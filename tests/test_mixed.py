"""混合（双适配器叠加）推理调度规则测试。"""
import threading

import numpy as np

from conftest import make_scheduler, x_vec, wait_done, wait_state, DIM_IN, DIM_OUT
from test_scheduler import install_gates, wait_until
from app.model import LinearLoRAModel
from app.scheduler import (
    SUCCESS, FAILED, REJECTED, LOADING, A_RESIDENT, LoRAScheduler,
)

RANKS = {"lora-small": 2, "lora-medium": 4, "lora-large": 8}


def _sizes():
    model = LinearLoRAModel(DIM_IN, DIM_OUT)
    return {a: model.adapter_nbytes(r) for a, r in RANKS.items()}


def _one_worker(limit):
    model = LinearLoRAModel(dim_in=DIM_IN, dim_out=DIM_OUT)
    metas = [{"id": a, "rank": r, "alpha": 16.0,
              "nbytes": model.adapter_nbytes(r)} for a, r in RANKS.items()]
    sched = LoRAScheduler(model=model, adapter_metas=metas,
                          memory_limit=limit, max_workers=1)
    sched._simulate_work = lambda *a, **k: None
    return sched


def test_mixed_numeric_formula_base_once(sizes):
    # 数值正确性：base 一次 + t·deltaA + (1-t)·deltaB，输出前 8 维与 L2 范数
    sched = make_scheduler(memory_limit=sum(sizes.values()))
    x = x_vec()
    rec = wait_done(sched, sched.submit(
        "lora-small", x, adapter_b_id="lora-medium", mix_t=0.3).id)
    assert rec.status == SUCCESS
    model = sched.model
    wa = sched.adapters["lora-small"].weights
    wb = sched.adapters["lora-medium"].weights
    expected = (
        model.base_output(x)
        + 0.3 * model.adapter_delta(x, wa, 2, 16.0)
        + 0.7 * model.adapter_delta(x, wb, 4, 16.0)
    )
    assert rec.result == [round(float(v), 6) for v in expected[:8]]
    assert len(rec.result) == 8
    assert abs(rec.result_norm - float(np.linalg.norm(expected))) < 1e-9
    sched.shutdown()


def test_mixed_request_is_single_row(sizes):
    sched = make_scheduler(memory_limit=sum(sizes.values()))
    rid = sched.submit("lora-small", x_vec(),
                       adapter_b_id="lora-medium", mix_t=0.5).id
    wait_done(sched, rid)
    rows = [r for r in sched.snapshot()["requests"] if r["id"] == rid]
    assert len(rows) == 1                       # 每笔混合请求只占一行
    assert rows[0]["is_mixed"] is True
    assert rows[0]["adapter_label"] == "lora-small × 0.5 + lora-medium × 0.5"
    sched.shutdown()


def test_each_fits_but_together_exceed_limit_completes(sizes):
    # 上限只够最大一个：单个都放得下，但 small+large 合起来超限仍要跑完
    limit = sizes["lora-large"]
    assert sizes["lora-small"] <= limit < sizes["lora-small"] + sizes["lora-large"]
    sched = make_scheduler(memory_limit=limit)
    rec = wait_done(sched, sched.submit(
        "lora-small", x_vec(), adapter_b_id="lora-large", mix_t=0.25).id)
    assert rec.status == SUCCESS
    assert sched.committed <= limit
    # 第一段 small 算完被 LRU 卸载，large 才能驻留
    assert sched.adapters["lora-small"].state != A_RESIDENT
    assert sched.adapters["lora-large"].state == A_RESIDENT
    assert sched.evictions >= 1
    sched.shutdown()


def test_first_stage_weights_releasable_while_waiting_second(sizes):
    # 等第二段权重时，第一段已算完且无人使用的权重必须可被卸载
    sched = make_scheduler(memory_limit=sizes["lora-large"], no_sleep=False)
    load_gates, _ = install_gates(sched, load_blocked=["lora-large"])
    rid = sched.submit("lora-small", x_vec(),
                       adapter_b_id="lora-large", mix_t=0.5).id
    import time
    end = time.time() + 5
    while time.time() < end:
        with sched._lock:
            rec = next(r for r in sched._requests if r.id == rid)
            if rec.mix_stage == 1 and sched.adapters["lora-small"].in_use == 0:
                break
        time.sleep(0.01)
    assert sched.adapters["lora-small"].in_use == 0
    load_gates["lora-large"].set()
    assert wait_done(sched, rid).status == SUCCESS
    assert sched.adapters["lora-small"].state != A_RESIDENT
    sched.shutdown()


def test_completes_with_single_worker(sizes):
    # 只有一个推理线程时混合请求也要跑完（等待期间不得占住该线程）
    sched = _one_worker(sizes["lora-large"])
    rec = wait_done(sched, sched.submit(
        "lora-small", x_vec(), adapter_b_id="lora-large", mix_t=0.4).id)
    assert rec.status == SUCCESS
    msgs = " ".join(e["message"] for e in rec.events)
    assert "第一段" in msgs and "第二段" in msgs
    sched.shutdown()


def test_waiting_does_not_hold_inference_thread(sizes):
    # 第二段加载被钉住期间，唯一工作线程仍能处理驻留适配器的普通请求
    sched = _one_worker(sizes["lora-large"] + sizes["lora-small"])
    load_gates, _ = install_gates(sched, load_blocked=["lora-large"])
    rid = sched.submit("lora-small", x_vec(),
                       adapter_b_id="lora-large", mix_t=0.5).id
    import time
    end = time.time() + 5
    while time.time() < end:
        with sched._lock:
            rec = next(r for r in sched._requests if r.id == rid)
            if (rec.mix_stage == 1 and rec.status == LOADING
                    and sched.adapters["lora-small"].in_use == 0):
                break
        time.sleep(0.01)
    # 驻留的 small 普通请求必须能被唯一线程立即服务
    normal = wait_done(sched, sched.submit("lora-small", x_vec()).id)
    assert normal.status == SUCCESS
    load_gates["lora-large"].set()
    assert wait_done(sched, rid).status == SUCCESS
    sched.shutdown()


def test_second_stage_load_failure_fails_whole_request(sizes):
    # 任一组加载失败：整笔报错、注明失败适配器与原因，并释放占用资源
    sched = make_scheduler(memory_limit=sum(sizes.values()),
                           fail_next=["lora-medium"])
    rec = wait_done(sched, sched.submit(
        "lora-small", x_vec(), adapter_b_id="lora-medium", mix_t=0.5).id)
    assert rec.status == FAILED
    assert "lora-medium" in rec.error and "加载失败" in rec.error and "损坏" in rec.error
    assert all(a.in_use == 0 for a in sched.adapters.values())
    # 第一段 small 已成功驻留，其额度保留；失败的 medium 不占额度
    assert sched.committed == sizes["lora-small"]
    sched.shutdown()


def test_first_stage_load_failure_releases_all(sizes):
    sched = make_scheduler(memory_limit=sum(sizes.values()),
                           fail_next=["lora-small"])
    rec = wait_done(sched, sched.submit(
        "lora-small", x_vec(), adapter_b_id="lora-medium", mix_t=0.5).id)
    assert rec.status == FAILED and "lora-small" in rec.error
    assert sched.committed == 0
    assert all(a.in_use == 0 for a in sched.adapters.values())
    sched.shutdown()


def test_mixed_validation_rejected(sizes):
    sched = make_scheduler(memory_limit=sum(sizes.values()))
    same = wait_done(sched, sched.submit(
        "lora-small", x_vec(), adapter_b_id="lora-small", mix_t=0.5).id)
    assert same.status == REJECTED and "不同" in same.error
    bad_t = wait_done(sched, sched.submit(
        "lora-small", x_vec(), adapter_b_id="lora-medium", mix_t=1.0).id)
    assert bad_t.status == REJECTED and "0 < t < 1" in bad_t.error
    unknown = wait_done(sched, sched.submit(
        "lora-small", x_vec(), adapter_b_id="nope", mix_t=0.5).id)
    assert unknown.status == REJECTED
    assert sched.committed == 0                  # 拒绝不占额度
    sched.shutdown()


def test_mixed_shares_load_batch_with_normal_request(sizes):
    # 混合请求与普通请求共用加载批次：同一适配器只加载一次
    sched = make_scheduler(memory_limit=sum(sizes.values()), load_delay=0.05)
    barrier = threading.Barrier(2)
    out = []

    def normal():
        barrier.wait()
        out.append(wait_done(sched, sched.submit("lora-medium", x_vec()).id))

    def mixed():
        barrier.wait()
        out.append(wait_done(sched, sched.submit(
            "lora-small", x_vec(), adapter_b_id="lora-medium", mix_t=0.5).id))

    ts = [threading.Thread(target=normal), threading.Thread(target=mixed)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=20)
    assert all(r.status == SUCCESS for r in out)
    assert sched.adapters["lora-medium"].load_attempts == 1
    sched.shutdown()


def test_mixed_concurrent_claim_balance_under_tight_limit(sizes):
    # 高并发 + 紧张额度：全部成功且 in_use 归零、额度不超限
    sched = make_scheduler(memory_limit=sizes["lora-large"])
    pairs = [("lora-small", "lora-medium"), ("lora-medium", "lora-large"),
             ("lora-small", "lora-large")]
    ids = []
    for i in range(30):
        a, b = pairs[i % len(pairs)]
        ids.append(sched.submit(a, x_vec(), adapter_b_id=b, mix_t=0.3).id)
    for _ in range(15):
        ids.append(sched.submit("lora-small", x_vec()).id)
    for rid in ids:
        rec = wait_done(sched, rid, timeout=30)
        assert rec.status == SUCCESS
    assert all(a.in_use == 0 for a in sched.adapters.values())
    assert sched.committed <= sched.memory_limit
    sched.shutdown()
