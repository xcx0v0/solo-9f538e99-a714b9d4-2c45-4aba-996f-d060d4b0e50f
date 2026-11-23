"""适配器内存调度器（本项目核心）。

内存规则
--------
* 启动时给定适配器权重内存上限（字节），基座模型不计入。
* 适配器一旦**开始加载**，就按完整大小计入 ``committed``，加载过程中
  其他适配器可用额度相应减少。
* 已驻留适配器的请求直接推理；同一适配器的并发请求只会触发一次加载，
  其余请求等待同一批加载（同一个 generation）完成。
* 用完的权重不主动卸载；只有新的加载装不下时，才按 LRU 顺序卸载
  处于闲置（``in_use == 0``）的已驻留适配器。
* 暂时装不下的请求挂起等待，直到有额度腾出再继续。
* 单个适配器超过内存上限：请求直接拒绝，不占用任何额度。
* 加载失败：本次加载的所有等待请求都收到错误，占用额度立即释放，
  后续请求会重新发起加载。
* 慢加载期间：已驻留的适配器继续接单；放得下的冷适配器也可以并行
  开始加载（多块适配器允许同时在途加载）。
"""
from __future__ import annotations

import itertools
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .model import LinearLoRAModel

# ---- 请求状态 ----
PENDING = "pending"        # 已提交，等待内存/加载
LOADING = "loading"        # 适配器加载中（请求在等权重）
RUNNING = "running"        # 权重就绪，推理中
SUCCESS = "success"
FAILED = "failed"
REJECTED = "rejected"

TERMINAL_STATES = {SUCCESS, FAILED, REJECTED}

# ---- 适配器状态 ----
A_UNLOADED = "unloaded"
A_LOADING = "loading"
A_RESIDENT = "resident"
A_FAILED = "failed"


@dataclass
class Adapter:
    id: str
    rank: int
    alpha: float
    nbytes: int
    state: str = A_UNLOADED
    weights: dict | None = None
    in_use: int = 0                 # 正在服务的请求数
    gen: int = 0                    # 当前加载批次编号
    load_attempts: int = 0          # 实际开始加载的次数
    load_successes: int = 0         # 加载成功次数
    last_used_at: float = 0.0       # LRU 依据（最近一次释放时刻）
    failed_gens: set = field(default_factory=set)  # 已失败的批次，唤醒等待者用
    last_error: str | None = None   # 最近一次加载失败原因


@dataclass
class RequestRecord:
    id: int
    adapter_id: str
    x: object
    status: str = PENDING
    detail: str = "排队中"
    result: list | None = None
    result_norm: float | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    wait_ms: float | None = None
    infer_ms: float | None = None
    loaded_for: bool = False        # 本次请求是否触发了实际加载
    claimed: bool = False           # 是否已认领（计入适配器 in_use）
    gen: int | None = None
    events: list = field(default_factory=list)

    # ---- 混合（双适配器叠加）请求字段；普通请求这些字段保持默认值 ----
    is_mixed: bool = False
    adapter_b_id: str | None = None
    mix_t: float = 0.0              # 第一个适配器增量的占比
    mix_stage: int = 0              # 0: 待处理 A+基座  1: 待处理 B  2: 完成
    base_out: object = None         # 只算一次的基座输出
    delta_a: object = None          # 第一段适配器增量（按原缩放）
    claimed_adapter: str | None = None
    infer_started_at: float | None = None
    fail_reason: str | None = None

    @property
    def adapter_ids(self) -> list[str]:
        """本请求涉及的全部适配器 id（普通请求只有一个）。"""
        if self.is_mixed:
            return [self.adapter_id, self.adapter_b_id]
        return [self.adapter_id]

    def add_event(self, message: str) -> None:
        self.events.append({"at": round(time.time(), 3), "message": message})


class LoRAScheduler:
    def __init__(
        self,
        model: LinearLoRAModel,
        adapter_metas: list[dict],
        memory_limit: int,
        load_delay: float = 2.0,
        infer_delay: float = 1.0,
        fail_next: list[str] | None = None,
        max_workers: int = 64,
        history: int = 200,
    ):
        self.model = model
        self.memory_limit = int(memory_limit)
        self.load_delay = float(load_delay)
        self.infer_delay = float(infer_delay)
        self.fail_next: set[str] = set(fail_next or [])
        self.max_workers = max_workers

        self.adapters: dict[str, Adapter] = {
            meta["id"]: Adapter(
                id=meta["id"], rank=meta["rank"], alpha=meta["alpha"],
                nbytes=int(meta["nbytes"]),
            )
            for meta in adapter_metas
        }

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._pool = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="lora-req"
        )
        self._req_seq = itertools.count(1)
        self._requests: deque[RequestRecord] = deque(maxlen=history)
        self.committed = 0             # 已占用额度（含加载中）
        self.evictions = 0
        self.current_loading: set[str] = set()  # 当前在途加载的适配器 id
        # 混合请求推进泵（pump）的合并提交标志：等待两段加载期间，
        # 混合请求只在条件变量上挂起、不占用任何推理工作线程
        self._pump_scheduled = False
        self._shutdown = False
        # 仍在进行中的混合请求 id；为空时 pump 不工作，
        # 纯普通请求场景的线程模型与原调度器完全一致
        self._active_mixed: set[int] = set()
        # 测试用：注册在此的 threading.Event 会在 teardown 时强制 set，
        # 避免阻塞在门闩上的 loader 线程跨测试泄漏
        self.test_gates: list = []

    # ------------------------------------------------------------------ #
    # 对外 API
    # ------------------------------------------------------------------ #
    def submit(self, adapter_id: str, x, *,
               adapter_b_id: str | None = None, mix_t: float | None = None) -> RequestRecord:
        """提交一次推理请求，立即返回记录；实际处理在线程池中进行。

        提供 ``adapter_b_id`` 时为**混合请求**：基座输出只算一次，两个适配器
        的增量按各自原缩放算出后分别乘 ``mix_t`` 与 ``1-mix_t`` 叠加。
        """
        is_mixed = adapter_b_id is not None
        with self._lock:
            record = RequestRecord(
                id=next(self._req_seq), adapter_id=adapter_id, x=x,
            )
            if is_mixed:
                record.is_mixed = True
                record.adapter_b_id = adapter_b_id
                record.mix_t = float(mix_t)
                record.detail = "混合请求排队中"
            record.add_event("请求已提交")
            self._requests.appendleft(record)

            # 入参校验（拒绝不占任何额度）
            adapter = self.adapters.get(adapter_id)
            if adapter is None:
                self._mark_terminal(record, REJECTED, f"未知适配器 {adapter_id}")
                return record
            if is_mixed:
                adapter_b = self.adapters.get(adapter_b_id)
                if adapter_b is None:
                    self._mark_terminal(record, REJECTED, f"未知适配器 {adapter_b_id}")
                    return record
                if adapter_b_id == adapter_id:
                    self._mark_terminal(
                        record, REJECTED, "混合推理必须选择两个不同的适配器"
                    )
                    return record
                if not (0.0 < float(mix_t) < 1.0):
                    self._mark_terminal(
                        record, REJECTED, "占比 t 必须满足 0 < t < 1"
                    )
                    return record
                involved = [adapter, adapter_b]
            else:
                involved = [adapter]

            # 单个适配器超限：直接拒绝，不占额度
            oversized = next(
                (a for a in involved if a.nbytes > self.memory_limit), None
            )
            if oversized is not None:
                self._mark_terminal(
                    record, REJECTED,
                    f"适配器大小 {self._fmt(oversized.nbytes)} 超过内存上限 "
                    f"{self._fmt(self.memory_limit)}",
                )
                return record

            if is_mixed:
                record.add_event(
                    f"混合请求：{adapter_id} 增量 × {record.mix_t:g} + "
                    f"{adapter_b_id} 增量 × {1 - record.mix_t:g}"
                )
                # 混合请求不经过 _process，由 pump 续驱推进；pump 等待时
                # 延迟重新入队、不占推理线程（单工作线程也能跑完）
                self._active_mixed.add(record.id)
                self._schedule_pump_locked()
                return record

        self._pool.submit(self._process, record)
        return record

    def update_config(self, *, load_delay=None, infer_delay=None) -> dict:
        with self._lock:
            if load_delay is not None:
                self.load_delay = max(0.0, float(load_delay))
            if infer_delay is not None:
                self.infer_delay = max(0.0, float(infer_delay))
            return {"load_delay": self.load_delay, "infer_delay": self.infer_delay}

    def set_fail_next(self, adapter_id: str, value: bool) -> Adapter:
        with self._lock:
            adapter = self.adapters.get(adapter_id)
            if adapter is None:
                raise KeyError(adapter_id)
            if value:
                self.fail_next.add(adapter_id)
            else:
                self.fail_next.discard(adapter_id)
            return adapter

    def snapshot(self) -> dict:
        """供网页轮询的整体状态快照。"""
        with self._lock:
            adapters = []
            for a in self.adapters.values():
                adapters.append({
                    "id": a.id,
                    "rank": a.rank,
                    "nbytes": a.nbytes,
                    "state": a.state,
                    "in_use": a.in_use,
                    "load_attempts": a.load_attempts,
                    "load_successes": a.load_successes,
                    "last_used_at": a.last_used_at,
                    "will_fail_next": a.id in self.fail_next,
                })
            requests = [
                {
                    "id": r.id,
                    "adapter_id": r.adapter_id,
                    "adapter_b_id": r.adapter_b_id,
                    "is_mixed": r.is_mixed,
                    "mix_t": r.mix_t if r.is_mixed else None,
                    "mix_stage": r.mix_stage if r.is_mixed else None,
                    "adapter_label": (
                        f"{r.adapter_id} × {r.mix_t:g} + {r.adapter_b_id} × {1 - r.mix_t:g}"
                        if r.is_mixed else r.adapter_id
                    ),
                    "status": r.status,
                    "detail": r.detail,
                    "error": r.error,
                    "result": r.result,
                    "result_norm": r.result_norm,
                    "wait_ms": r.wait_ms,
                    "infer_ms": r.infer_ms,
                    "loaded_for": r.loaded_for,
                    "events": list(r.events),
                }
                for r in self._requests
            ]
            counts = {s: 0 for s in (PENDING, LOADING, RUNNING, SUCCESS, FAILED, REJECTED)}
            for r in self._requests:
                counts[r.status] += 1
            return {
                "memory": {
                    "limit": self.memory_limit,
                    "committed": self.committed,
                    "free": self.memory_limit - self.committed,
                    "base_model_nbytes": self.model.base_nbytes,
                    "evictions": self.evictions,
                },
                "config": {
                    "load_delay": self.load_delay,
                    "infer_delay": self.infer_delay,
                    "max_workers": self.max_workers,
                    "dim_in": self.model.dim_in,
                    "dim_out": self.model.dim_out,
                },
                "adapters": adapters,
                "requests": requests,
                "counts": counts,
            }

    def clear_requests(self) -> None:
        with self._lock:
            active = [r for r in self._requests if r.status not in TERMINAL_STATES]
            kept_ids = {r.id for r in active}
            # 被清掉的混合请求不再需要 pump 推进
            self._active_mixed &= kept_ids
            self._requests = deque(active, maxlen=self._requests.maxlen)

    def shutdown(self) -> None:
        with self._lock:
            self._shutdown = True
            self._cond.notify_all()
        self.force_release_test_gates()
        self._pool.shutdown(wait=False)

    def force_release_test_gates(self) -> None:
        """测试辅助：解除所有已注册门闩，放行被挂起的加载/推理线程。"""
        for gate in list(self.test_gates):
            gate.set()

    # ------------------------------------------------------------------ #
    # 混合请求推进泵（pump）：事件驱动 + 延迟重排兜底
    #
    # 混合请求分两段串行计算。等待权重加载 / 等待内存腾出时，pump 任务直接
    # 结束并把自己延迟重新排到线程池队列尾部，**不占用 ThreadPoolExecutor
    # 的推理线程**；加载完成、认领释放、LRU 腾挪等事件会提前重排 pump 续驱。
    # 因此 max_workers=1 时混合请求也能完整跑完（唯一工作线程只在真正做
    # NumPy 计算的瞬间被占用，等待期间可正常服务队列里的普通请求）。
    # ------------------------------------------------------------------ #
    def _schedule_pump_locked(self) -> None:
        """调用时持锁。合并提交：同一时刻最多一个 pump 任务在线程池里。"""
        if self._shutdown or self._pump_scheduled or not self._active_mixed:
            return
        self._pump_scheduled = True
        try:
            self._pool.submit(self._pump)
        except RuntimeError:
            # 线程池已关闭（进程退出 / 测试 teardown）
            self._pump_scheduled = False

    def schedule_pump(self) -> None:
        with self._lock:
            self._schedule_pump_locked()

    # pump 无法推进时，延迟多久把自己重新排到线程池队列尾部
    _PUMP_RETRY_SECONDS = 0.05

    def _pump(self) -> None:
        """推进混合请求的**单次**扫描；绝不占着工作线程睡眠。

        一次调用在锁内扫描所有进行中的混合请求：
        * 可立即计算的 -> 释放锁、锁外跑 NumPy，随后再排一个 pump 续驱；
        * 可发起/加入加载的 -> 完成状态迁移（每笔每次扫描最多一次）；
        * 全部在等待（加载中 / 等内存）-> 本任务直接结束并把自己**延迟
          重新入队**，把工作线程让给队列里的普通请求。

        这样混合请求等待两段加载期间不持有任何推理线程：加载完成等事件会
        立即提前重排 pump，延迟重排只是兜底，因此 ``max_workers=1`` 时
        混合请求与普通请求都能被调度到、整笔混合推理也能跑完。
        """
        try:
            task = None
            with self._lock:
                if self._shutdown:
                    self._pump_scheduled = False
                    return
                # 每笔请求每次扫描最多做一次状态迁移，
                # 避免对 LOADING/等内存记录反复迁移形成持锁死循环
                handled: set[int] = set()
                progressed = True
                while progressed and task is None:
                    progressed = False
                    for rid in list(self._active_mixed):
                        if rid in handled:
                            continue
                        record = next(
                            (r for r in self._requests if r.id == rid), None
                        )
                        if record is None or record.status in TERMINAL_STATES:
                            self._active_mixed.discard(rid)
                            handled.add(rid)
                            continue
                        handled.add(rid)
                        result = self._advance_mixed_locked(record)
                        if result is None:
                            continue  # 本笔在等内存/加载，看下一笔
                        kind, rec, adapter, weights = result
                        progressed = True
                        if kind == "compute":
                            task = (rec, adapter, weights)
                            break
                        # kind == "loading"：已发起/加入加载，继续推进其余请求

                if task is None:
                    # 清理已终结项
                    self._active_mixed = {
                        rid for rid in self._active_mixed
                        if any(r.id == rid and r.status not in TERMINAL_STATES
                               for r in self._requests)
                    }
                    self._pump_scheduled = False
                    if self._active_mixed:
                        # 让出线程：延迟后把 pump 重新排到队列尾部。
                        # 加载完成/释放等事件会通过 _schedule_pump_locked 提前唤醒
                        self._schedule_pump_delayed(self._PUMP_RETRY_SECONDS)
                    return

            # 锁外执行计算（混合请求唯一真正占用推理线程的时刻）
            record, adapter, weights = task
            self._run_mixed_compute(record, adapter, weights)
            # 计算后续驱到下一段。当前 pump 任务尚未退出、_pump_scheduled
            # 仍为 True，直接 schedule 会被合并跳过，因此先清标志再排程；
            # 若此刻已无进行中的混合请求则自然不再排程
            with self._lock:
                self._pump_scheduled = False
                self._schedule_pump_locked()
                if self._active_mixed and not self._pump_scheduled:
                    # 兜底：极端竞争下没排上，用延迟任务保证续驱不丢
                    self._schedule_pump_delayed(self._PUMP_RETRY_SECONDS)
        except Exception:  # pragma: no cover - 防御性：泵任务绝不能静默死掉
            with self._lock:
                self._pump_scheduled = False
            self._schedule_pump_delayed(self._PUMP_RETRY_SECONDS)

    def _schedule_pump_delayed(self, delay: float) -> None:
        """延迟后重新排程 pump；用一次性守护定时器，不占推理工作线程。"""
        if self._shutdown:
            return
        timer = threading.Timer(delay, self._pump_timer_fired)
        timer.daemon = True
        timer.name = "lora-pump-retry"
        timer.start()

    def _pump_timer_fired(self) -> None:
        with self._lock:
            self._schedule_pump_locked()

    def _current_adapter_locked(self, record: RequestRecord) -> "Adapter":
        """混合请求当前阶段需要的适配器（stage 0 -> A，stage 1 -> B）。"""
        aid = record.adapter_id if record.mix_stage == 0 else record.adapter_b_id
        return self.adapters[aid]

    def _advance_mixed_locked(self, record: RequestRecord):
        """调用时持锁。推进单笔混合请求一个步骤。

        返回 ``None`` 表示本笔当前无法推进（等待内存 / 等待加载）；
        返回 ``("compute", record, adapter, weights)`` 表示可在锁外执行计算；
        返回 ``("loading", ...)`` 表示已发起/加入加载，需重新等待事件。
        """
        adapter = self._current_adapter_locked(record)

        # 复查本请求正在等待的那一批加载是否已失败：整笔报错并注明适配器
        if record.gen is not None and record.gen in adapter.failed_gens:
            self._release_claim(adapter, record)
            self._fail_mixed_locked(
                record,
                f"适配器 {adapter.id} 加载失败（第 {record.gen} 批）："
                f"{adapter.last_error or '未知原因'}",
            )
            return None

        if adapter.state == A_RESIDENT:
            # 已驻留：直接认领（与普通请求共用权重缓存与 in_use 计数）
            self._claim(adapter, record)
            adapter.last_used_at = time.time()
            if record.gen != adapter.gen:
                record.gen = adapter.gen
            if record.started_at is None:
                record.started_at = time.time()
            if record.mix_stage == 0:
                record.status = RUNNING
                record.detail = f"第一段：{adapter.id} 已驻留，计算基座输出与增量"
                record.add_event(f"命中已驻留权重 {adapter.id}，开始第一段计算")
            else:
                record.status = RUNNING
                record.detail = f"第二段：{adapter.id} 已驻留，计算增量并合成"
                record.add_event(f"命中已驻留权重 {adapter.id}，开始第二段计算")
            return ("compute", record, adapter, adapter.weights)

        if adapter.state == A_LOADING:
            # 复用同一加载批次（与普通请求共享 gen），只等不重复加载
            self._claim(adapter, record)
            record.status = LOADING
            record.gen = adapter.gen
            record.detail = (
                f"等待适配器 {adapter.id} 加载（第 {adapter.gen} 批，复用并发加载，"
                f"不额外占用推理线程）"
            )
            record.add_event(record.detail)
            return ("loading", record, adapter, None)

        # UNLOADED / FAILED：尝试发起新加载（复用普通请求的腾挪/计额逻辑）
        if not self._try_start_load_locked(adapter, record):
            record.status = PENDING
            record.detail = (
                f"等待内存腾出（{adapter.id} 需要 {self._fmt(adapter.nbytes)}，"
                f"空闲 {self._fmt(self.memory_limit - self.committed)}）"
            )
            if not record.events or record.events[-1]["message"] != record.detail:
                record.add_event(record.detail)
            return None

        # 已开始加载：立即认领，加载全程占住 in_use，杜绝被误 LRU 卸载
        self._claim(adapter, record)
        record.status = LOADING
        record.loaded_for = True
        record.gen = adapter.gen
        if record.started_at is None:
            record.started_at = time.time()
        record.add_event(f"触发适配器 {adapter.id} 加载（第 {adapter.gen} 批）")
        self._cond.notify_all()
        return ("loading", record, adapter, None)

    def _run_mixed_compute(self, record: RequestRecord,
                           adapter: Adapter, weights: dict) -> None:
        """锁外执行一段 NumPy 计算（这是混合请求唯一占用推理线程的时刻）。"""
        t0 = time.time()
        try:
            if record.mix_stage == 0:
                # 第一段：基座输出整笔只算这一次 + 适配器 A 的增量（原缩放）
                self._simulate_work(
                    self.infer_delay, reason="推理", adapter_id=adapter.id
                )
                base = self.model.base_output(record.x)
                delta = self.model.adapter_delta(
                    record.x, weights, adapter.rank, adapter.alpha
                )
                stage_ms = round((time.time() - t0) * 1000, 1)
                with self._lock:
                    record.base_out = base
                    record.delta_a = delta
                    if record.infer_started_at is None:
                        record.infer_started_at = t0
                    # 第一段完成：释放 A。已算完且无人使用的权重可被 LRU 卸载
                    self._release_claim(adapter, record)
                    adapter.last_used_at = time.time()
                    record.mix_stage = 1
                    record.status = PENDING
                    record.detail = (
                        f"第一段 {adapter.id} 完成（{stage_ms} ms），"
                        f"等待第二段适配器 {record.adapter_b_id}"
                    )
                    record.add_event(
                        f"基座输出与 {adapter.id} 增量计算完成，释放该权重认领；"
                        f"若闲置可被卸载"
                    )
                    self._cond.notify_all()
                    self._schedule_pump_locked()
                return

            # 第二段：适配器 B 的增量（原缩放），再按 t / 1-t 加权合成
            self._simulate_work(
                self.infer_delay, reason="推理", adapter_id=adapter.id
            )
            delta_b = self.model.adapter_delta(
                record.x, weights, adapter.rank, adapter.alpha
            )
            y = record.base_out + record.mix_t * record.delta_a \
                + (1.0 - record.mix_t) * delta_b
            stage_ms = round((time.time() - t0) * 1000, 1)
            with self._lock:
                if record.infer_started_at is None:
                    record.infer_started_at = t0
                self._release_claim(adapter, record)
                adapter.last_used_at = time.time()
                record.mix_stage = 2
                record.status = SUCCESS
                record.detail = "混合推理成功"
                record.result = [round(float(v), 6) for v in y[:8]]
                record.result_norm = float(np.linalg.norm(y))
                record.finished_at = time.time()
                record.infer_ms = round(
                    (record.finished_at - record.infer_started_at) * 1000, 1
                )
                record.wait_ms = round(
                    (record.infer_started_at - record.created_at) * 1000, 1
                )
                record.add_event(
                    f"第二段 {adapter.id} 增量计算完成（{stage_ms} ms）；"
                    f"按 t={record.mix_t:g} 合成，L2 范数 {record.result_norm:.4f}"
                )
                self._active_mixed.discard(record.id)
                self._cond.notify_all()
                self._schedule_pump_locked()
        except Exception as exc:
            with self._lock:
                self._release_claim(adapter, record)
                adapter.last_used_at = time.time()
                self._fail_mixed_locked(
                    record, f"适配器 {adapter.id} 计算失败：{exc!r}"
                )
                self._cond.notify_all()

    def _fail_mixed_locked(self, record: RequestRecord, message: str) -> None:
        """调用时持锁。整笔混合请求失败：注明失败适配器与原因，释放占用资源。"""
        # 释放当前仍持有的认领（同一时刻最多一个，且按适配器精确配对，
        # 不会重复扣减）；第一段完成后 A 早已释放，这里通常只剩当前段
        if record.claimed and record.claimed_adapter is not None:
            held = self.adapters.get(record.claimed_adapter)
            if held is not None:
                self._release_claim(held, record)
        record.fail_reason = message
        record.base_out = None
        record.delta_a = None
        self._mark_terminal(record, FAILED, message)

    # ------------------------------------------------------------------ #
    # 请求处理主循环（工作线程内运行）
    # ------------------------------------------------------------------ #
    def _process(self, record: RequestRecord) -> None:
        while True:
            with self._lock:
                adapter = self.adapters[record.adapter_id]

                # 唤醒后复查：本请求等待的那一批加载已经失败
                if record.gen is not None and record.gen in adapter.failed_gens:
                    self._release_claim(adapter, record)
                    self._mark_terminal(
                        record, FAILED,
                        f"适配器 {adapter.id} 加载失败（第 {record.gen} 批）",
                    )
                    return

                if adapter.state == A_RESIDENT:
                    # 已驻留：慢加载期间也照常接单。
                    # 若是从加载等待转来的，之前已认领；新请求在此认领一次。
                    self._claim(adapter, record)
                    adapter.last_used_at = time.time()
                    record.status = RUNNING
                    record.detail = "适配器已驻留，直接推理"
                    record.add_event("命中已驻留权重，开始推理")
                    if record.started_at is None:
                        record.started_at = time.time()
                    weights = adapter.weights
                    break

                if adapter.state == A_LOADING:
                    # 同适配器并发请求：复用同一次加载，只等不重复加载。
                    # 加入等待即认领，保证加载完成前 in_use>=1，绝不被误卸载。
                    self._claim(adapter, record)
                    record.status = LOADING
                    record.gen = adapter.gen
                    record.detail = f"等待适配器加载（第 {adapter.gen} 批，复用并发加载）"
                    record.add_event(record.detail)
                    self._cond.wait(timeout=30)
                    continue

                # adapter.state in (UNLOADED, FAILED)：尝试发起一次新加载
                if not self._try_start_load_locked(adapter, record):
                    record.status = PENDING
                    record.detail = (
                        f"等待内存腾出（需要 {self._fmt(adapter.nbytes)}，"
                        f"空闲 {self._fmt(self.memory_limit - self.committed)}）"
                    )
                    if not record.events or record.events[-1]["message"] != record.detail:
                        record.add_event(record.detail)
                    self._cond.wait(timeout=30)
                    continue

                # 已开始加载：发起者立即认领，在加载全程占住 in_use
                self._claim(adapter, record)
                record.status = LOADING
                record.loaded_for = True
                record.gen = adapter.gen
                if record.started_at is None:
                    record.started_at = time.time()
                record.add_event(f"触发适配器加载（第 {adapter.gen} 批）")
                self._cond.notify_all()

            # 加载由独立 loader 线程执行；本请求等待加载完成通知
            with self._cond:
                self._cond.wait(timeout=30)
            # 回到循环顶部复查状态 / failed_gens
            continue

        # ---- 权重已就绪，锁外执行 NumPy 推理（模拟慢推理）----
        t0 = time.time()
        try:
            self._simulate_work(
                self.infer_delay, reason="推理", adapter_id=adapter.id
            )
            y = self.model.forward(record.x, weights, adapter.rank, adapter.alpha)
            infer_ms = round((time.time() - t0) * 1000, 1)
            result = [round(float(v), 6) for v in y[:8]]
            with self._lock:
                self._release_claim(adapter, record)
                adapter.last_used_at = time.time()
                record.status = SUCCESS
                record.detail = "推理成功"
                record.result = result
                record.result_norm = float(np.linalg.norm(y))
                record.infer_ms = infer_ms
                record.finished_at = time.time()
                record.wait_ms = round((record.started_at - record.created_at) * 1000, 1)
                record.add_event(f"推理完成，用时 {infer_ms} ms；权重保留在内存")
                # 释放认领后适配器可能变闲置，唤醒排队者以触发 LRU 腾挪
                self._cond.notify_all()
                self._schedule_pump_locked()
        except Exception as exc:  # pragma: no cover - 防御性分支
            with self._lock:
                self._release_claim(adapter, record)
                adapter.last_used_at = time.time()
                self._mark_terminal(record, FAILED, f"推理异常: {exc!r}")
                self._cond.notify_all()
                self._schedule_pump_locked()

    def _claim(self, adapter: Adapter, record: RequestRecord) -> None:
        """调用时持锁。每个请求同一时刻只认领一个适配器。

        对**同一适配器**重复认领是幂等的（pump 多轮扫描、复用加载批次时
        会重复进入），不会重复累加 ``in_use``；只有当请求尚未认领、或此前
        认领的是另一个适配器时才计数。
        """
        if record.claimed and record.claimed_adapter == adapter.id:
            return  # 已认领该适配器：幂等，不重复计数
        if record.claimed:
            # 理论上不应发生：切换适配器前必须先释放旧认领
            self.adapters[record.claimed_adapter].in_use -= 1
        adapter.in_use += 1
        record.claimed = True
        record.claimed_adapter = adapter.id

    def _release_claim(self, adapter: Adapter, record: RequestRecord) -> None:
        """调用时持锁。仅当当前认领的正是该适配器时才释放，保证计数平衡。"""
        if record.claimed and record.claimed_adapter == adapter.id:
            adapter.in_use -= 1
            record.claimed = False
            record.claimed_adapter = None

    # ------------------------------------------------------------------ #
    # 加载 / 卸载
    # ------------------------------------------------------------------ #
    def _try_start_load_locked(self, adapter: Adapter, record: RequestRecord) -> bool:
        """调用时持锁。尝试为冷适配器腾空间并开始加载。"""
        need = adapter.nbytes

        # 空间不足：按 LRU 卸载闲置的已驻留适配器（加载中的不能动）
        if self.committed + need > self.memory_limit:
            idle = [
                a for a in self.adapters.values()
                if a.state == A_RESIDENT and a.in_use == 0
            ]
            idle.sort(key=lambda a: a.last_used_at)
            for victim in idle:
                if self.committed + need <= self.memory_limit:
                    break
                self.committed -= victim.nbytes
                victim.state = A_UNLOADED
                victim.weights = None
                self.evictions += 1
                record.add_event(
                    f"空间不足，按 LRU 卸载闲置适配器 {victim.id}，"
                    f"释放 {self._fmt(victim.nbytes)}"
                )

        if self.committed + need > self.memory_limit:
            return False  # 腾不出：调用方挂起等待

        # 加载中的权重按完整大小立即计入额度
        self.committed += need
        adapter.gen += 1
        adapter.state = A_LOADING
        adapter.weights = None
        adapter.load_attempts += 1
        adapter.last_used_at = time.time()
        threading.Thread(
            target=self._loader, args=(adapter.id, adapter.gen),
            name=f"loader-{adapter.id}-{adapter.gen}", daemon=True,
        ).start()
        return True

    def _loader(self, adapter_id: str, gen: int) -> None:
        """模拟磁盘读取 / 构造权重的慢加载过程。"""
        with self._lock:
            adapter = self.adapters[adapter_id]
            delay = self.load_delay
            will_fail = adapter_id in self.fail_next
            rank = adapter.rank
            nbytes = adapter.nbytes
            self.current_loading.add(adapter_id)
        if will_fail:
            # 一次性故障标记：只影响这一次加载
            with self._lock:
                self.fail_next.discard(adapter_id)

        try:
            self._simulate_work(
                delay, reason="加载", adapter_id=adapter_id
            )
            if will_fail:
                raise RuntimeError(f"模拟加载失败：{adapter_id} 权重文件损坏")
            weights = self.model.build_adapter(adapter_id, rank)
            actual = int(weights["A"].nbytes + weights["B"].nbytes)
            if actual != nbytes:  # pragma: no cover - 防御性校验
                raise RuntimeError(f"权重大小不一致: {actual} != {nbytes}")
        except Exception as exc:
            reason = str(exc) or repr(exc)
            with self._lock:
                self.current_loading.discard(adapter_id)
                if adapter.state == A_LOADING and adapter.gen == gen:
                    adapter.state = A_FAILED
                    adapter.weights = None
                    adapter.last_error = reason
                    # 注意：gen 保持单调递增、不复用，避免与 failed_gens 冲突
                    self.committed -= nbytes  # 失败立即释放额度
                    adapter.failed_gens.add(gen)
                    # 只保留最近若干批次记录，避免无界增长
                    adapter.failed_gens = set(sorted(adapter.failed_gens)[-16:])
                    self._cond.notify_all()  # 唤醒本次加载的全部等待者
                    self._schedule_pump_locked()
            return

        with self._lock:
            if adapter.state == A_LOADING and adapter.gen == gen:
                adapter.state = A_RESIDENT
                adapter.weights = weights
                adapter.load_successes += 1
                adapter.last_used_at = time.time()
                adapter.last_error = None
                self.current_loading.discard(adapter_id)
                self._cond.notify_all()  # 唤醒等待同一批加载的请求
                self._schedule_pump_locked()

    # ------------------------------------------------------------------ #
    # 工具方法
    # ------------------------------------------------------------------ #
    def _simulate_work(self, seconds: float, *, reason: str,
                       adapter_id: str | None = None) -> None:
        """可被测试 monkeypatch 的睡眠点。"""
        if seconds > 0:
            time.sleep(seconds)

    def _mark_terminal(self, record: RequestRecord, status: str, message: str) -> None:
        """调用时持锁。"""
        record.status = status
        record.detail = message
        record.error = message if status != SUCCESS else None
        record.finished_at = time.time()
        if record.started_at is not None:
            record.wait_ms = round((record.started_at - record.created_at) * 1000, 1)
        record.add_event(message)
        if record.is_mixed:
            self._active_mixed.discard(record.id)
        self._cond.notify_all()
        self._schedule_pump_locked()

    @staticmethod
    def _fmt(num_bytes: int) -> str:
        value = float(num_bytes)
        for unit in ("B", "KiB", "MiB", "GiB"):
            if value < 1024 or unit == "GiB":
                return f"{value:.1f}{unit}" if unit != "B" else f"{int(value)}B"
            value /= 1024
        return f"{value:.1f}GiB"
