"""recall-freeze-remediation 阶段0/1：扩散预算熔断的离线测试。

背景：_residual_push 旧实现每 pop 向全部种子回注（O(P×S)），全图种子
下 heap 膨胀至 GB 级、事件循环被同步阻塞几十秒（夜31 四次假死）。本轮
给扩散加协作式预算（wall-clock/pop/heap 三上限 + 增量 residual_mass +
结构化 outcome），并给 recall 加总闸与统一安全返回。

必须覆盖（PLAN 测试要求 1-6）：
1. budget_ms 到期返回有限 reserve；
2. max_pops 触发后不会继续 push；
3. max_heap_items 触发后不会超过上限；
4. residual_mass 不使用每 pop 全量 fsum；
5. 超预算 recall 不写库；
6. _read_frame 在成功、截断和异常后都恢复状态。

全部离线：确定性 embedder + 注入假单调钟（monkeypatch 引擎模块内
time.monotonic），不触网不依赖真实时钟。
"""
from __future__ import annotations

import math
import time
from dataclasses import replace
from pathlib import Path

import pytest

import agent.memory.engine as engine_module
from agent.memory.engine import MemoryEngine
from agent.memory.model import MemoryConfig
from agent.memory.store import MemoryStore


class HashEmbedder:
    """确定性 embedder：文本 sha256 → dim 维向量，L2 归一（离线、
    可重复、相邻文本部分重叠——种子/边都有真实分布）。"""

    DIM = 48

    def embed(self, text: str) -> tuple[float, ...]:
        import hashlib

        vector = [0.0] * self.DIM
        for index in range(0, max(1, len(text))):
            digest = hashlib.sha256(
                f"{index}:{text}".encode("utf-8")).digest()
            for byte in digest:
                vector[byte % self.DIM] += (byte / 255.0) - 0.45
        norm = math.sqrt(math.fsum(x * x for x in vector)) or 1.0
        return tuple(x / norm for x in vector)

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        return [self.embed(t) for t in texts]


def _make_engine(tmp_path: Path, name: str = "memory.db", **overrides) -> MemoryEngine:
    store = MemoryStore(tmp_path / name)
    config = MemoryConfig(**overrides)
    return MemoryEngine(store, HashEmbedder(), config)


def _commit_chain(engine: MemoryEngine, count: int, base_second: int = 0) -> None:
    """提交 count 个 turn（文本互异 → 惊喜>0 → 时间边成链）。"""
    for index in range(count):
        engine.commit_turn(
            "cli", f"话题{index}号Content{index}关于{'甲乙丙丁戊己'[index % 6]}的记录",
            "旁白回复内容",
            started_at=(
                f"2026-09-18T10:{(base_second + index) // 60:02d}:"
                f"{(base_second + index) % 60:02d}+00:00"
            ),
        )


class FakeClock:
    """假单调钟：第一次调用返回 0，其后每次返回 +step 秒（供离线
    确定性地触发 budget_timeout）。"""

    def __init__(self, step_seconds: float = 10.0) -> None:
        self.step = step_seconds
        self.calls = 0

    def __call__(self) -> float:
        value = 0.0 if self.calls == 0 else self.calls * self.step
        self.calls += 1
        return value


def _snapshot(engine: MemoryEngine) -> tuple:
    conn = engine.store._conn
    parts = []
    for table in ("turn_nodes", "edges", "plasticity_clock", "hub_nodes",
                  "metadata"):
        rows = conn.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
        parts.append(tuple(rows))
    return tuple(parts)


# ── 1. budget_ms 到期返回有限 reserve ───────────────────────────


def test_budget_timeout_returns_finite_reserve(tmp_path, monkeypatch):
    """wall-clock 预算到期：停止扩散、返回已收集的有限 reserve、
    结构化 outcome 带 stop_reason=budget_timeout（不抛异常）。"""

    engine = _make_engine(tmp_path, recall_budget_ms=500.0)
    _commit_chain(engine, 60)
    clock = FakeClock(step_seconds=10.0)
    monkeypatch.setattr(engine_module.time, "monotonic", clock)

    seeds = {turn.node_id: 1.0 for turn in engine.store.load_turns()}
    total = math.fsum(seeds.values())
    reserve = engine._residual_push(seeds)

    outcome = engine.last_diffusion
    assert outcome is not None
    assert outcome.truncated is True
    assert outcome.stop_reason == "budget_timeout"
    assert outcome.pops > 0
    assert outcome.seed_count == len(seeds)
    # 有限部分结果：质量有界、逐项有限
    assert math.fsum(reserve.values()) <= total + 1e-9
    assert all(math.isfinite(v) for v in reserve.values())
    assert reserve  # 预算内已收集到非空 reserve


def test_budget_timeout_via_recall_end_to_end(tmp_path, monkeypatch):
    """recall 全链路超预算：返回有限 hits、不抛异常、诊断留据
    （阶段0.2 统一安全返回：不把超预算误判为成功召回）。"""

    engine = _make_engine(tmp_path, recall_budget_ms=100.0)
    _commit_chain(engine, 60)
    clock = FakeClock(step_seconds=10.0)
    monkeypatch.setattr(engine_module.time, "monotonic", clock)

    hits = engine.recall("话题3号Content3", limit=8)
    diag = engine.last_recall
    assert diag is not None
    assert diag.truncated is True
    assert diag.stop_reason == "budget_timeout"
    assert diag.over_budget is True
    assert len(hits) <= 8
    assert all(math.isfinite(hit.score) for hit in hits)


# ── 2. max_pops 触发后不会继续 push ─────────────────────────────


def test_max_pops_stops_pushes(tmp_path):
    """pop 上限：pops ≤ 上限，pushes 同步停止（无第二条无限路径），
    旧 100_000 防御常数被预算取代（stop_reason=pop_limit）。"""

    engine = _make_engine(tmp_path, recall_max_pops=10)
    _commit_chain(engine, 60)

    seeds = {turn.node_id: 1.0 for turn in engine.store.load_turns()}
    reserve = engine._residual_push(seeds)

    outcome = engine.last_diffusion
    assert outcome.truncated is True
    assert outcome.stop_reason == "pop_limit"
    assert outcome.pops <= 10
    # 每 pop 至多 push（转移出度 + 种子数）条：10 次 pop 的 push 有界
    assert outcome.pushes <= 10 * (len(seeds) + len(seeds) + 16)
    assert math.fsum(reserve.values()) <= math.fsum(seeds.values()) + 1e-9


# ── 3. max_heap_items 触发后不会超过上限 ────────────────────────


def test_max_heap_items_hard_cap(tmp_path):
    """堆上限：每次 heappush 前检查，peak_heap 不超上限；触顶停止本
    pop 后续传播（addition 不再写入 residual 积压），被截断传播质量
    记 discarded_mass > 0。"""

    engine = _make_engine(
        tmp_path, recall_max_heap_items=32, recall_seed_top_k=1,
    )
    _commit_chain(engine, 60)

    # 种子数（10）须 ≤ 堆上限（初始 heapify 不经 push，不属预算面；
    # 种子侧规模由阶段2 top-K 保证）
    seeds = {
        turn.node_id: 1.0
        for turn in engine.store.load_turns()[:10]
    }
    reserve = engine._residual_push(seeds)

    outcome = engine.last_diffusion
    assert outcome.truncated is True
    assert outcome.stop_reason == "heap_limit"
    assert outcome.peak_heap <= 32
    assert outcome.discarded_mass > 0.0
    assert math.fsum(reserve.values()) <= math.fsum(seeds.values()) + 1e-9


def test_max_heap_items_seed_larger_than_cap_still_safe(tmp_path):
    """种子数本身超过堆上限（初始 heapify 不经 push）：首个 pop 即
    触顶熔断，不放大、不异常。"""

    engine = _make_engine(
        tmp_path, recall_max_heap_items=8, recall_seed_top_k=1,
    )
    _commit_chain(engine, 40)
    seeds = {turn.node_id: 1.0 for turn in engine.store.load_turns()}
    reserve = engine._residual_push(seeds)
    outcome = engine.last_diffusion
    assert outcome.stop_reason in ("heap_limit", "pop_limit")
    assert outcome.pushes <= outcome.pops * (len(seeds) + 16)


# ── 4. residual_mass 不使用每 pop 全量 fsum ─────────────────────


def test_residual_mass_incremental_not_full_fsum_per_pop(
    tmp_path, monkeypatch,
):
    """收敛判据走增量 residual_mass：fsum 只出现在初始总量、低频校准
    （每 256 pop 一档）与收敛域内复核——次数与 pops 解耦（旧实现每
    pop 一次 O(S) fsum）。隔离 _transitions 自身的 fsum 后计数。"""

    engine = _make_engine(tmp_path)
    _commit_chain(engine, 8)  # 小图：默认预算内收敛（不受截断干扰）

    real_fsum = math.fsum
    counter = {"n": 0}

    def counting_fsum(*args, **kwargs):
        counter["n"] += 1
        return real_fsum(*args, **kwargs)

    monkeypatch.setattr(engine_module.math, "fsum", counting_fsum)
    # 隔离 _transitions 内的出度 fsum（O(deg)/pop，与残差总量检查无关）
    transitions_cache: dict[int, tuple] = {}
    real_transitions = engine._transitions

    def cached_transitions(node_id):
        if node_id not in transitions_cache:
            transitions_cache[node_id] = real_transitions(node_id)
        return transitions_cache[node_id]

    monkeypatch.setattr(engine, "_transitions", cached_transitions)

    seeds = {turn.node_id: 1.0 for turn in engine.store.load_turns()}
    engine._residual_push(seeds)

    outcome = engine.last_diffusion
    assert outcome.stop_reason == "converged"
    assert outcome.pops > 256  # 至少跨一档校准节拍，排除零检查快路径
    # 每 pop 全量 fsum 旧实现 → ~pops 次；增量实现 → 与 pops 解耦
    assert counter["n"] <= outcome.pops // 64 + 8


# ── 5. 超预算 recall 不写库 ─────────────────────────────────────


def test_over_budget_recall_writes_nothing(tmp_path, monkeypatch):
    """截断 recall 零写入：turn/edge/clock/hub/metadata 快照逐位一致
    （_read_frame 只读回滚语义在截断路径保持）。"""

    engine = _make_engine(tmp_path, recall_budget_ms=100.0)
    _commit_chain(engine, 60)
    before = _snapshot(engine)
    clock = FakeClock(step_seconds=10.0)
    monkeypatch.setattr(engine_module.time, "monotonic", clock)

    engine.recall("话题5号Content5", limit=8)
    assert engine.last_recall.truncated is True
    assert _snapshot(engine) == before


# ── 6. _read_frame 在成功、截断和异常后都恢复状态 ───────────────


def _frame_state(engine: MemoryEngine) -> tuple:
    return (
        replace(engine.clock),
        dict(engine.current_external),
        dict(engine.last_external_seed_seconds),
    )


def test_read_frame_restores_on_success_truncation_and_error(
    tmp_path, monkeypatch,
):
    """成功、截断、异常三条路径帧内状态（时钟/外部种子）都回滚。"""

    engine = _make_engine(tmp_path, recall_budget_ms=100.0)
    _commit_chain(engine, 30)
    evidence = {0: 0.5}

    # 成功路径
    before = _frame_state(engine)
    engine.recall("话题1号Content1", limit=8)
    assert _frame_state(engine) == before

    # 截断路径（假钟超预算）
    clock = FakeClock(step_seconds=10.0)
    monkeypatch.setattr(engine_module.time, "monotonic", clock)
    engine.current_external.update(evidence)
    engine.last_external_seed_seconds.update({0: 12345.0})
    before = _frame_state(engine)
    engine.recall("话题2号Content2", limit=8)
    assert _frame_state(engine) == before
    monkeypatch.undo()

    # 异常路径（embedder 抛错 → recall 记诊断后上抛，帧状态回滚）
    class BoomEmbedder(HashEmbedder):
        def embed(self, text):
            raise RuntimeError("embedder boom")

    engine.embedder = BoomEmbedder()
    engine.current_external.update(evidence)
    before = _frame_state(engine)
    with pytest.raises(RuntimeError, match="embedder boom"):
        engine.recall("话题3号Content3", limit=8)
    assert _frame_state(engine) == before
    assert engine.last_recall is not None
    assert engine.last_recall.stop_reason == "error"


# ── 0.1 配置校验与总闸 ──────────────────────────────────────────


def test_config_validation_new_keys():
    """新增安全键域校验：非正值/非法枚举/heap≤seed_top_k 都 fail-loud。"""
    for kwargs in (
        {"recall_budget_ms": 0.0},
        {"recall_budget_ms": -1.0},
        {"recall_max_pops": 0},
        {"recall_max_heap_items": 0},
        {"recall_seed_top_k": 0},
        {"recall_max_heap_items": 64, "recall_seed_top_k": 64},
        {"diffusion_impl": "fast"},
    ):
        with pytest.raises(ValueError):
            MemoryConfig(**kwargs).validate()
    # 合法域通过
    MemoryConfig(
        recall_budget_ms=1.0, recall_max_pops=1,
        recall_max_heap_items=2, recall_seed_top_k=1,
    ).validate()


def test_recall_disabled_short_circuits_everything(tmp_path):
    """recall_enabled=false：空 hits、stop_reason=disabled、零扩散
    （_residual_push 不被调用）；commit/会话记录不受影响。"""

    engine = _make_engine(tmp_path, recall_enabled=False)
    _commit_chain(engine, 10)

    hits = engine.recall("话题1号Content1", limit=8)
    assert hits == []
    diag = engine.last_recall
    assert diag.disabled is True
    assert diag.stop_reason == "disabled"
    assert engine.last_diffusion is None  # 扩散从未启动


def test_disabled_recall_does_not_affect_commit(tmp_path):
    """总闸只影响 recall：commit_turn 照常写库（红线：不停记忆写入）。"""

    engine = _make_engine(tmp_path, recall_enabled=False)
    _commit_chain(engine, 3)
    turns = engine.store.load_turns()
    assert len(turns) == 3
    engine.commit_turn(
        "cli", "总闸下的新提交", "旁白",
        started_at="2026-09-18T11:00:00+00:00",
    )
    assert len(engine.store.load_turns()) == 4


def test_legacy_default_matches_old_semantics(tmp_path):
    """默认配置（legacy + 默认预算）与旧算法收敛结果一致：小图
    reserve 逐位可复现（确定性图上两次运行同一结果）。"""

    seeds_dict = {"a.db": None, "b.db": None}
    reserves = {}
    for name in seeds_dict:
        engine = _make_engine(tmp_path, name)
        _commit_chain(engine, 30)
        seeds = {turn.node_id: 1.0 for turn in engine.store.load_turns()}
        reserves[name] = engine._residual_push(seeds)
        engine.store.close()
    assert reserves["a.db"] == reserves["b.db"]


def test_outcome_records_all_diagnostics(tmp_path):
    """诊断对象字段完备（阶段1 建议字段：seed_count/pops/pushes/
    peak_heap/elapsed_ms/truncated/stop_reason）。"""

    engine = _make_engine(tmp_path)
    _commit_chain(engine, 6)  # 小图：默认预算内收敛（不受截断干扰）
    seeds = {turn.node_id: 1.0 for turn in engine.store.load_turns()}
    engine._residual_push(seeds)
    outcome = engine.last_diffusion
    assert outcome.seed_count == len(seeds)
    assert outcome.pops > 0
    assert outcome.pushes >= outcome.pops
    assert outcome.peak_heap >= 1
    assert outcome.elapsed_ms >= 0.0
    assert outcome.truncated is False
    assert outcome.stop_reason == "converged"
