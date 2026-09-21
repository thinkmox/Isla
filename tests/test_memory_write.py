"""e2-write-temporal：turn 写入 + 时间边 + 边级塑性的离线测试。"""
from __future__ import annotations

import math

import pytest

from agent.memory.engine import MemoryEngine
from agent.memory.model import (
    MEMBERSHIP,
    TEMPORAL_BACKWARD,
    TEMPORAL_FORWARD,
    Edge,
    MemoryConfig,
)
from agent.memory.store import MemoryStore

T0 = "2026-09-18T10:00:00+08:00"
T1 = "2026-09-18T10:05:00+08:00"  # +5min
T2 = "2026-09-18T10:20:00+08:00"  # +15min


class FakeEmbedder:
    """确定性单位向量：向量随文本内容变化（同文同向量、异文异向量）。

    night17 sanction：原实现按文本长度造向量——异文同向量在 surprise
    新颖度门下等价"完全重复 cue"（write_gain=0 不写印迹），budget/
    stimulation 用例随之失锚；改按 FNV-1a 内容哈希取正交单位基向量
    以守住 embedder 契约（engine._dense_seeds："L2 下即余弦"），断言
    零改动。
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        self.calls.append(list(texts))
        return [self._one(t) for t in texts]

    def _one(self, t: str) -> tuple[float, ...]:
        fingerprint = 2166136261
        for ch in t:
            fingerprint = ((fingerprint ^ ord(ch)) * 16777619) & 0xFFFFFFFF
        vec = [0.0] * self.dim
        vec[fingerprint % self.dim] = 1.0
        return tuple(vec)


def _make_engine(tmp_path, config: MemoryConfig | None = None):
    store = MemoryStore(tmp_path / "memory.db")
    embedder = FakeEmbedder()
    engine = MemoryEngine(store, embedder, config or MemoryConfig())
    return store, embedder, engine


def _find_edge(store: MemoryStore, kind: int, source: int, target: int) -> Edge:
    for edge in store.load_edges():
        if edge.kind == kind and edge.source == source and edge.target == target:
            return edge
    raise AssertionError(f"edge not found: kind={kind} {source}->{target}")


def test_two_commits_create_turns_and_temporal_edges(tmp_path):
    store, embedder, engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "问题一", "回答一", started_at=T0)
    engine.commit_turn("cli", "问题二", "回答二", started_at=T1)

    turns = store.load_turns()
    assert [t.node_id for t in turns] == [0, 1]
    assert turns[1].inter_gap_seconds == 300.0
    assert turns[0].inter_gap_seconds is None
    # embed 每轮一次批量两条
    assert embedder.calls == [["问题一", "回答一"], ["问题二", "回答二"]]
    # 向量已归一化（FakeEmbedder 出口即单位向量；float32 往返留 1e-6 容差）
    assert math.isclose(sum(v * v for v in turns[1].user_dense), 1.0, abs_tol=1e-6)

    forward = _find_edge(store, TEMPORAL_FORWARD, 0, 1)
    backward = _find_edge(store, TEMPORAL_BACKWARD, 1, 0)
    for edge in (forward, backward):
        assert 0.0 <= edge.weight <= 1.0
        assert 0.0 <= edge.resource <= 1.0
        assert 0.0 <= edge.plasticity_threshold <= 1.0


def test_out_edge_budget_normalized(tmp_path):
    store, _embedder, engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "一", "一", started_at=T0)
    engine.commit_turn("cli", "二", "二", started_at=T1)

    edges = store.load_edges()
    budget = engine.config.recurrent_budget
    for source in {e.source for e in edges}:
        for kind in (TEMPORAL_FORWARD, TEMPORAL_BACKWARD):
            total = math.fsum(
                e.weight for e in edges
                if e.source == source and e.kind == kind
            )
            limit = budget if kind == TEMPORAL_FORWARD else (
                engine.config.reverse_temporal_ratio * budget
            )
            assert total <= limit + 1e-9

    # 直接验证归一器：把源 0 的前向出边推到超预算再归一
    first_forward = engine._edges[engine._lookup[(TEMPORAL_FORWARD, 0, 1)]]
    first_forward.weight = 0.8
    over = Edge(source=0, target=2, kind=TEMPORAL_FORWARD, weight=0.7,
                resource=1.0, plasticity_threshold=0.0,
                created_event=2, last_updated=2)
    engine.store.upsert_edge(over)
    engine._edges[over.edge_id] = over
    engine._adjacency.setdefault(0, []).append(over.edge_id)
    engine._normalize_temporal_source(0, TEMPORAL_FORWARD)
    total = math.fsum(
        e.weight for e in (first_forward, engine._edges[over.edge_id])
    )
    assert total == pytest.approx(budget, rel=1e-9)
    assert 0.0 < first_forward.weight < 0.8


def test_stimulated_edge_resource_decreases(tmp_path):
    store, _embedder, engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "一", "一", started_at=T0)
    engine.commit_turn("cli", "二", "二", started_at=T1)
    backward = _find_edge(store, TEMPORAL_BACKWARD, 1, 0)
    resource_after_create = backward.resource

    # 第三次 commit：节点 1 以延续先验进入活动场，
    # 其既有反向边 (1→0) 被刺激 → resource 相对恢复值下降
    engine.commit_turn("cli", "三", "三", started_at=T2)
    stimulated = _find_edge(store, TEMPORAL_BACKWARD, 1, 0)
    assert stimulated.resource < resource_after_create
    # 阈值经刺激抬升+恢复，仍保持在 [0,1]
    assert 0.0 <= stimulated.plasticity_threshold <= 1.0


def test_elapsed_seconds_advances_with_real_gaps(tmp_path):
    store, _embedder, engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "一", "一", started_at=T0)
    assert engine.clock.elapsed_seconds == 0.0
    engine.commit_turn("cli", "二", "二", started_at=T1)
    assert engine.clock.elapsed_seconds == pytest.approx(300.0)
    engine.commit_turn("cli", "三", "三", started_at=T2)
    assert engine.clock.elapsed_seconds == pytest.approx(300.0 + 900.0)
    # 时钟已持久化
    assert store.get_or_init_clock().elapsed_seconds == pytest.approx(1200.0)


def test_retention_monotonic_and_switch(tmp_path):
    store, _embedder, engine = _make_engine(tmp_path)
    edge = Edge(source=0, target=1, kind=TEMPORAL_FORWARD, weight=0.5,
                resource=0.5, plasticity_threshold=0.2,
                last_support_seconds=0.0, created_event=1, last_updated=1)
    engine.store.upsert_edge(edge)

    # 喂入复发观测（60s 与 1h 两个尺度）后，retention 随 age 单调不增
    engine._observe_recurrence(60.0, credit=1.0)
    engine._observe_recurrence(3600.0, credit=1.0)
    engine.clock.elapsed_seconds = 1000.0
    ages = [1.0, 10.0, 100.0, 1000.0]
    retentions = []
    for age in ages:
        engine.clock.elapsed_seconds = age
        retentions.append(engine.retention_factor(edge))
    assert all(
        retentions[i] >= retentions[i + 1] - 1e-12
        for i in range(len(retentions) - 1)
    )
    assert retentions[-1] < retentions[0]

    # forgetting 关闭 → 恒 1
    off_store = MemoryStore(tmp_path / "off.db")
    off_engine = MemoryEngine(
        off_store, FakeEmbedder(), MemoryConfig(forgetting_enabled=False)
    )
    assert off_engine.retention_factor(edge) == 1.0
    assert off_engine.recurrence_survival(10 ** 9) == 1.0
    off_store.close()


def test_gap_scales_learned_online(tmp_path):
    store, _embedder, engine = _make_engine(tmp_path)
    # 第一次观测进入 short 桶，更大间隔进入 long 桶
    engine._observe_gap(30.0)
    assert engine.clock.short_log_gap == pytest.approx(math.log(30.0))
    engine._observe_gap(3600.0)
    assert engine.clock.long_log_gap == pytest.approx(math.log(3600.0))
    # tau 由两尺度导出
    assert engine.resource_tau_seconds == pytest.approx(
        math.exp((math.log(30.0) + math.log(3600.0)) / 2.0)
    )
    assert engine.threshold_tau_seconds == pytest.approx(math.exp(math.log(3600.0)))
    # 相近观测并入短桶（增量均值）
    engine._observe_gap(32.0)
    assert engine.clock.short_gap_count == 2
