"""e2-hub-engram：情景印迹 hub 节点与 membership 边的离线测试。"""
from __future__ import annotations

import math

import pytest

from agent.memory.engine import MemoryEngine
from agent.memory.model import MEMBERSHIP, TEMPORAL_FORWARD, MemoryConfig
from agent.memory.store import MemoryStore

T0 = "2026-09-18T10:00:00+08:00"
T1 = "2026-09-18T10:05:00+08:00"
T2 = "2026-09-18T10:20:00+08:00"
T3 = "2026-09-18T11:00:00+08:00"


class FakeEmbedder:
    """确定性单位向量：向量随文本内容变化（同文同向量、异文异向量）。

    night17 sanction：原实现按文本长度造向量且未归一——全部单字文本
    同向量且模长 >1（点积 >1 被 surprise 钳到 prediction=1），新颖度
    门下 write_gain=0 不写印迹，hub 用例失锚；改按 FNV-1a 内容哈希取
    正交单位基向量以守住 embedder 契约（engine._dense_seeds："L2 下
    即余弦"），断言零改动。
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.calls = 0

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        self.calls += 1
        return [self._one(t) for t in texts]

    def _one(self, t: str) -> tuple[float, ...]:
        fingerprint = 2166136261
        for ch in t:
            fingerprint = ((fingerprint ^ ord(ch)) * 16777619) & 0xFFFFFFFF
        vec = [0.0] * self.dim
        vec[fingerprint % self.dim] = 1.0
        return tuple(vec)


def _make_engine(tmp_path, name: str = "memory.db"):
    store = MemoryStore(tmp_path / name)
    engine = MemoryEngine(store, FakeEmbedder(), MemoryConfig())
    return store, engine


def _membership_edges(store: MemoryStore) -> list:
    return [e for e in store.load_edges() if e.kind == MEMBERSHIP]


def test_hubs_and_membership_emerge_after_three_commits(tmp_path):
    store, engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "一", "一", started_at=T0)
    # 首个事件活动场只有当前节点，支持集 < 2 → 无 hub
    assert store.load_hubs() == []
    assert _membership_edges(store) == []

    engine.commit_turn("cli", "二", "二", started_at=T1)
    engine.commit_turn("cli", "三", "三", started_at=T2)

    hubs = store.load_hubs()
    assert len(hubs) >= 2  # 第 2、3 次 commit 各产出一个 hub
    memberships = _membership_edges(store)
    assert len(memberships) >= 2 * len(hubs)
    # hub 命名空间：night19 起 hub id 从 [HUB_NODE_BASE,∞) 单调分配，
    # 与 turn 节点不冲突（原 turn_count+event 式已退役）
    for hub in hubs:
        assert hub.node_id >= store.turn_count()
        members = engine.hub_members(hub.node_id)
        assert len(members) >= 2
        assert all(0 <= m < store.turn_count() for m in members)
    # 成员边状态有界
    for edge in memberships:
        assert 0.0 <= edge.weight <= 1.0
        assert 0.0 <= edge.resource <= 1.0
        assert 0.0 <= edge.plasticity_threshold <= 1.0


def test_hub_out_edges_budget_normalized(tmp_path):
    store, engine = _make_engine(tmp_path)
    for text, t in (("一", T0), ("二", T1), ("三", T2), ("四", T3)):
        engine.commit_turn("cli", text, text, started_at=t)

    edges = {e.edge_id: e for e in store.load_edges()}
    budget = engine.config.recurrent_budget
    for hub in engine.hubs.values():
        total = math.fsum(edges[eid].weight for eid in hub.member_edge_ids)
        assert total <= budget + 1e-9

    # 刚创建（未经后续共适应）的 hub：innovation_mass 与成员边权重和一致
    fresh_store, fresh_engine = _make_engine(tmp_path, "fresh.db")
    fresh_engine.commit_turn("cli", "一", "一", started_at=T0)
    fresh_engine.commit_turn("cli", "二", "二", started_at=T1)
    fresh_edges = {e.edge_id: e for e in fresh_store.load_edges()}
    for hub in fresh_engine.hubs.values():
        total = math.fsum(fresh_edges[eid].weight for eid in hub.member_edge_ids)
        assert hub.innovation_mass == pytest.approx(total, rel=1e-9)

    # 单个成员的多 hub membership 出边同样按预算归一
    by_source = {}
    for edge in edges.values():
        if edge.kind == MEMBERSHIP:
            by_source.setdefault(edge.source, []).append(edge.weight)
    for source, weights in by_source.items():
        assert math.fsum(weights) <= budget + 1e-9


def test_co_adaptation_branch_runs_and_stays_bounded(tmp_path):
    store, engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "一", "一", started_at=T0)
    engine.commit_turn("cli", "二", "二", started_at=T1)
    first_hub = store.load_hubs()[0]
    weights_before = {
        eid: engine._edges[eid].weight for eid in first_hub.member_edge_ids
    }

    # 第 3 次 commit：第一 hub 的成员（节点 1）在活动场中 → 走共适应分支
    engine.commit_turn("cli", "三", "三", started_at=T2)
    edges = {e.edge_id: e for e in store.load_edges()}
    for eid, old in weights_before.items():
        edge = edges[eid]
        assert edge.last_updated == 2  # 被 event 2 共适应触碰
        assert 0.0 <= edge.weight <= 1.0
        assert edge.resource > 0.0  # 刺激有消耗但恢复有界

    # 第 4 次 commit 后图仍稳定有界（无发散）
    engine.commit_turn("cli", "四", "四", started_at=T3)
    for edge in store.load_edges():
        assert 0.0 <= edge.weight <= 1.0
        assert 0.0 <= edge.resource <= 1.0


def test_empty_hub_tolerance_and_reload(tmp_path):
    store, engine = _make_engine(tmp_path)
    # 无 hub 时：查询容错返回空，不报错
    assert engine.hubs == {}
    assert engine.hub_members(999) == ()
    assert engine.hub_members(0) == ()

    engine.commit_turn("cli", "一", "一", started_at=T0)
    assert store.load_hubs() == []  # 支持集不足，不产 hub

    engine.commit_turn("cli", "二", "二", started_at=T1)
    hubs_before = sorted(engine.hubs)
    assert hubs_before

    # 重启（同库新引擎）：hub 与成员边完整恢复
    store2 = MemoryStore(tmp_path / "memory.db")
    engine2 = MemoryEngine(store2, FakeEmbedder(), MemoryConfig())
    assert sorted(engine2.hubs) == hubs_before
    for hub_node in hubs_before:
        assert engine2.hub_members(hub_node) == engine.hub_members(hub_node)
    store2.close()
