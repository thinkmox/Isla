"""opt9-memory-batch：update_edge O(n²) 批量落盘（修 night3 备注
第 6 条）。

等价性：同一组边逐条 update_edge 与 update_edges 批量后库内终态逐字段
一致；engine commit_turn 后库内终态与内存终态一致；既有 memory 套件
全绿为回归证据。
"""
from __future__ import annotations

import pytest

from agent.memory.embedder import l2_normalize
from agent.memory.engine import MemoryEngine
from agent.memory.model import (
    TEMPORAL_FORWARD,
    Edge,
    MemoryConfig,
)
from agent.memory.store import MemoryStore


class FakeEmbedder:
    def __init__(self, dim: int = 4) -> None:
        self.dim = dim

    def embed(self, text: str):
        return self.embed_batch([text])[0]

    def embed_batch(self, texts):
        return [
            l2_normalize(tuple(float(len(t) + i + 1) for i in range(self.dim)))
            for t in texts
        ]


def _seed_edges(store: MemoryStore, n=4) -> list[Edge]:
    """写入 n 条时间边并返回带 edge_id 的 Edge 列表。"""
    edges = []
    for i in range(n):
        edge = Edge(
            source=i, target=i + 1, kind=TEMPORAL_FORWARD,
            weight=0.5, resource=1.0, plasticity_threshold=0.5,
        )
        edge.edge_id = store.upsert_edge(edge)
        edges.append(edge)
    return edges


def _mutate(edge: Edge, i: int) -> None:
    """对边做一组确定性字段变更（模拟学习路径的原地改写）。"""
    edge.weight = min(1.0, 0.5 + 0.01 * (i + 1))
    edge.resource = 0.8 + 0.01 * i
    edge.observed_credit += 0.1 * (i + 1)
    edge.recurrent_credit += 0.2
    edge.support_credit += 0.3
    edge.independent_credit += 0.4
    edge.last_support_seconds = 100.0 + i
    edge.last_stimulated_seconds = 200.0 + i
    edge.created_event = 3
    edge.last_updated = 4


def _load_by_id(store: MemoryStore) -> dict[int, Edge]:
    return {e.edge_id: e for e in store.load_edges() if e.edge_id is not None}


# ── store 层等价性 ────────────────────────────────────────────────

def test_update_edges_equivalent_to_per_edge_update(tmp_path):
    """同一组边：逐条 update_edge 与 update_edges 批量后终态逐字段一致。"""
    store_a = MemoryStore(tmp_path / "a.db")
    store_b = MemoryStore(tmp_path / "b.db")
    edges_a = _seed_edges(store_a)
    edges_b = _seed_edges(store_b)

    for i, edge in enumerate(edges_a):
        _mutate(edge, i)
        store_a.update_edge(edge)
    batch = []
    for i, edge in enumerate(edges_b):
        _mutate(edge, i)
        batch.append(edge)
    store_b.update_edges(batch)

    a, b = _load_by_id(store_a), _load_by_id(store_b)
    assert set(a) == set(b)
    for edge_id in a:
        ea, eb = a[edge_id], b[edge_id]
        assert (ea.weight, ea.resource, ea.plasticity_threshold,
                ea.observed_credit, ea.recurrent_credit, ea.support_credit,
                ea.independent_credit, ea.last_support_seconds,
                ea.last_stimulated_seconds, ea.created_event,
                ea.last_updated) == (
            eb.weight, eb.resource, eb.plasticity_threshold,
            eb.observed_credit, eb.recurrent_credit, eb.support_credit,
            eb.independent_credit, eb.last_support_seconds,
            eb.last_stimulated_seconds, eb.created_event,
            eb.last_updated,
        )


def test_update_edges_empty_noop(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    _seed_edges(store, n=1)
    store.update_edges([])  # 不抛、不改动
    assert len(store.load_edges()) == 1


def test_update_edges_validation_matches_update_edge(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    edges = _seed_edges(store, n=2)

    with pytest.raises(ValueError):
        store.update_edges([Edge(source=9, target=9, kind=TEMPORAL_FORWARD,
                                 weight=0.1, resource=1.0,
                                 plasticity_threshold=0.5)])  # 无 edge_id

    ghost = Edge(source=0, target=1, kind=TEMPORAL_FORWARD, weight=0.1,
                 resource=1.0, plasticity_threshold=0.5)
    ghost.edge_id = 99999  # 不存在
    with pytest.raises(ValueError):
        store.update_edges([ghost])
    # 失败后库内状态未被半途提交
    assert _load_by_id(store)[edges[0].edge_id].weight == 0.5


# ── engine commit_turn 终态一致 ───────────────────────────────────

def test_engine_commit_turn_flushes_all_updates(tmp_path):
    """commit_turn 后：库内边终态 == 内存边终态（批量落盘无遗漏）。"""
    store = MemoryStore(tmp_path / "m.db")
    engine = MemoryEngine(store, FakeEmbedder(), MemoryConfig())

    engine.commit_turn("cli", "第一轮", "回复一",
                       started_at="2026-09-18T10:00:00+08:00")
    engine.commit_turn("cli", "第二轮，接着第一轮继续", "回复二",
                       started_at="2026-09-18T10:05:00+08:00")
    engine.commit_turn("cli", "第三轮，时间边与 hub 都已生长", "回复三",
                       started_at="2026-09-18T10:20:00+08:00")

    in_memory = {eid: e for eid, e in engine._edges.items()}
    in_db = _load_by_id(store)
    assert set(in_memory) == set(in_db)
    for edge_id, mem_edge in in_memory.items():
        db_edge = in_db[edge_id]
        assert db_edge.weight == mem_edge.weight
        assert db_edge.observed_credit == mem_edge.observed_credit
        assert db_edge.recurrent_credit == mem_edge.recurrent_credit
        assert db_edge.support_credit == mem_edge.support_credit
        assert db_edge.independent_credit == mem_edge.independent_credit
        assert db_edge.last_stimulated_seconds == mem_edge.last_stimulated_seconds
    # 本轮缓冲已清空
    assert engine._pending_edge_updates == []


def test_engine_commit_count_commits_once_per_turn(tmp_path):
    """落盘计数：批量后 commit 次数与轮数同阶（不再随边数放大）。"""
    store = MemoryStore(tmp_path / "m.db")
    commits = {"n": 0}
    original_update_edges = store.update_edges

    def counting_update_edges(edges):
        commits["n"] += 1
        original_update_edges(edges)

    store.update_edges = counting_update_edges  # 包装计数（不改语义）
    engine = MemoryEngine(store, FakeEmbedder(), MemoryConfig())

    engine.commit_turn("cli", "第一轮", "回复一",
                       started_at="2026-09-18T10:00:00+08:00")
    engine.commit_turn("cli", "第二轮", "回复二",
                       started_at="2026-09-18T10:05:00+08:00")

    # 每轮恰好一次批量落盘（旧实现每边一次 commit，次数随边数放大）
    assert commits["n"] == 2
