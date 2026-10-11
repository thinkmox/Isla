"""recall-freeze-remediation 阶段2：种子 top-K 截断的离线测试。

背景：_recall_seeds 对几乎每个文档给正分（311 turn 全图入种子），种子
数随图规模无限增长是 O(P×S) 冻结的乘数之一。本轮在 _recall_seeds 出口
（dense/sparse 融合完成后、进扩散前）统一执行 top-K 截断：按 value 降
序、node_id 稳定次序取前 K；direct 语义（seed>0）不变；原始/截断后
seed_count 可观测；K 非法 fail-loud。

必须覆盖（PLAN 测试要求 7-9）：
7. top-K 次序稳定；
8. K 截断后 direct 语义不变；
9. sparse/dense 融合后只截断一次。

全部离线：确定性 embedder。
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agent.memory.engine import MemoryEngine
from agent.memory.model import MemoryConfig
from agent.memory.store import MemoryStore


class QuadEmbedder:
    """确定性 embedder：甲→e0、乙→e1、丙→e2、其余→e3（相互正交）。"""

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        def one(t: str) -> tuple[float, ...]:
            if "甲" in t:
                return (1.0, 0.0, 0.0, 0.0)
            if "乙" in t:
                return (0.0, 1.0, 0.0, 0.0)
            if "丙" in t:
                return (0.0, 0.0, 1.0, 0.0)
            return (0.0, 0.0, 0.0, 1.0)

        return [one(t) for t in texts]


def _make_engine(tmp_path: Path, name: str = "memory.db", **overrides) -> MemoryEngine:
    store = MemoryStore(tmp_path / name)
    return MemoryEngine(store, QuadEmbedder(), MemoryConfig(**overrides))


def _commit(engine: MemoryEngine, texts: list[str], base: int = 0) -> None:
    for index, text in enumerate(texts):
        engine.commit_turn(
            "cli", text, "旁白",
            started_at=f"2026-09-18T10:{(base + index) // 60:02d}:{(base + index) % 60:02d}+00:00",
        )


# ── 7. top-K 次序稳定 ───────────────────────────────────────────


def test_topk_order_stable_value_desc_node_id_tiebreak(tmp_path, monkeypatch):
    """次序规则：seed value 降序优先，同分按 node_id 升序稳定次序；
    重复调用结果一致（确定性）。"""

    engine = _make_engine(
        tmp_path, recall_seed_top_k=3,
    )
    _commit(engine, ["甲一", "乙二", "丙三", "丁四"])
    crafted = {9: 0.1, 3: 0.7, 7: 0.7, 1: 0.9, 5: 0.7}
    monkeypatch.setattr(
        engine, "_recall_seeds_fused", lambda text, query: dict(crafted)
    )
    query = engine.embedder.embed("任意")
    first = engine._recall_seeds("任意", query)
    second = engine._recall_seeds("任意", query)
    # 前 3 = 0.9(node1) + 两个 0.7 中 node_id 最小者（3、5）
    assert first == {1: 0.9, 3: 0.7, 5: 0.7}
    assert first == second
    assert engine._last_seed_count_before == 5


def test_topk_default_k64_no_truncation_under_k(tmp_path):
    """默认 K=64：种子数 ≤ K 时不截断（返回原 dict 语义，既有小图
    调用零变化）。"""

    engine = _make_engine(tmp_path)
    _commit(engine, ["甲一", "乙二", "丙三"])
    query = engine.embedder.embed("甲")
    seeds = engine._recall_seeds("甲", query)
    assert len(seeds) <= 64
    assert engine._last_seed_count_before == len(seeds)


def test_topk_truncates_large_seed_set(tmp_path):
    """种子数 > K：截断到 K 条，seed_count_before 保留原始值。"""

    engine = _make_engine(
        tmp_path, recall_seed_top_k=4, sparse_weight=0.0,
    )
    # 30 个 turn 全部命中同一主题（其余向量 e3，查询丁 → 全正分种子）
    _commit(engine, [f"丁{text}" for text in
                     ("一", "二", "三", "四", "五", "六")] * 5, base=0)
    query = engine.embedder.embed("丁")
    seeds = engine._recall_seeds("丁", query)
    assert len(seeds) == 4
    assert engine._last_seed_count_before == 30
    # 截断保留的是 value 降序前 4（同分全 1.0 → node_id 升序前 4）
    assert set(seeds) == {0, 1, 2, 3}


def test_topk_k_invalid_fail_loud(tmp_path):
    """K 非法 fail-loud：config 校验拒绝 0/负值；绕过校验注入非法值
    时 _recall_seeds 双保险抛 ValueError。"""

    with pytest.raises(ValueError):
        MemoryConfig(recall_seed_top_k=0).validate()
    engine = _make_engine(tmp_path)
    _commit(engine, ["甲一"])
    engine.config = replace(engine.config, recall_seed_top_k=0)
    with pytest.raises(ValueError):
        engine._recall_seeds("甲", engine.embedder.embed("甲"))


# ── 8. K 截断后 direct 语义不变 ─────────────────────────────────


def test_topk_direct_semantics_preserved(tmp_path):
    """direct 判定规则（seed>0）不变：截断后的种子节点命中 direct
    lane；纯靠图扩散到达的节点进 graph lane。被截种子不再以 direct
    身份出现（其原 seed 值不再参与判定——截断即种子集定义）。"""

    engine = _make_engine(
        tmp_path, recall_seed_top_k=1, dynamics_rank_weight=0.0,
    )
    _commit(engine, ["甲一", "甲二", "甲三"])
    hits = engine.recall("甲一", limit=8)
    assert hits
    direct = [hit for hit in hits if hit.direct]
    graph = [hit for hit in hits if not hit.direct]
    assert direct  # 截断后仍有种子命中
    assert all(hit.seed > 0.0 for hit in direct)
    assert all(hit.seed == 0.0 for hit in graph)
    # direct lane 在前（既有 lane 次序语义不变）
    assert hits[: len(direct)] == direct


# ── 9. sparse/dense 融合后只截断一次 ────────────────────────────


def test_single_truncation_after_fusion(tmp_path, monkeypatch):
    """截断点唯一性：融合体 _recall_seeds_fused 返回未截断种子集，
    截断只发生在 _recall_seeds 出口（两通道不在各自内部截断），
    sparse 开/关两态同一出口。"""

    engine = _make_engine(
        tmp_path, recall_seed_top_k=2, sparse_weight=0.0,
    )
    _commit(engine, [f"丁{text}" for text in
                     ("一", "二", "三", "四", "五", "六")] * 2, base=0)
    query = engine.embedder.embed("丁")
    fused = engine._recall_seeds_fused("丁", query)
    assert len(fused) == 12  # 融合体不截断
    truncated = engine._recall_seeds("丁", query)
    assert len(truncated) == 2  # 唯一出口截断一次

    # sparse 开态（默认）：融合面 > K 时同样只在出口截断
    engine_sparse = _make_engine(tmp_path, name="sparse.db",
                                 recall_seed_top_k=2)
    _commit(engine_sparse, [f"丁{text}" for text in
                            ("一", "二", "三", "四", "五", "六")] * 2, base=0)
    fused_sparse = engine_sparse._recall_seeds_fused("丁", query)
    assert len(fused_sparse) > 2
    assert len(engine_sparse._recall_seeds("丁", query)) == 2


def test_topk_seed_count_visible_in_recall_diagnostics(tmp_path):
    """原始/截断后 seed_count 进召回诊断（阶段5.1 观测面）。"""

    engine = _make_engine(
        tmp_path, recall_seed_top_k=2, sparse_weight=0.0,
    )
    _commit(engine, [f"丁{text}" for text in
                     ("一", "二", "三", "四", "五", "六")] * 2, base=0)
    engine.recall("丁一", limit=8)
    diag = engine.last_recall
    assert diag is not None
    assert diag.seed_count_before == 12
    assert diag.seed_count_after == 2
