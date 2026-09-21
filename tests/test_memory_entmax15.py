"""night17-entmax15：entmax15 自适应支持集移植的离线测试。

黄金对照值由常规设计实现（isla-core graph.py _entmax15，numpy）预
计算，round(·,9) 比较；稀疏残差 ~1e-32 是原实现的正常数值形态（不
是 bug），断言 <1e-6。全部离线：确定性 TopicEmbedder + 显式
started_at（无真实时钟/网络）。
"""
from __future__ import annotations

import math
from pathlib import Path

from agent.memory import evalset
from agent.memory.engine import MemoryEngine, _entmax15
from agent.memory.model import MEMBERSHIP, TEMPORAL_FORWARD, MemoryConfig
from agent.memory.store import MemoryStore

T0 = "2026-09-18T10:00:00+08:00"
T1 = "2026-09-18T10:05:00+08:00"
T2 = "2026-09-18T10:20:00+08:00"


# ── 黄金对照值（原实现预算，round(9) 比较）────────────────────────


def test_entmax15_golden_two_peaks():
    result = dict(_entmax15([2.0, 1.0, 0.0]))
    assert set(result) == {0, 1}
    assert round(result[0], 9) == 0.830718914
    assert round(result[1], 9) == 0.169281086


def test_entmax15_golden_sparse_residue():
    pairs = _entmax15([3.0, 1.0, 1.0, 1.0])
    result = dict(pairs)
    assert round(result[0], 9) == 1.0
    # 其余项是 ~1.2e-32 数值残差（原实现同形态）：严格 >0 进支持集，
    # 但量级可忽略
    assert set(result) == {0, 1, 2, 3}
    assert all(0.0 < result[i] < 1e-6 for i in (1, 2, 3))


def test_entmax15_golden_uniform():
    result = dict(_entmax15([1.0, 1.0, 1.0, 1.0]))
    assert set(result) == {0, 1, 2, 3}
    assert all(round(v, 9) == 0.25 for v in result.values())


def test_entmax15_golden_mixed():
    result = dict(_entmax15([0.5, 0.5, 0.1]))
    assert set(result) == {0, 1, 2}
    assert round(result[0], 9) == 0.404835589
    assert round(result[1], 9) == 0.404835589
    assert round(result[2], 9) == 0.190328822


def test_entmax15_single_element_is_unity():
    assert _entmax15([5.0]) == ((0, 1.0),)
    result = dict(_entmax15([1.0, 0.0, 0.0, 0.0, 0.0]))
    assert round(result[0], 9) == 0.64
    assert all(round(result[i], 9) == 0.09 for i in (1, 2, 3, 4))


# ── 性质断言 ─────────────────────────────────────────────────────


def test_entmax15_properties_sum_nonnegative_deterministic():
    for case in ([2.0, 1.0, 0.0], [3.0, 1.0, 1.0, 1.0], [0.5, 0.5, 0.1],
                 [1.0, 0.0, 0.0, 0.0, 0.0], [7.0, 2.0, 2.0, 2.0, 0.3]):
        pairs = _entmax15(case)
        total = math.fsum(weight for _, weight in pairs)
        assert math.isclose(total, 1.0, rel_tol=1e-12, abs_tol=1e-12)
        assert all(weight > 0.0 for _, weight in pairs)
        assert pairs == _entmax15(case)  # 重跑确定性


def test_entmax15_empty_and_all_zero_defensive():
    assert _entmax15([]) == ()
    assert _entmax15([0.0, 0.0, 0.0]) == ()


def test_entmax15_sparsity_kicks_in_on_disparity():
    """活动值差距够大时自适应剪枝（top-k 语义），而非固定 8 项截断。"""

    # 幂化×log1p 后最大项单独成峰（其余 0.001² 尺度被剪掉）
    values = [1.0, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001,
              0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001]
    scaled = [v ** 2 * math.log1p(len(values)) for v in values]
    pairs = _entmax15(scaled)
    assert dict(pairs).keys() == {0} or max(
        dict(pairs).values()) > 0.999


# ── 写路径动力学（entmax15 支持集下图结构仍成立）──────────────────


class PairEmbedder:
    """确定性 embedder：甲→e0、乙→e1、丙→e2、其余（含 assistant 文本
    "好的"）→e3（正交单位向量）。

    语料用相异关键词且与 assistant 向量正交：重复 cue（同向量复现）
    在 surprise 新颖度门下 write_gain=0 不写印迹（night17 语义），
    链式时间边断言需要新颖 cue。
    """

    DIM = 4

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


def _make_engine(tmp_path: Path, name: str = "memory.db") -> MemoryEngine:
    store = MemoryStore(tmp_path / name)
    return MemoryEngine(store, PairEmbedder(), MemoryConfig())


def test_three_commits_chained_temporal_edges(tmp_path):
    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "甲一", "好的", started_at=T0)
    engine.commit_turn("cli", "乙二", "好的", started_at=T1)
    engine.commit_turn("cli", "丙三", "好的", started_at=T2)

    forwards = [
        edge for edge in engine._edges.values()
        if edge.kind == TEMPORAL_FORWARD
    ]
    # 链式时间边：0→1、1→2（过去→当前 前向边）
    pairs = {(edge.source, edge.target) for edge in forwards}
    assert (0, 1) in pairs and (1, 2) in pairs
    for edge in forwards:
        assert 0.0 < edge.weight <= 1.0


def test_hub_budget_normalization_intact(tmp_path):
    engine = _make_engine(tmp_path)
    for text, t in (("甲一", T0), ("乙二", T1), ("甲三", T2)):
        engine.commit_turn("cli", text, text, started_at=t)

    budget = engine.config.recurrent_budget
    assert engine.hubs, "支持集 ≥2 应产出 hub"
    for hub in engine.hubs.values():
        total = math.fsum(
            engine._edges[edge_id].weight
            for edge_id in hub.member_edge_ids
        )
        assert total <= budget + 1e-9
    memberships = [
        edge for edge in engine._edges.values() if edge.kind == MEMBERSHIP
    ]
    assert memberships


def test_golden_eval_smoke_all_green(tmp_path):
    """golden 评测集在新支持集动力学下仍全绿（排序回归冒烟）。"""

    store = MemoryStore(tmp_path / "eval.db")
    engine = evalset.build_engine(store)
    result = evalset.run_eval(engine)
    assert result["hit_at_1"] == 1.0
    assert result["hit_at_3"] == 1.0
    assert result["mean_rank"] <= 2.0
