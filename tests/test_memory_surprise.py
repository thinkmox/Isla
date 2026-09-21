"""night17-surprise：query_surprise dense-only 移植的离线测试。

公式（features.py L88-122 dense-only 变体）：dense_prediction=
min(1,max(0,max(dense_scores)))（背景分布与 continuation 同源），
residual=1−prediction，单通道 RMS=残差本身；无历史/无 dense → 1.0。
写增益守卫：write_gain<=0（cue 被旧记忆完全预测）不写时间边/不建
hub（原版 graph.py L422/L703/L769 语义）。全部离线。
"""
from __future__ import annotations

import math
from pathlib import Path

from agent.memory.engine import MemoryEngine
from agent.memory.model import TEMPORAL_FORWARD, MemoryConfig
from agent.memory.store import MemoryStore

T0 = "2026-09-18T10:00:00+08:00"
T1 = "2026-09-18T10:05:00+08:00"
T2 = "2026-09-18T10:10:00+08:00"

E0 = (1.0, 0.0, 0.0)
E1 = (0.0, 1.0, 0.0)
E2 = (0.0, 0.0, 1.0)


class OrthoEmbedder:
    """甲→e0、乙→e1、其余（assistant 文本"旁白"等）→e2（正交）。"""

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        def one(t: str) -> tuple[float, ...]:
            if "甲" in t:
                return E0
            if "乙" in t:
                return E1
            return E2

        return [one(t) for t in texts]


class SkewEmbedder:
    """甲→(1,0)、乙→(cos60°,sin60°)（点积恰 0.5）、其余→第三正交维。"""

    DIM = 3

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        def one(t: str) -> tuple[float, ...]:
            if "甲" in t:
                return (1.0, 0.0, 0.0)
            if "乙" in t:
                return (0.5, math.sqrt(3.0) / 2.0, 0.0)
            return (0.0, 0.0, 1.0)

        return [one(t) for t in texts]


def _make_engine(tmp_path: Path, name: str = "memory.db",
                 embedder=None) -> MemoryEngine:
    store = MemoryStore(tmp_path / name)
    return MemoryEngine(store, embedder or OrthoEmbedder(), MemoryConfig())


# ── 公式单元 ─────────────────────────────────────────────────────


def test_first_turn_surprise_is_exactly_one(tmp_path):
    engine = _make_engine(tmp_path)
    assert engine._query_surprise([], E0) == 1.0


def test_orthogonal_corpus_surprise_stays_one(tmp_path):
    """对历史全新正交的 cue → surprise 恒 1（离线动力学不变的锚）。"""

    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    turns1 = engine.store.load_turns()
    assert engine._query_surprise(turns1, E1) == 1.0
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    turns2 = engine.store.load_turns()
    # 全新第 4 正交方向（历史只含 e0/e1/e2）→ 完全不可预测
    assert engine._query_surprise(turns2, (0.0, 0.0, 0.0, 1.0)) == 1.0
    # 正交语料写增益恒 1：时间边确实被写出
    forwards = [
        edge for edge in engine._edges.values()
        if edge.kind == TEMPORAL_FORWARD
    ]
    assert forwards


def test_repeated_cue_zero_surprise(tmp_path):
    """高相似 cue（重复上一 turn 文本向量）→ surprise 恰 0。"""

    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    turns = engine.store.load_turns()
    assert engine._query_surprise(turns, E1) == 0.0  # 重复乙（上一 turn）
    assert engine._query_surprise(turns, E0) == 0.0  # 重复甲（历史命中）


def test_partial_similarity_partial_surprise(tmp_path):
    """部分相似（点积 0.5）→ surprise=1−0.5=0.5（显著 <1，可手算）。"""

    store = MemoryStore(tmp_path / "skew.db")
    engine = MemoryEngine(store, SkewEmbedder(), MemoryConfig())
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    turns = engine.store.load_turns()
    value = engine._query_surprise(turns, (0.5, math.sqrt(3.0) / 2.0, 0.0))
    assert math.isclose(value, 0.5, rel_tol=1e-12)


def test_surprise_deterministic_rerun(tmp_path):
    values = []
    for name in ("a.db", "b.db"):
        engine = _make_engine(tmp_path, name)
        engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
        engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
        turns = engine.store.load_turns()
        values.append([
            engine._query_surprise(turns, cue) for cue in (E0, E1, E2)
        ])
    assert values[0] == values[1]


# ── write_gain 守卫路径（原版语义：完全预测的 cue 不写新印迹）──────


def test_fully_predicted_cue_writes_no_new_imprint(tmp_path):
    """第三 turn 重复首 turn 文本（surprise=0）：不写新时间边、不建
    新 hub；既有边的共适应（adaptation）照常发生。"""

    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    edges_before = {
        edge.edge_id: edge.weight for edge in engine._edges.values()
    }
    hubs_before = sorted(engine.hubs)
    assert hubs_before, "前两 turn 应产出 event-1 hub"

    engine.commit_turn("cli", "甲三", "旁白", started_at=T2)

    # 无新边：全部边的 created_event 仍属于 event 1
    for edge in engine._edges.values():
        assert edge.created_event != 2
    # 无新 hub，既有 hub 原样
    assert sorted(engine.hubs) == hubs_before
    # 共适应分支照常：既有边状态有界、可被触碰（不发散）
    for edge_id, before in edges_before.items():
        after = engine._edges[edge_id].weight
        assert 0.0 <= after <= 1.0
