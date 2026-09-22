"""night17-continuation：continuation_belief dense-only 移植的离线测试。

公式（features.py L169/L176-196 单史映射）：time_prior=(#{g≥gap}+0.5)
/(n+1)；context_dense=unit(上一 turn user_dense)；p=(#{b≥observed}+1)
/(N+1)；log_evidence=log((1−ln p)/2)；continuation=sigmoid(log-odds+
log_evidence)。全部离线：确定性正交向量 embedder + 显式 started_at。
时间先验语义（公式保真）：当前间隔小于全部历史 → 先验 >0.5（大概率
同一 burst 延续）；大于全部历史 → 先验 <0.5；单调递减。
"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

from agent.memory.engine import (
    MemoryEngine,
    _dense_scores,
    _log_evidence,
    _sigmoid,
    _time_prior,
    _unit,
)
from agent.memory.model import TEMPORAL_FORWARD, MemoryConfig
from agent.memory.store import MemoryStore

T0 = "2026-09-18T10:00:00+08:00"
T1 = "2026-09-18T10:05:00+08:00"
T2 = "2026-09-18T10:10:00+08:00"
T3 = "2026-09-18T10:15:00+08:00"

E0 = (1.0, 0.0, 0.0)
E1 = (0.0, 1.0, 0.0)
E2 = (0.0, 0.0, 1.0)


class TrioEmbedder:
    """确定性 embedder：甲→e0、乙→e1、其余→e2（相互正交单位向量）。"""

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


def _make_engine(tmp_path: Path, name: str = "memory.db") -> MemoryEngine:
    store = MemoryStore(tmp_path / name)
    return MemoryEngine(store, TrioEmbedder(), MemoryConfig())


def _turn(gap: float | None, user=E0) -> SimpleNamespace:
    return SimpleNamespace(inter_gap_seconds=gap, user_dense=user,
                           assistant_dense=E2)


# ── 公式单元（可手算）────────────────────────────────────────────


def test_time_prior_formula_and_monotonicity():
    turns = [_turn(None), _turn(600.0), _turn(600.0)]
    # 首 turn（无 gap）回退 0.5；无历史间隔回退 0.5
    assert _time_prior([], None) == 0.5
    assert _time_prior([_turn(None)], 600.0) == 0.5
    # 公式解析值（count 用 >=：恰等于历史间隔的项也计入）
    assert math.isclose(_time_prior(turns, 300.0), 2.5 / 3.0, abs_tol=1e-12)
    assert math.isclose(_time_prior(turns, 600.0), 2.5 / 3.0, abs_tol=1e-12)
    assert math.isclose(_time_prior(turns, 900.0), 0.5 / 3.0, abs_tol=1e-12)
    # 单调（阶梯）：间隔小于全部历史 >0.5（大概率延续），大于全部历史
    # <0.5（大概率断界），逐点不增
    assert _time_prior(turns, 300.0) > 0.5 > _time_prior(turns, 900.0)
    assert (
        _time_prior(turns, 300.0)
        >= _time_prior(turns, 600.0)
        >= _time_prior(turns, 900.0)
    )


def test_log_evidence_and_sigmoid_formula():
    # p=(count+1)/(N+1)：全背景 ≥ 观测 → p=1 → log_evidence=log(1/2)
    assert math.isclose(
        _log_evidence(1.0, [1.0]), math.log(0.5), abs_tol=1e-12
    )
    # 观测只有一半背景 ≥ → p=2/3
    expected = math.log((1.0 - math.log(2.0 / 3.0)) / 2.0)
    assert math.isclose(_log_evidence(1.0, [1.0, 0.0]), expected,
                        abs_tol=1e-12)
    # sigmoid 稳定形式两分支
    assert math.isclose(_sigmoid(0.0), 0.5, abs_tol=1e-12)
    assert math.isclose(_sigmoid(100.0), 1.0, abs_tol=1e-12)
    assert math.isclose(_sigmoid(-100.0), 0.0, abs_tol=1e-12)
    assert math.isclose(_sigmoid(-math.log(3.0)), 0.25, abs_tol=1e-12)


def test_dense_scores_max_of_user_assistant():
    turns = [_turn(None, user=E0), _turn(1.0, user=E1)]
    # cue=e0：turn0 user 得 1、assistant(e2) 得 0 → max 1；turn1 全 0
    assert _dense_scores(turns, E0) == [1.0, 0.0]
    assert _dense_scores([], E0) == []


def test_unit_normalizes_and_rejects_zero():
    assert _unit((3.0, 4.0)) == (0.6, 0.8)
    assert _unit((0.0, 0.0)) is None


# ── continuation_belief 解析预期（正交语料，时间先验主导）─────────


def test_first_turn_fallback_is_exactly_half(tmp_path):
    engine = _make_engine(tmp_path)
    assert engine._continuation_belief([], None, E0) == 0.5


def test_orthogonal_corpus_analytic_value(tmp_path):
    """两个正交 turn 后：time_prior=0.75、观测 0 超越全零背景 →
    p=1、log_evidence=log(1/2) → sigmoid(log 3 − log 2)=0.6（手算）。"""

    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    turns = engine.store.load_turns()
    # 正交 cue：观测 0，背景 [0,0] → 解析值 0.6
    value = engine._continuation_belief(turns, 300.0, E2)
    assert math.isclose(value, 0.6, rel_tol=1e-9)


def test_high_similarity_beats_orthogonal(tmp_path):
    """高相似 cue（重复历史文本）的 continuation 高于正交 cue。"""

    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    turns = engine.store.load_turns()
    similar = engine._continuation_belief(turns, 300.0, E1)  # 重复上一 turn
    orthogonal = engine._continuation_belief(turns, 300.0, E2)
    assert similar > orthogonal
    # 解析：observed=1、p=2/3 → log_evidence=log((1+ln(3/2))/2) →
    # round(·,9)=0.678270140（正交对照=0.6，见上）
    assert round(similar, 9) == 0.678270140


def test_temporal_forward_weight_equals_continuation(tmp_path):
    """端到端：单历史节点时前向边初始权重恰等于 continuation 公式值
    （forward = continuation·write_gain·w/total，w==total）。night19
    sanction：burst 上下文默认开启后 continuation 补 BM25 证据项
    （时间先验 0.5、dense 证据 log(1/2)、BM25 证据 log(1/2) →
    sigmoid(−2ln2) = 0.2，手算；night17 dense-only 值为 1/3，burst
    关（burst_context_enabled=False）时回 1/3——见
    tests/test_memory_burst_context.py）。"""

    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    expected = 0.2
    edge = next(
        edge
        for edge in engine._edges.values()
        if edge.kind == TEMPORAL_FORWARD
        and (edge.source, edge.target) == (0, 1)
    )
    assert math.isclose(edge.weight, expected, rel_tol=1e-9)


def test_continuation_deterministic_rerun(tmp_path):
    values = []
    for name in ("a.db", "b.db"):
        engine = _make_engine(tmp_path, name)
        engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
        engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
        engine.commit_turn("cli", "甲三", "旁白", started_at=T2)
        engine.commit_turn("cli", "乙四", "旁白", started_at=T3)
        turns = engine.store.load_turns()
        values.append([
            engine._continuation_belief(turns, 300.0, cue)
            for cue in (E0, E1, E2)
        ])
    assert values[0] == values[1]
