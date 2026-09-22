"""night19-burst-context：continuation 上下文 burst 融合与双通道证据。

原版语义（isla-core features.py，只读参照）：build_context
L223-249（成员 Σ=1 归一、dense=unit(Σw·dense)、terms=Σw·terms）、
continuation_belief L176-196（dense 证据 + bm25_document_score 证据
项相加进 log_evidence，背景 = 全库 per-turn bm25_scores）。Isla 规
则（偏离记 docs/memory.md #11）：burst 边界 = 自末
turn 起向前连续扩展，相邻 turn 对的 dense-only continuation 低于
BURST_CONTINUATION_THRESHOLD(0.5) 截断；成员等权。完整 burst 推理
（context_dependence）留 night20 评估。全部离线：确定性正交向量
embedder + 显式 started_at。
"""
from __future__ import annotations

import math
from pathlib import Path

from agent.memory import evalset, sparse
from agent.memory.engine import (
    BURST_CONTINUATION_THRESHOLD,
    MemoryEngine,
    _dense_only_continuation,
)
from agent.memory.model import TEMPORAL_FORWARD, MemoryConfig
from agent.memory.store import MemoryStore

E0 = (1.0, 0.0, 0.0, 0.0)
E1 = (0.0, 1.0, 0.0, 0.0)
E2 = (0.0, 0.0, 1.0, 0.0)
E3 = (0.0, 0.0, 0.0, 1.0)

T0 = "2026-09-23T10:00:00+08:00"
T1 = "2026-09-23T10:05:00+08:00"
T2 = "2026-09-23T10:10:00+08:00"
NEXT_DAY = "2026-09-24T10:10:00+08:00"


class QuadEmbedder:
    """确定性 embedder：甲→e0、乙→e1、丙→e2、其余→e3（相互正交）。"""

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        def one(t: str) -> tuple[float, ...]:
            if "甲" in t:
                return E0
            if "乙" in t:
                return E1
            if "丙" in t:
                return E2
            return E3

        return [one(t) for t in texts]


def _make_engine(
    tmp_path: Path,
    name: str = "memory.db",
    **config_kwargs,
) -> MemoryEngine:
    store = MemoryStore(tmp_path / name)
    return MemoryEngine(store, QuadEmbedder(), MemoryConfig(**config_kwargs))


def _seed_three(engine: MemoryEngine, third_started: str = T2) -> None:
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    engine.commit_turn("cli", "丙三", "旁白", started_at=third_started)


# ── burst 边界（Isla 规则：dense-only continuation 阈值截断）──────


def test_burst_boundary_small_gaps_two_members(tmp_path):
    """连续小间隔语料：末 turn 与前一 turn 的延续信念 0.6 ≥ 0.5 →
    并入；再往前一对 1/3 < 0.5 → 截断。成员 = [1, 2]（首 turn 不入）。"""

    engine = _make_engine(tmp_path)
    _seed_three(engine)
    turns = engine.store.load_turns()
    assert engine._burst_members(turns) == [2, 1]
    # 边界判据逐值复核（dense-only 公式，与查询 cue 无关）
    assert math.isclose(
        _dense_only_continuation(turns[:2], 300.0, turns[2].user_dense),
        0.6,
        rel_tol=1e-9,
    )
    assert math.isclose(
        _dense_only_continuation(turns[:1], 300.0, turns[1].user_dense),
        1.0 / 3.0,
        rel_tol=1e-9,
    )


def test_burst_boundary_big_gap_truncates(tmp_path):
    """边界截断案例：第二间隔放大到一天 → 末 turn 对前者的时间先验
    降到 0.5、延续信念 1/3 < 阈值 → 成员只剩末 turn（单史映射等值）。"""

    engine = _make_engine(tmp_path)
    _seed_three(engine, third_started=NEXT_DAY)
    turns = engine.store.load_turns()
    assert engine._burst_members(turns) == [2]


def test_burst_threshold_constant_is_half():
    """阈值契约：0.5（延续信念过半才并入），与文档一致。"""

    assert BURST_CONTINUATION_THRESHOLD == 0.5


# ── burst 融合已知值（两成员手算）────────────────────────────────


def test_burst_context_fusion_known_values(tmp_path):
    """成员 [2,1] 等权 w=0.5：dense=unit(0.5·e1+0.5·e2)=(0,.7071,
    .7071,0)；词项面 = 0.5·norm(乙二+旁白) + 0.5·norm(丙三+旁白) =
    {乙二:0.25, 旁白:0.5, 丙三:0.25}（turn_terms 按字段分词）。"""

    engine = _make_engine(tmp_path)
    _seed_three(engine)
    context_dense, context_terms = engine._burst_context(
        engine.store.load_turns()
    )
    assert context_dense is not None
    for acc, expected in zip(context_dense, (0.0, 0.5 ** 0.5, 0.5 ** 0.5, 0.0)):
        assert math.isclose(acc, expected, abs_tol=1e-12)
    assert context_terms == {"乙二": 0.25, "旁白": 0.5, "丙三": 0.25}


def test_burst_context_single_member_equals_last_turn(tmp_path):
    """单成员 burst：context_dense = unit(末 turn user_dense)——与
    night18 单史映射同值（边界截断时的等价性）。"""

    engine = _make_engine(tmp_path)
    _seed_three(engine, third_started=NEXT_DAY)
    context_dense, context_terms = engine._burst_context(
        engine.store.load_turns()
    )
    assert context_dense == E2
    assert context_terms == {"丙三": 0.5, "旁白": 0.5}


# ── continuation 双分支与双通道证据 ──────────────────────────────


def test_continuation_burst_on_differs_from_off(tmp_path):
    """可区分性：burst 开时上下文为两成员融合面，cue=e1 与融合面的点
    积 0.7071 → 证据项 p=0.5 → log_evidence=ln((1+ln2)/2)；关时上下
    文 = unit(e2)、观测 0 → p=1 → log(1/2)。解析值 0.8087… vs
    0.714285…（时间先验同为 2.5/3）。"""

    engine = _make_engine(tmp_path)
    _seed_three(engine)
    turns = engine.store.load_turns()
    on = engine._continuation_belief(turns, 300.0, E1)
    prior_log_odds = math.log((2.5 / 3.0) / (0.5 / 3.0))
    observed = 0.5 ** 0.5
    probability = (1 + 1) / 4  # 背景 [1,0,0] 中 ≥0.7071 的有 1 个
    log_evidence = math.log((1.0 - math.log(probability)) / 2.0)
    expected_on = 1.0 / (
        1.0 + math.exp(-(prior_log_odds + log_evidence))
    )
    assert math.isclose(on, expected_on, rel_tol=1e-12)
    off_engine = _make_engine(
        tmp_path, "off.db", burst_context_enabled=False
    )
    _seed_three(off_engine)
    off = off_engine._continuation_belief(turns, 300.0, E1)
    assert math.isclose(off, 1.0 / (1.0 + math.exp(-(
        prior_log_odds + math.log(0.5)
    ))), rel_tol=1e-12)
    assert on > off  # 融合面把 乙 拉近了上下文


def test_continuation_bm25_evidence_term_known_value(tmp_path):
    """双通道证据（cue_terms 提供时）：2 turn 正交语料、cue=e2、
    cue_terms={苹果:1}——dense 证据 log(1/2) + BM25 证据（背景全零、
    观测 0 → log(1/2)）→ sigmoid(ln3 − 2ln2) = 3/7（手算）。不传
    cue_terms 时保持 0.6（night17 解析值）。"""

    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    turns = engine.store.load_turns()
    value = engine._continuation_belief(
        turns, 300.0, E2, cue_terms={"苹果": 1}
    )
    assert math.isclose(value, 3.0 / 7.0, rel_tol=1e-9)
    assert math.isclose(
        engine._continuation_belief(turns, 300.0, E2),
        0.6,
        rel_tol=1e-9,
    )


def test_bm25_document_score_known_value():
    """bm25_document_score 手算（照原版：tf 用归一后的 context 权重、
    饱和长度用 context 文档总长）：N=2、文档 {苹果:1,好:1}/{香蕉:1,
    好:1}、query={苹果:1} 归一 1.0、context={苹果:0.5,旁白:0.5}——
    common={苹果}：idf=ln2、tf=0.5、len=1.0、avg=2 → sat=0.5·2.2/
    (0.5+1.2·(0.25+0.75·0.5))=0.70968 → 分数 = ln2·0.70968。"""

    documents = [{"苹果": 1, "好": 1}, {"香蕉": 1, "好": 1}]
    score = sparse.bm25_document_score(
        documents, {"苹果": 1}, {"苹果": 0.5, "旁白": 0.5}
    )
    expected = math.log(2.0) * (
        0.5 * 2.2 / (0.5 + 1.2 * (0.25 + 0.75 * 1.0 / 2.0))
    )
    assert math.isclose(score, expected, rel_tol=1e-12)


def test_forward_edge_weight_uses_upgraded_continuation(tmp_path):
    """端到端：burst 开（默认）下前向边初始权重 = 升级后 continuation
    （含 BM25 证据项）——正交 2 turn、300s 间隔：sigmoid(−2ln2)=0.2
    （手算；night17 dense-only 值为 1/3）。burst 关时回 1/3。"""

    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    edge = next(
        edge for edge in engine._edges.values()
        if edge.kind == TEMPORAL_FORWARD
        and (edge.source, edge.target) == (0, 1)
    )
    assert math.isclose(edge.weight, 0.2, rel_tol=1e-9)

    off_engine = _make_engine(
        tmp_path, "off.db", burst_context_enabled=False
    )
    off_engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    off_engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    off_edge = next(
        edge for edge in off_engine._edges.values()
        if edge.kind == TEMPORAL_FORWARD
        and (edge.source, edge.target) == (0, 1)
    )
    assert math.isclose(off_edge.weight, 1.0 / 3.0, rel_tol=1e-9)


# ── 开关与 golden 门 ─────────────────────────────────────────────


def test_burst_switch_off_write_path_bit_identical(tmp_path):
    """burst_context_enabled=False 时写路径与 night18 逐位一致：边/
    时钟/hub/metadata 快照与「无该开关时代码路径」不可区分——以
    _continuation_belief 闭式等值 + 快照零差异（两次独立构建同开关
    配置互比）落锚。"""

    def build(name: str) -> tuple:
        target = tmp_path / name
        if target.exists():
            target.unlink()
        engine = _make_engine(target.parent / name, burst_context_enabled=False)
        _seed_three(engine)
        conn = engine.store._conn
        parts = []
        for table in ("edges", "plasticity_clock", "hub_nodes", "metadata"):
            parts.append(tuple(
                conn.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
            ))
        engine.store.close()
        return parts

    assert build("a.db") == build("b.db")
    # 关态 continuation 与 dense-only 公式逐位一致
    engine = _make_engine(tmp_path, "check.db", burst_context_enabled=False)
    _seed_three(engine)
    turns = engine.store.load_turns()
    assert engine._continuation_belief(turns, 300.0, E0) == (
        _dense_only_continuation(turns, 300.0, E0)
    )


def test_v1_golden_gate_regression_default(tmp_path):
    """v1 golden 门（默认配置 burst 开）原样全绿：阈值与组合题顺序断
    言不动。"""

    store = MemoryStore(tmp_path / "golden.db")
    engine = evalset.build_engine(store)
    result = evalset.run_eval(engine)
    store.close()
    assert result["hit_at_1"] == 1.0
    assert result["hit_at_3"] == 1.0
    assert result["mean_rank"] <= 2.0
    photo_garden = next(
        row for row in result["per_query"]
        if row["expected"] == ["摄影", "种花"]
    )
    assert photo_garden["ranks"] == {"摄影": 1, "种花": 2}


def test_continuation_deterministic_rerun(tmp_path):
    """确定性重跑：两独立库同语料，burst 开 continuation 逐位相等。"""

    def run(name: str) -> float:
        engine = _make_engine(tmp_path, name)
        _seed_three(engine)
        return engine._continuation_belief(
            engine.store.load_turns(), 300.0, E1
        )

    assert run("a.db") == run("b.db")
