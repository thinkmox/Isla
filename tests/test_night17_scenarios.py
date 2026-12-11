"""night17 收尾场景硬门（全离线）。

(a) golden 评测集在新动力学（entmax15/continuation/surprise 三机制
    移植后）下全绿——hit@1==1.0、hit@3==1.0、mean_rank≤2，排序回归
    硬门不许放松；
(b) entmax15 黄金值 + continuation/surprise 已知值抽样复断言；
(c) 写路径结构性断言：连写链时间边存在、hub 预算归一、读路径零突变
    （复用 test_memory_recall 的 _snapshot 手法）；
(d) 契约 v1.1 inspect 冻结期望集合比对（复用 test_night16_scenarios
    .test_d 手法：零新钩子零新工具）；
(e) 零回归抽样——context_block/_dense_seeds/residual_push/recall
    lane 读路径语义未触碰断言。

真实语义重测（tools/memory_eval.py --embedder real）触网，不进
pytest——归 step 5 部署后 CLI 受控执行（全离线纪律）。
"""
from __future__ import annotations

import inspect
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from agent.memory import evalset
from agent.memory.engine import (
    MemoryEngine,
    _dense_scores,
    _entmax15,
    _log_evidence,
    _parse_time,
    _sigmoid,
    _time_prior,
    _unit,
)
from agent.memory.model import (
    MEMBERSHIP,
    TEMPORAL_FORWARD,
    MemoryConfig,
)
from agent.memory.store import MemoryStore
from agent.plugins.base import Plugin

T0 = "2026-09-18T10:00:00+08:00"
T1 = "2026-09-18T10:05:00+08:00"
T2 = "2026-09-18T10:10:00+08:00"
T3 = "2026-09-18T10:15:00+08:00"

E0 = (1.0, 0.0, 0.0, 0.0, 0.0)
E1 = (0.0, 1.0, 0.0, 0.0, 0.0)
E2 = (0.0, 0.0, 1.0, 0.0, 0.0)
E3 = (0.0, 0.0, 0.0, 1.0, 0.0)
E4 = (0.0, 0.0, 0.0, 0.0, 1.0)


class QuadEmbedder:
    """甲→e0、乙→e1、丙→e2、丁→e3、其余（assistant 文本"旁白"）→e4
    （正交；各 turn cue 均为全新方向，surprise=1 不触发新颖度门）。"""

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        def one(t: str) -> tuple[float, ...]:
            for keyword, vec in (("甲", E0), ("乙", E1), ("丙", E2), ("丁", E3)):
                if keyword in t:
                    return vec
            return E4

        return [one(t) for t in texts]


def _make_engine(tmp_path: Path, name: str = "memory.db") -> MemoryEngine:
    store = MemoryStore(tmp_path / name)
    return MemoryEngine(store, QuadEmbedder(), MemoryConfig())


def _snapshot(store: MemoryStore) -> tuple:
    """记忆逻辑状态全表快照（embeddings_cache 属缓存，不在零突变范围）。"""

    conn = store._conn
    parts = []
    for table in ("turn_nodes", "edges", "plasticity_clock", "hub_nodes", "metadata"):
        rows = conn.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
        parts.append(tuple(rows))
    return tuple(parts)


# ── (a) golden 评测集排序回归硬门 ─────────────────────────────────


def test_a_golden_eval_green_under_new_dynamics(tmp_path):
    """硬门：hit@1==1.0、hit@3==1.0、mean_rank≤2（阈值只紧不松）。"""

    store = MemoryStore(tmp_path / "eval.db")
    engine = evalset.build_engine(store)
    result = evalset.run_eval(engine)
    assert result["hit_at_1"] == 1.0
    assert result["hit_at_3"] == 1.0
    assert result["mean_rank"] <= 2.0
    # 组合查询的双节点结构：night19 sparse 通道默认开启后两节点均经
    # 种子直达（dense 或 BM25 词项命中，direct=True）——原「次节点图
    # 扩散 direct=False」语义被词项通道取代（sanction 记
    # NOTES/plugin-assumptions night19）；golden 阈值原样未动
    combined = [
        row for row in result["per_query"] if len(row["expected"]) == 2
    ]
    assert len(combined) == 2
    for row in combined:
        assert all(rank <= 3 for rank in row["ranks"].values())
        assert row["direct"][row["expected"][0]] is True
        assert row["direct"][row["expected"][1]] is True


# ── (b) 三机制已知值抽样复断言 ───────────────────────────────────


def test_b_entmax15_gold_values_resample():
    result = dict(_entmax15([2.0, 1.0, 0.0]))
    assert round(result[0], 9) == 0.830718914
    assert round(result[1], 9) == 0.169281086
    uniform = dict(_entmax15([1.0, 1.0, 1.0, 1.0]))
    assert all(round(v, 9) == 0.25 for v in uniform.values())
    sparse = dict(_entmax15([3.0, 1.0, 1.0, 1.0]))
    assert round(sparse[0], 9) == 1.0
    assert all(0.0 < sparse[i] < 1e-6 for i in (1, 2, 3))
    assert _entmax15([]) == () and _entmax15([0.0, 0.0]) == ()


def test_b_continuation_known_values_resample(tmp_path):
    engine = _make_engine(tmp_path)
    # 首 turn 回退 0.5
    assert engine._continuation_belief([], None, E0) == 0.5
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    turns = engine.store.load_turns()
    # 正交两 turn 历史：time_prior=0.75、p=1 → sigmoid(log1.5)=0.6
    assert math.isclose(
        engine._continuation_belief(turns, 300.0, E2), 0.6, rel_tol=1e-9
    )
    # 单元公式抽样
    turns3 = [turns[0], turns[1], turns[1]]
    assert math.isclose(_time_prior(turns3, 300.0), 2.5 / 3.0, abs_tol=1e-12)
    assert _time_prior([], None) == 0.5
    assert math.isclose(_log_evidence(1.0, [1.0]), math.log(0.5), abs_tol=1e-12)
    assert math.isclose(_sigmoid(-math.log(3.0)), 0.25, abs_tol=1e-12)


def test_b_surprise_known_values_resample(tmp_path):
    engine = _make_engine(tmp_path)
    assert engine._query_surprise([], E0) == 1.0
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    turns = engine.store.load_turns()
    assert engine._query_surprise(turns, E0) == 0.0  # 历史完全命中
    assert engine._query_surprise(turns, E3) == 1.0  # 全新方向（丁未入史）
    # 部分命中（与 user 点积 0.5、与 assistant 正交）→ 残差 0.5
    skew = MemoryStore(tmp_path / "skew.db")
    skew_engine = MemoryEngine(
        skew,
        type(
            "Skew",
            (),
            {
                "embed": lambda self, t: self.embed_batch([t])[0],
                "embed_batch": lambda self, ts: [
                    (1.0, 0.0, 0.0) if "甲" in t else (0.0, 0.0, 1.0)
                    for t in ts
                ],
            },
        )(),
        MemoryConfig(),
    )
    skew_engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    value = skew_engine._query_surprise(
        skew_engine.store.load_turns(), (0.5, math.sqrt(3.0) / 2.0, 0.0)
    )
    assert math.isclose(value, 0.5, rel_tol=1e-12)


# ── (c) 写路径结构 + 读路径零突变 ─────────────────────────────────


def test_c_write_path_structure_and_budget(tmp_path):
    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    engine.commit_turn("cli", "丙三", "旁白", started_at=T2)
    engine.commit_turn("cli", "丁四", "旁白", started_at=T3)

    # 连写链时间边存在（0→1→2→3 前向）
    pairs = {
        (edge.source, edge.target)
        for edge in engine._edges.values()
        if edge.kind == TEMPORAL_FORWARD
    }
    assert {(0, 1), (1, 2), (2, 3)} <= pairs
    # hub 预算归一不破
    budget = engine.config.recurrent_budget
    for hub in engine.hubs.values():
        total = math.fsum(
            engine._edges[edge_id].weight
            for edge_id in hub.member_edge_ids
        )
        assert total <= budget + 1e-9
    # 成员边源侧预算归一不破
    by_source: dict[int, float] = {}
    for edge in engine._edges.values():
        if edge.kind == MEMBERSHIP:
            by_source[edge.source] = (
                by_source.get(edge.source, 0.0) + edge.weight
            )
    assert all(total <= budget + 1e-9 for total in by_source.values())


def test_c_read_path_zero_mutation(tmp_path):
    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    engine.commit_turn("cli", "甲三", "旁白", started_at=T2)
    before = _snapshot(engine.store)

    hits = engine.recall("甲", limit=8)
    assert hits and hits[0].direct
    _ = engine.context_block(hits)
    assert _snapshot(engine.store) == before
    # 时钟与外部种子状态在帧后回滚
    assert engine.clock.elapsed_seconds == 600.0


# ── (d) 契约 v1.1 inspect 冻结集合比对 ───────────────────────────


def test_d_plugin_contract_v1_1_unchanged():
    expected = {
        "name",
        "initialize", "start", "terminate",
        "before_turn", "transform_history", "after_turn", "post_turn",
        "on_inbound", "before_tool_call", "after_tool_call",
        "before_outbound", "on_delivery_receipt",
        "on_error", "on_restore",
        "on_session_evicted",
        "contribute_tools",
        "contribute_prompt_blocks",
        "rewrites_history",
    }
    public = {n for n, _ in inspect.getmembers(Plugin)
              if not n.startswith("_")}
    assert public == expected, f"契约漂移: {public ^ expected}"
    assert inspect.iscoroutinefunction(Plugin.start)
    # night17 三机制（entmax15/continuation/surprise）全部落在
    # agent/memory/engine.py 写路径——零新钩子零新工具
    from agent.plugins.builtin.memory_plugin import MemoryPlugin
    memory_plugin = MemoryPlugin(engine=SimpleNamespace())
    assert memory_plugin.contribute_tools() == []
    assert memory_plugin.contribute_prompt_blocks() == []
    assert memory_plugin.rewrites_history is False


# ── (e) 读路径零回归抽样（读路径函数本轮未触碰）──────────────────


def test_e_dense_seeds_semantics_unchanged(tmp_path):
    """_dense_seeds：各 turn user/assistant 向量与 query 的最大点积，
    仅收 max>0 的 turn（读路径语义未触碰）。"""

    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    query = E0
    seeds = engine._dense_seeds(query)
    assert set(seeds) == {0}  # turn 1 全正交（max=0 不收录）
    assert math.isclose(seeds[0], 1.0, abs_tol=1e-12)  # 甲一 user 命中
    assert _dense_scores(engine.store.load_turns(), query) == [1.0, 0.0]


def test_e_residual_push_and_lanes_unchanged(tmp_path):
    """residual_push 沿转移扩散 + restart 留守；recall direct/graph
    双 lane 各按 started_at 降序、direct 在前（读路径语义未触碰）。"""

    engine = _make_engine(tmp_path)
    base = datetime(2026, 9, 18, 10, 0, 0, tzinfo=timezone.utc)
    for index, text in enumerate(("甲一", "乙二", "丙三", "丁四")):
        started = (base + timedelta(seconds=300 * index)).isoformat()
        engine.commit_turn("cli", text, "旁白", started_at=started)

    reserve = engine._residual_push({0: 1.0})
    # restart 留守原地 + 回注累积：节点 0 保留质量最多，其余沿转移到达
    assert reserve[0] >= engine.config.restart
    assert 1 in reserve and reserve[1] > 0.0
    assert math.fsum(reserve.values()) <= 1.0 + 1e-9  # 质量有界

    hits = engine.recall("丙三", limit=8)
    direct = [hit for hit in hits if hit.direct]
    graph = [hit for hit in hits if not hit.direct]
    assert hits[: len(direct)] == direct  # direct lane 在前
    times = [_parse_time(hit.started_at) for hit in direct]
    assert times == sorted(times, reverse=True)  # direct lane 时间降序
    times_graph = [_parse_time(hit.started_at) for hit in graph]
    assert times_graph == sorted(times_graph, reverse=True)


def test_e_context_block_two_lanes_and_citation(tmp_path):
    """context_block：左脑/右脑两段式 + 引用协议行（night15 语义）。"""

    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    hits = engine.recall("甲", limit=8)
    block = engine.context_block(hits)
    assert block.startswith("# Memory")
    assert "## 左脑记忆：精确回忆" in block
    assert "[mem:0]" in block
    assert "引用协议" in block
    assert engine.context_block([]) == ""
