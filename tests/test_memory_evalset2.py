"""night18 调优层测试：轴结构 / 确定性 / 间接联想黄金性质 / T1 排序行为。

全部离线：确定性正交 embedder + 显式递增 started_at（与 v1 同款确定性
纪律）。核心构造性断言：
- 间接联想轴黄金性质：查询与目标记忆无词语重叠（正交 embedder 下余
  弦恒 0）→ naive_topk 结构性拿不到 target，只有经图扩散（桥接 turn
  的时间/成员边）可达——"topk miss 而 engine hit"；
- T1 排序行为：动力学序下权重高者前移（干扰轴 target rank 3/6→1），
  λ=0 精确恢复 night17 时间降序语义，读路径零突变。
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from agent.memory import evalset, evalset2
from agent.memory.model import MemoryConfig
from agent.memory.store import MemoryStore


def _make_v1_engine(tmp_path: Path, name: str = "eval2base.db"):
    store = MemoryStore(tmp_path / name)
    engine = evalset.build_engine(store)
    return store, engine


def _snapshot(store: MemoryStore) -> tuple:
    """记忆逻辑状态全表快照（embeddings_cache 属缓存，不在零突变范围）。"""

    conn = store._conn
    parts = []
    for table in ("turn_nodes", "edges", "plasticity_clock", "hub_nodes", "metadata"):
        rows = conn.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
        parts.append(tuple(rows))
    return tuple(parts)


# ── 资产形状（语料自身的确定性保证）────────────────────────────────


def test_assoc_corpus_hygiene():
    """间接联想链语料：每个 turn 文本恰含自身主题词、不含他主题词；查询
    只含 cue 主题词且与 target 无词语重叠；assistant/收尾文案恒定中性
    ——首匹配 embedder 下期望节点无歧义、桥接不被向量播种的确定性保证。"""

    assert len(evalset2.ASSOC_CHAINS) == 3
    assert len(evalset2.ASSOC_QUERIES) == 3
    topics = [
        topic for chain in evalset2.ASSOC_CHAINS for topic in chain
    ]
    assert len(set(topics)) == len(topics)

    for topic, text in evalset2.ASSOC_CHAIN_TURNS.items():
        assert topic in text, f"{topic} 语料须内嵌主题词"
        for other in topics:
            if other != topic:
                assert other not in text, f"{topic} 语料混入 {other}"
    for topic in topics:
        assert topic not in evalset2.ASSISTANT2_TEXT
        assert topic not in evalset2.ASSOC_AGING_TEXT

    for index, (query, target) in enumerate(evalset2.ASSOC_QUERIES):
        cue, bridge, expected = evalset2.ASSOC_CHAINS[index]
        assert expected == target
        matched = [t for t in topics if t in query]
        assert matched == [cue], f"查询只应含 cue 主题词: {query}"
        assert target not in query and bridge not in query, "查询不得泄露桥/目标词"


# ── 轴结构与基础抽取轴 ───────────────────────────────────────────


def test_run_tuning_axis_structure(tmp_path):
    """run_tuning 骨架：版本/窗口/五轴齐备；hit@k 轴两侧同形，间接轴
    fresh/aged 双测量成形。"""

    _store, engine = _make_v1_engine(tmp_path)
    result = evalset2.run_tuning(engine)
    assert result["version"] == evalset2.TUNING_VERSION
    assert result["limit"] == evalset.EVAL_LIMIT
    assert set(result["axes"]) == {
        "basic_extraction", "indirect_association",
        "interference", "budget", "dynamic_anchors",
    }
    for name in ("basic_extraction",):
        axis = result["axes"][name]
        for side in ("engine", "naive_topk"):
            assert {"hit_at_1", "hit_at_3", "mean_rank", "per_query"} <= set(axis[side])
    indirect = result["axes"]["indirect_association"]
    for block in ("fresh", "aged"):
        for side in ("engine", "naive_topk"):
            assert {"hit_at_1", "hit_at_3", "mean_rank", "per_query"} <= set(
                indirect[block][side]
            )


def test_basic_axis_engine_side_matches_v1_gate(tmp_path):
    """基础抽取轴引擎侧与 v1 run_eval 同口径（默认配置含 T1）：golden
    门数值全绿——T1 默认系数不破坏 v1 排序门。"""

    _store, engine = _make_v1_engine(tmp_path)
    v1 = evalset.run_eval(engine)
    axis = evalset2.run_basic_axis(engine)
    assert axis["queries"] == v1["queries"] == 14
    assert axis["turns"] == v1["turns"] == 12
    assert axis["engine"]["hit_at_1"] == v1["hit_at_1"] == 1.0
    assert axis["engine"]["hit_at_3"] == v1["hit_at_3"] == 1.0
    assert axis["engine"]["mean_rank"] == v1["mean_rank"] <= 2.0
    assert axis["engine"]["per_query"] == v1["per_query"]


def test_basic_axis_naive_topk_discriminates(tmp_path):
    """对照方判别力：直答题与引擎同分（纯余弦够用），组合题第二期望
    节点结构性不可达（正交向量余弦恒 0）→ hit@3 掉到 12/14——图扩散
    的检索增量被单变量隔离。"""

    _store, engine = _make_v1_engine(tmp_path)
    axis = evalset2.run_basic_axis(engine)
    naive = axis["naive_topk"]
    assert naive["hit_at_1"] == 1.0  # 组合题首节点仍可直答
    assert naive["hit_at_3"] == 12 / 14
    assert naive["hit_at_3"] < axis["engine"]["hit_at_3"]
    combined_missing = [
        row for row in naive["per_query"] if None in row["ranks"].values()
    ]
    assert len(combined_missing) == 2
    for row in combined_missing:
        assert row["hit_at_1"] and not row["hit_at_3"]


# ── 间接联想轴黄金性质（构造性案例：topk miss 而 engine hit）──────


def test_indirect_golden_property_topk_miss_engine_hit():
    """逐链断言（fresh）：naive_topk 结构性拿不到 target（rank=None），
    引擎经图扩散可达（rank≤limit）且 hit.direct=False（非直接播种，
    右脑联想通道）；桥接 turn 同样不被 naive 播种——桥接靠图边而非
    向量相似。默认配置（T1 开）下 hit@3 恒 1.0。"""

    axis = evalset2.run_indirect_axis()
    assert axis["queries"] == 3
    fresh = axis["fresh"]
    assert fresh["naive_topk"]["hit_at_1"] == 0.0
    assert fresh["naive_topk"]["hit_at_3"] == 0.0
    assert fresh["engine"]["hit_at_3"] == 1.0
    assert fresh["engine"]["hit_at_3"] > fresh["naive_topk"]["hit_at_3"]
    for row in fresh["naive_topk"]["per_query"]:
        assert row["ranks"]["target"] is None


def test_indirect_bridge_reached_via_graph_not_vector():
    """桥接纯靠图边：桥接 turn 与查询无主题重叠（naive 不可见），引擎
    召回里 target 的 seed=0、direct=False（右脑联想通道）。"""

    with tempfile.TemporaryDirectory(prefix="isla-tuning-test-") as tmp:
        store = MemoryStore(Path(tmp) / "assoc.db")
        try:
            chain_engine = evalset2.build_assoc_engine(
                store, evalset2.ASSOC_CHAINS[0]
            )
            query, target = evalset2.ASSOC_QUERIES[0]
            naive_nodes = [
                node for node, _ in evalset2.naive_topk(
                    chain_engine, query, evalset.EVAL_LIMIT
                )
            ]
            assert 2 not in naive_nodes  # target 结构性缺席
            assert 1 not in naive_nodes, "桥接被向量播种即失格"
            hits = chain_engine.recall(query, limit=evalset.EVAL_LIMIT)
            by_node = {hit.node_id: hit for hit in hits}
            target_hit = by_node[2]
            assert target_hit.direct is False and target_hit.seed == 0.0
            bridge_hit = by_node[1]
            assert bridge_hit.direct is False and bridge_hit.seed == 0.0
        finally:
            store.close()


def test_indirect_aged_measurement_flips_with_forgetting():
    """久置测量 = 遗忘开关指针轴：+30d 老化 + 小时级复发尺度后，遗忘
    开（默认）久置链不可达（rank=None），遗忘关可达——开关拨动指针。"""

    aged_on = evalset2.run_indirect_axis()  # 默认 forgetting_enabled=True
    assert all(
        row["ranks"]["target"] is None
        for row in aged_on["aged"]["engine"]["per_query"]
    )
    aged_off = evalset2.run_indirect_axis(
        config=MemoryConfig(forgetting_enabled=False)
    )
    ranks = [
        row["ranks"]["target"] for row in aged_off["aged"]["engine"]["per_query"]
    ]
    assert all(rank is not None and rank <= evalset.EVAL_LIMIT for rank in ranks)
    assert aged_off["aged"]["engine"]["mean_rank"] < evalset.EVAL_LIMIT + 1


# ── T1 排序行为（读路径行为变更的构造性证据）──────────────────────


def test_t1_off_is_legacy_time_desc_semantics():
    """λ=0 精确恢复 night17 语义：直答 lane 在前、lane 内时间降序。
    单链库上 recall 序 = [cue(direct), target(新), bridge(旧)]。"""

    with tempfile.TemporaryDirectory(prefix="isla-tuning-test-") as tmp:
        store = MemoryStore(Path(tmp) / "assoc.db")
        try:
            engine = evalset2.build_assoc_engine(
                store,
                evalset2.ASSOC_CHAINS[0],
                config=MemoryConfig(dynamics_rank_weight=0.0),
            )
            hits = engine.recall(
                evalset2.ASSOC_QUERIES[0][0], limit=evalset.EVAL_LIMIT
            )
            assert [hit.node_id for hit in hits] == [0, 2, 1]
        finally:
            store.close()


def test_t1_moves_strongly_bonded_memory_up():
    """T1 构造性案例（干扰轴）：近似干扰 later-in-time 压制目标的读路
    径短板在 λ=0 下呈衰减曲线 [1,3,6]；默认 λ=0.9 下目标（reserve
    mass 最高 = 动力学键最强）前移回拉 [1,1,1]——权重高者前移。
    night19 sanction：双侧显式 sparse_weight=0.0（本测试归因 T1 开关；
    sparse 默认开启后融合面只播对比峰值节点，λ=0 曲线被词项通道拉平
    为 [1,1,1]——sparse 开行为由 test_memory_sparse 锚定并记校准矩
    阵）。"""

    off = evalset2.run_interference_axis(
        config=MemoryConfig(dynamics_rank_weight=0.0, sparse_weight=0.0)
    )
    on = evalset2.run_interference_axis(
        config=MemoryConfig(dynamics_rank_weight=0.9, sparse_weight=0.0)
    )
    assert off["engine_ranks"] == [1, 3, 6]
    assert on["engine_ranks"] == [1, 1, 1]
    # tier0 单节点无序可动；tier1 起目标前移严格成立
    assert all(
        before > after
        for before, after in zip(off["engine_ranks"][1:], on["engine_ranks"][1:])
    )
    # naive 对照方不受引擎排序影响：纯余弦恒 rank 1
    assert off["naive_ranks"] == on["naive_ranks"] == [1, 1, 1]


def test_t1_keeps_lane_membership_and_direct_flags(tmp_path):
    """T1 只动 lane 内排序：λ=0 与默认 λ 下命中集合、direct 旗标、
    直答 lane 先于联想 lane 的结构完全不变。"""

    def hit_signature(weight: float):
        with tempfile.TemporaryDirectory(prefix="isla-tuning-test-") as tmp:
            store = MemoryStore(Path(tmp) / "assoc.db")
            try:
                engine = evalset2.build_assoc_engine(
                    store,
                    evalset2.ASSOC_CHAINS[0],
                    config=MemoryConfig(dynamics_rank_weight=weight),
                )
                hits = engine.recall(
                    evalset2.ASSOC_QUERIES[0][0], limit=evalset.EVAL_LIMIT
                )
                return [
                    (hit.node_id, hit.direct, round(hit.score, 12))
                    for hit in hits
                ]
            finally:
                store.close()

    legacy = hit_signature(0.0)
    t1 = hit_signature(0.9)
    assert {node for node, _direct, _s in legacy} == {
        node for node, _direct, _s in t1
    }
    assert {node: direct for node, direct, _ in legacy} == {
        node: direct for node, direct, _ in t1
    }
    # mass 逐位相等：T1 不触碰 _dense_seeds/_residual_push
    assert {node: s for node, _d, s in legacy} == {node: s for node, _d, s in t1}
    # 结构不变：direct lane 全部在前
    flags = [direct for _n, direct, _s in t1]
    assert flags == sorted(flags, reverse=True)


def test_t1_recall_zero_mutation(tmp_path):
    """零突变（test_memory_recall 手法）：默认 λ=0.9 下 recall 前后记忆
    库全表快照不变（时钟/外部种子经 _read_frame 回滚）。"""

    with tempfile.TemporaryDirectory(prefix="isla-tuning-test-") as tmp:
        store = MemoryStore(Path(tmp) / "assoc.db")
        try:
            engine = evalset2.build_assoc_engine(store, evalset2.ASSOC_CHAINS[0])
            before = _snapshot(store)
            for query, _target in evalset2.ASSOC_QUERIES[:1]:
                engine.recall(query, limit=evalset.EVAL_LIMIT)
            assert _snapshot(store) == before
        finally:
            store.close()


def test_dynamics_rank_weight_validation():
    """混合系数契约：λ∈[0,1]，越界拒绝。"""

    assert MemoryConfig(dynamics_rank_weight=0.0).dynamics_rank_weight == 0.0
    assert MemoryConfig(dynamics_rank_weight=1.0).dynamics_rank_weight == 1.0
    for bad in (-0.1, 1.5):
        try:
            MemoryConfig(dynamics_rank_weight=bad).validate()
        except ValueError:
            continue
        raise AssertionError(f"dynamics_rank_weight={bad} 应拒绝")


# ── 干扰/预算/锚点轴机械判分 ─────────────────────────────────────


def test_budget_selector_beats_tail_truncation():
    """等预算轴：预算=全部近期填充成本之和的构造下，引擎序选择器
    （直答/权重优先）命中目标，尾部截断（最近优先）被填充耗尽预算
    漏掉目标——三档全分开，机械判分 1.0 vs 0.0。"""

    axis = evalset2.run_budget_axis()
    assert axis["filler_tiers"] == [2, 4, 6]
    assert axis["engine_included_rate"] == 1.0
    assert axis["tail_truncation_included_rate"] == 0.0
    budgets = [row["budget_chars"] for row in axis["per_scenario"]]
    assert budgets == sorted(budgets) and all(b > 0 for b in budgets)
    for row in axis["per_scenario"]:
        assert row["engine_included"] and not row["tail_included"]


def test_dynamic_anchors_all_pass():
    """动力学锚点（默认配置）：遗忘锚（生存单调 + 久置可及性下降）、
    复固锚（权重回升 + last_support 推进）、门控锚（完全预测 cue
    write_gain=0 不写新印迹、既有印迹仍在）全部 pass 并带数值。"""

    anchors = evalset2.run_anchors_axis()
    forget = anchors["forgetting"]
    assert forget["pass"] and forget["monotone_nonincreasing"]
    values = forget["survival_values"]
    assert all(a >= b for a, b in zip(values, values[1:]))
    assert 0.0 < forget["old_edge_retention"] < 1.0

    recons = anchors["reconsolidation"]
    assert recons["pass"]
    assert recons["weight_after"] > recons["weight_before"]
    assert recons["last_support_after"] > recons["last_support_before"]

    gating = anchors["gating"]
    assert gating["pass"]
    assert gating["write_gain"] == 0.0
    assert gating["new_engram_edges"] == 0 and gating["gated_hubs"] == 0
    assert gating["prior_engram_edges"] > 0


def test_forgetting_anchor_flips_with_switch():
    """开关归因：forgetting_enabled=False 时遗忘锚如实 fail（retention
    恒 1）——灵敏度校准矩阵里该轴的指针由开关拨动。"""

    anchors = evalset2.run_anchors_axis(
        config=MemoryConfig(forgetting_enabled=False)
    )
    forget = anchors["forgetting"]
    assert not forget["pass"]
    assert forget["old_edge_retention"] == 1.0
    assert forget["forgetting_enabled"] is False


# ── 确定性与 v1 冻结回环 ─────────────────────────────────────────


def test_run_tuning_deterministic_rerun(tmp_path):
    """可重跑：两个独立库各建一次，run_tuning JSON 逐字节相等。"""

    _s1, engine1 = _make_v1_engine(tmp_path, "a.db")
    _s2, engine2 = _make_v1_engine(tmp_path, "b.db")
    assert (
        json.dumps(evalset2.run_tuning(engine1), ensure_ascii=False, sort_keys=True)
        == json.dumps(evalset2.run_tuning(engine2), ensure_ascii=False, sort_keys=True)
    )


def test_v1_gate_untouched(tmp_path):
    """v1 冻结回环：evalset.run_eval 硬门原样全绿（本文件内显式复断言）。"""

    _store, engine = _make_v1_engine(tmp_path, "v1.db")
    result = evalset.run_eval(engine)
    assert result["hit_at_1"] == 1.0
    assert result["hit_at_3"] == 1.0
    assert result["mean_rank"] <= 2.0
