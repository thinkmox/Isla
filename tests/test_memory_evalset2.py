"""night18-evalset-v2：调优层骨架测试（轴结构/确定性/间接联想黄金性质）。

全部离线：确定性正交 embedder + 显式递增 started_at（与 v1 同款确定性
纪律）。间接联想轴黄金性质是本文件的构造性核心：查询与目标记忆无词
语重叠（正交 embedder 下余弦恒 0）→ naive_topk 结构性拿不到 target，
只有经图扩散（桥接 turn 的时间/成员边）可达——"topk miss 而 engine
hit"逐题断言。
"""
from __future__ import annotations

import json
from pathlib import Path

from agent.memory import evalset, evalset2
from agent.memory.store import MemoryStore


def _make_v1_engine(tmp_path: Path, name: str = "eval2base.db"):
    store = MemoryStore(tmp_path / name)
    engine = evalset.build_engine(store)
    return store, engine


# ── 资产形状（语料自身的确定性保证）────────────────────────────────


def test_assoc_corpus_hygiene():
    """间接联想语料：每个 turn 文本恰含自身主题词、不含他主题词；查询
    只含 cue 主题词；assistant 文案恒定中性——首匹配 embedder 下期望
    节点无歧义、桥接不被向量播种的确定性保证。"""

    assert len(evalset2.ASSOC_TURNS) == 12
    assert len(evalset2.ASSOC_QUERIES) == 3
    topics = list(evalset2.ASSOC_TOPICS)
    assert len(set(topics)) == len(topics)

    for topic, user_text in evalset2.ASSOC_TURNS:
        assert topic in user_text, f"{topic} 语料须内嵌主题词"
        for other in topics:
            if other != topic:
                assert other not in user_text, f"{topic} 语料混入 {other}"
    for topic in topics:
        assert topic not in evalset2.ASSISTANT2_TEXT

    cues = []
    for query, target in evalset2.ASSOC_QUERIES:
        assert target in topics
        assert target not in query, "查询与目标记忆须无词语重叠"
        matched = [t for t in topics if t in query]
        assert len(matched) == 1, f"查询只应含唯一 cue 主题词: {query}"
        cues.append(matched[0])
    assert len(set(cues)) == len(cues)
    assert all(target not in cues for _q, target in evalset2.ASSOC_QUERIES)

    # 链结构：cue→bridge→target 相邻提交，bridge 与查询亦无主题重叠
    for index, (query, target) in enumerate(evalset2.ASSOC_QUERIES):
        base = index * 4
        assert evalset2.ASSOC_NODE[cues[index]] == base
        assert evalset2.ASSOC_NODE[target] == base + 2
        bridge = evalset2.ASSOC_TURNS[base + 1][0]
        assert bridge not in query


# ── 轴结构与基础抽取轴 ───────────────────────────────────────────


def test_run_tuning_axis_structure(tmp_path):
    """run_tuning 骨架：版本/窗口/两轴齐备，engine 与 naive_topk 两侧
    同形（hit@1/hit@3/mean_rank/per_query）。"""

    _store, engine = _make_v1_engine(tmp_path)
    result = evalset2.run_tuning(engine)
    assert result["version"] == evalset2.TUNING_VERSION
    assert result["limit"] == evalset.EVAL_LIMIT
    assert set(result["axes"]) == {"basic_extraction", "indirect_association"}
    for axis in result["axes"].values():
        for side in ("engine", "naive_topk"):
            assert {"hit_at_1", "hit_at_3", "mean_rank", "per_query"} <= set(axis[side])


def test_basic_axis_engine_side_matches_v1_gate(tmp_path):
    """基础抽取轴引擎侧与 v1 run_eval 同口径：golden 门数值全绿。"""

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


def test_indirect_golden_property_topk_miss_engine_hit(tmp_path):
    """逐链断言：naive_topk 结构性拿不到 target（rank=None），引擎经
    图扩散可达（rank≤limit）且 hit.direct=False（非直接播种，联想通
    道）；桥接 turn 同样不被 naive 播种——桥接靠图边而非向量相似。"""

    _store, engine = _make_v1_engine(tmp_path)
    axis = evalset2.run_indirect_axis(config=engine.config)
    assert axis["queries"] == 3 and axis["turns"] == 12
    assert axis["naive_topk"]["hit_at_1"] == 0.0
    assert axis["naive_topk"]["hit_at_3"] == 0.0
    assert axis["engine"]["hit_at_3"] > axis["naive_topk"]["hit_at_3"]

    limit = evalset.EVAL_LIMIT
    for index, (query, target) in enumerate(evalset2.ASSOC_QUERIES):
        naive_row = axis["naive_topk"]["per_query"][index]
        assert naive_row["ranks"][target] is None, f"{query} 的 target 被 naive 拿到"
        engine_row = axis["engine"]["per_query"][index]
        rank = engine_row["ranks"][target]
        assert rank is not None and rank <= limit, f"{query} 的 target 跌出窗口"
        assert engine_row["hit_at_3"] == (rank <= 3)


def test_indirect_bridge_reached_via_graph_not_vector(tmp_path):
    """桥接纯靠图边：桥接 turn 与查询无主题重叠（naive 不可见），引擎
    召回里 target 的 seed=0、direct=False（右脑联想通道）。"""

    import tempfile

    with tempfile.TemporaryDirectory(prefix="isla-tuning-test-") as tmp:
        store = MemoryStore(Path(tmp) / "assoc.db")
        try:
            axis_engine = evalset2.build_assoc_engine(store)
            for index, (query, target) in enumerate(evalset2.ASSOC_QUERIES):
                bridge_node = evalset2.ASSOC_NODE[
                    evalset2.ASSOC_TURNS[index * 4 + 1][0]
                ]
                naive_nodes = [
                    node for node, _ in evalset2.naive_topk(
                        axis_engine, query, evalset.EVAL_LIMIT
                    )
                ]
                assert evalset2.ASSOC_NODE[target] not in naive_nodes
                assert bridge_node not in naive_nodes, "桥接被向量播种即失格"
                hits = axis_engine.recall(query, limit=evalset.EVAL_LIMIT)
                by_node = {hit.node_id: hit for hit in hits}
                target_hit = by_node.get(evalset2.ASSOC_NODE[target])
                assert target_hit is not None, f"{query} 引擎须够达 target"
                assert target_hit.direct is False and target_hit.seed == 0.0
        finally:
            store.close()


def test_indirect_deterministic_rerun(tmp_path):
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
