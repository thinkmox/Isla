"""night16-golden-eval：golden 评测集离线回归门（排序/管线硬门）。

全部离线：确定性 TopicEmbedder（正交单位向量）+ 显式递增 started_at
（塑性时钟推进确定，无真实时钟/网络）。本文件断言 hit@3 == 1.0、
mean_rank ≤ 2 即 night16 排序回归硬门——后续轮次阈值只能收紧不能
放松（放宽须 NOTES/plugin-assumptions.md 记录 sanction）；night17
算法保真轮以同一份语料/查询为对照组（真实语义基线走 CLI，不进
pytest）。
"""
from __future__ import annotations

from pathlib import Path

from agent.memory import evalset
from agent.memory.store import MemoryStore


def _make_engine(tmp_path: Path, name: str = "eval.db"):
    store = MemoryStore(tmp_path / name)
    engine = evalset.build_engine(store)
    return store, engine


# ── 资产形状（评测集自身的确定性保证）────────────────────────────


def test_evalset_shape_and_disjoint_topics():
    """12 语料 + 14 查询（12 直答 + 2 组合）；主题互异；user_text 内嵌
    自身主题词且不携带他主题词（期望节点无歧义的确定性保证）。"""

    assert len(evalset.GOLDEN_TURNS) == 12
    assert len(evalset.GOLDEN_QUERIES) == 14
    combined = [q for q, e in evalset.GOLDEN_QUERIES if not isinstance(e, str)]
    assert len(combined) == 2

    topics = [topic for topic, _ in evalset.GOLDEN_TURNS]
    assert len(set(topics)) == 12
    assert evalset.TOPIC_NODE["天气"] == 0  # commit 序即列表序

    for topic, user_text in evalset.GOLDEN_TURNS:
        assert topic in user_text, f"{topic} 语料须内嵌主题词"
        for other in topics:
            if other != topic:
                assert other not in user_text, f"{topic} 语料混入 {other}"
    # assistant 文案恒定中性：不含任何主题词（dense 种子不受污染）
    for topic in topics:
        assert topic not in evalset.ASSISTANT_TEXT

    for _query, expected in evalset.GOLDEN_QUERIES:
        expected_topics = evalset._normalize_topics(expected)
        assert all(t in topics for t in expected_topics)
        assert 1 <= len(expected_topics) <= 2


def test_topic_embedder_orthogonal_and_first_match():
    """正交单位向量；未匹配落 filler；首匹配按 TOPICS 顺序。"""

    emb = evalset.TopicEmbedder()
    a = emb.embed("天气")
    b = emb.embed("美食")
    assert len(a) == 13 and sum(a) == 1.0  # 单位向量
    assert all(x * y == 0.0 for x, y in zip(a, b))  # 相互正交
    filler = emb.embed("完全无关的闲聊")
    assert sum(a * b for a, b in zip(a, filler)) == 0.0  # filler 正交
    # 组合文本首匹配 TOPICS 顺序较前者（摄影=10 < 种花=11）
    assert emb.embed("摄影和种花") == emb.embed("摄影")


# ── 回归硬门 ─────────────────────────────────────────────────────


def test_run_eval_all_green(tmp_path):
    """硬门：hit@1 == 1.0、hit@3 == 1.0、mean_rank ≤ 2。"""

    _store, engine = _make_engine(tmp_path)
    result = evalset.run_eval(engine)
    assert result["hit_at_1"] == 1.0
    assert result["hit_at_3"] == 1.0
    assert result["mean_rank"] <= 2.0
    assert result["queries"] == 14 and result["turns"] == 12
    assert len(result["per_query"]) == 14


def test_direct_queries_expected_node_precise_at_rank1(tmp_path):
    """直答查询：期望节点精确唯一且恰在第 1 位、走左脑 direct 通道。"""

    _store, engine = _make_engine(tmp_path)
    hits = engine.recall("入门摄影需要买什么镜头和机身", limit=8)
    assert hits[0].node_id == evalset.TOPIC_NODE["摄影"]
    assert hits[0].direct and hits[0].seed > 0.0

    result = evalset.run_eval(engine)
    direct_rows = [
        row for row in result["per_query"] if len(row["expected"]) == 1
    ]
    assert len(direct_rows) == 12
    for row in direct_rows:
        topic = row["expected"][0]
        assert row["ranks"][topic] == 1
        assert row["direct"][topic] is True
        assert row["hit_at_1"] and row["hit_at_3"]


def test_combined_queries_both_nodes_in_top3(tmp_path):
    """组合查询：两期望节点均进 top-3；night19 sparse 通道默认开启后
    两节点均经种子直达（dense 或 BM25 词项命中，direct=True）——原
    「次节点靠图扩散 direct=False」语义被词项通道取代（sanction 记
    NOTES/plugin-assumptions night19）；golden 门阈值与组合题顺序断
    言原样未动。"""

    _store, engine = _make_engine(tmp_path)
    result = evalset.run_eval(engine)
    combined_rows = [
        row for row in result["per_query"] if len(row["expected"]) == 2
    ]
    assert len(combined_rows) == 2
    for row in combined_rows:
        first, second = row["expected"]
        assert 1 <= row["ranks"][first] <= 3
        assert 1 <= row["ranks"][second] <= 3
        assert row["direct"][first] is True
        assert row["direct"][second] is True
        assert row["hit_at_3"]
    # 语料把组合主题放尾部相邻位：组合题顺序断言原样（night19 门）
    photo_garden = next(
        row for row in combined_rows if row["expected"] == ["摄影", "种花"]
    )
    assert photo_garden["ranks"] == {"摄影": 1, "种花": 2}


def test_run_eval_deterministic_rerun(tmp_path):
    """可重跑：两个独立库各建一次，评测 JSON 逐字节相等。"""

    _s1, engine1 = _make_engine(tmp_path, "a.db")
    _s2, engine2 = _make_engine(tmp_path, "b.db")
    assert evalset.run_eval(engine1) == evalset.run_eval(engine2)


def test_run_eval_limit_shrink_penalizes(tmp_path):
    """limit 收紧为 1 时组合查询次期望节点跌出窗口：hit@3 变差——
    指标对召回窗口敏感（不是恒真装饰）。"""

    _store, engine = _make_engine(tmp_path)
    strict = evalset.run_eval(engine, limit=1)
    assert strict["hit_at_3"] < 1.0
