"""night19-sparse-bm25：BM25 稀疏通道与双通道种子融合的离线测试。

语义来源（常规设计只读参照）：features.py bm25_scores（idf/saturation/
查询词归一）与 _tail_surprisal（−ln(#严格更大/N)、全零返回全零）；
readout._evidence_fields 的 current = current_dense + current_bm25
双通道相加。全部离线：确定性正交向量 embedder + 显式 started_at。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from agent.memory import evalset, evalset2, sparse
from agent.memory.engine import MemoryEngine
from agent.memory.model import MemoryConfig
from agent.memory.store import MemoryStore

T0 = "2026-09-23T10:00:00+08:00"
T1 = "2026-09-23T10:05:00+08:00"
T2 = "2026-09-23T10:10:00+08:00"


class DuoEmbedder:
    """确定性 embedder：苹果→e0、香蕉→e1、其余→e2（相互正交单位向量）。"""

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        def one(t: str) -> tuple[float, ...]:
            if "苹果" in t:
                return (1.0, 0.0, 0.0)
            if "香蕉" in t:
                return (0.0, 1.0, 0.0)
            return (0.0, 0.0, 1.0)

        return [one(t) for t in texts]


def _make_engine(
    tmp_path: Path,
    name: str = "memory.db",
    **config_kwargs,
) -> MemoryEngine:
    store = MemoryStore(tmp_path / name)
    return MemoryEngine(store, DuoEmbedder(), MemoryConfig(**config_kwargs))


# ── tokenize / turn_terms ─────────────────────────────────────────


def test_tokenize_search_words_and_identifiers():
    assert sparse.tokenize("你好，世界 HELLO hello! 猫 User_ID42") == {
        "你好": 1, "世界": 1, "猫": 1, "hello": 2, "user_id42": 1,
    }
    assert sparse.tokenize("   ！？🙂") == {}
    assert sparse.tokenize("苹果苹果") == {"苹果": 2}
    assert sparse.tokenize("甲一") == {"甲一": 1}
    assert sparse.tokenize("南京市长江大桥") == {"南京市": 1, "长江大桥": 1}
    assert sparse.turn_terms("南京市长江大桥", "") == {
        "南京": 1, "京市": 1, "南京市": 1, "长江": 1, "大桥": 1, "长江大桥": 1,
    }


def test_turn_terms_merges_user_and_assistant():
    """文档词频 = user + assistant 合并计数（features._combined_terms
    语义）。"""

    assert sparse.turn_terms("苹果", "好") == {"苹果": 1, "好": 1}
    assert sparse.turn_terms("苹果苹果", "苹果") == {"苹果": 3}


# ── bm25_scores 已知值（构造语料手算）────────────────────────────


def test_bm25_scores_hand_computed():
    """三文档手算：N=3、avg_len=5/3；苹果 df=2 → idf=ln1.6、梨 df=1 →
    idf=ln(8/3)；saturation=tf·2.2/(tf+1.2·(0.25+0.75·len/avg))。
    d0={苹果:2,香蕉:1}：0.5·ln1.6·4.4/3.92 = 0.263777547；
    d1={苹果:1}：0.5·ln1.6·2.2/1.84 = 0.280980431；
    d2={梨:1}：0.5·ln(8/3)·2.2/1.84 = 0.586365314。"""

    documents = [
        {"苹果": 2, "香蕉": 1},
        {"苹果": 1},
        {"梨": 1},
    ]
    scores = sparse.bm25_scores(documents, {"苹果": 1, "梨": 1})
    assert round(scores[0], 9) == 0.263777547
    assert round(scores[1], 9) == 0.280980431
    assert round(scores[2], 9) == 0.586365314


def test_bm25_scores_query_normalization_and_edges():
    """查询词频归一 Σ=1（查询词频整体缩放不改变分数——归一面的语义）；
    空查询/空文档返回全零。"""

    documents = [{"苹果": 1}, {"苹果": 1, "梨": 2}]
    base = sparse.bm25_scores(documents, {"苹果": 1})
    scaled = sparse.bm25_scores(documents, {"苹果": 7})
    assert math.isclose(scaled[0], base[0], rel_tol=1e-12)
    assert math.isclose(scaled[1], base[1], rel_tol=1e-12)
    assert sparse.bm25_scores(documents, {}) == [0.0, 0.0]
    assert sparse.bm25_scores([], {"苹果": 1}) == []
    # 查询词全不在语料 → 全零
    assert sparse.bm25_scores(documents, {"不存在": 1}) == [0.0, 0.0]


# ── tail_surprisal 已知值（照搬 _tail_surprisal）─────────────────


def test_tail_surprisal_hand_computed():
    """[3,1,3,0]：3 有 1 个严格更大 → −ln(1/4)？否——严格更大的计数
    按 bisect_left：3 → 4−2=2 → −ln(2/4)；1 → 4−1=3 → −ln(3/4)；
    0（最小）→ 4 → 0。"""

    scores = sparse.tail_surprisal([3.0, 1.0, 3.0, 0.0])
    assert math.isclose(scores[0], 0.6931471805599453, abs_tol=1e-12)
    assert math.isclose(scores[1], 0.2876820724517809, abs_tol=1e-12)
    assert math.isclose(scores[2], 0.6931471805599453, abs_tol=1e-12)
    assert scores[3] == 0.0  # 最小值恒 0（-0.0 == 0.0）
    # 全零/空输入返回全零
    assert sparse.tail_surprisal([0.0, 0.0]) == [0.0, 0.0]
    assert sparse.tail_surprisal([]) == []
    # 单文档无对比 → 恒零（干扰轴 tier0 的语义来源）
    assert sparse.tail_surprisal([2.5]) == [0.0]


# ── 种子融合面（唯一读路径改动点）────────────────────────────────


def test_sparse_off_seed_face_bit_identical(tmp_path):
    """开关等价：sparse_weight=0 时 _recall_seeds 与 _dense_seeds 逐位
    一致（night18 行为基线；零回归的技术前提）。"""

    engine = _make_engine(tmp_path, "off.db", sparse_weight=0.0)
    engine.commit_turn("cli", "苹果甜", "好的", started_at=T0)
    engine.commit_turn("cli", "香蕉配苹果", "好的", started_at=T1)
    query = engine.embedder.embed("苹果")
    assert engine._recall_seeds("苹果", query) == engine._dense_seeds(query)


def test_sparse_on_fused_seed_hand_computed(tmp_path):
    """融合面已知值（两 turn 手算）：query=苹果，dense_scores=[1,0] →
    ts_dense=[−ln(1/2),0]；bm25：苹果 df=1、N=2 → idf=ln2、sat=1.0 →
    scores=[ln2,0] → ts_bm25=[−ln(1/2),0]；w=1 → seed0=2·ln2、turn1
    无种子（值 0 不收录）。"""

    engine = _make_engine(tmp_path, "on.db", sparse_weight=1.0)
    engine.commit_turn("cli", "苹果", "好", started_at=T0)
    engine.commit_turn("cli", "香蕉", "好", started_at=T1)
    query = engine.embedder.embed("苹果")
    seeds = engine._recall_seeds("苹果", query)
    assert set(seeds) == {0}
    assert math.isclose(seeds[0], 2.0 * math.log(2.0), rel_tol=1e-12)
    # 通道配比：w 减半 → bm25 项减半，dense 项不变
    engine_half = _make_engine(tmp_path, "half.db", sparse_weight=0.5)
    engine_half.commit_turn("cli", "苹果", "好", started_at=T0)
    engine_half.commit_turn("cli", "香蕉", "好", started_at=T1)
    seeds_half = engine_half._recall_seeds("苹果", engine_half.embedder.embed("苹果"))
    assert math.isclose(
        seeds_half[0], math.log(2.0) + 0.5 * math.log(2.0), rel_tol=1e-12
    )


def test_sparse_on_direct_semantics_unchanged(tmp_path):
    """direct 语义（seed>0）不变：词项命中 turn 走 direct=True；纯图
    扩散 turn direct=False 且 seed=0。"""

    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "苹果甜", "好的", started_at=T0)
    engine.commit_turn("cli", "香蕉香", "好的", started_at=T1)
    engine.commit_turn("cli", "香蕉配苹果", "好的", started_at=T2)
    hits = engine.recall("苹果", limit=8)
    by_text = {hit.user_text: hit for hit in hits}
    assert by_text["苹果甜"].direct and by_text["苹果甜"].seed > 0.0
    banana = by_text["香蕉香"]
    assert banana.direct is False and banana.seed == 0.0


def test_sparse_recall_uses_search_words_after_reopening_store(tmp_path):
    # DuoEmbedder gives these texts and queries the same vector.
    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "南京市长江大桥", "记下了", started_at=T0)
    engine.commit_turn("cli", "Please run hostname", "记下了", started_at=T1)
    engine.commit_turn("cli", "Calculate the mean", "记下了", started_at=T2)
    engine.store.close()

    reopened = _make_engine(tmp_path)
    try:
        for query, expected in (("长江", "南京市长江大桥"), ("MEAN", "Calculate the mean")):
            hits = reopened.recall(query, limit=8)
            assert hits[0].user_text == expected
            seeds = reopened._recall_seeds_fused(query, reopened.embedder.embed(query))
            assert set(seeds) == {hits[0].node_id}
    finally:
        reopened.store.close()


# ── v1 golden 门（默认配置，任何情况下不许放松）──────────────────


def test_v1_golden_gate_all_green_default(tmp_path):
    """默认配置（sparse_weight=1.0 + T1 λ=0.9）下 v1 硬门原样全绿：
    hit@1/hit@3 == 1.0、mean_rank ≤ 2。"""

    store = MemoryStore(tmp_path / "golden.db")
    engine = evalset.build_engine(store)
    result = evalset.run_eval(engine)
    store.close()
    assert result["hit_at_1"] == 1.0
    assert result["hit_at_3"] == 1.0
    assert result["mean_rank"] <= 2.0


def test_v1_gate_degrades_without_t1(tmp_path):
    """校准事实（诚实留痕）：sparse 开 × T1 关（λ=0）时 v1 门被打破
    ——词项 direct 命中在时间降序 lane 内反超（组合题第二主题更晚）。
    sparse 通道必须配 T1 动力学排序使用（默认 λ=0.9 全绿）。"""

    store = MemoryStore(tmp_path / "not1.db")
    engine = evalset.build_engine(
        store, config=MemoryConfig(dynamics_rank_weight=0.0)
    )
    result = evalset.run_eval(engine)
    store.close()
    assert result["hit_at_1"] < 1.0


# ── 干扰轴 sparse 行（校准矩阵的测试锚）──────────────────────────


def test_interference_axis_sparse_on_flattens_curve():
    """sparse 开（默认）下干扰轴：融合面对比面只播峰值节点（干扰项词
    项/密度分 0 不被播种）→ λ 两档曲线均 [1,1,1]（λ=0 的时间降序弱
    点被词项通道拉平）；tier0 单文档库融合面无对比 → 回退 dense 种子
    面，rank 1 保持。sparse 关的 night18 曲线 [1,3,6]/[1,1,1] 由
    test_memory_evalset2 以 sparse_weight=0 锚定。"""

    on_default = evalset2.run_interference_axis()  # sparse=1.0, λ=0.9
    assert on_default["engine_ranks"] == [1, 1, 1]
    on_t1_off = evalset2.run_interference_axis(
        config=MemoryConfig(dynamics_rank_weight=0.0)
    )
    assert on_t1_off["engine_ranks"] == [1, 1, 1]
    assert on_default["naive_ranks"] == on_t1_off["naive_ranks"] == [1, 1, 1]


def test_sparse_fallback_on_degenerate_uniform_corpus(tmp_path):
    """回退偏离（NOTES/memory-assumptions #7）：全语料同分的退化均匀
    语料（同 embedder 向量、同文档词频）下融合面恒零 → 回退 night18
    dense 种子面，召回不空（原版有 basin/completion 兜底，Isla 种子是
    唯一检索驱动）。"""

    class UniformEmbedder:
        """KEY 文本全部同向量（构造退化语料）。"""

        def embed(self, text):
            return self.embed_batch([text])[0]

        def embed_batch(self, texts):
            return [(0.0, 1.0, 0.0) for _ in texts]

    engine = MemoryEngine(
        MemoryStore(tmp_path / "uniform.db"), UniformEmbedder(), MemoryConfig()
    )
    for index in range(3):
        engine.commit_turn(
            "cli", f"星空灯塔第{index}次守护", "好的",
            started_at=T0.replace("10:00", f"1{index}:00"),
        )
    hits = engine.recall("星空灯塔还在吗", limit=8)
    assert hits, "退化语料回退 dense 面，不允许空召回"
    assert hits[0].direct and hits[0].seed > 0.0


def test_sparse_fallback_on_single_document_store(tmp_path):
    """单文档库：N=1 时 tail_surprisal 恒零（无对比）→ 回退 dense 面
    ——首条记忆在 sparse 默认开启下仍可召回（web 端到端场景）。"""

    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "苹果甜", "好的", started_at=T0)
    hits = engine.recall("苹果", limit=8)
    assert hits and hits[0].node_id == 0
    assert hits[0].direct and hits[0].seed > 0.0


# ── 确定性与零突变 ───────────────────────────────────────────────


def test_sparse_recall_deterministic_rerun(tmp_path):
    """可重跑：两个独立库各建一次，召回序与分数逐位相等。"""

    def run(name: str) -> list[tuple[int, bool, float]]:
        engine = _make_engine(tmp_path, name)
        engine.commit_turn("cli", "苹果甜", "好的", started_at=T0)
        engine.commit_turn("cli", "香蕉香", "好的", started_at=T1)
        engine.commit_turn("cli", "香蕉配苹果", "好的", started_at=T2)
        return [
            (hit.node_id, hit.direct, round(hit.score, 12))
            for hit in engine.recall("苹果", limit=8)
        ]

    assert run("a.db") == run("b.db")


def test_sparse_recall_zero_mutation(tmp_path):
    """零突变（test_memory_recall 手法）：默认配置 recall 前后记忆库
    全表快照不变（时钟/外部种子经 _read_frame 回滚）。"""

    def snapshot(store: MemoryStore) -> tuple:
        conn = store._conn
        parts = []
        for table in (
            "turn_nodes", "edges", "plasticity_clock", "hub_nodes", "metadata",
        ):
            rows = conn.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
            parts.append(tuple(rows))
        return tuple(parts)

    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "苹果甜", "好的", started_at=T0)
    engine.commit_turn("cli", "香蕉香", "好的", started_at=T1)
    before = snapshot(engine.store)
    engine.recall("苹果", limit=8)
    engine.recall("无关查询", limit=8)
    assert snapshot(engine.store) == before


def test_sparse_weight_validation():
    """开关契约：sparse_weight ≥ 0，负值拒绝。"""

    assert MemoryConfig(sparse_weight=0.0).sparse_weight == 0.0
    assert MemoryConfig(sparse_weight=2.5).sparse_weight == 2.5
    try:
        MemoryConfig(sparse_weight=-0.1).validate()
    except ValueError:
        pass
    else:
        raise AssertionError("sparse_weight=-0.1 应拒绝")


def test_json_serializable_fused_seeds(tmp_path):
    """融合种子面 JSON 可序列化（评测管线口径）。"""

    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "苹果甜", "好的", started_at=T0)
    engine.commit_turn("cli", "香蕉香", "好的", started_at=T1)
    query = engine.embedder.embed("苹果")
    payload = json.dumps(engine._recall_seeds("苹果", query))
    assert json.loads(payload)  # 不抛即合规
