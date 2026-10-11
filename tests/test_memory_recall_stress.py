"""recall-freeze-remediation 阶段5.2：压力评测矩阵的离线测试。

背景（夜31 事故）：311 节点/24,557 边生产图上全图种子召回实测 40-60 秒
纯 CPU + ~4400 万条 heap tuple（≈3-4GB 内存），在 3.7GB 生产机上四次
假死。本轮在合成同规模压力图上验收硬门：

- 压力图单次 recall wall-clock ≤ 1 秒（预算内）；
- heap 峰值有硬上限（≤ recall_max_heap_items，≈几十 MB 量级）；
- 普通短消息/长 wake 查询/自然表达查询/空查询/重复查询都不冻结；
- 超预算返回有限部分结果，返回结果与收敛参照的 top 重叠率可测。

矩阵配置（PLAN 5.2）：全图种子 311 节点稠密图（含 hub 密集面）、
seed_count≈全图的短消息、长查询、空查询、重复 query。全部离线合成
（不依赖生产库副本）：确定性伪随机图 + 注入邻接，逐值断言。
"""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

from agent.memory.engine import MemoryEngine
from agent.memory.model import Edge, MemoryConfig, TEMPORAL_FORWARD
from agent.memory.store import MemoryStore

N_TURNS = 311
TARGET_EDGES = 24_000  # 生产审计规模：311 turn / 24,557 边（平均度~79）


class HashEmbedder:
    """确定性 embedder（sha256 → 48 维 L2 归一）。"""

    DIM = 48

    def embed(self, text: str) -> tuple[float, ...]:
        import hashlib

        vector = [0.0] * self.DIM
        for index in range(0, max(1, len(text))):
            digest = hashlib.sha256(
                f"{index}:{text}".encode("utf-8")).digest()
            for byte in digest:
                vector[byte % self.DIM] += (byte / 255.0) - 0.45
        norm = math.sqrt(math.fsum(x * x for x in vector)) or 1.0
        return tuple(x / norm for x in vector)

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        return [self.embed(t) for t in texts]


def _build_stress_graph(engine: MemoryEngine, *, seed: int = 42) -> int:
    """注入 N_TURNS 节点 / ~TARGET_EDGES 边的稠密有向图（时间链 +
    随机横向边 + 30 个 hub 全图辐射）。只填引擎内存邻接（读路径消费
    面），不写库——纯读路径压力，零持久副作用。"""

    rng = random.Random(seed)
    edge_id = 0

    def add_edge(source: int, target: int, weight: float) -> None:
        nonlocal edge_id
        edge = Edge(
            source=source, target=target, kind=TEMPORAL_FORWARD,
            weight=weight, resource=0.5, plasticity_threshold=0.1,
            edge_id=edge_id,
        )
        engine._edges[edge_id] = edge
        engine._adjacency.setdefault(source, []).append(edge_id)
        edge_id += 1

    for node in range(N_TURNS):
        add_edge(node, (node + 1) % N_TURNS, 0.4 + 0.4 * rng.random())
        for _ in range(39):
            target = rng.randrange(N_TURNS)
            if target != node:
                add_edge(node, target, 0.3 + 0.6 * rng.random())
    for hub in range(30):  # hub 密集面：30 个节点各辐射 60 条远端边
        for k in range(60):
            add_edge(hub, (hub * 17 + k * 29 + 7) % N_TURNS,
                     0.3 + 0.5 * rng.random())
    return edge_id


def _insert_turn_rows(engine: MemoryEngine, count: int = N_TURNS) -> None:
    """直插 turn 行（绕过写路径学习，纯读路径压力）：user/assistant
    文本互异 → sparse/dense 种子面有真实分布。"""

    from agent.memory.model import Turn

    for node in range(count):
        engine.store.upsert_turn(Turn(
            node_id=node,
            turn_id=f"turn-{node}",
            channel="cli",
            user_text=f"话题{node}关于{'甲乙丙丁戊己庚辛壬癸'[node % 10]}的记录{node}",
            assistant_text=f"旁白回复{node}",
            user_dense=HashEmbedder().embed(f"话题{node}记录{node}"),
            assistant_dense=HashEmbedder().embed(f"旁白回复{node}"),
            started_at=(
                f"2026-09-18T{(node // 3600) % 24:02d}:"
                f"{(node // 60) % 60:02d}:{node % 60:02d}+00:00"
            ),
            committed_at="2026-09-18T12:00:00+00:00",
            inter_gap_seconds=60.0,
        ))


def _make_stress_engine(tmp_path: Path, name: str = "stress.db",
                        graph_seed: int = 42,
                        with_turns: bool = False,
                        **overrides) -> MemoryEngine:
    config = MemoryConfig(**overrides)
    engine = MemoryEngine(MemoryStore(tmp_path / name), HashEmbedder(),
                          config)
    _build_stress_graph(engine, seed=graph_seed)
    if with_turns:
        _insert_turn_rows(engine)
    return engine


def _full_graph_seeds() -> dict[int, float]:
    """全图种子（审计实测：普通短消息也 310/311 入种子）。"""

    return {node: 1.0 / (node + 1) for node in range(N_TURNS)}


# ── 硬门：压力图单次扩散 wall-clock ≤ 1s、heap 有硬上限 ──────────


def test_stress_full_graph_seeds_within_hard_budget(tmp_path):
    """311 节点稠密图 + 全图种子（冻结同款条件）：默认预算下单次扩散
    wall-clock ≤ 5s（预算 1s + CI 松量）、heap 峰值 ≤ 上限、截断返回
    有限 reserve、结果逐项有限且质量有界。改造前同条件 40-60s + GB 级
    堆（AUDIT-recall-freeze.md 第 5 节）。"""

    engine = _make_stress_engine(tmp_path)
    seeds = _full_graph_seeds()
    total = math.fsum(seeds.values())

    started = time.perf_counter()
    reserve = engine._residual_push(seeds)
    wall = time.perf_counter() - started

    outcome = engine.last_diffusion
    assert wall <= 5.0, f"压力图扩散冻结回归：{wall:.1f}s"
    assert outcome.truncated is True
    assert outcome.stop_reason in ("budget_timeout", "pop_limit", "heap_limit")
    assert outcome.peak_heap <= engine.config.recall_max_heap_items
    assert outcome.seed_count == N_TURNS
    assert 0 < len(reserve) <= N_TURNS
    assert math.fsum(reserve.values()) <= total + 1e-9
    assert all(math.isfinite(value) for value in reserve.values())
    # heap 峰值 ≈ 20 万 tuple × ~100B ≈ 20MB 量级——GB 级膨胀不可能
    assert outcome.peak_heap * 128 < 64 * 1024 * 1024


def test_stress_recall_end_to_end_no_freeze(tmp_path):
    """recall 全链路（种子构造→top-K→扩散→取窗）：短消息/长 wake 查
    询/自然表达查询三类在默认预算下都不冻结，诊断留据齐全。"""

    engine = _make_stress_engine(tmp_path, name="e2e.db", with_turns=True)
    queries = (
        "今天有点累，先睡了",                                   # 短消息（审计 C1 同型）
        "这是一条很长的主动分享召回查询" * 12 + "末尾关键词",      # 长 wake 查询
        "心事：最近总想起上次聊到的打球约定，想问问这周有没有空",  # 自然表达型
    )
    for query in queries:
        started = time.perf_counter()
        hits = engine.recall(query, limit=3, source="wake")
        wall = time.perf_counter() - started
        assert wall <= 5.0, f"recall 冻结回归：{wall:.1f}s"
        assert len(hits) <= 3
        diag = engine.last_recall
        assert diag is not None
        assert diag.source == "wake"
        assert diag.seed_count_after <= engine.config.recall_seed_top_k
        assert diag.seed_count_before <= N_TURNS
        assert diag.truncated is True  # 全图种子下预算必然截断（有界）
        assert diag.stop_reason in (
            "budget_timeout", "pop_limit", "heap_limit")


def test_stress_empty_and_whitespace_queries_fast(tmp_path):
    """空查询/纯空白：零扩散零 embed，直接空结果。"""

    engine = _make_stress_engine(tmp_path)
    for query in ("", "   "):
        started = time.perf_counter()
        assert engine.recall(query, limit=3) == []
        assert time.perf_counter() - started <= 5.0
        assert engine.last_recall.stop_reason == "empty_query"


def test_stress_repeated_query_bounded_and_zero_mutation(tmp_path):
    """重复 query：两次召回都有界（无状态累积放大），库快照零变化。"""

    engine = _make_stress_engine(tmp_path)
    conn = engine.store._conn
    snapshot = tuple(
        conn.execute("SELECT * FROM edges ORDER BY 1").fetchall())
    for _ in range(2):
        started = time.perf_counter()
        engine.recall("重复查询文本", limit=3)
        assert time.perf_counter() - started <= 5.0
    assert engine.last_recall.pops <= engine.config.recall_max_pops
    assert tuple(
        conn.execute("SELECT * FROM edges ORDER BY 1").fetchall()) == snapshot


def test_stress_hub_dense_node_bounded(tmp_path):
    """hub 密集面：单 hub 连接全图 1/4 节点的出边不产生无界 heap。"""

    engine = _make_stress_engine(tmp_path, name="hub.db", graph_seed=7)
    seeds = _full_graph_seeds()
    engine._residual_push(seeds)
    outcome = engine.last_diffusion
    assert outcome.peak_heap <= engine.config.recall_max_heap_items
    assert outcome.truncated is True


def test_stress_top_overlap_with_legacy_reference(tmp_path):
    """截断召回与旧算法参照的重叠率：参照=旧算法同款防御上限
    （100k pops、无 heap 上限——旧代码的 100_000 防御常数，等同旧
    实际行为），被测=pop 截断 500 次的默认预算面。60 节点图上
    top-10 重叠 ≥ 8/10（头部 mass 主导排序，截断保留主体排序）。"""

    edge_id = 0
    rng = random.Random(7)
    nodes = 60
    seeds = {node: 1.0 / (node + 1) for node in range(nodes)}

    def add_edge(engine, source, target, weight):
        nonlocal edge_id
        edge = Edge(source=source, target=target, kind=TEMPORAL_FORWARD,
                    weight=weight, resource=0.5, plasticity_threshold=0.1,
                    edge_id=edge_id)
        engine._edges[edge_id] = edge
        engine._adjacency.setdefault(source, []).append(edge_id)
        edge_id += 1

    reference = MemoryEngine(
        MemoryStore(tmp_path / "ref.db"), HashEmbedder(),
        MemoryConfig(recall_budget_ms=1e9, recall_max_pops=100_000,
                     recall_max_heap_items=10**9),
    )
    for node in range(nodes):
        add_edge(reference, node, (node + 1) % nodes, 0.5)
        for _ in range(10):
            target = rng.randrange(nodes)
            if target != node:
                add_edge(reference, node, target, 0.3 + 0.6 * rng.random())
    reference_reserve = reference._residual_push(seeds)
    assert reference.last_diffusion.stop_reason == "pop_limit"
    assert reference.last_diffusion.pops == 100_000

    truncated = MemoryEngine(
        MemoryStore(tmp_path / "trunc.db"), HashEmbedder(),
        MemoryConfig(recall_budget_ms=1e9, recall_max_pops=500,
                     recall_max_heap_items=10**9),
    )
    truncated._edges = reference._edges
    truncated._adjacency = reference._adjacency
    truncated_reserve = truncated._residual_push(seeds)
    assert truncated.last_diffusion.stop_reason == "pop_limit"
    assert truncated.last_diffusion.pops == 500

    top_reference = [
        node for node, _ in sorted(
            reference_reserve.items(), key=lambda kv: -kv[1])[:10]
    ]
    top_truncated = [
        node for node, _ in sorted(
            truncated_reserve.items(), key=lambda kv: -kv[1])[:10]
    ]
    overlap = len(set(top_reference) & set(top_truncated))
    assert overlap >= 8, f"截断排序质量崩塌：重叠 {overlap}/10"
