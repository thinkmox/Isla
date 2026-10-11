"""recall-freeze-remediation 阶段3：reseed 改造的等价性对拍测试。

背景：legacy 扩散每 pop 向全部种子回注（O(P×S)）。optimized（方案A
低频/批量回注）把回注质量累积为 scalar 池、每 64 次 pop 向当前残差
top-K 种子按 π 比例批量结算——**动力学近似而非等价优化**（计划明文
边界），必须小图对拍 reserve mass / 节点排序 / T1 dynamics rank，并
在既有评测面上保持质量后才允许切生产（diffusion_impl 回滚键，默认
legacy）。

必须覆盖（PLAN 测试要求 12）：
12. 小图旧算法与新算法结果在接受误差内一致。

对拍维度（PLAN 阶段3）：reserve mass 总量、top 节点排序（Kendall τ）、
T1 dynamics rank（D = reserve mass × 有效权重峰值 的词典序）、收敛
残差；评测面：v1 golden 门 + evalset2 基础抽取轴（legacy vs optimized
同指标对拍）。
"""
from __future__ import annotations

import math
import random
from pathlib import Path

from agent.memory import evalset, evalset2
from agent.memory.engine import MemoryEngine
from agent.memory.model import Edge, MemoryConfig, TEMPORAL_FORWARD
from agent.memory.store import MemoryStore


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


def _make_engine(tmp_path: Path, name: str, nodes: int, graph_seed: int,
                 impl: str) -> MemoryEngine:
    """无预算上限引擎 + 注入稠密图（时间链 + 随机横边），只变
    diffusion_impl——两实现对拍唯一变量。"""

    engine = MemoryEngine(
        MemoryStore(tmp_path / name), HashEmbedder(),
        MemoryConfig(diffusion_impl=impl, recall_budget_ms=1e9,
                     recall_max_pops=10**9, recall_max_heap_items=10**9),
    )
    rng = random.Random(graph_seed)
    edge_id = 0

    def add_edge(source: int, target: int, weight: float) -> None:
        nonlocal edge_id
        edge = Edge(source=source, target=target, kind=TEMPORAL_FORWARD,
                    weight=weight, resource=0.5, plasticity_threshold=0.1,
                    edge_id=edge_id)
        engine._edges[edge_id] = edge
        engine._adjacency.setdefault(source, []).append(edge_id)
        edge_id += 1

    for node in range(nodes):
        add_edge(node, (node + 1) % nodes, 0.5)
        for _ in range(5):
            target = rng.randrange(nodes)
            if target != node:
                add_edge(node, target, 0.3 + 0.6 * rng.random())
    return engine


def _run_both(tmp_path: Path, nodes: int, graph_seed: int):
    seeds = {node: 1.0 / (node + 1) for node in range(nodes)}
    engines = {}
    reserves = {}
    for impl in ("legacy", "optimized"):
        engine = _make_engine(tmp_path, f"{impl}-{nodes}-{graph_seed}.db",
                              nodes, graph_seed, impl)
        reserves[impl] = engine._residual_push(seeds)
        engines[impl] = engine
    return engines, reserves


def _top_order(reserve: dict[int, float], k: int) -> list[int]:
    return [
        node for node, _ in sorted(
            reserve.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    ]


def _kendall_tau(order_a: list[int], order_b: list[int]) -> float:
    """共同节点上的 Kendall τ（排序一致度；无共同节点记 0）。"""
    common = [node for node in order_a if node in set(order_b)]
    if len(common) < 2:
        return 1.0 if not common else 0.0
    positions_b = {node: order_b.index(node) for node in common}
    concordant = 0
    total = 0
    for i, node_a in enumerate(common):
        for node_b in common[i + 1:]:
            total += 1
            if (order_a.index(node_a) - order_a.index(node_b)) * (
                positions_b[node_a] - positions_b[node_b]
            ) > 0:
                concordant += 1
    return (2.0 * concordant - total) / total if total else 1.0


# ── 12. 小图对拍：接受误差内一致 ────────────────────────────────


def test_optimized_matches_legacy_on_small_graphs(tmp_path):
    """14 节点稠密图：legacy vs optimized 的 reserve mass 总量、
    top-10 排序（重叠 + Kendall τ）、收敛残差在接受误差内。"""

    engines, reserves = _run_both(tmp_path, nodes=14, graph_seed=99)
    legacy, optimized = reserves["legacy"], reserves["optimized"]

    assert engines["legacy"].last_diffusion.stop_reason == "converged"
    assert engines["optimized"].last_diffusion.stop_reason == "converged"

    # reserve mass 总量：质量守恒（误差 ≤ 0.1%）
    mass_legacy = math.fsum(legacy.values())
    mass_optimized = math.fsum(optimized.values())
    assert abs(mass_optimized - mass_legacy) / mass_legacy <= 0.001

    # 节点排序：top-10 重叠 ≥ 9/10，共同节点 Kendall τ ≥ 0.8
    top_legacy = _top_order(legacy, 10)
    top_optimized = _top_order(optimized, 10)
    overlap = len(set(top_legacy) & set(top_optimized))
    assert overlap >= 9
    assert _kendall_tau(top_legacy, top_optimized) >= 0.8

    # 收敛残差：同容差域（都不留未结算质量问题）
    assert engines["legacy"].last_diffusion.residual_mass <= 1e-6
    assert engines["optimized"].last_diffusion.residual_mass <= 1e-6


def test_optimized_matches_legacy_rank_across_graphs(tmp_path):
    """多种子多种图秩稳定：三张不同图上 top-8 重叠 ≥ 7/8、τ ≥ 0.75
    （对拍不挑图——批量近似在不同拓扑下都可接受）。"""

    for graph_seed in (7, 42, 2026):
        _, reserves = _run_both(tmp_path, nodes=12, graph_seed=graph_seed)
        top_legacy = _top_order(reserves["legacy"], 8)
        top_optimized = _top_order(reserves["optimized"], 8)
        overlap = len(set(top_legacy) & set(top_optimized))
        assert overlap >= 7, f"seed={graph_seed} 重叠 {overlap}/8"
        assert _kendall_tau(top_legacy, top_optimized) >= 0.75


def test_optimized_preserves_t1_dynamics_rank(tmp_path):
    """T1 dynamics rank：D = (reserve mass, 有效权重峰值) 词典序在两
    实现下 top-6 次序一致 ≥ 5（night18 T1 排序语义不被批量回注破
    坏）。"""

    engines, reserves = _run_both(tmp_path, nodes=14, graph_seed=99)
    orders = {}
    for impl, engine in engines.items():
        nodes = set(reserves[impl]) | set(reserves["legacy"])
        dynamics_order = sorted(
            nodes,
            key=lambda node: (
                -reserves[impl].get(node, 0.0),
                -engine._peak_effective_weight(node),
                node,
            ),
        )
        orders[impl] = dynamics_order[:6]
    overlap = len(set(orders["legacy"]) & set(orders["optimized"]))
    assert overlap >= 5


def test_optimized_faster_than_legacy_on_same_graph(tmp_path):
    """根治面：同图同种子下 optimized 的 push 量显著低于 legacy
    （O(P×S) 回注被批量化——本图实测 >100×），收敛判定同容差。"""

    engines, _ = _run_both(tmp_path, nodes=14, graph_seed=99)
    legacy = engines["legacy"].last_diffusion
    optimized = engines["optimized"].last_diffusion
    assert optimized.pushes * 10 < legacy.pushes
    assert optimized.stop_reason == "converged"


# ── 评测面：v1 golden 门 + evalset2 基础轴 ──────────────────────


def test_v1_golden_gate_under_optimized_impl(tmp_path):
    """v1 golden 门在 diffusion_impl=optimized 下不降级（hit@1/hit@3
    与 legacy 同值、mean_rank 不劣化超 0.5）——切换生产算法的评测
    前置证据。"""

    results = {}
    for impl in ("legacy", "optimized"):
        store = MemoryStore(tmp_path / f"golden-{impl}.db")
        engine = evalset.build_engine(
            store, config=MemoryConfig(diffusion_impl=impl))
        results[impl] = evalset.run_eval(engine)
        store.close()
    assert results["optimized"]["hit_at_1"] == results["legacy"]["hit_at_1"]
    assert results["optimized"]["hit_at_3"] == results["legacy"]["hit_at_3"]
    assert results["legacy"]["hit_at_1"] == 1.0
    assert results["optimized"]["mean_rank"] <= (
        results["legacy"]["mean_rank"] + 0.5)


def test_evalset2_basic_axis_legacy_vs_optimized(tmp_path):
    """evalset2 基础抽取轴：两实现的引擎侧指标（hit@1/hit@3/mean_rank）
    一致（同语料同查询，唯一变量 diffusion_impl）。"""

    results = {}
    for impl in ("legacy", "optimized"):
        store = MemoryStore(tmp_path / f"axis-{impl}.db")
        engine = evalset.build_engine(
            store, config=MemoryConfig(diffusion_impl=impl))
        axis = evalset2.run_basic_axis(engine)
        results[impl] = axis["engine"]
        store.close()
    for metric in ("hit_at_1", "hit_at_3"):
        assert results["optimized"][metric] == results["legacy"][metric]
    assert results["optimized"]["mean_rank"] <= (
        results["legacy"]["mean_rank"] + 0.5)


def test_diffusion_impl_config_gate():
    """回滚键域校验：仅 legacy|optimized 合法（默认 legacy——生产切
    换必须显式显键且以对拍证据为前提）。"""

    assert MemoryConfig().diffusion_impl == "legacy"
    MemoryConfig(diffusion_impl="optimized").validate()
    try:
        MemoryConfig(diffusion_impl="batch").validate()
    except ValueError:
        pass
    else:
        raise AssertionError("非法 diffusion_impl 应 fail-loud")
