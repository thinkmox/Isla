"""night20-citation-loop：T2 引用强化闭环的离线测试。

语义来源（常规设计只读参照）：graph.py reinforce_feedback_nodes
L342-383（gain=boost**learning_rate、credit=log(gain)、own-hub 成员
边 weight=min(1,w·gain) + last_updated + _support_edge renewal、
受影响 hub/成员源预算重归一、boost==1.0 no-op）。全部离线：确定性
正交向量 embedder + 显式 started_at + 假 provider。
"""
from __future__ import annotations

import asyncio
import math
from pathlib import Path
from types import SimpleNamespace

from agent.memory.engine import MemoryEngine
from agent.memory.model import MEMBERSHIP, MemoryConfig, Turn
from agent.memory.store import MemoryStore
from agent.plugins.builtin.memory_plugin import MemoryPlugin
from bus.events import InboundMessage

T0 = "2026-09-23T10:00:00+08:00"
T1 = "2026-09-23T10:05:00+08:00"
T2 = "2026-09-23T10:10:00+08:00"


class TrioEmbedder:
    """确定性 embedder：苹果→e0、香蕉→e1、其余→e2（相互正交单位向量）。"""

    DIM = 3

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
) -> tuple[MemoryStore, MemoryEngine]:
    store = MemoryStore(tmp_path / name)
    engine = MemoryEngine(store, TrioEmbedder(), MemoryConfig(**config_kwargs))
    return store, engine


def _commit_two_turns(engine: MemoryEngine) -> tuple[int, int]:
    """提交两个正交主题回合 → 第二回合的 own hub（created_event==1）。"""

    engine.commit_turn("cli", "苹果很甜", "好的", started_at=T0)
    engine.commit_turn("cli", "香蕉也不错", "收到", started_at=T1)
    return 0, 1


def _membership_edge(engine: MemoryEngine, node_id: int):
    """节点的 own-hub 成员边（hub.created_event==node 且 source==node）。"""

    for hub in engine.hubs.values():
        if hub.created_event != node_id:
            continue
        own = [
            engine._edges[eid]
            for eid in hub.member_edge_ids
            if engine._edges[eid].source == node_id
        ]
        if len(own) == 1:
            return own[0]
    return None


def _expected_weight_after(
    engine: MemoryEngine, node_id: int, gain: float
) -> float:
    """强化终态期望：potentiate（min 1 截断）后按 own-hub 预算重归一
    （原版第 3 步受影响 hub 重归一语义；其余成员边不变）。"""

    edge = _membership_edge(engine, node_id)
    hub = next(
        h for h in engine.hubs.values() if h.created_event == node_id
    )
    members = {
        engine._edges[eid].source: engine._edges[eid].weight
        for eid in hub.member_edge_ids
    }
    members[node_id] = min(1.0, members[node_id] * gain)
    total = math.fsum(members.values())
    budget = engine.config.recurrent_budget
    if total > budget:
        members = {n: w * budget / total for n, w in members.items()}
    return members[node_id]


# ── 原版公式逐项（构造用例数值断言）──────────────────────────────


def test_cite_potentiates_membership_edge_exact_formula(tmp_path):
    """cite 后成员边权重恰按 potentiate+重归一、support/independent
    信用推进、last_support renewal 前移、last_updated 盖当前事件戳。
    （第三个正交回合只推时钟：renewal 前移需要 spacing>0 才可测。）"""

    store, engine = _make_engine(tmp_path)
    _commit_two_turns(engine)
    engine.commit_turn("cli", "天气如何", "晴", started_at=T2)

    edge = _membership_edge(engine, 1)
    assert edge is not None  # 第二回合 own hub 已写入

    boost = engine.config.citation_boost
    gain = boost ** engine.config.learning_rate
    credit = math.log(gain)
    w0 = edge.weight
    support0 = edge.support_credit
    independent0 = edge.independent_credit
    last_support0 = edge.last_support_seconds
    expected = _expected_weight_after(engine, 1, gain)
    assert expected > w0  # 单引用场景强化净生效（不被归一完全吃掉）
    renewal = -math.expm1(-credit)
    expected_last_support = last_support0 + renewal * (
        engine.clock.elapsed_seconds - last_support0
    )

    engine.reinforce_citations([1])

    assert math.isclose(edge.weight, expected, rel_tol=1e-12)
    assert math.isclose(edge.support_credit, support0 + credit, rel_tol=1e-12)
    assert math.isclose(
        edge.independent_credit, independent0 + credit, rel_tol=1e-12
    )
    # renewal 推进：last_support 向 elapsed_seconds 前移（严格增大）
    assert math.isclose(
        edge.last_support_seconds, expected_last_support, rel_tol=1e-12
    )
    assert edge.last_support_seconds > last_support0
    assert edge.last_updated == 2  # current_event = 刚提交的 turn 节点
    store.close()


def test_cite_persists_batch_and_survives_reopen(tmp_path):
    """强化就地批量落盘（update_edges 单事务）；重开引擎复核终态。"""

    store, engine = _make_engine(tmp_path)
    _commit_two_turns(engine)
    edge = _membership_edge(engine, 1)
    w0, support0 = edge.weight, edge.support_credit
    gain = engine.config.citation_boost ** engine.config.learning_rate
    expected = _expected_weight_after(engine, 1, gain)

    engine.reinforce_citations([1])
    engine.store.close()

    store2 = MemoryStore(tmp_path / "memory.db")
    engine2 = MemoryEngine(store2, TrioEmbedder(), MemoryConfig())
    edge2 = _membership_edge(engine2, 1)
    assert math.isclose(edge2.weight, expected, rel_tol=1e-12)
    assert edge2.weight > w0
    assert edge2.support_credit > support0
    store2.close()


def test_cite_then_recall_rank_no_drop(tmp_path):
    """再召回该记忆排名不降（权重/生存强化只抬不压被引用记忆）。"""

    store, engine = _make_engine(tmp_path)
    node_a, node_b = _commit_two_turns(engine)

    hits_before = engine.recall("苹果有多甜？")
    ranks_before = {h.node_id: i for i, h in enumerate(hits_before)}
    assert node_a in ranks_before  # 目标在召回窗口内

    engine.reinforce_citations([node_a])

    hits_after = engine.recall("苹果有多甜？")
    ranks_after = {h.node_id: i for i, h in enumerate(hits_after)}
    assert node_a in ranks_after
    assert ranks_after[node_a] <= ranks_before[node_a]
    store.close()


# ── 开关与 no-op 面 ──────────────────────────────────────────────


def _snapshot_edges(engine: MemoryEngine) -> dict:
    return {
        e.edge_id: (e.weight, e.last_updated, e.last_support_seconds,
                    e.support_credit, e.independent_credit)
        for e in engine._edges.values()
    }


def test_switch_off_bitwise_noop(tmp_path):
    """开关关：reinforce_citations 逐位不变（night19 行为）。"""

    store, engine = _make_engine(
        tmp_path, citation_reinforce_enabled=False
    )
    _commit_two_turns(engine)
    before = _snapshot_edges(engine)
    engine.reinforce_citations([1], boost=3.0)
    assert _snapshot_edges(engine) == before
    store.close()


def test_boost_default_one_noop(tmp_path):
    """boost<=1.0（gain=1）公式层 no-op（原版 boost==1.0 早退语义）。"""

    store, engine = _make_engine(tmp_path, citation_boost=1.0)
    _commit_two_turns(engine)
    before = _snapshot_edges(engine)
    engine.reinforce_citations([1])  # 缺省取 config.citation_boost=1.0
    assert _snapshot_edges(engine) == before

    engine.reinforce_citations([1], boost=1.0)  # 显式 1.0 同样 no-op
    assert _snapshot_edges(engine) == before
    store.close()


def test_boost_explicit_override(tmp_path):
    """显式 boost 覆盖 config 缺省（原版 per-marker boost 入参语义）。"""

    store, engine = _make_engine(tmp_path, citation_boost=3.0)
    _commit_two_turns(engine)
    edge = _membership_edge(engine, 1)
    w0 = edge.weight
    gain = 1.5 ** engine.config.learning_rate
    expected = _expected_weight_after(engine, 1, gain)

    engine.reinforce_citations([1], boost=1.5)
    assert math.isclose(edge.weight, expected, rel_tol=1e-12)
    store.close()


def test_config_citation_fields_validate():
    """开关默认开、boost 默认 3.0（原版 marker 默认）、越界 fail-loud。"""

    config = MemoryConfig()
    assert config.citation_reinforce_enabled is True
    assert config.citation_boost == 3.0
    for bad in (0.99, 3.01):
        try:
            MemoryConfig(citation_boost=bad).validate()
            raised = False
        except ValueError:
            raised = True
        assert raised


# ── 容错面 ───────────────────────────────────────────────────────


def test_unknown_node_and_no_hub_skipped(tmp_path):
    """未知节点 / 无 own hub / 空 own hub 成员面：跳过不 raise。"""

    store, engine = _make_engine(tmp_path)
    # 首回合单节点 → len(support)<2 不建 hub；node 0 无 own hub
    engine.commit_turn("cli", "苹果很甜", "好的", started_at=T0)
    before = _snapshot_edges(engine)
    engine.reinforce_citations([999, 0])  # 999 未知、0 无 own hub
    assert _snapshot_edges(engine) == before

    # 空 node_ids 直接返回
    engine.reinforce_citations([])
    assert _snapshot_edges(engine) == before
    store.close()


def test_normalize_membership_source_budget(tmp_path):
    """受影响 hub 重归一：强化后成员预算超限由 _normalize_hub 压回。"""

    store, engine = _make_engine(tmp_path)
    _commit_two_turns(engine)
    hub = next(h for h in engine.hubs.values() if h.created_event == 1)
    edge = _membership_edge(engine, 1)
    w0 = edge.weight

    engine.reinforce_citations([1])

    members = [engine._edges[eid] for eid in hub.member_edge_ids]
    total = math.fsum(m.weight for m in members)
    budget = engine.config.recurrent_budget
    assert total <= budget + 1e-9  # hub 预算不变式保持
    assert edge.weight >= w0  # 被引用成员边不被归一压到强化前之下
    store.close()


# ── memory_plugin 接线（after_turn 端到端 + duck-typed 容错）──────


class _FakeEngine:
    """真 store + 假召回/commit；无 reinforce_citations（duck-typed）。"""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def recall(self, query_text: str) -> list:
        return []

    def context_block(self, hits) -> str:
        return ""

    def commit_turn(self, **kwargs) -> None:
        self.committed = getattr(self, "committed", 0) + 1


def _handle(reply: str | None, content: str = "你好") -> SimpleNamespace:
    msg = InboundMessage(channel="cli", sender="u", chat_id="c", content=content)
    return SimpleNamespace(
        msg=msg, session_key="cli:c", channel="cli",
        history=[], seqs=[], ctx={}, scratch={}, reply=reply,
    )


def test_plugin_after_turn_reinforces_cited_nodes(tmp_path):
    """端到端：真引擎 + 插件，回复含 <mem:1> → own hub 成员边恰 ×gain。"""

    store, engine = _make_engine(tmp_path)
    _commit_two_turns(engine)
    edge = _membership_edge(engine, 1)
    w0 = edge.weight
    gain = engine.config.citation_boost ** engine.config.learning_rate
    expected = _expected_weight_after(engine, 1, gain)

    plugin = MemoryPlugin(engine)
    asyncio.run(plugin.after_turn(_handle("我想起 <mem:1> 香蕉那事")))

    assert math.isclose(edge.weight, expected, rel_tol=1e-12)
    assert edge.weight > w0
    cited = [r["node_id"] for r in store.list_recent(10) if r["event"] == "cited"]
    assert cited == [1]
    store.close()


def test_plugin_duck_typed_engine_without_method(tmp_path):
    """duck-typed 引擎无 reinforce_citations：静默跳过不 raise。"""

    store = MemoryStore(tmp_path / "m.db")
    store.upsert_turn(Turn(
        node_id=1, turn_id="turn-1", channel="cli",
        user_text="事实", assistant_text="好的",
        user_dense=None, assistant_dense=None,
        started_at=T0, committed_at=T0, inter_gap_seconds=None,
    ))
    engine = _FakeEngine(store)
    plugin = MemoryPlugin(engine)
    asyncio.run(plugin.after_turn(_handle("引用 <mem:1>")))  # 不抛
    store.close()


def test_plugin_reinforce_failure_does_not_break_turn(tmp_path):
    """reinforce 抛异常只 warning：cited 审计与 commit 不受影响。"""

    store, engine = _make_engine(tmp_path)
    _commit_two_turns(engine)

    class _BoomEngine:
        def __init__(self, inner):
            self._inner = inner
            self.store = inner.store
            self.commits = 0

        def commit_turn(self, **kwargs):
            self.commits += 1

        def reinforce_citations(self, node_ids, boost=None):
            raise RuntimeError("reinforce db locked")

    boom = _BoomEngine(engine)
    plugin = MemoryPlugin(boom)
    asyncio.run(plugin.after_turn(_handle("引用 <mem:1>")))  # 不抛
    assert boom.commits == 1  # commit 照常
    cited = [r["node_id"] for r in store.list_recent(10) if r["event"] == "cited"]
    assert cited == [1]  # cited 审计先行，未受强化故障影响
    store.close()


def test_plugin_reinforce_runs_when_breaker_open(tmp_path):
    """熔断开门（embedding 故障面）：强化不依赖 embedder 照常执行。"""

    store, engine = _make_engine(tmp_path)
    _commit_two_turns(engine)
    edge = _membership_edge(engine, 1)
    w0 = edge.weight
    gain = engine.config.citation_boost ** engine.config.learning_rate
    expected = _expected_weight_after(engine, 1, gain)

    plugin = MemoryPlugin(engine)
    plugin.breaker.record_failure()
    plugin.breaker.record_failure()
    plugin.breaker.record_failure()  # 连续 3 次失败 → 开门
    assert not plugin.breaker.allow()
    asyncio.run(plugin.after_turn(_handle("引用 <mem:1>")))

    assert math.isclose(edge.weight, expected, rel_tol=1e-12)
    assert edge.weight > w0
    store.close()


def test_plugin_no_tags_no_reinforce(tmp_path):
    """回复无 <mem:N>：零 cited 记录（强化触发器结构性缺席）。"""

    store, engine = _make_engine(tmp_path)
    _commit_two_turns(engine)
    plugin = MemoryPlugin(engine)
    asyncio.run(plugin.after_turn(_handle("普通回复，没有标注")))
    assert all(
        r["event"] != "cited" for r in store.list_recent(50)
    )
    store.close()


# ── loop 全链（fake provider，含 <mem:N> 回复触发强化）────────────


class ScriptedProvider:
    streams_deltas = False

    def __init__(self, content: str) -> None:
        self.content = content

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   **kwargs):
        return SimpleNamespace(tool_calls=None, content=self.content)


def test_loop_end_to_end_citation_reinforces(tmp_path):
    """AgentLoop 全链：两回合建库后，<mem:1> 回复触发强化（真引擎）。"""

    from agent.loop import AgentLoop
    from agent.tools.registry import ToolRegistry
    from bus.queue import MessageBus

    store = MemoryStore(tmp_path / "memory.db")
    engine = MemoryEngine(store, TrioEmbedder(), MemoryConfig())
    engine.commit_turn("cli", "苹果很甜", "好的", started_at=T0)
    engine.commit_turn("cli", "香蕉也不错", "收到", started_at=T1)
    edge = _membership_edge(engine, 1)
    w0 = edge.weight
    gain = engine.config.citation_boost ** engine.config.learning_rate
    expected = _expected_weight_after(engine, 1, gain)

    async def flow():
        bus = MessageBus()
        loop = AgentLoop(
            bus=bus, provider=ScriptedProvider("我记得 <mem:1> 香蕉的事"),
            tools=ToolRegistry(), memory=engine,
        )
        # 查询与两主题正交：本回合 commit 不暴露 hub（continuation=0），
        # 强化作用在冻结的成员边上，期望值可精确预算
        await loop.handle_message(
            InboundMessage(channel="cli", sender="u", chat_id="c",
                           content="天气如何")
        )
        loop.stop()

    asyncio.run(flow())
    assert math.isclose(edge.weight, expected, rel_tol=1e-12)
    assert edge.weight > w0
    cited = [r["node_id"] for r in store.list_recent(10) if r["event"] == "cited"]
    assert cited == [1]
    store.close()
