"""night19-query-diffusion：查询期扩散进写路径的离线测试。

原版语义（isla-core graph.py，只读参照）：learn() 的
_event_activity 把 DiffusionResult.reserve 峰值归一后逐节点 max 融合
进活动场（top reserve 节点活动值=1.0）；observed = event ∪ seed 节
点，扩散到达节点不进 observed（信用走 recurrent 面）。Isla：commit_
turn 增可选 reserve 入参（None 时与现行为逐位一致）；MemoryPlugin
把 pre-turn 召回窗口内 hit.score 作为 reserve 分布传入。全部离线：
确定性正交 embedder + 显式 started_at。
"""
from __future__ import annotations

import asyncio
import math
from pathlib import Path
from types import SimpleNamespace

from agent.loop import AgentLoop
from agent.memory.engine import MemoryEngine
from agent.memory.model import (
    MEMBERSHIP,
    TEMPORAL_FORWARD,
    MemoryConfig,
    RecallHit,
)
from agent.memory.store import MemoryStore
from agent.prompting import PromptAssembler, behavior_rules_block, memory_block
from bus.events import InboundMessage
from bus.queue import MessageBus
from agent.tools.registry import ToolRegistry

T0 = "2026-09-23T10:00:00+08:00"
T1 = "2026-09-23T10:05:00+08:00"
T2 = "2026-09-23T10:10:00+08:00"
T3 = "2026-09-23T10:15:00+08:00"


class QuadEmbedder:
    """确定性 embedder：甲→e0、乙→e1、丙→e2、其余→e3（相互正交）。"""

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        def one(t: str) -> tuple[float, ...]:
            if "甲" in t:
                return (1.0, 0.0, 0.0, 0.0)
            if "乙" in t:
                return (0.0, 1.0, 0.0, 0.0)
            if "丙" in t:
                return (0.0, 0.0, 1.0, 0.0)
            return (0.0, 0.0, 0.0, 1.0)

        return [one(t) for t in texts]


def _make_engine(tmp_path: Path, name: str = "memory.db") -> MemoryEngine:
    store = MemoryStore(tmp_path / name)
    return MemoryEngine(store, QuadEmbedder(), MemoryConfig())


def _snapshot(store: MemoryStore) -> tuple:
    conn = store._conn
    parts = []
    for table in (
        "turn_nodes", "edges", "plasticity_clock", "hub_nodes", "metadata",
    ):
        rows = conn.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
        parts.append(tuple(rows))
    return tuple(parts)


# ── _fuse_reserve 融合已知值 ─────────────────────────────────────


def test_fuse_reserve_known_values():
    """峰值归一 max 融合：{0:0.5, 1:0.25} → 节点 0 活动值抬到 1.0、节
    点 1 抬到 0.5；已有更高值不被压低；None/空/全非正为无操作。"""

    activity = {2: 1.0, 0: 0.3}
    MemoryEngine._fuse_reserve(activity, {0: 0.5, 1: 0.25})
    assert activity == {2: 1.0, 0: 1.0, 1: 0.5}
    higher = {0: 1.0, 1: 0.8}
    MemoryEngine._fuse_reserve(higher, {0: 0.5, 1: 0.25})
    assert higher == {0: 1.0, 1: 0.8}  # max 融合不压低既有值
    untouched = {2: 1.0}
    MemoryEngine._fuse_reserve(untouched, None)
    MemoryEngine._fuse_reserve(untouched, {})
    MemoryEngine._fuse_reserve(untouched, {0: 0.0, 1: -0.5})
    assert untouched == {2: 1.0}  # 无操作逐位一致


def test_event_activity_reserve_fusion(tmp_path):
    """hub 活动场：无 reserve 时邻居质量峰值归一（night18 行为）；
    传 reserve 时扩散节点以 value/peak 融合（无邻居也可达活动场）。"""

    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    activity = engine._event_activity(1, reserve={0: 0.5, 2: 0.25})
    # 事件节点 1.0；reserve 峰值 0.5 → 节点 0 → 1.0、节点 2 → 0.5
    assert activity[1] == 1.0
    assert math.isclose(activity[0], 1.0, abs_tol=1e-12)
    assert math.isclose(activity[2], 0.5, abs_tol=1e-12)
    # None / 空字典：与 night18 逐位一致
    plain = engine._event_activity(1)
    assert plain == engine._event_activity(1, reserve=None)
    assert plain == engine._event_activity(1, reserve={})
    # 融合只抬升 reserve 节点：其余活动值不被改写
    for node, value in plain.items():
        assert activity[node] >= value - 1e-12


def test_reserve_writes_temporal_edge_with_recurrent_credit(tmp_path):
    """端到端数值：reserve 使无种子节点进入时间边支持集（前向边 0→2
    得正权重），且该节点不进 observed（recurrent 信用而非 observed）。
    """

    engine = _make_engine(tmp_path)
    engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
    engine.commit_turn("cli", "乙二", "旁白", started_at=T1)
    engine.commit_turn(
        "cli", "丙三", "旁白", started_at=T2,
        reserve={0: 0.5},  # 节点 0：无 evidence 种子、纯扩散到达
    )
    edge = next(
        edge for edge in engine._edges.values()
        if edge.kind == TEMPORAL_FORWARD
        and (edge.source, edge.target) == (0, 2)
    )
    assert edge.weight > 0.0
    assert edge.recurrent_credit > 0.0
    assert edge.observed_credit == 0.0  # reserve-only 节点不进 observed


def test_commit_turn_none_reserve_bit_identical(tmp_path):
    """零回归基线：reserve=None / 缺省 / 空字典三种提交的边/时钟/hub/
    metadata 快照逐位一致（turn_nodes 含真实 committed_at 不比）。"""

    def build(name: str, **kwargs) -> tuple:
        target = tmp_path / name
        if target.exists():
            target.unlink()
        store = MemoryStore(target)
        engine = MemoryEngine(store, QuadEmbedder(), MemoryConfig())
        engine.commit_turn("cli", "甲一", "旁白", started_at=T0)
        engine.commit_turn("cli", "乙二", "旁白", started_at=T1, **kwargs)
        conn = store._conn
        parts = []
        for table in (
            "edges", "plasticity_clock", "hub_nodes", "metadata",
        ):
            parts.append(tuple(
                conn.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
            ))
        store.close()
        return tuple(parts)

    assert build("a.db") == build("b.db", reserve=None)
    assert build("a.db") == build("c.db", reserve={})


# ── loop 接线（fake provider 端到端）────────────────────────────


class FakeProvider:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls.append({"system": system, "messages": list(messages)})
        return SimpleNamespace(tool_calls=None, content="好的，记得。")


class RecordingEngine(SimpleNamespace):
    """记录 recall/commit_turn 入参的引擎代理（reserve 接线观测）。"""

    def __init__(self, engine: MemoryEngine) -> None:
        super().__init__(**{
            name: getattr(engine, name)
            for name in ("store", "embedder", "config", "clock", "hubs")
        })
        self._engine = engine
        self.commit_kwargs: list[dict] = []
        self.recall_log: list[tuple[str, list]] = []

    def recall(self, query_text: str, limit: int = 8):
        hits = self._engine.recall(query_text, limit=limit)
        self.recall_log.append((query_text, hits))
        return hits

    def context_block(self, hits, **kwargs):
        return self._engine.context_block(hits, **kwargs)

    def commit_turn(self, **kwargs):
        self.commit_kwargs.append(kwargs)
        return self._engine.commit_turn(**kwargs)


def _build_loop(engine, provider) -> AgentLoop:
    prompts = PromptAssembler()
    prompts.add(memory_block())
    prompts.add(behavior_rules_block("规范"))
    return AgentLoop(
        bus=MessageBus(), provider=provider, tools=ToolRegistry(),
        prompts=prompts, memory=engine,
    )


def test_loop_passes_preturn_reserve_to_commit(tmp_path):
    """loop 端到端：首轮无召回（reserve 为 None 或空）；第二轮 pre-turn
    召回命中首轮 → commit 收到等值 reserve 分布（注入窗口 hit.score）。"""

    store = MemoryStore(tmp_path / "loop.db")
    engine = MemoryEngine(store, QuadEmbedder(), MemoryConfig())
    recorder = RecordingEngine(engine)
    provider = FakeProvider()
    loop = _build_loop(recorder, provider)

    asyncio.run(loop.handle_message(InboundMessage(
        channel="cli", sender="user", chat_id="default", content="甲一",
    )))
    first_kwargs = recorder.commit_kwargs[0]
    assert not first_kwargs.get("reserve")

    asyncio.run(loop.handle_message(InboundMessage(
        channel="cli", sender="user", chat_id="default", content="甲一",
    )))
    second_kwargs = recorder.commit_kwargs[1]
    reserve = second_kwargs.get("reserve")
    assert reserve, "第二轮召回非空，commit 应携带 reserve 分布"
    assert set(reserve) == {0}
    # reserve 分布 = 该轮 pre-turn 召回窗口的 hit.score 原样
    _query, second_hits = recorder.recall_log[1]
    assert reserve == {
        hit.node_id: hit.score for hit in second_hits if hit.score > 0.0
    }
    store.close()


def test_loop_commit_failure_tolerance_unchanged(tmp_path):
    """容错面：commit 抛错只记失败不拖垮回合（既有语义在 reserve 接线
    下保持）。"""

    class BoomEngine(SimpleNamespace):
        def __init__(self, engine: MemoryEngine) -> None:
            super().__init__(**{
                name: getattr(engine, name)
                for name in ("store", "embedder", "config", "clock", "hubs")
            })
            self._engine = engine

        def recall(self, query_text: str, limit: int = 8):
            return self._engine.recall(query_text, limit=limit)

        def context_block(self, hits, **kwargs):
            return self._engine.context_block(hits, **kwargs)

        def commit_turn(self, **kwargs):
            raise RuntimeError("boom")

    store = MemoryStore(tmp_path / "boom.db")
    engine = BoomEngine(MemoryEngine(store, QuadEmbedder(), MemoryConfig()))
    provider = FakeProvider()
    loop = _build_loop(engine, provider)
    reply = asyncio.run(loop.handle_message(InboundMessage(
        channel="cli", sender="user", chat_id="default", content="甲一",
    )))
    assert reply.text == "好的，记得。"  # 回复照常返回
    store.close()


# ── golden 回归 ──────────────────────────────────────────────────


def test_v1_golden_gate_regression(tmp_path):
    """v1 golden 门在 reserve 接线下原样全绿（evalset 直接 commit 不带
    reserve，写路径默认分支逐位不变）。"""

    from agent.memory import evalset

    store = MemoryStore(tmp_path / "golden.db")
    engine = evalset.build_engine(store)
    result = evalset.run_eval(engine)
    store.close()
    assert result["hit_at_1"] == 1.0
    assert result["hit_at_3"] == 1.0
    assert result["mean_rank"] <= 2.0
