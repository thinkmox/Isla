"""e2-recall-inject：召回（扩散+遗忘）、memory prompt block 与读写闭环的离线测试。"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agent.loop import AgentLoop
from agent.memory.engine import MemoryEngine, _assistant_preview
from agent.memory.model import MemoryConfig, RecallHit
from agent.memory.store import MemoryStore
from agent.prompting import (
    PromptAssembler,
    PromptBlock,
    behavior_rules_block,
    memory_block,
)
from bus.events import InboundMessage
from bus.queue import MessageBus
from agent.tools.registry import ToolRegistry

DAY = 86400.0
T0 = "2026-09-01T10:00:00+08:00"
T1 = "2026-09-02T10:00:00+08:00"
T2 = "2026-09-03T10:00:00+08:00"


class KeywordEmbedder:
    """关键词 → 单位基向量：苹果=e0、香蕉=e1、其他=e2（相互正交）。"""

    DIM = 4

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        def one(t: str) -> tuple[float, ...]:
            if "苹果" in t:
                base = (1.0, 0.0, 0.0, 0.0)
            elif "香蕉" in t:
                base = (0.0, 1.0, 0.0, 0.0)
            else:
                base = (0.0, 0.0, 1.0, 0.0)
            return base

        return [one(t) for t in texts]


def _make_engine(tmp_path, name: str = "memory.db", **config_kwargs):
    store = MemoryStore(tmp_path / name)
    engine = MemoryEngine(store, KeywordEmbedder(), MemoryConfig(**config_kwargs))
    return store, engine


def _seed_three_turns(engine: MemoryEngine) -> None:
    engine.commit_turn("cli", "苹果甜", "好的", started_at=T0)
    engine.commit_turn("cli", "香蕉香", "好的", started_at=T1)
    engine.commit_turn("cli", "香蕉配苹果", "好的", started_at=T2)


def _snapshot(store: MemoryStore) -> tuple:
    """记忆逻辑状态全表快照（embeddings_cache 属缓存，不在零突变范围）。"""

    conn = store._conn
    parts = []
    for table in ("turn_nodes", "edges", "plasticity_clock", "hub_nodes", "metadata"):
        rows = conn.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
        parts.append(tuple(rows))
    return tuple(parts)


def test_relevant_query_ranks_first(tmp_path):
    store, engine = _make_engine(tmp_path)
    _seed_three_turns(engine)

    hits = engine.recall("苹果", limit=8)
    assert hits, "应召回至少一条"
    assert "苹果" in hits[0].user_text
    assert hits[0].direct and hits[0].seed > 0.0
    # 其余命中要么也是苹果直接命中，要么纯靠图扩散（seed=0，如纯香蕉 turn）
    assert all(
        "苹果" in h.user_text or h.seed == 0.0 for h in hits[1:]
    )
    # 纯香蕉 turn 不被苹果查询直接命中
    banana_only = [h for h in hits if h.user_text == "香蕉香"]
    assert all(h.seed == 0.0 for h in banana_only)

    # limit 生效
    few = engine.recall("苹果", limit=1)
    assert len(few) == 1

    # 空查询容错
    assert engine.recall("   ") == []


def test_retention_aging_lowers_old_reach(tmp_path):
    """旧 turn 只能靠时间边扩散到达时，遗忘开启会压低其召回分。"""

    store_off, engine_off = _make_engine(
        tmp_path, "off.db", forgetting_enabled=False
    )
    _seed_three_turns(engine_off)
    store_on, engine_on = _make_engine(tmp_path, "on.db")
    _seed_three_turns(engine_on)
    # 学到小时级复发尺度 → 天级 age 的边 retention→0
    engine_on._observe_recurrence(3600.0, credit=1.0)
    engine_on._observe_recurrence(7200.0, credit=1.0)

    hits_off = engine_off.recall("香蕉", limit=8)
    hits_on = engine_on.recall("香蕉", limit=8)

    def score_of(hits, node):
        return next((h.score for h in hits if h.node_id == node), 0.0)

    # 节点 0（苹果）无直接种子，只能靠图扩散到达
    assert score_of(hits_off, 0) > 0.0
    assert score_of(hits_on, 0) < score_of(hits_off, 0)
    # 直接命中的香蕉 turn 在两种引擎下都排最前
    assert "香蕉" in hits_off[0].user_text
    assert "香蕉" in hits_on[0].user_text


def test_recall_zero_mutation(tmp_path):
    store, engine = _make_engine(tmp_path)
    _seed_three_turns(engine)
    before = _snapshot(store)

    engine.recall("苹果", limit=8)
    engine.recall("香蕉", limit=8)
    engine.recall("无关查询", limit=8)

    assert _snapshot(store) == before


def test_context_block_two_lanes_and_truncation(tmp_path):
    store, engine = _make_engine(tmp_path)

    direct = RecallHit(
        node_id=1, turn_id="t1", user_text="苹果的问题",
        assistant_text="苹果的回答", started_at=T1,
        score=0.9, seed=0.9, direct=True,
    )
    graph_only = RecallHit(
        node_id=0, turn_id="t0", user_text="旧话题",
        assistant_text="旧回答", started_at=T0, score=0.1,
    )
    block = engine.context_block([direct, graph_only])
    assert block.startswith("# Memory now=")
    assert "## 左脑记忆：精确回忆" in block
    assert "## 右脑联想：潜意识第一反应" in block
    assert '- user="苹果的问题"' in block
    assert "assistant=" in block and " t=09-02" in block

    # 无召回渲染为空
    assert engine.context_block([]) == ""

    # 超预算截断并标注省略字数
    huge = RecallHit(
        node_id=2, turn_id="t2", user_text="长" * 500,
        assistant_text="回" * 500, started_at=T2, score=0.5,
        seed=0.5, direct=True,
    )
    truncated = engine.context_block([huge], inject_max_chars=200)
    assert "...[Memory 已截断" in truncated
    assert len(truncated) < 300

    # 预览 ≤50 字
    assert _assistant_preview("字" * 80).endswith("...")
    assert len(_assistant_preview("字" * 80)) == 53


def test_memory_prompt_block_priority_and_ctx():
    assembler = PromptAssembler()
    assembler.add(PromptBlock("veda", 10, lambda ctx: "人格文本"))
    assembler.add(memory_block())
    assembler.add(behavior_rules_block("规范文本"))

    system = assembler.render_system({"memory_block": "MEMBLOCK"})
    assert "人格文本" in system and "MEMBLOCK" in system and "规范文本" in system
    # priority 50 位于 veda=10 与 behavior_rules=100 之间
    assert system.index("人格文本") < system.index("MEMBLOCK") < system.index("规范文本")

    # 无召回（键缺失）时块渲染为空
    assert "MEMBLOCK" not in assembler.render_system({})


class FakeProvider:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls.append({"system": system, "messages": list(messages)})
        return SimpleNamespace(tool_calls=None, content="好的，记得。")


def _build_loop(engine: MemoryEngine, provider: FakeProvider) -> AgentLoop:
    prompts = PromptAssembler()
    prompts.add(memory_block())
    prompts.add(behavior_rules_block("规范"))
    return AgentLoop(
        bus=MessageBus(),
        provider=provider,
        tools=ToolRegistry(),
        prompts=prompts,
        memory=engine,
    )


def test_loop_read_write_closure(tmp_path):
    store, engine = _make_engine(tmp_path)
    provider = FakeProvider()
    loop = _build_loop(engine, provider)

    first = asyncio.run(loop.handle_message(InboundMessage(
        channel="cli", sender="user", chat_id="default", content="苹果富含维生素",
    )))
    assert first.text
    assert store.turn_count() == 1  # 回复产出后 commit turn 节点

    asyncio.run(loop.handle_message(InboundMessage(
        channel="cli", sender="user", chat_id="default", content="再讲讲苹果",
    )))
    assert store.turn_count() == 2

    # 第二轮 pre-turn 召回注入：system prompt 出现记忆块与第一轮内容
    system2 = provider.calls[1]["system"] or ""
    assert "# Memory now=" in system2
    assert "苹果富含维生素" in system2

    # commit 复用了 pre-turn 召回证据（外部种子登记）
    assert engine.last_external_seed_seconds  # 有查询方种子被记录
