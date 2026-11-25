import asyncio
import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from agent.compaction import (
    CompactionCheckpoint,
    CompactionConfig,
    CompactionManager,
    CompactionStore,
    estimate_tokens,
)
from agent.config import Config
from agent.consolidation import ProfileStore
from agent.context_dehydration import (
    DehydrationConfig,
    HistoryDehydrator,
    ReadToolArtifactTool,
    ToolArtifactStore,
    estimate_rich_messages_tokens,
    estimate_wire_tokens,
    fold_assistant_skeleton,
    fold_consumed_tool_output,
    fold_user_paste,
)
from agent.interrupt import InterruptController
from agent.loop import AgentLoop
from agent.outbound import OutboundMessage
from agent.plugins.base import PluginContext, TurnHandle
from agent.plugins.builtin.compaction_plugin import CompactionPlugin
from agent.prompting import (
    PromptAssembler,
    PromptBlock,
    memory_block,
    recent_shares_block,
    session_context_block,
)
from agent.provider import LLMProvider, LLMResponse, ToolCall
from agent.session_store import SessionStore
from agent.tools.base import Tool
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus


def message(role, content, **fields):
    return {"role": role, "content": content, **fields}


def inbound(text="新问题", chat="chat", *, programmatic=False):
    return InboundMessage("cli", "sender", chat, text,
                          metadata={"programmatic": True} if programmatic else {})


def long_reply(label="", size=2800):
    return f"Opening {label}\n\n## Plan\n1. First step\n2. Second step\n\n" + (
        "详" * size) + f"\n\nFollow-up {label}?"


def test_estimates_count_text_attachments_tools_and_system():
    parts = [
        {"type": "text", "text": "正文abcd"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "x" * 100000}},
        {"type": "input_audio", "input_audio": {"data": "a" * 100000}},
    ]
    multimodal = [message("user", parts)]
    assert estimate_rich_messages_tokens(multimodal) == 1 + 3 + 2 * 256
    calls = [{"id": "call_1", "function": {"name": "lookup", "arguments": "{}"}}]
    history = multimodal + [
        message("assistant", None, tool_calls=calls),
        message("tool", "答复", tool_call_id="call_1"),
    ]
    schemas = [{"type": "function", "function": {"name": "lookup"}}]
    compact_json = lambda value: json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    rich = 516 + 3 + estimate_tokens(compact_json(calls)) + 1 + 2 + 2
    assert estimate_rich_messages_tokens(history) == rich
    assert estimate_wire_tokens(history, system="系统", tools=schemas) == (
        rich + 2 + estimate_tokens(compact_json(schemas)))
    assert estimate_wire_tokens([]) == 0


def test_assistant_outline_preserves_structure_and_exact_recall_note():
    original = (
        "Opening paragraph.\n\n# Title\n## Section\n### Subsection\n#### Details\n"
        "4. First retained number\n   - Nested content\n5) Second retained number\n"
        "* Another bullet\n\n"
        "| Key | Value |\n| :--- | ---: |\n| A | 1 |\n| B | 2 |\n\n"
        "````python\n# hidden heading\n```\n- hidden code\n````\n"
        "~~~\n1. Hidden by tilde fence\n~~~\n\n"
        + "详" * 1800 + "\n\nWhich part should we expand?"
    )
    folded = fold_assistant_skeleton(original, event_id=42)
    expected = (
        "Opening paragraph.", "# Title", "## Section", "### Subsection", "#### Details",
        "4. First retained number", "5) Second retained number", "* Another bullet",
        "| Key | Value |", "[表格共 2 行数据已略]", "[代码块共 3 行已略]",
        "[代码块共 1 行已略]", "Which part should we expand?",
    )
    lines = folded.splitlines()
    assert lines[:-1] == list(expected)
    assert lines[-1] == (
        f"[长回复已折叠：原长 {len(original)} 字，已保留首尾与结构大纲；"
        "如需某节完整原文请调 recall_history(event_id=42)]")
    assert fold_assistant_skeleton(folded, event_id=999, min_chars=0) == folded
    assert len(folded) <= 650


def test_assistant_threshold_gain_guard_and_dense_numbering():
    assert fold_assistant_skeleton("x" * 800) == "x" * 800
    short_outline = "# Heading\n" * 8
    assert fold_assistant_skeleton(short_outline, min_chars=10) == short_outline
    original = "opening\n\n" + "\n".join(f"{i}. " + "x" * 140 for i in range(1, 21))
    folded = fold_assistant_skeleton(original + "\n\nLast question?")
    assert len(folded) <= 650
    assert all(f"\n{i}. " in folded for i in range(1, 17))
    assert "\n17. " not in folded
    assert "Last question?" in folded
    folded = fold_assistant_skeleton("FIRST " + "x" * 1100 + " LAST?")
    assert folded.startswith("FIRST ") and " LAST?\n" in folded


def test_paste_and_consumed_tool_folding_thresholds_and_budgets():
    assert fold_user_paste("用" * 1500, min_chars=10) == "用" * 1500
    paste = "H" * 280 + "x" * 1800 + "T" * 200
    folded = fold_user_paste(paste, event_id=11)
    assert folded.startswith("H" * 280) and "T" * 200 in folded
    assert folded.endswith("recall_history(event_id=11)]")
    assert fold_user_paste(paste, min_chars=len(paste)) == paste
    assert len(fold_user_paste(paste, max_chars=100)) <= 100
    assert fold_consumed_tool_output("x" * 400) == "x" * 400
    raw = json.dumps({"status": "ok", "items": ["x" * 200] * 3})
    folded_tool = fold_consumed_tool_output(raw)
    assert json.loads(folded_tool.splitlines()[0]) == {"status": "ok", "items_count": 3}
    assert folded_tool.endswith(f"[历史工具输出已折叠：原长 {len(raw)} 字]")
    fallback = fold_consumed_tool_output("A" * 180 + "x" * 600 + "Z" * 100)
    assert fallback.startswith("A" * 180) and "Z" * 100 in fallback
    assert len(fallback) <= 320
    assert len(fold_consumed_tool_output("x" * 401, max_chars=80)) == 80


def test_artifact_pages_bound_scope_and_evict_fifo():
    artifacts = ToolArtifactStore()
    text = "甲乙丙丁" * 1000
    a, b = ("cli", "chat"), ("cli", "other")
    first = artifacts.put(a, text)
    other = artifacts.put(b, "other")
    assert artifacts.put(None, text) is None
    assert artifacts.put(("cli", ""), text) is None
    assert artifacts.read(b, first) is None
    assert artifacts.read(("qq", "chat"), first) is None
    assert artifacts.read(None, first) is None

    scope = a
    reader = ReadToolArtifactTool(artifacts, lambda: scope)
    page1 = json.loads(asyncio.run(reader.execute(first, limit=5000)))
    assert page1["next_offset"] == 3000
    page2 = json.loads(asyncio.run(reader.execute(first, offset=page1["next_offset"])))
    assert page1["content"] + page2["content"] == text
    assert page2["next_offset"] is None and page2["total_chars"] == len(text)
    scope = b
    assert "error" in json.loads(asyncio.run(reader.execute(first)))
    scope = None
    assert "error" in json.loads(asyncio.run(reader.execute(first)))
    for i in range(32):
        newest = artifacts.put(a, str(i))
    assert artifacts.read(a, first) is None
    assert artifacts.read(a, newest)["content"] == "31"
    assert artifacts.read(b, other)["content"] == "other"


def test_resolve_event_ids_uses_target_before_matching_seq():
    store = SessionStore(":memory:")
    rows = [
        store.append_event(OutboundMessage(channel=channel, chat_id=target,
                                           role="user", text="text"))
        for channel, target in [("cli", "a"), ("cli", "b"), ("qq", "a"), ("cli", "")]
    ]
    args = [row.seq for row in rows]
    assert store.resolve_event_ids_by_seqs("cli", "a", iter(args)) == {
        rows[0].seq: rows[0].event_id}
    assert store.resolve_event_ids_by_seqs("qq", "a", args) == {
        rows[2].seq: rows[2].event_id}
    assert store.resolve_event_ids_by_seqs("cli", "", [*range(1, 1100)]) == {
        rows[3].seq: rows[3].event_id}
    assert store.resolve_event_ids_by_seqs("cli", "a", []) == {}


def test_history_dehydration_batch_steps_preserve_steady_state_prefix():
    dehydrator = HistoryDehydrator(DehydrationConfig(
        high_watermark_tokens=5000, low_target_tokens=3500, hot_max_tokens=10000))
    history = [message("user", "old"), message("assistant", long_reply("1", 2100)),
               message("user", "active")]
    seqs = [101, 102, 103]
    lookups = []

    def resolve(requested):
        lookups.append(requested)
        return {102: 8, 104: 9}

    def project(active_start):
        return dehydrator.project(history, session_key="cli:chat", active_start=active_start,
                                  seqs=seqs, resolve_event_ids=resolve)

    original = deepcopy(history)
    assert project(2) == original
    history.extend([message("assistant", long_reply("2", 3100)), message("user", "active 2")])
    seqs.extend([104, 105])
    batch = project(4)
    assert "recall_history(event_id=8)" in batch[1]["content"]
    assert batch[3:] == history[3:]
    assert history[:3] == original
    history.extend([message("assistant", "short"), message("user", "active 3")])
    seqs.extend([106, 107])
    steady = project(6)
    assert json.dumps(steady[:len(batch)]) == json.dumps(batch)
    assert steady[5:] == history[5:]
    assert lookups == [[101, 102, 103, 104]]
    dehydrator.on_evict("cli:chat")
    assert project(6)[1]["content"] == batch[1]["content"]
    assert len(lookups) == 2


def test_hot_limits_and_single_reply_cap_advance_even_below_high_watermark():
    config = DehydrationConfig()
    dehydrator = HistoryDehydrator(config)
    history = []
    for label in range(6):
        history.append(message("user", f"turn {label}"))
        view = dehydrator.project(history, session_key="heavy", active_start=len(history) - 1)
        assert view[-1] == history[-1]
        assert estimate_rich_messages_tokens(view) <= config.hot_max_tokens
        history.append(message("assistant", long_reply(label, 3800)))
    assert "[长回复已折叠：" in view[1]["content"]
    assert view[-2] == history[-3]
    huge = [message("user", "first"), message("assistant", long_reply(size=4100)),
            message("user", "active")]
    view = dehydrator.project(huge, session_key="single", active_start=2)
    assert "[长回复已折叠：" in view[1]["content"]
    assert "recall_history(" not in view[1]["content"]


def test_history_aging_alone_preserves_bytes_until_window_overhead_triggers_batch():
    dehydrator = HistoryDehydrator()
    history = [message("user", "old"), message("assistant", long_reply(size=1900))]
    for i in range(6):
        history.append(message("user", f"user {i}"))
        assert dehydrator.project(history, session_key="target", active_start=len(history) - 1) == history
        history.append(message("assistant", "short"))
    history.append(message("user", "active"))
    view = dehydrator.project(history, session_key="target", active_start=len(history) - 1,
                              request_overhead=3000, input_limit=4700)
    assert "[长回复已折叠：" in view[1]["content"]
    assert view[-1] is history[-1]


def test_projection_respects_active_boundary_and_tool_pairing():
    prefix = message("user", "[对话摘要]\n" + "章" * 1800)
    call = {"id": "id"}
    output = "工" * 4400
    history = [prefix, message("user", "贴" * 2000),
               message("assistant", "", tool_calls=[call]),
               message("tool", output, tool_call_id="id"), message("assistant", "done"),
               message("user", "newer"), message("assistant", "reply"),
               message("user", "活" * 1800), message("assistant", "", tool_calls=[call]),
               message("tool", output, tool_call_id="id")]
    view = HistoryDehydrator().project(history, session_key="target", active_start=7)
    assert view[0] is prefix
    assert "[历史粘贴已折叠：" in view[1]["content"]
    assert view[2] is history[2]
    assert view[3]["tool_call_id"] == "id" and "[历史工具输出已折叠：" in view[3]["content"]
    assert view[7:] == history[7:] and history[3]["content"] == output
    assert len(view) == len(history)


def test_hot_limit_can_fold_a_large_tool_body_after_its_turn_finishes():
    results = [message("assistant", "", tool_calls=[{"id": "first"}]),
               message("tool", "工" * 8000, tool_call_id="first")]
    history = [message("user", "old"), *results]
    dehydrator = HistoryDehydrator()
    assert dehydrator.project(history, session_key="target", active_start=0) == history
    history.extend([message("assistant", "done"), message("user", "active")])
    view = dehydrator.project(history, session_key="target", active_start=4)
    assert view[1] == results[0]
    assert view[2]["tool_call_id"] == "first" and len(view[2]["content"]) <= 320
    assert estimate_rich_messages_tokens(view) < 6500


def test_render_request_keeps_legacy_order_and_guidance_stable():
    prompts = (PromptAssembler().add(recent_shares_block())
               .add(PromptBlock("stable", 10, lambda ctx: "Stable"))
               .add(session_context_block()).add(memory_block()))
    ctx = {"channel": "one", "memory_block": "Older event",
           "recent_shares": [{"content": "Shared thing"}]}
    stable, local = prompts.render_request(ctx)
    other_stable, other_local = prompts.render_request({"channel": "two"})
    assert stable == other_stable
    assert stable.startswith("Stable\n\n") and "recall_history(event_id=N)" in stable
    assert "Older event" in local and "Shared thing" in local and "one" in local
    assert "Older event" not in other_local and "two" in other_local
    legacy = prompts.render_system(ctx)
    assert legacy.index("Stable") < legacy.index("Older event") < legacy.index("Shared thing")
    assert legacy.endswith(local.rsplit("\n\n", 1)[1])
    assert "[本轮上下文资料]" not in legacy
    assert PromptAssembler().render_request() == ("", "")


class RecordingProvider:
    def __init__(self, responses=()):
        self.responses = iter(responses)
        self.calls = []

    async def chat(self, messages, tools, model, max_tokens, system=None, **kwargs):
        self.calls.append((deepcopy(messages), system, kwargs))
        return next(self.responses, LLMResponse(content="ok", tool_calls=[]))


class BigTool(Tool):
    name = "big_output"
    description = "Return a large result."
    parameters = {"type": "object", "properties": {}}
    result = "开" * 1000 + "中" * 3500 + "尾" * 350

    async def execute(self, **kwargs):
        return self.result


def tool_reply(*calls):
    return LLMResponse(content=None, tool_calls=[
        ToolCall(id=f"call_{i}", name=name, arguments=args)
        for i, (name, args) in enumerate(calls)
    ])


def test_loop_projects_context_at_fixed_index_and_offloads_only_eligible_results():
    class Recall(BigTool):
        name = "recall_history"

    class Provider(RecordingProvider):
        async def chat(self, messages, tools, model, max_tokens, system=None, **kwargs):
            if len(self.calls) == 1:
                preview = json.loads(messages[-3]["content"])
                self.responses = iter([tool_reply(("read_tool_artifact", {
                    "artifact_id": preview["artifact_id"], "offset": 900, "limit": 1000,
                }))])
            return await super().chat(messages, tools, model, max_tokens, system, **kwargs)

    provider = Provider([tool_reply(
        ("big_output", {}), ("recall_history", {"event_id": 1}), ("recall_history", {"query": "x"}))])
    store = SessionStore(":memory:")
    registry = ToolRegistry()
    registry.register(BigTool())
    registry.register(Recall())
    render_calls = []

    def render_local(ctx):
        render_calls.append(1)
        return "资料"

    prompts = (PromptAssembler().add(PromptBlock("persona", 1, lambda ctx: "Stable"))
               .add(PromptBlock("local", 2, render_local, request_local=True)))
    loop = AgentLoop(MessageBus(), provider, registry, "model", prompts=prompts,
                     session_store=store, context_projection_enabled=True,
                     context_dehydration_enabled=True, history_time_markers_enabled=False,
                     dehydration_config=DehydrationConfig(tool_inline_max_tokens=500))
    store.append_event(OutboundMessage(channel="cli", chat_id="chat", role="user", text="earlier"))
    asyncio.run(loop.handle_message(inbound("now")))
    first, second, third = [request for request, _, _ in provider.calls]
    assert first == [message("user", "earlier"), message("user", "[本轮上下文资料]\n资料"),
                     message("user", "now")]
    assert first == second[:len(first)] and second == third[:len(second)]
    assert len({system for _, system, _ in provider.calls}) == len(render_calls) == 1
    preview = json.loads(second[-3]["content"])
    assert preview["head"] == BigTool.result[:900] and preview["tail"] == BigTool.result[-300:]
    assert preview["total_chars"] == len(BigTool.result)
    assert "read_tool_artifact(" in preview["note"]
    assert second[-2]["content"] == BigTool.result
    assert "artifact_id" in json.loads(second[-1]["content"])
    assert json.loads(third[-1]["content"])["content"] == BigTool.result[900:1900]
    assert not any("[本轮上下文资料]" in str(m["content"]) for m in loop._history["cli:chat"])
    assert [row.text for row in store.load_history("cli", chat_id="chat")] == ["earlier", "now", "ok"]
    assert "error" in json.loads(asyncio.run(registry.execute(
        "read_tool_artifact", {"artifact_id": preview["artifact_id"]})))


@pytest.mark.parametrize("isolation_enabled", [False, True])
@pytest.mark.parametrize("output_kind", [None, "assistant", "task_output"])
def test_restore_history_isolates_legacy_programmatic_tasks(isolation_enabled, output_kind):
    store = SessionStore(":memory:")
    rows = [
        ("user", None, "ordinary question"),
        ("assistant", None, "ordinary answer"),
        ("user", "programmatic_task", "legacy task"),
        ("assistant", output_kind, "legacy output"),
        ("user", "programmatic_task", "task before share"),
        ("assistant", "share", "delivered share"),
        ("assistant", "assistant", "answer after share"),
    ]
    events = [
        store.append_event(OutboundMessage(
            channel="cli", chat_id="chat", role=role, text=content, delivery_status="delivered",
        ), event_kind=kind)
        for role, kind, content in rows
    ]
    loop = AgentLoop(MessageBus(), RecordingProvider(), ToolRegistry(), "model",
                     session_store=store, conversation_isolation_enabled=isolation_enabled)

    history, seqs = loop._restore_history("cli", session_key="cli:chat")

    expected = events[:2] + events[5:] if isolation_enabled else events
    assert history == [message(event.role, event.text) for event in expected]
    assert seqs == [event.seq for event in expected]
    store.close()


def test_loop_heavy_turns_use_real_event_locators_and_skip_llm_compaction():
    store = SessionStore(":memory:")
    manager = CompactionManager(CompactionStore(":memory:"))
    provider = RecordingProvider([LLMResponse(content=long_reply(i, 4300), tool_calls=[])
                                  for i in range(8)])
    loop = AgentLoop(MessageBus(), provider, ToolRegistry(), "model", session_store=store,
                     compaction=manager, context_dehydration_enabled=True,
                     history_time_markers_enabled=False)
    # Another channel consumes event IDs independently of the cli sequence.
    store.append_event(OutboundMessage(channel="qq", chat_id="chat", role="user", text="other"))
    for i in range(8):
        asyncio.run(loop.handle_message(inbound(f"test {i}")))
    events = store.load_history("cli", chat_id="chat")
    for i, (wire, _, _) in enumerate(provider.calls):
        assert estimate_rich_messages_tokens(wire) < 6500
        assert wire[-1] == message("user", f"test {i}")
        if i:
            assert f"recall_history(event_id={events[2 * i - 1].event_id})" in wire[-2]["content"]
    assert len(provider.calls) == 8
    assert manager.latest("cli", session_key="cli:chat") is None
    assert loop._history["cli:chat"][1]["content"] == events[1].text


def test_loop_does_not_insert_an_empty_local_message():
    provider = RecordingProvider()
    prompts = PromptAssembler().add(memory_block())
    loop = AgentLoop(MessageBus(), provider, ToolRegistry(), "model", prompts=prompts,
                     context_projection_enabled=True, history_time_markers_enabled=False)
    asyncio.run(loop.handle_message(inbound("ask")))
    wire, system, _ = provider.calls[0]
    assert wire == [message("user", "ask")]
    assert "本轮上下文资料" in system


def test_in_turn_pressure_uses_wire_budget_and_keeps_active_tool_result():
    tool = BigTool()
    tool.result = "工" * 1800
    registry = ToolRegistry()
    registry.register(tool)
    provider = RecordingProvider([tool_reply(("big_output", {}))])
    compaction = CompactionManager(CompactionStore(":memory:"), CompactionConfig(
        context_window_tokens=1900))
    loop = AgentLoop(MessageBus(), provider, registry, "model", max_tokens=300,
                     compaction=compaction, context_dehydration_enabled=True,
                     history_time_markers_enabled=False)
    asyncio.run(loop.handle_message(inbound("ask")))
    wire, system, _ = provider.calls[1]
    assert "请立即停止调用工具" in system
    assert wire[-1]["content"] == tool.result
    assert wire[-2]["tool_calls"][0]["id"] == wire[-1]["tool_call_id"]


def test_share_arriving_during_tool_execution_preserves_pairing_and_event_alignment():
    store = SessionStore(":memory:")
    provider = RecordingProvider([tool_reply(("incoming_share", {}))])
    registry = ToolRegistry()
    loop = AgentLoop(MessageBus(), provider, registry, "model", session_store=store,
                     context_dehydration_enabled=True, history_time_markers_enabled=False)
    share = long_reply("shared content", 4300)

    class IncomingShare(BigTool):
        name = "incoming_share"

        async def execute(self, **kwargs):
            event = store.append_event(OutboundMessage(channel="cli", chat_id="chat",
                role="assistant", text=share, delivery_status="delivered"))
            assert loop._insert_share_ordered("cli:chat", event.seq, event.text)
            return "tool answer"

    registry.register(IncomingShare())
    asyncio.run(loop.handle_message(inbound("ask")))
    first, continuation = [request for request, _, _ in provider.calls]
    assert continuation[:len(first)] == first
    assert continuation[-2]["tool_calls"][0]["id"] == continuation[-1]["tool_call_id"]
    asyncio.run(loop.handle_message(inbound("follow up")))
    events = store.load_history("cli", chat_id="chat")
    share_event = next(event for event in events if event.text == share)
    wire = provider.calls[-1][0]
    assert f"recall_history(event_id={share_event.event_id})" in wire[1]["content"]


def test_interrupted_turn_keeps_user_seq_and_recall_locator():
    store = SessionStore(":memory:")
    provider = RecordingProvider()
    interrupt = InterruptController()
    loop = AgentLoop(MessageBus(), provider, ToolRegistry(), "model", session_store=store,
                     interrupt=interrupt, context_dehydration_enabled=True,
                     history_time_markers_enabled=False,
                     dehydration_config=DehydrationConfig(high_watermark_tokens=1000, hot_turns=1))
    interrupt.request("cli:chat")
    asyncio.run(loop.handle_message(inbound("贴" * 2000)))
    assert not provider.calls
    events = store.load_history("cli", chat_id="chat")
    assert loop._seqs["cli:chat"] == [event.seq for event in events]
    asyncio.run(loop.handle_message(inbound("short follow-up")))
    asyncio.run(loop.handle_message(inbound("next turn")))
    wire = provider.calls[-1][0]
    assert f"recall_history(event_id={events[0].event_id})" in wire[0]["content"]


@pytest.mark.parametrize("warm_session", [True, False])
def test_programmatic_isolation_does_not_write_or_compact_consolidate(warm_session, tmp_path):
    store = SessionStore(":memory:")
    provider = RecordingProvider()
    manager = CompactionManager(CompactionStore(":memory:"), CompactionConfig(
        context_window_tokens=500, keep_recent_tokens=1))
    loop = AgentLoop(MessageBus(), provider, ToolRegistry(), "model", session_store=store,
                     compaction=manager, consolidation=ProfileStore(
                         tmp_path / "MEMORY.md", tmp_path / "SELF.md", tmp_path / "backups"),
                     conversation_isolation_enabled=True, history_time_markers_enabled=False)
    first = store.append_event(OutboundMessage(channel="cli", chat_id="chat", role="user",
                                               text="原" * 500))
    if warm_session:
        loop._history["cli:chat"] = [message("user", first.text)]
        loop._seqs["cli:chat"] = [first.seq]
        loop._last_user_append["cli:chat"] = 123
    before = deepcopy((loop._history, loop._seqs, loop._last_user_append))
    answer = asyncio.run(loop.handle_message(inbound("background task", programmatic=True)))
    assert answer.text == "ok" and answer.chat_id == "chat"
    assert provider.calls[0][0] == [message("user", first.text), message("user", "background task")]
    assert len(provider.calls) == 1
    assert before == (loop._history, loop._seqs, loop._last_user_append)
    assert [e.seq for e in store.load_history("cli", chat_id="chat")] == [first.seq]
    consolidation = next(p for p in loop._plugins._plugins if p.name == "consolidation")
    assert consolidation._turn_counts == {}
    assert manager.latest("cli", session_key="cli:chat") is None


def test_loop_undo_and_lru_clear_pinned_views_and_artifacts(monkeypatch):
    provider = RecordingProvider([LLMResponse(content=long_reply(size=4500), tool_calls=[])])
    store = SessionStore(":memory:")
    loop = AgentLoop(MessageBus(), provider, ToolRegistry(), "model", session_store=store,
                     context_dehydration_enabled=True, history_time_markers_enabled=False)
    asyncio.run(loop.handle_message(inbound("one")))
    asyncio.run(loop.handle_message(inbound("two")))
    assert loop._dehydrator._pinned["cli:chat"]
    scope = ("cli", "chat")
    artifact = loop._tool_artifacts.put(scope, "payload")
    asyncio.run(loop.handle_message(inbound("/undo")))
    assert "cli:chat" not in loop._dehydrator._pinned
    assert loop._tool_artifacts.read(scope, artifact) is None
    asyncio.run(loop.handle_message(inbound("three")))
    assert loop._dehydrator._pinned["cli:chat"]
    artifact = loop._tool_artifacts.put(scope, "payload")
    monkeypatch.setattr("agent.loop._MAX_TRACKED_SESSIONS", 1)
    asyncio.run(loop.handle_message(inbound("new", chat="elsewhere")))
    assert "cli:chat" not in loop._dehydrator._pinned
    assert loop._tool_artifacts.read(scope, artifact) is None


def test_checkpoint_no_new_raw_events_and_monotonic_coverage():
    store = CompactionStore(":memory:")
    manager = CompactionManager(store, CompactionConfig(
        context_window_tokens=50, keep_recent_tokens=1))
    previous = store.save(CompactionCheckpoint(
        channel="cli", session_key="cli:chat", summary="旧" * 80,
        source_from_seq=12, covered_seqs=(3, 12),
        covered_expression_ids=("old",), coverage_version=1))
    summary = manager.summary_prefix_message(previous.summary)
    history = [summary, message("user", "ask")]
    calls = []

    async def summarize(prompt):
        calls.append(prompt)
        return "new summary"

    def compact(messages, seqs):
        return asyncio.run(manager.compact_if_needed(
            "cli", messages, summarize, seqs=seqs, session_key="cli:chat",
            share_identity_of=lambda channel, seq: "new" if seq == 19 else None))

    assert compact(history, [None, 13]) is history
    assert compact(history, [12, 13]) is history
    assert not calls and manager.latest("cli", session_key="cli:chat") == previous
    active = history[-1]
    compacted = compact([summary, message("user", "fresh"), message("assistant", "fresh"),
                         active], [None, 19, 15, 20])
    assert compacted == [manager.summary_prefix_message("new summary"), active]
    assert "严格区分用户本人事实与用户对助手的角色/语气设定" in calls[0]
    updated = manager.latest("cli", session_key="cli:chat")
    assert updated.source_from_seq == 19
    assert updated.covered_seqs == (3, 12, 15, 19)
    assert updated.covered_expression_ids == ("new", "old")


def test_compaction_plugin_applies_equal_length_replacement_and_exact_seqs():
    class LegacyProvider:
        async def chat(self, messages, tools, model, max_tokens, system=None):
            return SimpleNamespace(content="short")

    manager = CompactionManager(CompactionStore(":memory:"), CompactionConfig(
        context_window_tokens=50, keep_recent_tokens=1))
    plugin = CompactionPlugin(manager)
    plugin.initialize(PluginContext(MessageBus(), LegacyProvider(), "model", 100))
    history = [message("assistant", "旧" * 100), message("user", "new")]
    seqs = [5, 6]
    turn = TurnHandle(msg=inbound(), session_key="cli:chat", channel="cli",
                      history=history, seqs=seqs, ctx={})
    asyncio.run(plugin.transform_history(turn))
    assert history == [manager.summary_prefix_message("short"), message("user", "new")]
    assert seqs == [None, 6]
    assert manager.latest("cli", session_key="cli:chat").source_from_seq == 5


def test_compaction_backoff_steps_are_per_scope_and_source_and_reject_no_savings():
    now = 0
    manager = CompactionManager(CompactionStore(":memory:"), CompactionConfig(
        context_window_tokens=50, keep_recent_tokens=1, min_saving_tokens=40),
        clock=lambda: now)
    history = [message("assistant", "旧" * 100), message("user", "new")]
    calls = []
    outcomes = iter(["", RuntimeError("failed"), "多" * 80, "good", "good", "good"])

    async def summarize(prompt):
        calls.append(prompt)
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def compact(messages=history, key="cli:chat"):
        return asyncio.run(manager.compact_if_needed(
            "cli", messages, summarize, seqs=[1, 2], session_key=key))

    assert compact() is history
    now = 119
    assert compact() is history and len(calls) == 1
    now = 120
    with pytest.raises(RuntimeError, match="failed"):
        compact()
    now = 419
    assert compact() is history and len(calls) == 2
    now = 420
    assert compact() is history and len(calls) == 3
    now = 1319
    assert compact() is history and len(calls) == 3
    assert compact(key="cli:other") is not history
    changed = [message("assistant", "另" * 100), history[-1]]
    assert compact(changed) is not changed
    assert len(calls) == 5


def test_compaction_backoff_allows_retry_at_900_second_boundary():
    now = 0
    manager = CompactionManager(CompactionStore(":memory:"), CompactionConfig(
        context_window_tokens=50, keep_recent_tokens=1), clock=lambda: now)
    calls = []
    history = [message("user", "旧" * 100), message("user", "active")]

    async def summarize(prompt):
        calls.append(prompt)
        return "good" if len(calls) == 4 else ""

    for now in (0, 120, 420, 1319, 1320):
        result = asyncio.run(manager.compact_if_needed(
            "cli", history, summarize, seqs=[1, 2], session_key="cli:chat"))
        assert (result is history) == (now < 1320)
    assert len(calls) == 4


@pytest.mark.parametrize("reject_truncated", [True, False])
def test_compaction_disables_thinking_and_handles_truncation(reject_truncated):
    provider = RecordingProvider([LLMResponse(content="partial", finish_reason="length")])
    manager = CompactionManager(CompactionStore(":memory:"), CompactionConfig(
        context_window_tokens=50, keep_recent_tokens=1, reject_truncated=reject_truncated))
    plugin = CompactionPlugin(manager)
    plugin.initialize(PluginContext(MessageBus(), provider, "model", 100))
    history = [message("assistant", "旧" * 100), message("user", "new")]
    seqs = [5, 6]
    turn = TurnHandle(msg=inbound(), session_key="cli:chat", channel="cli",
                      history=history, seqs=seqs, ctx={})
    asyncio.run(plugin.transform_history(turn))
    if reject_truncated:
        asyncio.run(plugin.transform_history(turn))
    assert len(provider.calls) == 1
    assert provider.calls[0][2] == {"thinking_enabled": False}
    assert (manager.latest("cli", session_key="cli:chat") is None) == reject_truncated
    assert seqs == ([5, 6] if reject_truncated else [None, 6])


@pytest.mark.parametrize(("option", "extra"), [
    ({}, {}),
    ({"thinking_enabled": None}, {}),
    ({"thinking_enabled": True}, {"enable_thinking": True}),
    ({"thinking_enabled": False}, {"thinking": {"type": "disabled"}}),
])
def test_provider_thinking_option_merges_with_stream_options(option, extra):
    requests = []

    async def chunks():
        yield SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content="ok", tool_calls=[]), finish_reason="stop")])

    async def create(**kwargs):
        requests.append(kwargs)
        return chunks()

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    provider = LLMProvider(api_key="unused", client=client)
    response = asyncio.run(provider.chat([], [], "model", 10, **option))
    assert response.content == "ok"
    assert requests[0]["extra_body"] == {"stream_options": {"include_usage": True}, **extra}


@pytest.mark.parametrize("enabled", [True, False])
def test_main_wires_independent_switches_and_compaction_defaults(enabled, tmp_path, monkeypatch):
    import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "WORKSPACE", tmp_path)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "provider": "openai", "model": "test", "api_key": "unused",
        "context_dehydration_enabled": enabled, "tool_inline_max_tokens": 777,
        "conversation_isolation_enabled": False,
    }), encoding="utf-8")
    cfg = Config.load(config_path)
    assert cfg.context_projection_enabled is True
    loop, _ = main.build_agent(str(config_path))
    assert loop._context_projection_enabled and not loop._conversation_isolation_enabled
    assert ("read_tool_artifact" in loop.tools._tools) == enabled
    compaction = loop.compaction.config
    assert (compaction.keep_recent_tokens, compaction.summary_max_tokens,
            compaction.min_saving_tokens) == ((10_000, 2048, 4000) if enabled else (20_000, 8192, 0))
    if enabled:
        assert loop._dehydrator.config == replace(DehydrationConfig(), tool_inline_max_tokens=777)


@pytest.mark.parametrize(("key", "value"), [
    ("context_projection_enabled", 1),
    ("context_dehydration_enabled", "false"),
    ("conversation_isolation_enabled", None),
    ("dehydration_high_watermark_tokens", 0),
    ("dehydration_low_target_tokens", 1.1),
    ("dehydration_hot_turns", -4),
    ("dehydration_hot_max_tokens", False),
    ("dehydration_single_msg_cap_tokens", "4000"),
    ("tool_inline_max_tokens", 0),
    ("compaction_min_saving_tokens", -1),
])
def test_config_validates_stage_one_fields(key, value, tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"provider": "test", "model": "test", key: value}),
                           encoding="utf-8")
    with pytest.raises(ValueError, match=rf"config\.{key}"):
        Config.load(config_path)
