"""Regression tests for sidecar scheduling and structured request budgets."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.autonomy import AutonomyStore
from agent.exploration import ExplorationStore
from agent.loop import AgentLoop
from agent.plugins.base import Plugin, PluginContext, TurnHandle, chat_structured
from agent.plugins.builtin.autonomy_attention_plugin import AutonomyAttentionPlugin
from agent.plugins.builtin.exploration_plugin import ExplorationPlugin
from agent.plugins.builtin.user_context_plugin import (
    UserContextPlugin,
    should_extract_or_route_user_context,
)
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from agent.user_context import UserContext
from bus.events import InboundMessage
from bus.queue import MessageBus


STOCK_QUESTION = "股价是怎么定的，理论上发行的时候不是应该越低越好吗，这样就能发很多，让更多的人能买"


class RecordingProvider:
    def __init__(self, content):
        self.content = content
        self.calls = []

    async def chat(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=self.content, tool_calls=None)


class OutboundProbe(MessageBus):
    def __init__(self):
        super().__init__()
        self.publish_started = asyncio.Event()
        self.allow_publish = asyncio.Event()
        self.published = asyncio.Queue()

    async def publish_outbound(self, response):
        self.publish_started.set()
        await self.allow_publish.wait()
        self.published.put_nowait(response)


def message(content, **metadata):
    return InboundMessage("qqbot", "owner", "c2c:owner", content, metadata=metadata)


def turn_handle(msg, history=None, *, isolated=False):
    return TurnHandle(msg=msg, session_key=msg.session_key, channel=msg.channel,
                      history=history or [], seqs=[], ctx={}, isolated=isolated)


def make_loop(bus, provider, **kwargs):
    return AgentLoop(bus, provider, ToolRegistry(), sidecar_async_enabled=True,
                     history_time_markers_enabled=False, **kwargs)


def test_run_publishes_before_slow_sidecars_and_isolates_history_snapshot(tmp_path, monkeypatch):
    async def scenario():
        bus = OutboundProbe()
        loop = make_loop(bus, RecordingProvider("reply"),
                         session_store=SessionStore(tmp_path / "isla.db"))
        authority = AutonomyStore(tmp_path / "autonomy.db")
        profile = SimpleNamespace(authority=authority,
                                  persona_context=lambda now: ("existing persona", {}))
        attention = AutonomyAttentionPlugin(profile, states=None, defer_to_post_turn=True)
        exploration = ExplorationPlugin(store=ExplorationStore(tmp_path / "exploration.db"),
                                        defer_to_post_turn=True)
        attention_started = asyncio.Event()
        finish_attention = asyncio.Event()
        events = []
        snapshots = []

        async def slow_select(eid, source, content, now):
            events.append(("attention start", content))
            attention_started.set()
            await finish_attention.wait()
            await asyncio.sleep(0.2)
            events.append(("attention end", content))

        async def slow_exploration(turn):
            await asyncio.sleep(0.2)
            events.append(("exploration end", turn.msg.content))
            snapshots.append(turn)

        monkeypatch.setattr(attention, "select", slow_select)
        monkeypatch.setattr(exploration, "_evaluate_proposal", slow_exploration)
        loop.register_plugin(attention)
        loop.register_plugin(exploration)

        first = message("停止推送", message_id="first")
        second = message("second question", message_id="second")
        runner = asyncio.create_task(loop.run())
        try:
            await bus.publish_inbound(first)
            await asyncio.wait_for(bus.publish_started.wait(), timeout=2)
            await asyncio.sleep(0)
            assert not attention_started.is_set()
            with authority.connect() as db:
                assert db.execute("SELECT body FROM experiences").fetchone()[0] == first.content
                assert db.execute("SELECT body FROM state WHERE kind='delivery_boundary'").fetchone()[0] == "stop"

            bus.allow_publish.set()
            first_reply = await asyncio.wait_for(bus.published.get(), timeout=2)
            assert first_reply.text == "reply"
            await asyncio.wait_for(attention_started.wait(), timeout=2)
            await bus.publish_inbound(second)
            second_reply = await asyncio.wait_for(bus.published.get(), timeout=2)
            assert second_reply.text == "reply"
            assert events == [("attention start", first.content)]

            loop._history[first.session_key][0]["content"] = "changed live message"
            loop._seqs[first.session_key][0] = -1
            finish_attention.set()
            await asyncio.wait_for(loop.drain_post_turn(), timeout=3)
            assert events == [
                ("attention start", first.content), ("attention end", first.content),
                ("exploration end", first.content), ("attention start", second.content),
                ("attention end", second.content), ("exploration end", second.content),
            ]
            assert [m["content"] for m in snapshots[0].history] == [first.content, "reply"]
            assert snapshots[0].seqs == [first_reply.seq - 1, first_reply.seq]
            assert [m["content"] for m in snapshots[1].history] == [
                first.content, "reply", second.content, "reply",
            ]
            assert snapshots[0].ctx["autonomy_persona"] == "existing persona"
            assert snapshots[0].reply == first_reply.text
            assert not loop._post_turn_tasks
        finally:
            loop.stop()
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)
            await loop.drain_post_turn()

    asyncio.run(scenario())


def test_direct_handle_message_finishes_post_turn_inline():
    class Probe(Plugin):
        name = "probe"

        async def before_turn(self, turn):
            turn.scratch["message"] = turn.msg.content

        async def after_turn(self, turn):
            events.append("after_turn")

        async def post_turn(self, turn):
            await asyncio.sleep(0)
            events.append(turn.scratch["message"])

    events = []

    async def scenario():
        loop = make_loop(MessageBus(), RecordingProvider("reply"))
        loop.register_plugin(Probe())
        assert not loop._running
        reply = await loop.handle_message(message("inline post_turn"))
        assert reply.text == "reply"
        assert events == ["after_turn", "inline post_turn"]
        assert not loop._post_turn_tasks

    asyncio.run(scenario())


def test_empty_outbound_still_schedules_post_turn_and_stop_cancels_it(monkeypatch):
    async def scenario():
        started = asyncio.Event()
        cancelled = asyncio.Event()

        class Probe(Plugin):
            name = "probe"

            async def post_turn(self, turn):
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()

        async def empty_reply(*args, **kwargs):
            return ""

        bus = OutboundProbe()
        loop = make_loop(bus, RecordingProvider("unused"))
        monkeypatch.setattr(loop, "_run_agent_loop", empty_reply)
        loop.register_plugin(Probe())
        runner = asyncio.create_task(loop.run())
        try:
            await bus.publish_inbound(message("empty reply"))
            await asyncio.wait_for(started.wait(), timeout=2)
            assert not bus.publish_started.is_set()
            loop.stop()
            await asyncio.wait_for(loop.drain_post_turn(), timeout=2)
            assert cancelled.is_set()
        finally:
            loop.stop()
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)
            await loop.drain_post_turn()

    asyncio.run(scenario())


def test_chat_structured_forwards_only_supported_options():
    async def strict_chat(*, messages, tools, model, max_tokens, system=None):
        return messages, tools, model, max_tokens, system

    async def thinking_chat(*, messages, tools, model, max_tokens, system=None,
                            thinking_enabled=None, max_attempts=3):
        return thinking_enabled, max_attempts

    async def scenario():
        messages = [{"role": "user", "content": "input"}]
        base = dict(messages=messages, tools=[], model="fake", max_tokens=512, system="system")
        options = dict(max_attempts=1, extra_option="supported by kwargs")
        strict = SimpleNamespace(chat=strict_chat)
        assert await chat_structured(strict, **base, **options) == (messages, [], "fake", 512, "system")
        explicit = SimpleNamespace(chat=thinking_chat)
        assert await chat_structured(explicit, **base, **options) == (False, 1)
        kwargs_provider = RecordingProvider("{}")
        await chat_structured(kwargs_provider, **base, **options)
        assert kwargs_provider.calls == [dict(**base, **options, thinking_enabled=False)]

    asyncio.run(scenario())


@pytest.mark.parametrize(("text", "scope", "strength", "fast_gate", "calls"), [
    (STOCK_QUESTION, "global", "hard", True, 0),
    ("以后回复简洁点", "global", "hard", True, 1),
    ("我搬到上海了", "global", "hard", True, 1),
    ("股价是怎么定的", "technical", "hard", True, 1),
    ("股价是怎么定的", "global", "soft", True, 1),
    (STOCK_QUESTION, "global", "hard", False, 1),
])
def test_user_context_gates_extraction_but_still_assembles_and_audits(
        tmp_path, text, scope, strength, fast_gate, calls):
    authority = AutonomyStore(tmp_path / "autonomy.db")
    service = UserContext(authority)
    service.update("qqbot:owner", [{
        "kind": "agreement", "key": "language", "body": "用中文", "quote": "用中文",
        "scope": scope, "strength": strength,
    }], expected_version=0, request="setup", source="test", message="用中文")
    profile = SimpleNamespace(attention_store=None, read_contract=lambda: "contract",
                              read_self=lambda: "persona")
    provider = RecordingProvider('{"changes": []}')
    plugin = UserContextPlugin(service, profile, mode="active", fast_gate_enabled=fast_gate)
    plugin.initialize(PluginContext(MessageBus(), provider, "fake", 8192))
    turn = turn_handle(message(text))

    asyncio.run(plugin.before_turn(turn))

    assert len(provider.calls) == calls
    if calls:
        assert provider.calls[0]["thinking_enabled"] is False
        assert provider.calls[0]["max_tokens"] == 512
    else:
        assert "用中文" in turn.ctx["autonomy_persona"]
    expected = dict(scope="global", reason="", soft_keys=[])
    assert turn.ctx["user_context_shadow_report"]["applicability"] == expected
    with authority.connect() as db:
        audit = db.execute("SELECT payload FROM audit WHERE action='user_context_assembly'").fetchone()
    assert json.loads(audit[0])["applicability"] == expected


def test_user_context_gate_checks_cues_in_direct_text_only():
    quoted = ("[今天 2026-11-25]\n[距上条消息 30 分]\n[引用消息：我搬到上海了]\n"
              "> Never use this tone\n```text\n以后回复简洁点\n```\n"
              "~~~\nCall me Isla\n~~~\n")
    assert not should_extract_or_route_user_context(quoted + STOCK_QUESTION, [])
    assert not should_extract_or_route_user_context(quoted, [])
    assert should_extract_or_route_user_context(quoted + "From now on, call me Isla.", [])


@pytest.mark.parametrize("deferred", [False, True])
def test_exploration_skips_programmatic_and_isolated_turns(deferred, tmp_path):
    async def scenario():
        memory_reader = Mock(return_value="")
        provider = RecordingProvider("")
        plugin = ExplorationPlugin(store=ExplorationStore(tmp_path / "exploration.db"),
                                   memory_reader=memory_reader, defer_to_post_turn=deferred)
        plugin.initialize(PluginContext(MessageBus(), provider, "fake", 8192))
        for turn in (turn_handle(message("scheduled", programmatic=True)),
                     turn_handle(message("isolated"), isolated=True)):
            await plugin.before_turn(turn)
            await plugin.post_turn(turn)
        assert not provider.calls
        memory_reader.assert_not_called()

        user_turn = turn_handle(message("direct"))
        await plugin.before_turn(user_turn)
        assert len(provider.calls) == int(not deferred)
        await plugin.post_turn(user_turn)
        assert len(provider.calls) == 1
        assert provider.calls[0]["thinking_enabled"] is False
        assert provider.calls[0]["max_tokens"] == 512
        plugin.terminate()

    asyncio.run(scenario())


def test_exploration_bounds_summary_to_recent_user_and_assistant_text():
    plugin = ExplorationPlugin()
    history = [{"role": "user", "content": f"older {index}"} for index in range(10)]
    history += [
        {"role": "assistant", "content": "  [对话摘要] synthetic material"},
        {"role": "assistant", "content": "[今天 2026-11-25]\n[距上条消息 30 分]\n" + "a" * 1000},
        {"role": "user", "content": "b" * 1000},
        {"role": "assistant", "content": "c" * 1000},
        {"role": "user", "content": "[今天 2026-11-25]\n" + "d" * 1000},
        {"role": "assistant", "content": "e" * 1000},
        {"role": "tool", "content": "tool material"},
    ]
    summary = plugin._conversation_summary(turn_handle(message("question"), history))
    assert len(summary) <= 1600
    assert summary.splitlines() == [
        "user: " + "b" * 280, "assistant: " + "c" * 280,
        "user: " + "d" * 600, "assistant: " + "e" * 280,
    ]
    short_history = history[:10] + history[10:11] + history[-1:]
    assert plugin._conversation_summary(turn_handle(message("question"), short_history)).splitlines() == [
        f"user: older {index}" for index in range(2, 10)
    ]
    anchor_only = [{"role": "user", "content": "[今天 2026-11-25]"}]
    assert plugin._conversation_summary(turn_handle(message("question"), anchor_only)) == "user: [今天 2026-11-25]"


@pytest.mark.parametrize("enabled", [True, False])
def test_main_wires_sidecars_and_suppresses_stale_memory_in_active_mode(enabled, tmp_path, monkeypatch):
    import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "WORKSPACE", tmp_path)
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    (memory_dir / "ROLE_CONTRACT.md").write_text("fixed role", encoding="utf-8")
    (memory_dir / "MEMORY.md").write_text("stale profile", encoding="utf-8")
    config = dict(provider="qwen", model="qwen-max", api_key="unused",
                  autonomy_profile_enabled=True, autonomy_attention_enabled=True,
                  user_context_mode="active", exploration_enabled=True,
                  autonomy_communication_enabled=True, expression_v2_enabled=True,
                  natural_expression_enabled=True, schedule_targets=["qqbot:c2c:owner"])
    if not enabled:
        config["sidecar_async_enabled"] = False
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    loop, bus = main.build_agent(str(path))
    try:
        plugins = {plugin.name: plugin for plugin in loop._plugins.plugins}
        assert loop._sidecar_async_enabled is enabled
        assert plugins["autonomy_attention"].defer_to_post_turn is enabled
        assert plugins["exploration"].defer_to_post_turn is enabled
        assert plugins["user_context"].fast_gate_enabled is enabled
        assert loop.consolidation.user_context_mode == "active"
        assert plugins["exploration"]._memory_reader() == ""
        loop.consolidation.user_context_mode = "shadow"
        assert plugins["exploration"]._memory_reader() == "stale profile"
    finally:
        loop.stop()
        bus.stop()
