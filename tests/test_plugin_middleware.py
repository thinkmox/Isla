"""Exercise plugin middleware through the loop and message bus."""

import asyncio
import logging
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest

from agent.expression_delivery import STATUS_DELIVERED, STATUS_GENERATED
from agent.loop import AgentLoop, current_turn_scope
from agent.outbound import OutboundMessage
from agent.plugins import Plugin, ToolCallContext
from agent.provider import LLMResponse, ToolCall
from agent.tools.base import Tool
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus


class ScriptedProvider:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    async def chat(self, *, messages, **kwargs):
        self.requests.append([dict(message) for message in messages])
        return next(self.responses, LLMResponse("provider reply"))


class EchoTool(Tool):
    name = "echo"
    description = "Echo text"
    parameters = {"type": "object", "properties": {"text": {"type": "string"}}}

    def __init__(self):
        self.inputs = []

    async def execute(self, text):
        self.inputs.append(text)
        return f"echo: {text}"


def _loop(provider, *plugins, bus=None, tools=None, **kwargs):
    loop = AgentLoop(
        bus=bus if bus is not None else MessageBus(), provider=provider,
        tools=tools if tools is not None else ToolRegistry(), **kwargs,
    )
    for plugin in plugins:
        loop.register_plugin(plugin)
    return loop


def _inbound():
    return InboundMessage(channel="cli", sender="user", chat_id="chat", content="original")


def _warnings(caplog):
    return [record.getMessage() for record in caplog.records
            if record.name == "agent.plugins.loader" and record.levelno == logging.WARNING]


def test_inbound_rewrites_chain_and_survive_plugin_error(caplog):
    events = []

    class Rewrite(Plugin):
        name = "rewrite"

        def initialize(self, ctx):
            events.append("initialized")

        async def on_inbound(self, msg):
            events.append(msg.content)
            return replace(msg, channel="web", chat_id="new-chat", content="first")

    class BrokenInbound(Plugin):
        name = "broken-inbound"

        async def on_inbound(self, msg):
            events.append((self.name, msg.content))
            raise RuntimeError("inbound failure")

    class FinishRewrite(Plugin):
        name = "finish-rewrite"

        async def on_inbound(self, msg):
            events.append((self.name, msg.content))
            return replace(msg, content="second", metadata=None)

        async def before_turn(self, turn):
            events.append((turn.msg.content, turn.msg.metadata, current_turn_scope()))

    provider = ScriptedProvider()
    loop = _loop(provider, Rewrite(), BrokenInbound(), FinishRewrite())
    response = asyncio.run(loop.handle_message(_inbound()))

    assert events == [
        "initialized", "original", ("broken-inbound", "first"),
        ("finish-rewrite", "first"), ("second", {}, ("web", "new-chat")),
    ]
    assert provider.requests == [[{"role": "user", "content": "second"}]]
    assert response.channel == loop.current_channel == "web"
    assert loop.current_chat_id == "new-chat"
    assert current_turn_scope() is None
    assert any("broken-inbound on_inbound" in message for message in _warnings(caplog))


def test_inbound_short_circuit_still_runs_outbound_middleware():
    calls = []
    original = _inbound()

    class Stop(Plugin):
        name = "stop"

        async def on_inbound(self, msg):
            return OutboundMessage(channel=msg.channel, text="handled by plugin")

    class Observe(Plugin):
        name = "observe"

        async def on_inbound(self, msg):
            calls.append("inbound")

        async def before_turn(self, turn):
            calls.append("turn")

        async def before_outbound(self, response, msg):
            calls.append((response.text, msg is original))
            return replace(response, text="final short-circuit reply")

    provider = ScriptedProvider()
    loop = _loop(provider, Stop(), Observe())
    response = asyncio.run(loop.handle_message(original))

    assert calls == [("handled by plugin", True)]
    assert response.text == "final short-circuit reply"
    assert provider.requests == []
    assert loop.current_channel == ""


def test_outbound_rewrites_chain_and_survive_plugin_error(caplog):
    observed = []

    class First(Plugin):
        name = "first"

        async def on_inbound(self, msg):
            return replace(msg, content="rewritten input")

        async def before_outbound(self, response, msg):
            observed.append((response.text, msg.content, current_turn_scope()))
            return replace(response, text="first rewrite")

    class BrokenOutbound(Plugin):
        name = "broken-outbound"

        async def before_outbound(self, response, msg):
            raise RuntimeError("outbound failure")

    class Last(Plugin):
        name = "last"

        async def before_outbound(self, response, msg):
            return replace(response, text=response.text + " then last rewrite")

    loop = _loop(ScriptedProvider(), First(), BrokenOutbound(), Last())
    response = asyncio.run(loop.handle_message(_inbound()))

    assert observed == [("provider reply", "rewritten input", ("cli", "chat"))]
    assert response.text == "first rewrite then last rewrite"
    assert any("broken-outbound before_outbound" in message for message in _warnings(caplog))


@pytest.mark.parametrize("replacement", ["replacement", "", None])
def test_tool_rewrites_arguments_and_postprocesses_result(replacement, caplog, monkeypatch):
    observed = []
    tool = EchoTool()
    tools = ToolRegistry()
    tools.register(tool)

    class RewriteTool(Plugin):
        name = "rewrite-tool"

        async def before_turn(self, turn):
            turn.scratch["marker"] = "start"

        async def before_tool_call(self, call: ToolCallContext):
            observed.append((call.name, call.tool_call_id, call.session_key,
                             call.channel, call.programmatic, call.turn.scratch["marker"]))
            call.turn.scratch["arguments"] = call.arguments["text"]
            call.arguments["text"] = "rewritten"

        async def after_tool_call(self, call: ToolCallContext):
            observed.append((call.result, call.turn.scratch["arguments"]))
            call.result = replacement

    class BrokenToolHooks(Plugin):
        name = "broken-tool-hooks"

        async def before_tool_call(self, call):
            observed.append(("separate scratch", dict(call.turn.scratch)))
            raise RuntimeError("before failure")

        async def after_tool_call(self, call):
            raise RuntimeError("after failure")

    provider = ScriptedProvider(LLMResponse(
        None, [ToolCall("call-1", "echo", {"text": "input"})],
    ))
    loop = _loop(provider, BrokenToolHooks(), RewriteTool(), tools=tools)
    format_result = Mock(return_value="formatted result")
    monkeypatch.setattr(loop, "_tool_result_for_history", format_result)
    message = replace(_inbound(), metadata={"programmatic": True})
    response = asyncio.run(loop.handle_message(message))

    assert response.text == "provider reply"
    assert tool.inputs == ["rewritten"]
    format_result.assert_called_once_with("echo", {"text": "rewritten"}, "echo: rewritten")
    assert observed == [
        ("separate scratch", {}), ("echo", "call-1", "cli:chat", "cli", True, "start"),
        ("formatted result", "input"),
    ]
    assert provider.requests[1][-1] == {
        "role": "tool", "tool_call_id": "call-1",
        "content": "formatted result" if replacement is None else replacement,
    }
    for hook in ("before_tool_call", "after_tool_call"):
        assert any(f"broken-tool-hooks {hook}" in message for message in _warnings(caplog))


@pytest.mark.parametrize("blocked_result", ["blocked", ""])
def test_tool_block_skips_execution_and_remaining_before_hooks(blocked_result, monkeypatch):
    calls = []

    class Block(Plugin):
        name = "block"

        async def before_tool_call(self, call):
            call.blocked_result = blocked_result

        async def after_tool_call(self, call):
            calls.append((self.name, call.result))
            call.result = f"blocked result: {call.result}"

    class Observe(Plugin):
        name = "observe"

        async def before_tool_call(self, call):
            calls.append("before")

        async def after_tool_call(self, call):
            calls.append((self.name, call.result))

    provider = ScriptedProvider(LLMResponse(
        None, [ToolCall("call-1", "echo", {"text": "input"})],
    ))
    loop = _loop(provider, Block(), Observe())
    execute = Mock()
    format_result = Mock()
    monkeypatch.setattr(loop.tools, "execute", execute)
    monkeypatch.setattr(loop, "_tool_result_for_history", format_result)
    asyncio.run(loop.handle_message(_inbound()))

    execute.assert_not_called()
    format_result.assert_not_called()
    final_result = f"blocked result: {blocked_result}"
    assert calls == [("block", blocked_result), ("observe", final_result)]
    assert provider.requests[1][-1]["content"] == final_result


def test_tool_guards_run_before_middleware(monkeypatch):
    observed = []

    class Observe(Plugin):
        name = "observe"

        async def before_tool_call(self, call):
            observed.append(("before", call.tool_call_id))

        async def after_tool_call(self, call):
            observed.append(("after", call.tool_call_id))

    calls = [ToolCall(f"call-{index}", "echo", {"text": "repeat"}) for index in range(3)]
    calls.append(ToolCall("settle", "inbox", {"action": "settle"}))
    provider = ScriptedProvider(LLMResponse(None, calls))
    loop = _loop(provider, Observe())
    execute = AsyncMock(return_value="executed")
    monkeypatch.setattr(loop.tools, "execute", execute)
    asyncio.run(loop.handle_message(replace(_inbound(), metadata={"programmatic": True})))

    assert execute.await_count == 2
    assert observed == [
        ("before", "call-0"), ("after", "call-0"),
        ("before", "call-1"), ("after", "call-1"),
    ]
    results = {message["tool_call_id"]: message["content"]
               for message in provider.requests[1] if message["role"] == "tool"}
    assert results["call-2"].startswith("tool_loop_guard:")
    assert results["settle"].startswith("主动任务只能读取信箱")


@pytest.mark.parametrize("with_coordinator", [False, True])
def test_bus_delivery_receipts_reach_plugins_in_order(with_coordinator, caplog):
    received = []

    class BrokenReceipt(Plugin):
        name = "broken-receipt"

        async def on_delivery_receipt(self, expression_id, status):
            received.append((self.name, expression_id, status))
            raise RuntimeError("receipt failure")

    class Observe(Plugin):
        name = "observe"

        async def on_delivery_receipt(self, expression_id, status):
            received.append((self.name, expression_id, status))

    bus = MessageBus()
    coordinator = Mock() if with_coordinator else None
    _loop(ScriptedProvider(), BrokenReceipt(), Observe(), bus=bus,
          settlement_coordinator=coordinator)

    async def emit_receipts():
        await bus.emit_delivery_receipt("expression-1", STATUS_GENERATED)
        await bus.emit_delivery_receipt("expression-1", STATUS_DELIVERED)

    asyncio.run(emit_receipts())

    assert received == [
        ("broken-receipt", "expression-1", STATUS_GENERATED),
        ("observe", "expression-1", STATUS_GENERATED),
        ("broken-receipt", "expression-1", STATUS_DELIVERED),
        ("observe", "expression-1", STATUS_DELIVERED),
    ]
    assert sum("broken-receipt on_delivery_receipt" in message for message in _warnings(caplog)) == 2
