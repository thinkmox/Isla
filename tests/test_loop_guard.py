"""night15-loopguard：工具环路熔断（同参重复 ≥3 deny）。

全离线：假 provider 脚本化工具调用序列 + 假工具记录副作用次数。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agent.loop import AgentLoop
from agent.tools.base import Tool
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

DENY_MARKER = "tool_loop_guard: 同参数重复调用已熔断"


class CountingTool(Tool):
    """记录 execute 次数的假工具（副作用 = 计数增长）。"""

    def __init__(self, name: str = "echo") -> None:
        self._name = name
        self.calls: list[dict] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "计数假工具"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs) -> str:
        self.calls.append(kwargs)
        return f"{self._name} ok #{len(self.calls)}"


class ScriptedProvider:
    """按脚本逐轮返回：每项是 (tool_name, arguments) 列表或 None（纯正文）。"""

    def __init__(self, script: list) -> None:
        self.script = script
        self.calls = 0
        self.request_messages: list[list[dict]] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls += 1
        self.request_messages.append([dict(m) for m in messages])
        step = self.script[min(self.calls, len(self.script)) - 1]
        if step is None:
            return SimpleNamespace(tool_calls=None, content="最终回复")
        tool_calls = [
            SimpleNamespace(id=f"t{self.calls}-{i}", name=name, arguments=args)
            for i, (name, args) in enumerate(step)
        ]
        return SimpleNamespace(tool_calls=tool_calls, content="")


def _build_loop(provider, tools) -> AgentLoop:
    return AgentLoop(bus=MessageBus(), provider=provider, tools=tools)


def _msg(content: str, programmatic: bool = False) -> InboundMessage:
    metadata = {"programmatic": True} if programmatic else None
    return InboundMessage(
        channel="cli", sender="u", chat_id="c", content=content,
        metadata=metadata,
    )


def _tool_message_texts(provider, round_index: int) -> list[str]:
    """取第 round_index 次 provider 请求里的 role=tool 消息文本。"""
    return [
        m["content"] for m in provider.request_messages[round_index]
        if m.get("role") == "tool"
    ]


def test_same_args_third_call_denied_first_two_execute():
    """同参第 1/2 次真执行（副作用可见），第 3 次熔断（错误串回模型）。"""
    tool = CountingTool()
    provider = ScriptedProvider([
        [("echo", {"q": "x"})], [("echo", {"q": "x"})],
        [("echo", {"q": "x"})], None,
    ])
    loop = _build_loop(provider, _registry(tool))

    reply = asyncio.run(loop.handle_message(_msg("刷")))

    assert len(tool.calls) == 2  # 第 1/2 次执行，第 3 次被熔断
    # 熔断错误串作为 tool 结果回给模型（模型随后收尾）
    final_tools = _tool_message_texts(provider, 3)
    assert any(DENY_MARKER in t and "echo 第 3 次" in t for t in final_tools)
    assert reply.text == "最终回复"


def _registry(*tools: Tool) -> ToolRegistry:
    reg = ToolRegistry()
    for t in tools:
        reg.register(t)
    return reg


def test_different_args_or_tools_not_tripped():
    """不同参数/不同工具不误伤：各键独立计数。"""
    tool_a = CountingTool("echo")
    tool_b = CountingTool("other")
    provider = ScriptedProvider([
        [("echo", {"q": "a"})],
        [("echo", {"q": "b"})],   # 不同参数：另一键
        [("other", {"q": "a"})],  # 不同工具：又一键
        [("echo", {"q": "a"})],   # 同键第 2 次：仍执行
        None,
    ])
    loop = _build_loop(provider, _registry(tool_a, tool_b))
    reply = asyncio.run(loop.handle_message(_msg("刷")))
    assert len(tool_a.calls) == 3  # a 同键 2 次 + b 键 1 次
    assert len(tool_b.calls) == 1
    assert reply.text == "最终回复"
    for msgs in provider.request_messages:
        for m in msgs:
            if m.get("role") == "tool":
                assert DENY_MARKER not in m["content"]


def test_cross_turn_counter_reset():
    """跨回合计数重置：第二回合同键第 1/2 次仍真执行。"""
    tool = CountingTool()
    provider = ScriptedProvider([
        [("echo", {"q": "x"})], [("echo", {"q": "x"})], None,  # 回合 1
        [("echo", {"q": "x"})], [("echo", {"q": "x"})], None,  # 回合 2
    ])
    loop = _build_loop(provider, _registry(tool))
    asyncio.run(loop.handle_message(_msg("第一回合")))
    asyncio.run(loop.handle_message(_msg("第二回合")))
    assert len(tool.calls) == 4  # 两个回合各真执行 2 次
    # 第二回合请求中不得出现熔断错误串
    for msgs in provider.request_messages[3:]:
        for m in msgs:
            if m.get("role") == "tool":
                assert DENY_MARKER not in m["content"]


def test_programmatic_turn_guarded():
    """programmatic 回合同样生效：第 3 次同参调用被熔断。"""
    tool = CountingTool()
    provider = ScriptedProvider([
        [("echo", {"q": "x"})], [("echo", {"q": "x"})],
        [("echo", {"q": "x"})], None,
    ])
    loop = _build_loop(provider, _registry(tool))
    reply = asyncio.run(loop.handle_message(_msg("播报", programmatic=True)))
    assert len(tool.calls) == 2
    assert reply.text == "最终回复"


def test_normal_mixed_tool_path_unaffected():
    """正常混合多轮工具调用零影响：无熔断、全部执行。"""
    tool_a = CountingTool("echo")
    tool_b = CountingTool("other")
    provider = ScriptedProvider([
        [("echo", {"q": 1})],
        [("other", {}), ("echo", {"q": 2})],
        [("echo", {"q": 3})],
        None,
    ])
    loop = _build_loop(provider, _registry(tool_a, tool_b))
    reply = asyncio.run(loop.handle_message(_msg("干活")))
    assert len(tool_a.calls) == 3
    assert len(tool_b.calls) == 1
    assert reply.text == "最终回复"
    # 每条 tool 消息都是真执行结果（无熔断串）
    for msgs in provider.request_messages:
        for m in msgs:
            if m.get("role") == "tool":
                assert DENY_MARKER not in m["content"]


def test_further_repeats_report_increasing_count():
    """熔断后模型若继续同参调用：第 4 次报第 4 次，仍不执行。"""
    tool = CountingTool()
    provider = ScriptedProvider([
        [("echo", {"q": "x"})], [("echo", {"q": "x"})],
        [("echo", {"q": "x"})], [("echo", {"q": "x"})], None,
    ])
    loop = _build_loop(provider, _registry(tool))
    asyncio.run(loop.handle_message(_msg("刷")))
    assert len(tool.calls) == 2  # 副作用恒为 2，后续全被拦
    fourth = _tool_message_texts(provider, 4)
    assert any("echo 第 4 次" in t for t in fourth)
