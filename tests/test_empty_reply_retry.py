"""night11 r11-empty-retry-fallback：loop 空回复主动重试。

空响应（无 tool_calls 且 content 非非空字符串）时，追加修复 user 消息
同迭代内重试恰好一次；重试成功 → 回复正常文本、第二次调用 messages 含
修复 user 消息（逐字符比对）；重试仍空 → 走「（无响应）」占位归一化
（96e12a0 语义保持，历史无 None）。全部离线（ScriptedProvider）。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agent.loop import AgentLoop, _EMPTY_REPLY_REPAIR_PROMPT
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

_REPAIR = "你刚才没有给出正式回复或工具调用。请继续：直接回复用户。"


class ScriptedProvider:
    """按脚本逐项弹出回复；记录每轮收到的 messages。"""

    streams_deltas = False

    def __init__(self, script) -> None:
        self.script = list(script)
        self.calls: list[list[dict]] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls.append([dict(m) for m in messages])
        return SimpleNamespace(tool_calls=None, content=self.script.pop(0))


def _run(provider, text="第一条"):
    async def flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        reply = await loop.handle_message(InboundMessage(
            channel="cli", sender="u", chat_id="c", content=text))
        bus.stop()
        return reply, loop

    return asyncio.run(flow())


def test_empty_reply_repaired_once_then_normal():
    provider = ScriptedProvider([None, "回复正常"])
    reply, _loop = _run(provider)

    assert reply.text == "回复正常"
    assert len(provider.calls) == 2  # 空回复 → 重试恰好一次
    # 第二轮 messages 含修复 user 消息（逐字符比对）
    assert provider.calls[1] == [
        {"role": "user", "content": "第一条"},
        {"role": "user", "content": _REPAIR},
    ]
    assert _EMPTY_REPLY_REPAIR_PROMPT == _REPAIR
    # 历史无 None：assistant 回复正常文本
    history = _loop._history["cli:c"]
    assert history[-1] == {"role": "assistant", "content": "回复正常"}
    assert all(m["content"] is not None for m in history)


def test_empty_reply_still_empty_normalized():
    provider = ScriptedProvider(["", "   "])  # 首次空串、重试纯空白
    reply, loop = _run(provider)

    assert reply.text == "（无响应）"
    assert len(provider.calls) == 2  # 重试恰好一次，不无限重试
    assistant = [m for m in loop._history["cli:c"] if m["role"] == "assistant"]
    assert assistant == [{"role": "assistant", "content": "（无响应）"}]


def test_whitespace_and_none_normalized_placeholder():
    provider = ScriptedProvider([None, None])
    reply, loop = _run(provider)

    assert reply.text == "（无响应）"
    assistant = [m for m in loop._history["cli:c"] if m["role"] == "assistant"]
    assert assistant[0]["content"] == "（无响应）"
