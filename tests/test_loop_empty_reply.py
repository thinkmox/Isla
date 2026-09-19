"""修复回归：loop 空 assistant 回复归一化（防历史毒消息）。

2026-09-19 服务器实测：模型返回空回复（无 content 且无 tool_calls）时，
{"role": "assistant", "content": None} 进入会话历史，该会话后续每轮
请求都被 provider 以 400「Invalid assistant message: content or
tool_calls must be set」拒绝。修复：空回复（None/空串/纯空白）一律以
占位文本「（无响应）」进历史。全部离线（ScriptedProvider 记录收到的
messages，不触网）。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agent.loop import AgentLoop
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus


class ScriptedProvider:
    """第一次返回空回复（content=_empty），之后正常；记录每轮收到的
    messages 供断言（provider 视角 = 真实发给 API 的内容）。"""

    streams_deltas = False

    def __init__(self, empty) -> None:
        self.empty = empty
        self.calls: list[list[dict]] = []
        self._n = 0

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls.append([dict(m) for m in messages])
        self._n += 1
        if self._n == 1:
            return SimpleNamespace(tool_calls=None, content=self.empty)
        return SimpleNamespace(tool_calls=None, content="回复正常")


def _run(provider, first_text, second_text):
    async def flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        r1 = await loop.handle_message(InboundMessage(
            channel="cli", sender="u", chat_id="c", content=first_text))
        r2 = await loop.handle_message(InboundMessage(
            channel="cli", sender="u", chat_id="c", content=second_text))
        bus.stop()
        return r1, r2, provider.calls

    return asyncio.run(flow())


def test_none_content_reply_normalized_to_placeholder():
    provider = ScriptedProvider(None)
    r1, r2, calls = _run(provider, "第一条", "第二条")
    assert r1.text == "（无响应）"
    # 修复前：第二轮把 None 助手消息发给 provider 必被 400，回复异常
    assert r2.text == "回复正常"
    assistant = [m for m in calls[1] if m["role"] == "assistant"]
    assert assistant and all(
        isinstance(m["content"], str) and m["content"] for m in assistant)
    assert assistant[0]["content"] == "（无响应）"


def test_empty_and_whitespace_reply_normalized():
    for empty in ("", "   "):
        provider = ScriptedProvider(empty)
        r1, r2, calls = _run(provider, "a", "b")
        assert r1.text == "（无响应）"
        assert r2.text == "回复正常"
        assistant = [m for m in calls[1] if m["role"] == "assistant"]
        assert all(m["content"] == "（无响应）" for m in assistant)
