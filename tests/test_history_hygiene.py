"""night11 r11-history-hygiene：历史发送前终闸归一 + 会话 LRU 上限。

终闸：预置脏历史（assistant content=None/空白、user content=None、
tool content 非 str）→ provider 收到的 messages 全部合法（content
为 str，或 assistant 带 tool_calls）。LRU：插入 129 个会话后最旧被
淘汰出 _history，再访问能从 tmp SessionStore 恢复且回复正常；不足
上限不淘汰。全部离线（CapturingProvider + tmp 事件库）。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agent.loop import (
    _EMPTY_REPLY_PLACEHOLDER,
    _MAX_TRACKED_SESSIONS,
    _repair_tool_pairing,
    AgentLoop,
)
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus


class CapturingProvider:
    """恒返回「收到」；记录每轮收到的 messages。"""

    streams_deltas = False

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls.append([dict(m) for m in messages])
        return SimpleNamespace(tool_calls=None, content="收到")


def test_dirty_history_sanitized_before_provider():
    async def flow():
        bus = MessageBus()
        provider = CapturingProvider()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        loop._history["cli:c"] = [
            {"role": "user", "content": "之前的问题"},
            {"role": "assistant", "content": None},
            {"role": "user", "content": None},
            {"role": "assistant", "content": "   "},
        ]
        reply = await loop.handle_message(InboundMessage(
            channel="cli", sender="u", chat_id="c", content="新消息"))
        bus.stop()
        return provider

    provider = asyncio.run(flow())
    msgs = provider.calls[0]
    # 所有 content 均为 str；assistant 均非空（user 允许清洗为空串）
    assert all(isinstance(m["content"], str) for m in msgs)
    assert all(m["content"] for m in msgs if m["role"] == "assistant")
    assert msgs[1]["content"] == _EMPTY_REPLY_PLACEHOLDER
    assert msgs[2]["content"] == ""
    assert msgs[3]["content"] == _EMPTY_REPLY_PLACEHOLDER


def test_assistant_with_tool_calls_kept_tool_content_fixed():
    async def flow():
        bus = MessageBus()
        provider = CapturingProvider()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        loop._history["cli:c"] = [
            {"role": "user", "content": "查一下"},
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "t1", "type": "function",
                             "function": {"name": "web_fetch",
                                          "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "t1", "content": 123},
        ]
        await loop.handle_message(InboundMessage(
            channel="cli", sender="u", chat_id="c", content="继续"))
        bus.stop()
        return provider

    provider = asyncio.run(flow())
    msgs = provider.calls[0]
    # 有 tool_calls 的 assistant 不清洗（content=None + tool_calls 合法）
    assert msgs[1]["content"] is None and msgs[1]["tool_calls"]
    # tool 的 content 非 str → 置空串
    assert msgs[2]["content"] == ""


def test_lru_evicts_oldest_and_restores_from_store(tmp_path):
    async def flow():
        store = SessionStore(str(tmp_path / "session.db"))
        bus = MessageBus()
        provider = CapturingProvider()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         session_store=store)
        # 每会话独立渠道（_restore_history 按渠道重建事件，独立渠道使
        # 恢复断言只含本会话事件）
        for i in range(_MAX_TRACKED_SESSIONS + 1):  # 129 个会话
            await loop.handle_message(InboundMessage(
                channel=f"ch{i}", sender="u", chat_id="c", content=f"m{i}"))
        assert len(loop._history) == _MAX_TRACKED_SESSIONS  # 上限 128
        assert "ch0:c" not in loop._history                 # 最旧被淘汰
        # 被淘汰会话再发消息：从事件库重建历史且回复正常
        reply = await loop.handle_message(InboundMessage(
            channel="ch0", sender="u", chat_id="c", content="回来了"))
        assert reply.text == "收到"
        hist = loop._history["ch0:c"]
        assert hist[0]["content"] == "m0"      # 早前事件从 store 恢复
        assert [m["content"] for m in hist] == ["m0", "收到", "回来了", "收到"]
        bus.stop()
        store.close()

    asyncio.run(flow())


def test_no_eviction_under_limit(tmp_path):
    async def flow():
        store = SessionStore(str(tmp_path / "session.db"))
        bus = MessageBus()
        provider = CapturingProvider()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         session_store=store)
        for i in range(_MAX_TRACKED_SESSIONS):  # 恰好 128 个，不超限
            await loop.handle_message(InboundMessage(
                channel=f"ch{i}", sender="u", chat_id="c", content=f"m{i}"))
        assert len(loop._history) == _MAX_TRACKED_SESSIONS
        assert "ch0:c" in loop._history        # 无淘汰
        bus.stop()
        store.close()

    asyncio.run(flow())


# ── tool 配对修复（2026-09-29 400 热修：终闸第二层出站副本） ──────

def test_repair_drops_orphan_tool_keeps_live_history():
    history = [
        {"role": "user", "content": "早"},
        {"role": "assistant", "content": "早"},
        {"role": "tool", "tool_call_id": "x", "content": "孤儿结果"},
    ]
    repaired = _repair_tool_pairing(history)
    assert [m["role"] for m in repaired] == ["user", "assistant"]
    # 副本语义：入参不被改动（live history 与平行 seqs 对齐不破坏）
    assert len(history) == 3
    assert history[2]["role"] == "tool"


def test_repair_keeps_complete_group():
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "1", "type": "function",
                         "function": {"name": "web_fetch",
                                      "arguments": "{}"}},
                        {"id": "2", "type": "function",
                         "function": {"name": "web_fetch",
                                      "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "r1"},
        {"role": "tool", "tool_call_id": "2", "content": "r2"},
        {"role": "assistant", "content": "答"},
    ]
    repaired = _repair_tool_pairing(history)
    assert len(repaired) == 5
    assert repaired[1]["tool_calls"]
    assert [m["role"] for m in repaired] == [
        "user", "assistant", "tool", "tool", "assistant"]


def test_repair_degrades_incomplete_group():
    # 中断路径产生：assistant 带 2 个 tool_calls 但只有 1 个结果，
    # 后面直接是 user——降级为普通 assistant（占位）+孤儿 tool 剔除
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "1", "type": "function",
                         "function": {"name": "web_fetch",
                                      "arguments": "{}"}},
                        {"id": "2", "type": "function",
                         "function": {"name": "web_fetch",
                                      "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "r1"},
        {"role": "user", "content": "下一句"},
    ]
    repaired = _repair_tool_pairing(history)
    assert [m["role"] for m in repaired] == ["user", "assistant", "user"]
    assert repaired[1]["tool_calls"] is None
    assert repaired[1]["content"] == _EMPTY_REPLY_PLACEHOLDER


def test_orphan_tool_never_reaches_provider(tmp_path):
    async def flow():
        bus = MessageBus()
        provider = CapturingProvider()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        # 模拟生产事故形态：内存历史以孤儿 tool 消息挂在正常消息后
        loop._history["cli:c"] = [
            {"role": "user", "content": "早"},
            {"role": "assistant", "content": "早"},
            {"role": "tool", "tool_call_id": "x", "content": "孤儿"},
        ]
        await loop.handle_message(InboundMessage(
            channel="cli", sender="u", chat_id="c", content="在吗"))
        bus.stop()
        return provider

    provider = asyncio.run(flow())
    msgs = provider.calls[0]
    # 出站消息序列中不存在孤儿 tool（400 根因消除——请求必然合法）
    for i, m in enumerate(msgs):
        if m["role"] == "tool":
            prev = msgs[i - 1]
            assert prev.get("role") == "assistant" and prev.get("tool_calls")
