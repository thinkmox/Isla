"""night21 soft 回合工具策略（night21-soft-tools-policy）。

遵循 ToolGrant 语义（scheduler plugin.py:59-64 小黑名单）：
programmatic 回合 = 带工具的真实 agent 回合，围栏只剔四件
（push_message/schedule/list_schedules/cancel_schedule）。night13
防套娃断言（test_night13_scenarios.isdisjoint）零放松继续把关；
本文件补放开后的正面断言：围栏四件不在场 + inbox/web_fetch 在场，
三处模板文本从禁令改为"按需用工具 + 推送与调度类不可用"，schedule
description 教学位改为 inbox 优先、digest: 降级为兼容。
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

from agent.eventmail import EventMailStore
from agent.loop import AgentLoop
from agent.plugins.builtin.scheduler_plugin import (
    _DIGEST_HEADER,
    _SOFT_DISABLED_TOOLS,
    _SOFT_TEMPLATE,
    ScheduleTool,
)
from agent.plugins.builtin.wake_plugin import _WAKE_TEMPLATE
from agent.tools.inbox import InboxTool
from agent.tools.message_push import PushTool
from agent.tools.registry import ToolRegistry
from agent.tools.web_fetch import WebFetchTool

BASE = 1_700_000_000.0
TARGET = "qqbot:c2c:owner"
SRC = "ruanyifeng-weekly"


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(epoch))


class FakeBus:
    def __init__(self) -> None:
        self.outbound: list = []
        self.inbound: list = []

    async def publish_outbound(self, msg) -> None:
        self.outbound.append(msg)

    async def publish_inbound(self, msg) -> None:
        self.inbound.append(msg)


class RecordingProvider:
    streams_deltas = False

    def __init__(self, content="好的") -> None:
        self.content = content
        self.calls: list[dict] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls.append({"messages": [dict(m) for m in messages],
                           "tools": tools, "system": system})
        return SimpleNamespace(tool_calls=None, content=self.content)


# ── programmatic 回合 schema：正面（inbox/web_fetch 在场） + 负面 ──

def test_programmatic_schema_read_tools_in_fence_tools_out(tmp_path):
    async def flow():
        em = EventMailStore(tmp_path / "eventmail.db")
        em.submit_content(SRC, "b1", [{
            "title": "周刊第 400 期", "url": "https://r.example/0",
            "summary": "摘要"}], now=BASE)
        bus = FakeBus()
        provider = RecordingProvider()
        registry = ToolRegistry()
        registry.register(InboxTool(em))
        registry.register(WebFetchTool())
        registry.register(PushTool(bus))  # 在册但围栏应剔除
        loop = AgentLoop(bus=bus, provider=provider, tools=registry,
                         schedule_targets=[TARGET],
                         schedule_db_path=str(tmp_path / "s.db"))
        plugin = loop._plugins.plugins[-1]
        plugin._eventmail = em  # AgentLoop 注册路径不传 eventmail（测试注入同款）
        plugin._clock = lambda: BASE
        loop._ensure_plugins_initialized()
        plugin.create_job(
            name="早报", trigger="at", payload="digest:早报",
            channel="qqbot", chat_id="c2c:owner", mode="soft",
            at_time=_iso(BASE + 60), now=BASE)
        await plugin.tick(BASE + 60)
        assert len(bus.inbound) == 1  # digest 注入在场
        reply = await loop.handle_message(bus.inbound[0])
        loop.stop()
        em.close()
        return provider, reply

    provider, reply = asyncio.run(flow())
    call = provider.calls[0]
    assert call["messages"][0]["content"].startswith("【定时播报任务·早报】")
    names = {t["function"]["name"] for t in call["tools"]}
    assert "inbox" in names          # 内容源=能力（night21 放开）
    assert "web_fetch" in names      # 只读检索同放
    assert names.isdisjoint(_SOFT_DISABLED_TOOLS)  # 围栏四件照剔
    assert "push_message" not in names  # 在册也剔（不靠注册缺席）
    assert reply.chat_id == "c2c:owner"


# ── 三处模板：无禁令文本，有豁免 + 围栏提示 ───────────────────────

def test_soft_template_announces_tools_with_fence():
    soft = _SOFT_TEMPLATE.format(payload="晨间问候")
    assert "不要调用任何工具" not in soft
    assert "可使用你的工具" in soft
    assert "推送与调度类工具不可用" in soft


def test_digest_header_announces_tools_with_fence():
    digest = _DIGEST_HEADER.format(theme="早报")
    assert "不要调用任何工具" not in digest
    assert "web_fetch" in digest and "inbox" in digest
    assert "推送与调度类工具不可用" in digest


def test_wake_template_announces_tools_with_fence():
    wake = _WAKE_TEMPLATE.format(title="t", summary="s", source="weekly")
    assert "不要调用任何工具" not in wake
    assert "请结合你的记忆判断值不值得展开说" in wake  # 授权语保留
    assert "可使用工具" in wake
    assert "推送与调度类工具不可用" in wake


# ── ScheduleTool description：教学位退役为"两种等效做法" ──────────

def test_schedule_description_teaches_inbox_first_digest_compat():
    desc = ScheduleTool.description
    assert "两种等效做法" in desc
    assert "inbox 工具" in desc and "（推荐）" in desc
    assert "digest:" in desc and "到点自动注入" in desc
    # 旧教学句退役：不再教"必须 digest: 开头"
    assert "payload 以 digest: 开头" not in desc
