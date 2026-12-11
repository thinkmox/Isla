"""night13 sched13-soft：soft 档 programmatic 注入 + 防套娃围栏。

全离线：真 MessageBus + 假 provider + tmp sqlite + 注入时钟（tick 直调）。
- soft 到期 → InboundMessage(programmatic) 注入 → 完整 _process 管线：
  provider 收到 messages[0]=注入模板、system 含记忆块（记忆在场）、
  工具 schema 被确定性剔除 _SOFT_DISABLED_TOOLS；
- 回复经正常出站送达目标 chat（programmatic 定向 chat_id）；
- 普通回合工具 schema 不受影响、出站 chat_id=None（零回归）；
- InboundMessage.metadata 默认空 dict（既有构造零改动）；
- soft 任务同受白名单与全局冷却治理。
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

from agent.eventmail import EventMailStore
from agent.loop import AgentLoop
from agent.outbound import OutboundMessage, SCHEDULER_DIGEST
from agent.plugins.base import PluginContext
from agent.plugins.builtin.scheduler_plugin import (
    _SOFT_DISABLED_TOOLS,
    SchedulerPlugin,
)
from agent.prompting import PromptAssembler, PromptBlock
from agent.provider import ToolCall
from agent.tools.inbox import InboxTool
from agent.tools.message_push import PushTool
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

BASE = 1_700_000_000.0
TARGET = "qqbot:c2c:owner"


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(epoch))


class RecordingProvider:
    """恒返回固定文本；记录每次收到的 messages/tools/system。"""

    streams_deltas = False

    def __init__(self, content="早安，今天也记得喝水") -> None:
        self.content = content
        self.calls: list[dict] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls.append({
            "messages": [dict(m) for m in messages],
            "tools": tools, "system": system,
        })
        return SimpleNamespace(tool_calls=None, content=self.content)


class FakeBus:
    """记录双向发布的假 bus（治理单测用）。"""

    def __init__(self) -> None:
        self.outbound: list = []
        self.inbound: list = []

    async def publish_outbound(self, msg) -> None:
        self.outbound.append(msg)

    async def publish_inbound(self, msg) -> None:
        self.inbound.append(msg)


def _plugin(tmp_path, targets=(TARGET,), cooldown=0, bus=None):
    plugin = SchedulerPlugin(
        targets=list(targets), cooldown_seconds=cooldown,
        db_path=str(tmp_path / "schedules.db"), clock=lambda: BASE)
    plugin.initialize(PluginContext(
        bus=bus or FakeBus(), provider=object(), model="m", max_tokens=1))
    return plugin


def _soft_job(plugin, fire_at=BASE + 60, payload="晨间问候"):
    return plugin.create_job(
        name="播报", trigger="at", payload=payload, channel="qqbot",
        chat_id="c2c:owner", mode="soft", at_time=_iso(fire_at), now=BASE)


def test_programmatic_inbox_cannot_consume_before_delivery(tmp_path):
    async def flow():
        mailbox = EventMailStore(tmp_path / "eventmail.db")
        receipt = mailbox.submit_content("test", "batch", [{"title": "测试条目"}], now=BASE)
        registry = ToolRegistry()
        registry.register(InboxTool(mailbox))

        class SettlingProvider(RecordingProvider):
            async def chat(self, *, messages, tools, model, max_tokens, system):
                if len(self.calls) == 0:
                    await super().chat(messages=messages, tools=tools, model=model,
                                       max_tokens=max_tokens, system=system)
                    return SimpleNamespace(content=None, tool_calls=[
                        ToolCall("settle", "inbox", {
                            "action": "settle", "mail_ids": receipt["mail_ids"],
                        }),
                    ])
                assert "主动任务只能读取信箱" in messages[-1]["content"]
                return SimpleNamespace(content="简报正文", tool_calls=None)

        loop = AgentLoop(bus=MessageBus(), provider=SettlingProvider(), tools=registry)
        reply = await loop.handle_message(InboundMessage(
            channel="qqbot", chat_id="c2c:owner", sender="scheduler",
            content="结算信箱",
            metadata={
                "programmatic": True, "expression_id": "digest:test",
                "source_kind": SCHEDULER_DIGEST,
            },
        ))
        assert reply.text == "简报正文"
        assert [item["mail_id"] for item in mailbox.unsettled_content()] == receipt["mail_ids"]
        mailbox.close()

    asyncio.run(flow())


# ── soft 全链路（真 bus + run() 消费） ────────────────────────────

def test_soft_due_full_pipeline_and_targeted_delivery(tmp_path):
    async def flow():
        bus = MessageBus()
        provider = RecordingProvider()
        prompts = PromptAssembler()
        prompts.add(PromptBlock("memory", 50,
                                lambda ctx: "【记忆】共同回忆测试"))
        loop = AgentLoop(
            bus=bus, provider=provider, tools=ToolRegistry(),
            prompts=prompts, schedule_targets=[TARGET],
            schedule_db_path=str(tmp_path / "schedules.db"))
        plugin = loop._plugins.plugins[-1]
        plugin._clock = lambda: BASE
        loop.tools.register(PushTool(bus))  # 证明 programmatic 回合被剔除
        loop._ensure_plugins_initialized()
        job = _soft_job(plugin)

        received: list = []

        async def collector(msg):
            received.append(msg)

        bus.subscribe_outbound("qqbot", collector)
        runner = asyncio.create_task(loop.run())
        pump = asyncio.create_task(bus.dispatch_outbound())

        sent = await plugin.tick(BASE + 60)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not received:
            await asyncio.sleep(0.02)

        loop.stop()
        bus.stop()
        await asyncio.gather(runner, pump, return_exceptions=True)
        return sent, received, provider, plugin, job, loop

    sent, received, provider, plugin, job, loop = asyncio.run(flow())
    assert sent == 1
    # provider 视角：messages[0]=注入模板；system 含记忆块（全管线证据）
    first = provider.calls[0]
    assert first["messages"][0]["role"] == "user"
    assert first["messages"][0]["content"].startswith("【定时播报任务】")
    assert "晨间问候" in first["messages"][0]["content"]
    assert "【记忆】共同回忆测试" in first["system"]
    # 防套娃围栏：programmatic 回合 schema 无被剔名单
    names = {t["function"]["name"] for t in first["tools"]}
    assert names.isdisjoint(_SOFT_DISABLED_TOOLS)
    # 回复经正常出站送达目标会话（programmatic 定向 chat_id）
    assert len(received) == 1
    assert received[0].channel == "qqbot"
    assert received[0].chat_id == "c2c:owner"
    assert received[0].text == "早安，今天也记得喝水"
    # 注入回合照常进会话历史（陪伴定位：进记忆路径不 suppress）
    assert loop._history["qqbot:c2c:owner"][0]["content"].startswith(
        "【定时播报任务】")
    assert loop._history["qqbot:c2c:owner"][-1]["content"] == "早安，今天也记得喝水"
    # 任务结算：at 一次性触发过即 disabled
    after = plugin.store.get_job(job["id"])
    assert after["run_count"] == 1 and after["enabled"] == 0


def test_normal_turn_keeps_tools_and_none_chat_id(tmp_path):
    async def flow():
        bus = MessageBus()
        provider = RecordingProvider(content="好的")
        loop = AgentLoop(
            bus=bus, provider=provider, tools=ToolRegistry(),
            schedule_targets=[TARGET],
            schedule_db_path=str(tmp_path / "schedules.db"))
        loop.tools.register(PushTool(bus))
        loop._ensure_plugins_initialized()
        out = await loop.handle_message(InboundMessage(
            channel="cli", sender="u", chat_id="c", content="你好"))
        loop.stop()
        bus.stop()
        return provider, out

    provider, out = asyncio.run(flow())
    names = {t["function"]["name"] for t in provider.calls[0]["tools"]}
    assert "push_message" in names and "schedule" in names  # 普通回合不剔
    assert out.chat_id is None  # 普通回合出站路由保持现状（零回归）


# ── 治理与向后兼容 ────────────────────────────────────────────────

def test_soft_governance_whitelist_and_cooldown(tmp_path):
    async def flow():
        # 白名单空：soft 创建被拒
        denied = _plugin(tmp_path, targets=())
        with __import__("pytest").raises(ValueError, match="白名单"):
            _soft_job(denied)

        # 冷却内：soft 到期延后不注入
        bus = FakeBus()
        plugin = _plugin(tmp_path / "d2", cooldown=100, bus=bus)
        job = _soft_job(plugin, fire_at=BASE + 10)
        plugin._last_push_at = BASE  # 刚投递过
        sent = await plugin.tick(BASE + 10)
        assert sent == 0 and bus.inbound == []  # 零注入
        after = plugin.store.get_job(job["id"])
        assert after["last_status"] == "deferred"
        assert after["next_fire"] == BASE + 100

        # 冷却过后：programmatic 注入
        sent = await plugin.tick(BASE + 100)
        assert sent == 1
        assert len(bus.inbound) == 1
        msg = bus.inbound[0]
        assert msg.channel == "qqbot" and msg.chat_id == "c2c:owner"
        assert msg.sender == "scheduler"
        assert msg.metadata.get("programmatic") is True
        assert msg.metadata.get("job_id") == job["id"]
        assert "晨间问候" in msg.content
        return plugin

    asyncio.run(flow())


def test_inbound_metadata_default_empty_dict():
    msg = InboundMessage(channel="cli", sender="u", chat_id="c", content="x")
    assert msg.metadata == {}  # 默认空 dict：既有构造与测试零改动
