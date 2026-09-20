"""night13 sched13-tools：schedule / list_schedules / cancel_schedule
模型工具面。

全离线 function calling 链路：ScriptedProvider 返回 tool_calls 调
schedule → 任务入库 → tick(now) → 假 bus 收到逐字段投递；list/cancel
文本；白名单外/过去时间错误串；chat_id 缺省解析（唯一白名单项自动
填充）。治理不被绕过：工具实现走插件封装 API。
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

from agent.loop import AgentLoop
from agent.plugins.builtin.scheduler_plugin import SchedulerPlugin
from agent.tools.registry import ToolRegistry
from bus.queue import MessageBus

BASE = 1_700_000_000.0


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(epoch))


class FakeBus:
    def __init__(self) -> None:
        self.outbound: list = []

    async def publish_outbound(self, msg) -> None:
        self.outbound.append(msg)


def _resp(tool_calls=None, content="好的"):
    return SimpleNamespace(tool_calls=tool_calls, content=content)


def _tc(name, arguments, tid="t1"):
    return SimpleNamespace(id=tid, name=name, arguments=arguments)


class ScriptedProvider:
    """按脚本逐项返回；记录每次收到的 tools schema 与 messages。"""

    streams_deltas = False

    def __init__(self, script) -> None:
        self.script = list(script)
        self.i = 0
        self.calls: list[dict] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls.append({"messages": messages, "tools": tools})
        item = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        return item


class FakeInterrupt:
    pass


def _build(tmp_path, targets=("qqbot:c2c:owner",), cooldown=0):
    """组装 loop（经 kwarg 注册 scheduler 插件）+ 注入时钟 + 脚本 provider。"""
    from agent.plugins.base import PluginContext

    bus = FakeBus()
    provider = ScriptedProvider([])
    loop = AgentLoop(
        bus=bus, provider=provider, tools=ToolRegistry(),
        schedule_targets=list(targets),
        schedule_cooldown_seconds=cooldown,
        schedule_db_path=str(tmp_path / "schedules.db"),
    )
    plugin = loop._plugins.plugins[-1]
    assert isinstance(plugin, SchedulerPlugin)
    plugin._clock = lambda: BASE
    loop._ensure_plugins_initialized()  # 工具进注册表
    return loop, bus, provider, plugin


def _inbound(text):
    from bus.events import InboundMessage
    return InboundMessage(channel="cli", sender="u", chat_id="c",
                          content=text)


# ── function calling 全链路：建任务 → tick → 投递 ─────────────────

def test_tool_call_creates_job_and_tick_delivers(tmp_path):
    async def flow():
        loop, bus, provider, plugin = _build(tmp_path)
        provider.script = [
            _resp([_tc("schedule", {
                "trigger": "at", "payload": "明早 9 点提醒我喝水",
                "at_time": _iso(BASE + 3600), "name": "喝水提醒",
            })]),
            _resp(content="已安排"),
        ]
        reply = await loop.handle_message(_inbound("明早 9 点提醒我喝水"))
        assert reply.text == "已安排"
        # 工具结果回到历史（role=tool），任务入库
        tool_msgs = [m for m in loop._history["cli:c"] if m.get("role") == "tool"]
        assert any("已创建定时任务" in m["content"] for m in tool_msgs)
        jobs = plugin.list_jobs()
        assert len(jobs) == 1
        assert jobs[0]["name"] == "喝水提醒"
        # 到期 tick → 假 bus 收到逐字段投递
        sent = await plugin.tick(BASE + 3600)
        assert sent == 1
        msg = bus.outbound[-1]
        assert msg.channel == "qqbot" and msg.chat_id == "c2c:owner"
        assert msg.text == "明早 9 点提醒我喝水"
        loop.stop()
        return provider

    provider = asyncio.run(flow())
    # 模型可见的工具 schema 含三件
    names = {t["function"]["name"] for t in provider.calls[0]["tools"]}
    assert {"schedule", "list_schedules", "cancel_schedule"} <= names


def test_chat_id_default_resolves_from_unique_target(tmp_path):
    async def flow():
        loop, bus, provider, plugin = _build(tmp_path)
        provider.script = [_resp([_tc("schedule", {
            "trigger": "daily_at", "payload": "早报", "anchor_time": "09:00",
            "mode": "instant",
        })]), _resp()]
        await loop.handle_message(_inbound("每天九点给我早报"))
        jobs = plugin.list_jobs()
        assert len(jobs) == 1
        assert jobs[0]["channel"] == "qqbot"       # 唯一白名单项自动填充
        assert jobs[0]["chat_id"] == "c2c:owner"
        loop.stop()

    asyncio.run(flow())


# ── list / cancel ─────────────────────────────────────────────────

def test_list_and_cancel_tools(tmp_path):
    async def flow():
        loop, bus, provider, plugin = _build(tmp_path)
        provider.script = [
            _resp([_tc("schedule", {
                "trigger": "at", "payload": "任务甲",
                "at_time": _iso(BASE + 60), "name": "甲",
            }, tid="t1")]),
            _resp([_tc("list_schedules", {}, tid="t2")]),
            _resp([_tc("cancel_schedule", {"id_or_name": "甲"}, tid="t3")]),
            _resp(),
        ]
        await loop.handle_message(_inbound("建个任务"))
        tool_msgs = [m for m in loop._history["cli:c"] if m.get("role") == "tool"]
        list_text = tool_msgs[-2]["content"]
        cancel_text = tool_msgs[-1]["content"]
        assert "当前定时任务（1 个）" in list_text
        assert "甲" in list_text
        assert "已取消 1 个" in cancel_text
        assert plugin.list_jobs(enabled_only=True) == []
        # 取消后 tick 零投递
        sent = await plugin.tick(BASE + 60)
        assert sent == 0
        loop.stop()

    asyncio.run(flow())


# ── 错误串：白名单外 / 过去时间 / 目标不明确 ──────────────────────

def test_error_strings_reach_model_as_tool_results(tmp_path):
    async def flow():
        loop, bus, provider, plugin = _build(
            tmp_path, targets=("telegram:123",))
        provider.script = [
            _resp([_tc("schedule", {
                "trigger": "at", "payload": "x",
                "at_time": _iso(BASE + 60),
                "channel": "qqbot", "chat_id": "c2c:stranger",
            }, tid="t1")]),
            _resp([_tc("schedule", {
                "trigger": "at", "payload": "x",
                "at_time": _iso(BASE - 3600),  # 过去
            }, tid="t2")]),
            _resp([_tc("schedule", {"trigger": "at", "payload": ""}, tid="t3")]),
            _resp(),
        ]
        await loop.handle_message(_inbound("测试"))
        tool_msgs = [m for m in loop._history["cli:c"] if m.get("role") == "tool"]
        assert "错误" in tool_msgs[0]["content"]
        assert "白名单" in tool_msgs[0]["content"]
        assert "错误" in tool_msgs[1]["content"]
        assert "过去" in tool_msgs[1]["content"]
        assert "payload 不能为空" in tool_msgs[2]["content"]
        assert plugin.list_jobs() == []  # 全部被拒，零任务
        loop.stop()

    asyncio.run(flow())


def test_multi_target_without_explicit_target_asks_model(tmp_path):
    async def flow():
        loop, bus, provider, plugin = _build(
            tmp_path, targets=("qqbot:c2c:owner", "telegram:123"))
        provider.script = [
            _resp([_tc("schedule", {"trigger": "at", "payload": "x",
                                    "at_time": _iso(BASE + 60)}, tid="t1")]),
            _resp(),
        ]
        await loop.handle_message(_inbound("测试"))
        tool_msgs = [m for m in loop._history["cli:c"] if m.get("role") == "tool"]
        assert "目标未明确" in tool_msgs[-1]["content"]
        assert plugin.list_jobs() == []
        loop.stop()

    asyncio.run(flow())


# ── 默认 targets=[]：工具在场但创建被拒零投递 ─────────────────────

def test_default_empty_targets_tool_rejects(tmp_path):
    async def flow():
        loop, bus, provider, plugin = _build(tmp_path, targets=())
        provider.script = [
            _resp([_tc("schedule", {"trigger": "every", "payload": "hi",
                                    "interval_seconds": 60}, tid="t1")]),
            _resp(),
        ]
        await loop.handle_message(_inbound("测试"))
        tool_msgs = [m for m in loop._history["cli:c"] if m.get("role") == "tool"]
        assert "白名单" in tool_msgs[-1]["content"]
        assert plugin.list_jobs() == []
        assert await plugin.tick(BASE) == 0
        loop.stop()

    asyncio.run(flow())
