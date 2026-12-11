"""night13 收尾场景硬门（sched13-e2e-docs）。

全离线：tmp db/注入时钟/假 bus+provider。覆盖：
(a) 零回归——默认配置（targets 空）建任务被拒且零投递；Config 新键
    默认值；alarm 链路不受 scheduler 影响；
(b) instant 全链路——工具建任务→tick→逐字段投递→cancel 不触发；
(c) 重启恢复——同 db 新 AgentLoop 续执行（durable）；
(d) soft 全链路——注入→provider 带记忆→回复送达→防套娃剔除；
(e) Alert 即时链路——report→due→投递→delivered；超 deadline→
    expire+通知；幂等零重复；
(f) 治理——冷却延后、白名单拒绝；
(g) 插件契约——inspect Plugin 公开成员与 NOTES/plugin-assumptions.md
    第 1 节当前冻结清单逐项比对，文档漂移即红灯。
"""
from __future__ import annotations

import asyncio
import inspect
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.config import Config
from agent.eventmail import EventMailStore
from agent.loop import AgentLoop
from agent.plugins.base import Plugin, PluginContext
from agent.plugins.builtin.alarm_plugin import AlarmPlugin
from agent.plugins.builtin.scheduler_plugin import (
    _SOFT_DISABLED_TOOLS,
    SchedulerPlugin,
)
from agent.prompting import PromptAssembler, PromptBlock
from agent.tools.message_push import PushTool
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

BASE = 1_700_000_000.0
TARGET = "qqbot:c2c:owner"
REPO = Path(__file__).resolve().parents[1]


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

    def stop(self) -> None:
        pass


class ScriptedProvider:
    """恒返回固定文本；记录 calls（messages/tools/system）。"""

    streams_deltas = False

    def __init__(self, content="好的") -> None:
        self.content = content
        self.calls: list[dict] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls.append({"messages": [dict(m) for m in messages],
                           "tools": tools, "system": system})
        return SimpleNamespace(tool_calls=None, content=self.content)


def _plugin(tmp_path, targets=(TARGET,), cooldown=0, eventmail=None):
    plugin = SchedulerPlugin(
        targets=list(targets), cooldown_seconds=cooldown,
        db_path=str(tmp_path / "schedules.db"), clock=lambda: BASE,
        eventmail=eventmail)
    plugin.initialize(PluginContext(
        bus=FakeBus(), provider=object(), model="m", max_tokens=1))
    return plugin


# ── (a) 零回归硬门 ────────────────────────────────────────────────

def test_zero_regression_default_config(tmp_path):
    async def flow():
        bus = FakeBus()
        provider = ScriptedProvider()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        assert all(p.name != "scheduler" for p in loop._plugins.plugins)
        reply = await loop.handle_message(InboundMessage(
            channel="cli", sender="u", chat_id="c", content="你好"))
        assert reply.text == "好的"
        # 抽样：alarm 链路不受 scheduler 影响（AlarmPlugin 正常构造分发）
        loop2 = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                          alarm_channel="qqbot", alarm_chat_id="c2c:o")
        alarms = [p for p in loop2._plugins.plugins
                  if isinstance(p, AlarmPlugin)]
        assert len(alarms) == 1
        await loop2._plugins.dispatch_on_error(
            InboundMessage(channel="cli", sender="u", chat_id="c",
                           content="x"), RuntimeError("故障"))
        loop.stop()
        loop2.stop()
        bus.stop()

    asyncio.run(flow())

    # Config 新键默认值（保守关）
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(
        {"provider": "qwen", "model": "qwen-max", "api_key": "k"}),
        encoding="utf-8")
    config = Config.load(cfg_path)
    assert config.schedule_targets == []
    # 冷却默认 0 + 每日主动上限默认 30（owner 指示 2026-09-23，原
    # 保守默认 3600——行为变更 sanctioned，见 NOTES/proactive-
    # assumptions 治理小节）
    assert config.schedule_cooldown_seconds == 0
    assert config.schedule_daily_cap == 30
    assert config.schedule_db_path == "data/schedules.db"


def test_zero_regression_empty_targets_reject_and_zero_delivery(tmp_path):
    plugin = _plugin(tmp_path, targets=())
    with pytest.raises(ValueError, match="白名单"):
        plugin.create_job(
            name="x", trigger="every", interval_seconds=60, payload="hi",
            channel="qqbot", chat_id="c2c:owner", now=BASE)
    assert asyncio.run(plugin.tick(BASE)) == 0
    assert plugin._ctx.bus.outbound == []
    plugin.terminate()


# ── (b) instant 全链路（工具→tick→投递→cancel） ───────────────────

def test_instant_full_chain_tool_to_delivery_to_cancel(tmp_path):
    async def flow():
        bus = FakeBus()
        provider = ScriptedProvider()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         schedule_targets=[TARGET],
                         schedule_db_path=str(tmp_path / "s.db"))
        plugin = loop._plugins.plugins[-1]
        plugin._clock = lambda: BASE
        loop._ensure_plugins_initialized()

        # 工具建任务
        schedule_tool = loop.tools._tools["schedule"]
        result = await schedule_tool.execute(
            trigger="daily_at", payload="早间提醒", anchor_time="09:00",
            name="晨提醒")
        assert "已创建定时任务" in result
        jobs = plugin.list_jobs()
        assert len(jobs) == 1 and jobs[0]["enabled"] == 1
        fire_at = jobs[0]["next_fire"]

        # 到期 tick（取任务实际 next_fire）→ 逐字段投递
        await plugin.tick(fire_at)
        msg = bus.outbound[0]
        assert (msg.channel, msg.role, msg.chat_id, msg.text) == (
            "qqbot", "assistant", "c2c:owner", "早间提醒")

        # 再建一个 future 任务后取消 → 不触发
        await schedule_tool.execute(
            trigger="at", payload="不该发", at_time=_iso(BASE + 7200),
            name="CancelCmd", channel="qqbot", chat_id="c2c:owner")
        cancel_tool = loop.tools._tools["cancel_schedule"]
        cancel_text = await cancel_tool.execute(id_or_name="CancelCmd")
        assert "已取消 1 个" in cancel_text
        await plugin.tick(BASE + 7200)
        assert len(bus.outbound) == 1  # 取消的任务零投递
        loop.stop()
        bus.stop()

    asyncio.run(flow())


# ── (c) 重启恢复（durable） ───────────────────────────────────────

def test_restart_recovery_with_new_agentloop(tmp_path):
    db = str(tmp_path / "schedules.db")

    async def flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=ScriptedProvider(),
                         tools=ToolRegistry(), schedule_targets=[TARGET],
                         schedule_db_path=db)
        plugin = loop._plugins.plugins[-1]
        plugin._clock = lambda: BASE
        loop._ensure_plugins_initialized()
        plugin.create_job(
            name="幸存", trigger="at", payload="重启后仍送达",
            channel="qqbot", chat_id="c2c:owner",
            at_time=_iso(BASE + 60), now=BASE)
        loop.stop()
        bus.stop()

    asyncio.run(flow())  # "停机"

    async def flow2():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=ScriptedProvider(),
                         tools=ToolRegistry(), schedule_targets=[TARGET],
                         schedule_db_path=db)  # 同库新 AgentLoop
        plugin = loop._plugins.plugins[-1]
        loop._ensure_plugins_initialized()

        received: list = []

        async def collector(msg):
            received.append(msg)

        bus.subscribe_outbound("qqbot", collector)
        sent = await plugin.tick(BASE + 60)
        pump = asyncio.create_task(bus.dispatch_outbound())
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not received:
            await asyncio.sleep(0.02)
        loop.stop()
        bus.stop()
        await asyncio.gather(pump, return_exceptions=True)
        return sent, received

    sent, received = asyncio.run(flow2())
    assert sent == 1
    assert received[0].text == "重启后仍送达"


# ── (d) soft 全链路（含防套娃） ───────────────────────────────────

def test_soft_full_pipeline_with_nanny_fence(tmp_path):
    async def flow():
        bus = MessageBus()
        provider = ScriptedProvider(content="晚安")
        prompts = PromptAssembler()
        prompts.add(PromptBlock("memory", 50,
                                lambda ctx: "【记忆】测试记忆"))
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         prompts=prompts, schedule_targets=[TARGET],
                         schedule_db_path=str(tmp_path / "s.db"))
        plugin = loop._plugins.plugins[-1]
        plugin._clock = lambda: BASE
        loop.tools.register(PushTool(bus))
        loop._ensure_plugins_initialized()
        plugin.create_job(
            name="晚安", trigger="at", payload="睡前播报",
            channel="qqbot", chat_id="c2c:owner", mode="soft",
            at_time=_iso(BASE + 60), now=BASE)

        received: list = []

        async def collector(msg):
            received.append(msg)

        bus.subscribe_outbound("qqbot", collector)
        runner = asyncio.create_task(loop.run())
        pump = asyncio.create_task(bus.dispatch_outbound())
        await plugin.tick(BASE + 60)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not received:
            await asyncio.sleep(0.02)
        loop.stop()
        bus.stop()
        await asyncio.gather(runner, pump, return_exceptions=True)
        return received, provider, loop

    received, provider, loop = asyncio.run(flow())
    call = provider.calls[0]
    assert call["messages"][0]["content"].startswith("【定时播报任务】")
    assert "【记忆】测试记忆" in call["system"]  # 记忆在场
    names = {t["function"]["name"] for t in call["tools"]}
    assert names.isdisjoint(_SOFT_DISABLED_TOOLS)  # 防套娃剔除
    assert len(received) == 1 and received[0].chat_id == "c2c:owner"
    assert received[0].text == "晚安"
    assert loop._history["qqbot:c2c:owner"][-1]["content"] == "晚安"


# ── (e) Alert 即时链路 ────────────────────────────────────────────

def test_alert_chain_report_deliver_expire_idempotent(tmp_path):
    em = EventMailStore(tmp_path / "eventmail.db")
    plugin = _plugin(tmp_path, eventmail=em, cooldown=3600)
    em.report_alert("health", "ev-ok", {"v": 1}, now=BASE)
    em.report_alert("health", "ev-dead", {}, deadline=_iso(BASE - 50),
                    now=BASE)
    em.report_alert("health", "ev-ok", {"v": 1}, now=BASE + 1)  # 源重试

    assert asyncio.run(plugin.drain_alerts(BASE + 10)) == 2
    texts = [m.text for m in plugin._ctx.bus.outbound]
    assert any("ev-ok" in t for t in texts)
    assert any("已超时未处理" in t for t in texts if "ev-dead" in t)
    assert em.due_alerts(BASE + 10) == []
    assert em.expired_alerts(BASE + 10) == []
    assert asyncio.run(plugin.drain_alerts(BASE + 11)) == 0  # 幂等零重复
    assert len(plugin._ctx.bus.outbound) == 2
    # 豁免冷却：冷却正中（_last_push_at 刚记账）告警照投
    plugin._last_push_at = BASE + 20
    em.report_alert("health", "ev-urgent", {}, now=BASE + 21)
    assert asyncio.run(plugin.drain_alerts(BASE + 22)) == 1
    em.close()
    plugin.terminate()


# ── (f) 治理：冷却延后 + 白名单拒绝 ───────────────────────────────

def test_governance_cooldown_and_whitelist(tmp_path):
    plugin = _plugin(tmp_path, cooldown=100)
    plugin.create_job(
        name="A", trigger="at", payload="先到", channel="qqbot",
        chat_id="c2c:owner", at_time=_iso(BASE + 10), now=BASE)
    b = plugin.create_job(
        name="B", trigger="at", payload="后到", channel="qqbot",
        chat_id="c2c:owner", at_time=_iso(BASE + 20), now=BASE)
    assert asyncio.run(plugin.tick(BASE + 20)) == 1  # A 投、B 冷却延后
    b_after = plugin.store.get_job(b["id"])
    assert b_after["last_status"] == "deferred"
    assert b_after["next_fire"] == BASE + 120
    assert asyncio.run(plugin.tick(BASE + 120)) == 1  # 延后不丢
    assert [m.text for m in plugin._ctx.bus.outbound] == ["先到", "后到"]

    # 白名单外：创建拒绝
    with pytest.raises(ValueError, match="白名单"):
        plugin.create_job(
            name="X", trigger="at", payload="x", channel="qqbot",
            chat_id="c2c:stranger", at_time=_iso(BASE + 130), now=BASE)
    # 白名单空：Alert 留 pending 待配置（不丢）
    em2 = EventMailStore(tmp_path / "em2.db")
    rogue = _plugin(tmp_path / "rogue", targets=(), eventmail=em2)
    em2.report_alert("health", "ev-hold", {}, now=BASE)
    assert asyncio.run(rogue.drain_alerts(BASE + 130)) == 0
    assert [x["event_id"] for x in em2.due_alerts(BASE + 131)] == ["ev-hold"]
    em2.close()
    rogue.terminate()


# ── (f2) 每日主动上限：达限 defer 到次日零点；Alert 豁免照投 ──────

def test_governance_daily_cap_defers_to_next_midnight(tmp_path):
    from agent.plugins.builtin.scheduler_plugin import _next_local_midnight

    plugin = _plugin(tmp_path, cooldown=0)
    gov = plugin._governance
    gov.daily_cap = 2
    gov.mark_pushed(BASE)      # 模拟当日已有主动投递（wake/soft 共账本）
    gov.mark_pushed(BASE + 1)
    job = plugin.create_job(
        name="到限", trigger="at", payload="挤一挤", channel="qqbot",
        chat_id="c2c:owner", at_time=_iso(BASE + 10), now=BASE)
    assert asyncio.run(plugin.tick(BASE + 10)) == 0  # 达限 → 零投递
    after = plugin.store.get_job(job["id"])
    assert after["last_status"] == "deferred"
    assert after["next_fire"] == _next_local_midnight(BASE + 10)
    # 次日账本滚动清零 → 照发不丢
    next_day = _next_local_midnight(BASE + 10) + 60
    plugin._clock = lambda: next_day
    assert asyncio.run(plugin.tick(next_day)) == 1
    assert plugin._ctx.bus.outbound[-1].text == "挤一挤"

    # Alert 豁免：达限日告警照投、不记账（告警优先语义不变）
    em = EventMailStore(tmp_path / "eventmail.db")
    plugin._eventmail = em
    em.report_alert("health", "ev-cap", {"v": 1}, now=BASE)
    assert asyncio.run(plugin.drain_alerts(BASE + 20)) == 1
    assert gov.pushes_today(BASE + 20) == 2        # 告警未计入账本
    assert em.due_alerts(BASE + 20) == []
    em.close()
    plugin.terminate()


# ── (g) 插件契约 inspect 冻结清单比对 ──────────────────────────────

def test_plugin_contract_v1_1_frozen_members():
    # 与 NOTES/plugin-assumptions.md 第 1 节冻结清单逐项一致（当前 v1.2）
    expected = {
        "name",                                # 抽象成员
        "initialize", "start", "terminate",    # 生命周期（v1.1 加 start）
        "before_turn", "transform_history",    # 回合钩子
        "after_turn", "post_turn",
        "on_inbound", "before_tool_call", "after_tool_call",
        "before_outbound", "on_delivery_receipt",
        "on_error", "on_restore",              # 事件钩子
        "on_session_evicted",
        "contribute_tools",                    # 贡献钩子
        "contribute_prompt_blocks",
        "rewrites_history",                    # 特权声明（类属性）
    }
    public = {n for n, _ in inspect.getmembers(Plugin)
              if not n.startswith("_")}
    assert public == expected, f"契约漂移: {public ^ expected}"
    assert inspect.iscoroutinefunction(Plugin.start)  # v1.1：async start
    assert not inspect.iscoroutinefunction(Plugin.terminate)  # terminate 同步
    # 文档锚点：NOTES 第 1 节表格必须含 start 行（文档漂移即红灯）
    notes = (REPO / "NOTES" / "plugin-assumptions.md").read_text(
        encoding="utf-8")
    assert "`async start(ctx: PluginContext) -> None`" in notes
    assert "v1.1" in notes


# ── 既有 542 语义抽样保持（alarm 原语义回归） ─────────────────────

def test_alarm_semantics_untouched_by_scheduler(tmp_path, monkeypatch):
    import agent.plugins.builtin.alarm_plugin as alarm_module

    monkeypatch.setattr(alarm_module, "_monotonic", lambda: 100000.0)

    class FailProvider:
        streams_deltas = False

        async def chat(self, **kwargs):
            raise RuntimeError("故障")

    async def flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=FailProvider(),
                         tools=ToolRegistry(), alarm_channel="qqbot",
                         alarm_chat_id="c2c:owner",
                         schedule_targets=["qqbot:c2c:owner"],
                         schedule_db_path=str(tmp_path / "s.db"))
        received: list = []

        async def collector(msg):
            received.append(msg)

        bus.subscribe_outbound("qqbot", collector)
        for i in range(3):
            await bus.publish_inbound(InboundMessage(
                channel="cli", sender="u", chat_id="c", content=f"m{i}"))
        runner = asyncio.create_task(loop.run())
        pump = asyncio.create_task(bus.dispatch_outbound())
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            await asyncio.sleep(0.02)
            if any(m.text.startswith("[Isla 自警]") for m in received):
                break
        loop.stop()
        bus.stop()
        await asyncio.gather(runner, pump, return_exceptions=True)
        return received

    received = asyncio.run(flow())
    alarms = [m for m in received if m.text.startswith("[Isla 自警]")]
    assert len(alarms) == 1  # 3 连败恰 1 条（night11 语义原样）
    assert alarms[0].chat_id == "c2c:owner"
