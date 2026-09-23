"""night13 sched13-instant：SchedulerPlugin instant 档 + 治理。

全离线：注入 clock（tick(now) 公开方法直调，不真 sleep）、tmp sqlite、
假 bus（记录 publish_outbound）。覆盖：到期触发投递逐字段、every 推进
/at 置 disabled、冷却内延后不丢、白名单外创建+触发双拒绝、重启（同
db 新实例）恢复执行、默认 targets=[] 零投递、start/terminate 无泄漏、
AgentLoop kwarg 注册与 config 三键读取/校验。
"""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from agent.config import Config
from agent.loop import AgentLoop
from agent.plugins.base import PluginContext
from agent.plugins.builtin.scheduler_plugin import SchedulerPlugin
from agent.scheduler import ScheduleStore
from agent.tools.registry import ToolRegistry
from bus.queue import MessageBus

BASE = 1_700_000_000.0
TARGET = "qqbot:c2c:owner"


class FakeBus:
    """记录出站的最小 bus（tick 只调 publish_outbound）。"""

    def __init__(self) -> None:
        self.outbound: list = []

    async def publish_outbound(self, msg) -> None:
        self.outbound.append(msg)


def _ctx(bus=None) -> PluginContext:
    return PluginContext(bus=bus or FakeBus(), provider=object(),
                         model="m", max_tokens=1)


def _plugin(tmp_path, targets=(TARGET,), cooldown=0):
    plugin = SchedulerPlugin(
        targets=list(targets), cooldown_seconds=cooldown,
        db_path=str(tmp_path / "schedules.db"),
        clock=lambda: BASE)
    plugin.initialize(_ctx())
    return plugin


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(epoch))


def _at_job(plugin, name, fire_at, now=BASE, **kw):
    return plugin.create_job(
        name=name, trigger="at", payload=f"提醒:{name}",
        channel="qqbot", chat_id="c2c:owner",
        at_time=_iso(fire_at), now=now, **kw)


# ── 到期触发投递（逐字段） ────────────────────────────────────────

def test_due_instant_dispatch_fields(tmp_path):
    plugin = _plugin(tmp_path)
    job = _at_job(plugin, "喝水", BASE + 60)
    bus = plugin._ctx.bus

    sent = asyncio.run(plugin.tick(BASE + 60))
    assert sent == 1
    assert len(bus.outbound) == 1
    msg = bus.outbound[0]
    assert msg.channel == "qqbot"
    assert msg.role == "assistant"
    assert msg.chat_id == "c2c:owner"
    assert msg.text == "提醒:喝水"
    after = plugin.store.get_job(job["id"])
    assert after["enabled"] == 0  # at 一次性：触发过即 disabled
    assert after["run_count"] == 1
    assert after["last_status"] == "done"
    plugin.terminate()


def test_every_advances_and_repeats(tmp_path):
    plugin = _plugin(tmp_path)
    job = plugin.create_job(
        name="heartbeat", trigger="every", interval_seconds=60,
        payload="tick", channel="qqbot", chat_id="c2c:owner", now=BASE)
    bus = plugin._ctx.bus

    asyncio.run(plugin.tick(BASE + 60))
    after = plugin.store.get_job(job["id"])
    assert after["enabled"] == 1
    assert after["next_fire"] == BASE + 120  # 对齐未来的下一间隔
    asyncio.run(plugin.tick(BASE + 120))
    assert len(bus.outbound) == 2  # every 周期重复投递
    assert plugin.store.get_job(job["id"])["run_count"] == 2
    plugin.terminate()


# ── 治理：白名单 + 冷却 ───────────────────────────────────────────

def test_cooldown_defers_without_dropping(tmp_path):
    plugin = _plugin(tmp_path, cooldown=100)
    a = _at_job(plugin, "A", BASE + 10)
    b = _at_job(plugin, "B", BASE + 20)
    bus = plugin._ctx.bus

    sent = asyncio.run(plugin.tick(BASE + 20))
    assert sent == 1  # A 首发；B 命中冷却
    assert bus.outbound[0].text == "提醒:A"
    b_after = plugin.store.get_job(b["id"])
    assert b_after["enabled"] == 1
    assert b_after["last_status"] == "deferred"
    assert b_after["next_fire"] == BASE + 120  # 延后到冷却结束（不丢）

    sent = asyncio.run(plugin.tick(BASE + 120))
    assert sent == 1  # 冷却过后 B 补上
    assert [m.text for m in bus.outbound] == ["提醒:A", "提醒:B"]
    assert plugin.store.get_job(a["id"])["enabled"] == 0
    plugin.terminate()


def test_whitelist_rejects_create_and_trigger(tmp_path):
    # 默认 targets=[]：创建被拒（治理保守起步）
    plugin = _plugin(tmp_path, targets=())
    with pytest.raises(ValueError, match="白名单"):
        _at_job(plugin, "喝水", BASE + 60)
    assert plugin.list_jobs() == []

    # 触发侧拒绝：绕过插件门直接入库（模拟白名单事后收紧）
    store = ScheduleStore(tmp_path / "schedules.db")
    job = store.add_job(
        name=" smuggled", trigger="at", at_time=_iso(BASE + 30),
        payload="不该发", channel="qqbot", chat_id="c2c:stranger", now=BASE)
    store.close()
    sent = asyncio.run(plugin.tick(BASE + 30))
    assert sent == 0
    after = plugin.store.get_job(job["id"])
    assert after["enabled"] == 0
    assert after["last_status"] == "rejected"
    assert plugin._ctx.bus.outbound == []  # 零投递
    plugin.terminate()


# ── durable：重启恢复 ─────────────────────────────────────────────

def test_restart_recovery_same_db(tmp_path):
    db = str(tmp_path / "schedules.db")
    p1 = SchedulerPlugin(targets=[TARGET], cooldown_seconds=0, db_path=db,
                         clock=lambda: BASE)
    ctx = _ctx()
    p1.initialize(ctx)
    job = p1.create_job(
        name="恢复", trigger="at", payload="重启后仍送达",
        channel="qqbot", chat_id="c2c:owner", at_time=_iso(BASE + 60),
        now=BASE)
    p1.terminate()  # 模拟停机（store 关闭）

    p2 = SchedulerPlugin(targets=[TARGET], cooldown_seconds=0, db_path=db,
                         clock=lambda: BASE)
    p2.initialize(ctx)  # 同库新实例 = 重启后的进程
    assert [j["id"] for j in p2.list_jobs(enabled_only=True)] == [job["id"]]
    sent = asyncio.run(p2.tick(BASE + 60))
    assert sent == 1
    assert p2._ctx.bus.outbound[0].text == "重启后仍送达"
    p2.terminate()


# ── start/terminate 无泄漏 ────────────────────────────────────────

def test_start_loop_and_terminate_idempotent(tmp_path):
    async def flow():
        plugin = _plugin(tmp_path)
        ctx = _ctx()
        plugin.initialize(ctx)
        await plugin.start(ctx)
        await plugin.start(ctx)  # 幂等：重复 start 不重建任务
        assert plugin._task is not None
        await asyncio.sleep(0.05)  # 循环跑几轮 tick（注入时钟恒定，零投递）
        plugin.terminate()
        assert plugin._task is None
        plugin.terminate()  # 二次 terminate no-op
        assert await plugin.tick(BASE) == 0  # terminate 后 tick 守卫
        return plugin

    plugin = asyncio.run(flow())
    assert plugin._terminated is True


# ── AgentLoop kwarg 注册（默认零回归） ────────────────────────────

class ScriptedProvider:
    streams_deltas = False

    async def chat(self, *, messages, tools, model, max_tokens, system):
        return SimpleNamespace(tool_calls=None, content="好的")


def test_agentloop_registers_scheduler_only_when_configured(tmp_path):
    async def flow():
        bus = MessageBus()
        provider = ScriptedProvider()
        # 默认：不注册（逐字节零回归）
        plain = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        assert all(p.name != "scheduler" for p in plain._plugins.plugins)
        # 配置后：注册在 alarm 之后（注册序末位）
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         alarm_channel="qqbot", alarm_chat_id="c2c:o",
                         schedule_targets=["qqbot:c2c:owner"],
                         schedule_db_path=str(tmp_path / "s.db"))
        names = [p.name for p in loop._plugins.plugins]
        assert names[-1] == "scheduler"
        plugin = loop._plugins.plugins[-1]
        assert isinstance(plugin, SchedulerPlugin)
        loop._ensure_plugins_initialized()
        await loop._plugins.start_all(loop._plugin_ctx)  # v1.1 start 起循环
        assert plugin._task is not None
        loop.stop()  # terminate 逆序：scheduler 被取消
        bus.stop()
        assert plugin._terminated is True

    asyncio.run(flow())


# ── config 三键：load + _validate 码表 ────────────────────────────

def _write_config(tmp_path, extra, name="config.json"):
    data = {"provider": "qwen", "model": "qwen-max", "api_key": "k"}
    data.update(extra)
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_config_loads_schedule_keys(tmp_path):
    path = _write_config(tmp_path, {
        "schedule_targets": ["qqbot:c2c:owner", "telegram:123"],
        "schedule_cooldown_seconds": 60,
        "schedule_db_path": "data/other.db",
    })
    config = Config.load(path)
    assert config.schedule_targets == ["qqbot:c2c:owner", "telegram:123"]
    assert config.schedule_cooldown_seconds == 60
    assert config.schedule_db_path == "data/other.db"

    # 默认值：冷却 0（owner 指示 2026-09-23，原 3600）+ 每日上限 30
    config = Config.load(_write_config(tmp_path, {}, name="c2.json"))
    assert config.schedule_targets == []
    assert config.schedule_cooldown_seconds == 0
    assert config.schedule_daily_cap == 30
    assert config.schedule_db_path == "data/schedules.db"


def test_config_schedule_keys_validation(tmp_path):
    bad = _write_config(tmp_path, {
        "schedule_targets": "qqbot:c2c:owner",       # list 键给了 str
        "schedule_cooldown_seconds": "3600",          # int 键给了 str
        "schedule_db_path": 123,                      # str 键给了 int
    }, name="bad.json")
    with pytest.raises(ValueError) as ei:
        Config.load(bad)
    message = str(ei.value)
    assert "config.schedule_targets" in message
    assert "config.schedule_cooldown_seconds" in message
    assert "config.schedule_db_path" in message


def test_config_cooldown_and_daily_cap_zero_allowed(tmp_path):
    # 0 = 关闭冷却/不设上限（owner 指示 2026-09-23 起合法值，校验
    # 特例同 consolidation_every_turns/wake_daily_cap）
    path = _write_config(tmp_path, {
        "schedule_cooldown_seconds": 0, "schedule_daily_cap": 0})
    config = Config.load(path)
    assert config.schedule_cooldown_seconds == 0
    assert config.schedule_daily_cap == 0
