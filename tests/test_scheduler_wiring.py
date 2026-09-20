"""night13 生产接线（owner 批准的 build_agent 装配步）：scheduler 插件
经 config.schedule_targets 非空装配进 build_agent。

tmp config + monkeypatch WORKSPACE（同 test_plugin_external 手法）：
- targets 非空 → scheduler 注册在末位、eventmail 信箱已注入、三工具
  上注册表、冷却/库路径取自 config；
- targets 缺省（空）→ 完全不注册、工具面不可见（零回归）；
- eventmail 路径锚定 WORKSPACE/data/eventmail.db（与服务器
  health-probe/feed-watch 共写同一库）；
- 经注册表 function calling 建任务 → 注入时钟推进 tick → 真 bus 出站
  收到投递（装配层到投递全链）。
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import main as main_module
from agent.eventmail import EventMailStore
from agent.plugins.builtin.scheduler_plugin import SchedulerPlugin
from bus.events import InboundMessage
from conftest import ensure_event_loop

BASE = 1_700_000_000.0
TARGET = "qqbot:c2c:owner"


class CapturingProvider:
    streams_deltas = False

    async def chat(self, *, messages, tools, model, max_tokens, system):
        return SimpleNamespace(tool_calls=None, content="好的")


def _write_config(tmp_path: Path, targets) -> str:
    config_path = tmp_path / "config.json"
    data = {
        "provider": "qwen",
        "model": "qwen-max",
        "api_key": "k",
        "db_path": str(tmp_path / "isla.db"),
    }
    if targets is not None:
        data["schedule_targets"] = targets
        data["schedule_cooldown_seconds"] = 60
        data["schedule_db_path"] = str(tmp_path / "schedules.db")
    config_path.write_text(json.dumps(data), encoding="utf-8")
    return str(config_path)


def _build(tmp_path, monkeypatch, targets):
    ensure_event_loop()
    config_path = _write_config(tmp_path, targets)
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)  # VEDA/eventmail 指 tmp
    loop, bus = main_module.build_agent(config_path)
    loop.provider = CapturingProvider()  # 首条消息前换装
    return loop, bus


def _plugin_by_name(loop, name):
    return next(p for p in loop._plugins.plugins if p.name == name)


def test_build_agent_wires_scheduler_when_targets_configured(
        tmp_path, monkeypatch):
    loop, bus = _build(tmp_path, monkeypatch, [TARGET])
    loop._ensure_plugins_initialized()  # 惰性初始化：贡献工具上注册表
    plugin = _plugin_by_name(loop, "scheduler")
    assert isinstance(plugin, SchedulerPlugin)
    assert loop._plugins.plugins[-1] is plugin  # 注册序末位（alarm 之后）
    assert plugin._targets == [TARGET]
    assert plugin._cooldown == 60  # 来自 config
    assert isinstance(plugin._eventmail, EventMailStore)
    assert plugin._eventmail.db_path == tmp_path / "data" / "eventmail.db"
    # 三工具上注册表
    for name in ("schedule", "list_schedules", "cancel_schedule"):
        assert name in loop.tools._tools
    loop.stop()
    bus.stop()
    plugin._eventmail.close()


def test_build_agent_without_targets_no_scheduler(tmp_path, monkeypatch):
    loop, bus = _build(tmp_path, monkeypatch, None)
    assert all(p.name != "scheduler" for p in loop._plugins.plugins)
    for name in ("schedule", "list_schedules", "cancel_schedule"):
        assert name not in loop.tools._tools
    loop.stop()
    bus.stop()


def test_wired_scheduler_delivers_end_to_end(tmp_path, monkeypatch):
    ensure_event_loop()

    async def flow():
        loop, bus = _build(tmp_path, monkeypatch, [TARGET])
        plugin = _plugin_by_name(loop, "scheduler")
        plugin._clock = lambda: BASE
        loop._ensure_plugins_initialized()

        schedule_tool = loop.tools._tools["schedule"]
        result = await schedule_tool.execute(
            trigger="at", payload="接线自检", at_time=time.strftime(
                "%Y-%m-%dT%H:%M:%S", time.localtime(BASE + 60)),
            name="自检")
        assert "已创建定时任务" in result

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
        return received

    received = asyncio.run(flow())
    assert len(received) == 1
    assert received[0].chat_id == "c2c:owner"
    assert received[0].text == "接线自检"
