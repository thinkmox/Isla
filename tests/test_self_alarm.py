"""night11 r11-self-alarm：loop 连续失败自报警。

run() 的「处理消息出错」错误路径计数：3 连败 → 恰好 1 条告警
（channel/chat_id/text 逐字段断言）；冷却期内第 4 次失败不重发
（_monotonic 打桩不推进时间）；成功一次后计数清零（再连败 3 次才
再次告警，需推进时钟越过冷却期）；未配置 → 5 连败零发布。
全部离线（假 provider + 真 MessageBus 订阅收集）。

注意（night9 教训）：MessageBus 内含 asyncio.Queue，Python 3.9 下
构造即绑 loop——bus/loop 一律在 asyncio.run 的事件循环内构造。
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import agent.plugins.builtin.alarm_plugin as alarm_plugin_module
from agent.loop import AgentLoop
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

_ALARM_CHANNEL = "qqbot"
_ALARM_CHAT_ID = "c2c:owner"
_ALARM_TEXT = (
    "[Isla 自警] 连续 3 轮消息处理失败，请检查 journalctl -u isla-qqbot"
)


class ScriptedFailProvider:
    """按脚本逐项：True=抛异常（一次失败），False=正常回复。"""

    streams_deltas = False

    def __init__(self, script) -> None:
        self.script = list(script)
        self.i = 0

    async def chat(self, *, messages, tools, model, max_tokens, system):
        item = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        if item:
            raise RuntimeError("主模型故障")
        return SimpleNamespace(tool_calls=None, content="正常")


async def _drive_async(provider, contents, expected_outbound, *,
                       alarm_channel=_ALARM_CHANNEL,
                       alarm_chat_id=_ALARM_CHAT_ID):
    """事件循环内构造 bus/loop（Python 3.9 Queue 绑 loop），投递
    contents、跑 run() + 出站泵，收集出站消息后收停。"""
    bus = MessageBus()
    loop = AgentLoop(
        bus=bus, provider=provider, tools=ToolRegistry(),
        alarm_channel=alarm_channel, alarm_chat_id=alarm_chat_id,
    )
    received: list = []

    async def collector(msg):
        received.append(msg)

    bus.subscribe_outbound("cli", collector)
    bus.subscribe_outbound(_ALARM_CHANNEL, collector)
    bus.subscribe_outbound("", collector)  # 误发空渠道也能被抓到
    for c in contents:
        await bus.publish_inbound(InboundMessage(
            channel="cli", sender="u", chat_id="c", content=c))
    runner = asyncio.create_task(loop.run())
    dispatch = asyncio.create_task(bus.dispatch_outbound())
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        await asyncio.sleep(0.02)
        if len(received) >= expected_outbound and bus.inbound_size == 0:
            break
    loop.stop()
    bus.stop()
    await asyncio.gather(runner, dispatch, return_exceptions=True)
    return received


def _drive(provider, contents, expected_outbound, **kw):
    return asyncio.run(
        _drive_async(provider, contents, expected_outbound, **kw))


def test_three_consecutive_failures_alarm_once(monkeypatch):
    # 打桩时钟取大常量（≥ 冷却期），首条告警不被初始冷却挡住
    monkeypatch.setattr(alarm_plugin_module, "_monotonic", lambda: 100000.0)
    received = _drive(ScriptedFailProvider([True, True, True]),
                      ["m1", "m2", "m3"], 4)

    alarms = [m for m in received if m.channel == _ALARM_CHANNEL]
    assert len(alarms) == 1  # 第 3 次失败后恰好 1 条
    assert alarms[0].channel == _ALARM_CHANNEL
    assert alarms[0].chat_id == _ALARM_CHAT_ID
    assert alarms[0].role == "assistant"
    assert alarms[0].text == _ALARM_TEXT  # 逐字符
    assert len([m for m in received if m.channel == "cli"]) == 3


def test_fourth_failure_within_cooldown_not_resent(monkeypatch):
    # 时钟恒定不推进：第 4 次失败在冷却期内不重发
    monkeypatch.setattr(alarm_plugin_module, "_monotonic", lambda: 100000.0)
    received = _drive(ScriptedFailProvider([True] * 4),
                      ["m1", "m2", "m3", "m4"], 5)

    alarms = [m for m in received if m.channel == _ALARM_CHANNEL]
    assert len(alarms) == 1  # 冷却期内不重发


def test_success_resets_counter_cooldown_still_counts(monkeypatch):
    # 时钟仅在达到阈值的失败时被调用（未达阈值提前 return），每次调用
    # 前进 1800s（恰为冷却期）：败3(t=1800→告警#1,last=1800) 成功(清零)
    # 败6(t=3600→计数3,3600-1800≥冷却→告警#2)；若无清零，败4 即告警
    state = {"t": 0.0}

    def fake_monotonic():
        state["t"] += 1800.0
        return state["t"]

    monkeypatch.setattr(alarm_plugin_module, "_monotonic", fake_monotonic)
    received = _drive(ScriptedFailProvider(
        [True, True, True, False, True, True, True]),
        ["a", "b", "c", "ok", "d", "e", "f"], 9)

    alarms = [m for m in received if m.channel == _ALARM_CHANNEL]
    assert len(alarms) == 2  # 成功清零后需再连败 3 次才再次告警
    assert [m.text for m in alarms] == [_ALARM_TEXT, _ALARM_TEXT]


def test_unconfigured_never_publishes(monkeypatch):
    monkeypatch.setattr(alarm_plugin_module, "_monotonic", lambda: 100000.0)
    received = _drive(ScriptedFailProvider([True] * 5),
                      ["1", "2", "3", "4", "5"],
                      5, alarm_channel="", alarm_chat_id="")

    assert len(received) == 5  # 5 连败只有 5 条「出错：…」
    assert all(m.channel == "cli" for m in received)
    assert not any(m.text.startswith("[Isla 自警]") for m in received)
