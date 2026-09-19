"""night11 收尾场景（r11-deploy-e2e）：全离线。

(a) Config 新键默认值硬门——night11 五键全部默认关/空 + night10/night9
    键默认值保持；
(b) 空回复重试全链路——空回复 → 修复重试成功，第二轮 messages 含修复
    user 消息且最终回复正常；
(c) 历史终闸——预置 None 毒历史 → provider 收到的 messages 全部合法；
(d) 自报警全链路——3 连败 → 告警发布 → 冷却期内不重发；
(e) deploy/rollback.sh 存在且 bash -n 语法通过（bash 不在 PATH 则
    pytest.skip）。
"""
from __future__ import annotations

import asyncio
import shutil
import subprocess
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest

import agent.plugins.builtin.alarm_plugin as alarm_plugin_module
from agent.config import Config
from agent.loop import AgentLoop, _EMPTY_REPLY_REPAIR_PROMPT
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

REPO = Path(__file__).resolve().parents[1]
_REPAIR = "你刚才没有给出正式回复或工具调用。请继续：直接回复用户。"
_ALARM_TEXT = (
    "[Isla 自警] 连续 3 轮消息处理失败，请检查 journalctl -u isla-qqbot"
)


# ── (a) Config 新键默认值硬门 ────────────────────────────────────

def test_night11_config_defaults():
    defaults = {f.name: getattr(Config("qwen", "m", "k", ""), f.name)
                for f in fields(Config)}
    # night11 五键：全部默认关/空（默认配置下行为零回归）
    assert defaults["fallback_model"] == ""
    assert defaults["fallback_base_url"] == ""
    assert defaults["web_fetch_allow_domains"] == []
    assert defaults["alarm_channel"] == ""
    assert defaults["alarm_chat_id"] == ""
    # night10 键默认值保持
    assert defaults["enable_shell_tool"] is False
    # night9 键默认值保持（抽样）
    assert defaults["web_stream_delta"] is True
    assert defaults["enable_push_tool"] is False
    assert defaults["delivery_sharded"] is False
    assert defaults["qqbot_stream_preview"] is False
    assert defaults["telegram_delivery"] is False


# ── 共用假 provider ──────────────────────────────────────────────

class ScriptedProvider:
    """按脚本逐项弹出回复；记录每轮收到的 messages。"""

    streams_deltas = False

    def __init__(self, script) -> None:
        self.script = list(script)
        self.calls: list[list[dict]] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls.append([dict(m) for m in messages])
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(tool_calls=None, content=item)


# ── (b) 空回复重试全链路 ─────────────────────────────────────────

def test_empty_reply_retry_full_chain():
    async def flow():
        bus = MessageBus()
        provider = ScriptedProvider([None, "回复正常"])
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        reply = await loop.handle_message(InboundMessage(
            channel="cli", sender="u", chat_id="c", content="第一条"))
        bus.stop()
        return reply, provider

    reply, provider = asyncio.run(flow())
    assert reply.text == "回复正常"
    assert len(provider.calls) == 2  # 重试恰好一次
    assert provider.calls[1] == [
        {"role": "user", "content": "第一条"},
        {"role": "user", "content": _REPAIR},
    ]
    assert _EMPTY_REPLY_REPAIR_PROMPT == _REPAIR


# ── (c) 历史终闸 ─────────────────────────────────────────────────

def test_history_terminal_gate():
    async def flow():
        bus = MessageBus()
        provider = ScriptedProvider(["收到"])
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        loop._history["cli:c"] = [
            {"role": "assistant", "content": None},   # 毒消息
            {"role": "user", "content": None},        # 脏 user
        ]
        await loop.handle_message(InboundMessage(
            channel="cli", sender="u", chat_id="c", content="新消息"))
        bus.stop()
        return provider

    provider = asyncio.run(flow())
    msgs = provider.calls[0]
    assert all(isinstance(m["content"], str) for m in msgs)
    assert msgs[0]["content"] == "（无响应）"   # assistant 毒消息被归一
    assert msgs[1]["content"] == ""             # user None 被置空串


# ── (d) 自报警全链路 ─────────────────────────────────────────────

class FailingProvider:
    streams_deltas = False

    async def chat(self, **kwargs):
        raise RuntimeError("主模型故障")


def test_self_alarm_full_chain(monkeypatch):
    # 恒定时钟（≥ 冷却期初值）：3 连败告警 1 条；第 4 败冷却期内不重发
    monkeypatch.setattr(alarm_plugin_module, "_monotonic", lambda: 100000.0)

    async def flow():
        bus = MessageBus()
        loop = AgentLoop(
            bus=bus, provider=FailingProvider(), tools=ToolRegistry(),
            alarm_channel="qqbot", alarm_chat_id="c2c:owner",
        )
        received: list = []

        async def collector(msg):
            received.append(msg)

        bus.subscribe_outbound("cli", collector)
        bus.subscribe_outbound("qqbot", collector)
        for c in ("m1", "m2", "m3", "m4"):
            await bus.publish_inbound(InboundMessage(
                channel="cli", sender="u", chat_id="c", content=c))
        runner = asyncio.create_task(loop.run())
        dispatch = asyncio.create_task(bus.dispatch_outbound())
        for _ in range(200):
            await asyncio.sleep(0.02)
            if len(received) >= 5 and bus.inbound_size == 0:
                break
        loop.stop()
        bus.stop()
        await asyncio.gather(runner, dispatch, return_exceptions=True)
        return received

    received = asyncio.run(flow())
    alarms = [m for m in received if m.channel == "qqbot"]
    assert len(alarms) == 1  # 3 连败告警 1 条；冷却期内第 4 次失败不重发
    assert alarms[0].chat_id == "c2c:owner"
    assert alarms[0].text == _ALARM_TEXT


# ── (e) deploy/rollback 脚本语法门 ───────────────────────────────

def test_deploy_scripts_exist_and_pass_bash_n():
    deploy = REPO / "automation" / "deploy.sh"
    rollback = REPO / "automation" / "rollback.sh"
    assert deploy.exists()
    assert rollback.exists()
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash 不在 PATH，跳过语法检查")
    for script in (deploy, rollback):
        r = subprocess.run([bash, "-n", str(script)], capture_output=True)
        assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
