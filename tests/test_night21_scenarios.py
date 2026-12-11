"""night21 收尾场景硬门（night21-e2e-docs）。

全离线：tmp eventmail + ScriptedProvider 带 tool_calls 两段脚本 +
假 bus/注入时钟。覆盖：
(a) programmatic soft 回合真调 inbox——两段脚本（调 inbox → 汇报），
    回复含真实条目标题且工具结果在回合内可见；
(b) programmatic 工具 schema：含 inbox/web_fetch，不含
    schedule/push_message/list_schedules/cancel_schedule；
(c) soft/wake 模板不含「不要调用任何工具」且含
    「推送与调度类工具不可用」；
(d) digest: 到点发送正文，确认送达后结算；
(e) inbox settle 与 digest 消费先到先得（互斥不双花）；
(f) 契约 v1.1 不变 inspect（inbox 是工具不是插件钩子）；
(g) night13/night14 语义抽样（scheduler tick 投递、wake 池阈值）。
"""
from __future__ import annotations

import asyncio
import inspect
import time
from pathlib import Path
from types import SimpleNamespace

from agent.eventmail import EventMailStore
from agent.loop import AgentLoop
from agent.outbound import SCHEDULER_DIGEST
from agent.plugins.base import Plugin, PluginContext
from agent.plugins.builtin.scheduler_plugin import (
    _DIGEST_HEADER,
    _SOFT_DISABLED_TOOLS,
    _SOFT_TEMPLATE,
    SchedulerPlugin,
)
from agent.plugins.builtin.wake_plugin import _WAKE_TEMPLATE, WakePlugin
from agent.proactive_governance import ProactiveGovernance
from agent.tools.base import Tool
from agent.tools.inbox import InboxTool
from agent.tools.registry import ToolRegistry
from agent.tools.web_fetch import WebFetchTool
from agent.wake import WakeState

BASE = 1_700_000_000.0
TARGET = "qqbot:c2c:owner"
SRC = "ruanyifeng-weekly"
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

    async def publish_inbound_confirmed(self, msg) -> bool:
        await self.publish_inbound(msg)
        return True


class TwoStageProvider:
    """两段脚本：第 1 段发起 inbox 工具调用，第 2 段基于工具结果汇报。"""

    streams_deltas = False

    def __init__(self, final: str) -> None:
        self.final = final
        self.calls = 0
        self.request_messages: list[list[dict]] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls += 1
        self.request_messages.append([dict(m) for m in messages])
        if self.calls == 1:
            return SimpleNamespace(tool_calls=[SimpleNamespace(
                id="t1", name="inbox", arguments={"action": "list"},
            )], content="")
        return SimpleNamespace(tool_calls=None, content=self.final)


class OneShotProvider:
    streams_deltas = False

    def __init__(self, content="好的") -> None:
        self.content = content
        self.calls: list[dict] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls.append({"messages": [dict(m) for m in messages],
                           "tools": tools, "system": system})
        return SimpleNamespace(tool_calls=None, content=self.content)


def _ctx(bus) -> PluginContext:
    return PluginContext(bus=bus, provider=OneShotProvider(), model="m", max_tokens=4000)


def _plugin(tmp_path, eventmail=None):
    plugin = SchedulerPlugin(
        targets=[TARGET], cooldown_seconds=0,
        db_path=str(tmp_path / "schedules.db"), clock=lambda: BASE,
        eventmail=eventmail)
    plugin.initialize(_ctx(FakeBus()))
    return plugin


def _seed(em, titles, src=SRC, start=BASE):
    items = [{"title": t, "url": f"https://r.example/{i}", "summary": f"摘要{i}"}
             for i, t in enumerate(titles)]
    em.submit_content(src, f"b{start}-{len(titles)}", items, now=start)
    return [r["mail_id"] for r in em.unsettled_content()]


def _soft_loop_job(plugin, payload="读 inbox 未读做早报", fire=BASE + 60):
    return plugin.create_job(
        name="早报", trigger="at", payload=payload, channel="qqbot",
        chat_id="c2c:owner", mode="soft", at_time=_iso(fire), now=BASE)


def _loop_with(registry, provider, tmp_path):
    loop = AgentLoop(bus=FakeBus(), provider=provider, tools=registry,
                     schedule_targets=[TARGET],
                     schedule_db_path=str(tmp_path / "loop-s.db"))
    return loop


# ── (a) programmatic soft 回合真调 inbox（两段脚本全链） ───────────

def test_programmatic_soft_round_really_calls_inbox(tmp_path):
    async def flow():
        em = EventMailStore(tmp_path / "eventmail.db")
        _seed(em, ["周刊第 400 期", "周刊第 401 期"])
        provider = TwoStageProvider(final="早报：周刊第 400 期值得一读。")
        registry = ToolRegistry()
        registry.register(InboxTool(em))
        registry.register(WebFetchTool())
        loop = _loop_with(registry, provider, tmp_path)
        plugin = loop._plugins.plugins[-1]
        plugin._eventmail = em
        plugin._clock = lambda: BASE
        loop._ensure_plugins_initialized()
        _soft_loop_job(plugin)
        assert await plugin.tick(BASE + 60) == 1
        assert len(plugin._ctx.bus.inbound) == 1
        reply = await loop.handle_message(plugin._ctx.bus.inbound[0])
        loop.stop()
        em.close()
        return provider, reply

    provider, reply = asyncio.run(flow())
    assert provider.calls == 2  # 调 inbox → 汇报（真两段）
    # 工具结果在回合内可见：第 2 段请求里有 role=tool 消息（真实条目）
    tool_msgs = [m for m in provider.request_messages[1]
                 if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert "周刊第 400 期" in tool_msgs[0]["content"]
    assert "mail_id=" in tool_msgs[0]["content"]
    # 回复含真实条目标题
    assert "周刊第 400 期" in reply.text
    assert reply.chat_id == "c2c:owner"


# ── (b) programmatic 工具 schema 正/反面 ─────────────────────────

def test_programmatic_schema_allows_read_blocks_fence(tmp_path):
    async def flow():
        em = EventMailStore(tmp_path / "eventmail.db")
        provider = OneShotProvider()
        registry = ToolRegistry()
        registry.register(InboxTool(em))
        registry.register(WebFetchTool())
        loop = _loop_with(registry, provider, tmp_path)
        plugin = loop._plugins.plugins[-1]
        plugin._eventmail = em
        plugin._clock = lambda: BASE
        loop._ensure_plugins_initialized()
        _soft_loop_job(plugin)
        await plugin.tick(BASE + 60)
        reply = await loop.handle_message(plugin._ctx.bus.inbound[0])
        loop.stop()
        em.close()
        return provider, reply

    provider, reply = asyncio.run(flow())
    names = {t["function"]["name"] for t in provider.calls[0]["tools"]}
    assert {"inbox", "web_fetch"} <= names
    assert names.isdisjoint(_SOFT_DISABLED_TOOLS)


# ── (c) soft/wake 回合工具围栏 ──────────────────────────────────

def test_tool_using_templates_fence_text():
    for text in (_SOFT_TEMPLATE.format(payload="晨间问候"),
                 _WAKE_TEMPLATE.format(title="t", summary="s",
                                       source="weekly")):
        assert "不要调用任何工具" not in text
        assert "推送与调度类工具不可用" in text


# ── (d) digest: 发送正文并在确认后结算 ───────────────────────────

def test_digest_publishes_content_and_settles_on_confirmation(tmp_path):
    em = EventMailStore(tmp_path / "eventmail.db")
    mail_id, = _seed(em, ["周刊第 400 期"])
    plugin = _plugin(tmp_path, eventmail=em)
    job = _soft_loop_job(plugin, payload="digest:早报")
    assert asyncio.run(plugin.tick(BASE + 60)) == 1
    msg, = plugin._ctx.bus.inbound
    assert msg.content.splitlines() == [
        _DIGEST_HEADER.format(theme="早报"),
        f"1. [{SRC}] 周刊第 400 期  https://r.example/0",
    ]
    assert msg.metadata["programmatic"] is True
    assert msg.metadata["source_kind"] == SCHEDULER_DIGEST
    assert msg.metadata["expression_id"].startswith(f"digest:{job['id']}:")
    assert em.unsettled_content() == []
    detail = {t["action"]: t["detail"]
              for t in em.transitions_for(mail_id)}
    assert detail["delivered"]["settlement_ref"] == msg.metadata["expression_id"]
    assert plugin.store.get_job(job["id"])["enabled"] == 0
    em.close()
    plugin.terminate()


# ── (e) inbox settle 与 digest 消费先到先得（互斥不双花） ──────────

def test_inbox_and_digest_first_consumer_wins(tmp_path):
    # inbox 先手：settle 后 digest 到点空仓 → 静默跳过零注入
    em = EventMailStore(tmp_path / "em1.db")
    ids = _seed(em, ["先手条目"])
    plugin = _plugin(tmp_path, eventmail=em)
    _soft_loop_job(plugin, payload="digest:早报")
    out = asyncio.run(InboxTool(em).execute(
        action="settle", mail_ids=ids))
    assert "已结算 1 条" in out
    assert asyncio.run(plugin.tick(BASE + 60)) == 0
    assert plugin._ctx.bus.inbound == []
    em.close()
    plugin.terminate()

    # digest 先手：digest 消费后 inbox list 空箱
    em2 = EventMailStore(tmp_path / "em2.db")
    _seed(em2, ["先到条目"], start=BASE + 100)
    plugin2 = _plugin(tmp_path / "p2", eventmail=em2)
    _soft_loop_job(plugin2, payload="digest:早报")
    assert asyncio.run(plugin2.tick(BASE + 160)) == 1
    listing = asyncio.run(InboxTool(em2).execute(action="list"))
    assert "信箱是空的" in listing
    em2.close()
    plugin2.terminate()


# ── (f) 契约 v1.1 不变 inspect：inbox 是工具不是钩子 ──────────────

def test_inbox_is_tool_not_plugin_hook(tmp_path):
    assert issubclass(InboxTool, Tool)
    assert not issubclass(InboxTool, Plugin)
    assert not hasattr(InboxTool, "contribute_tools")  # 非钩子贡献者
    assert not hasattr(InboxTool, "start")             # 无插件生命周期
    # 走 tools.register 工具面（非 register_plugin 钩子面）
    reg = ToolRegistry()
    em = EventMailStore(tmp_path / "eventmail.db")
    reg.register(InboxTool(em))
    assert "inbox" in reg._tools
    # 契约冻结清单文档锚点仍在（v1.1 未被本轮改动）
    notes = (REPO / "NOTES" / "plugin-assumptions.md").read_text(
        encoding="utf-8")
    assert "`async start(ctx: PluginContext) -> None`" in notes
    assert "v1.1" in notes
    em.close()


# ── (g) night13/night14 语义抽样 ─────────────────────────────────

def test_night13_scheduler_tick_delivery_sampling(tmp_path):
    plugin = _plugin(tmp_path)
    plugin.create_job(
        name="提醒", trigger="at", payload="该喝水了", channel="qqbot",
        chat_id="c2c:owner", mode="instant", at_time=_iso(BASE + 30),
        now=BASE)
    assert asyncio.run(plugin.tick(BASE + 30)) == 1
    assert [m.text for m in plugin._ctx.bus.outbound] == ["该喝水了"]
    plugin.terminate()


def test_night14_wake_pool_threshold_sampling(tmp_path):
    OLD = BASE - 25 * 3600  # 25h 龄：单条 0.693×2^(-25/36)≈0.429

    def _wake(n, path):
        mail = EventMailStore(path / "eventmail.db")
        for i in range(n):
            mail.submit_content("weekly", f"b{i}", [{
                "title": f"文章{i}", "url": f"https://e.com/{i}",
                "summary": "摘要"}], now=OLD)
        plugin = WakePlugin(
            targets=[TARGET],
            governance=ProactiveGovernance(
                targets=[TARGET], cooldown_seconds=3600,
                clock=lambda: BASE),
            wake_state=WakeState(path / "wake.db"), eventmail=mail,
            clock=lambda: BASE)
        plugin.initialize(_ctx(FakeBus()))
        return plugin, mail

    # 2 条 ≈0.858 < 阈值 1.0 → 不开口
    low, mail_low = _wake(2, tmp_path / "low")
    assert asyncio.run(low.tick(BASE)) == 0
    assert low._ctx.bus.inbound == []
    mail_low.close()
    low.terminate()
    # 3 条 ≈1.29 过阈 → 开口注入（【主动分享任务】）
    high, mail_high = _wake(3, tmp_path / "high")
    assert asyncio.run(high.tick(BASE)) == 1
    msg = high._ctx.bus.inbound[0]
    assert msg.metadata["programmatic"] is True
    assert "【主动分享任务】" in msg.content
    mail_high.close()
    high.terminate()
