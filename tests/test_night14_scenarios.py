"""night14 收尾场景硬门（wake14-e2e-docs）。

全离线：tmp db/注入时钟/假 bus+provider。覆盖：
(a) 零回归——wake_enabled 缺省 build_agent 不装配 wake、零投递；
    scheduler/alarm 语义原样抽样；Config 四键默认值；
(b) 池阈值——低分少量新增不开口；
(c) 全链路——多条高分攒够→soft 注入含选中条目→送达白名单→seen
    记录→再评估零重说；
(d) 每日上限 cap 生效；
(e) 静音窗跳过（含跨夜）；
(f) 治理共享——wake 推送 mark_pushed 后 scheduler 到期任务延后
    （共享冷却记账证据）；
(g) proactive 账本行存在且 delivered；
(h) attempt 崩溃恢复；
(i) 契约 v1.1 不变——inspect Plugin 公开成员期望集合原样（wake 无
    新钩子），与 NOTES/plugin-assumptions.md 第 1 节逐项比对。
"""
from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import main as main_module
from agent.config import Config
from agent.dispatch.inbox import DeliveryInbox
from agent.eventmail import EventMailStore
from agent.loop import AgentLoop
from agent.outbound import OutboundMessage
from agent.plugins.base import Plugin, PluginContext
from agent.plugins.builtin.alarm_plugin import AlarmPlugin
from agent.plugins.builtin.scheduler_plugin import SchedulerPlugin
from agent.plugins.builtin.wake_plugin import WakePlugin
from agent.proactive_governance import ProactiveGovernance
from agent.tools.registry import ToolRegistry
from agent.wake import WakeState
from bus.queue import MessageBus
from channels.qqbot import QQBotChannel
from conftest import ensure_event_loop

TARGET = "qqbot:c2c:owner"
REPO = Path(__file__).resolve().parents[1]


def _local_epoch(spec: str) -> float:
    return time.mktime(time.strptime(spec, "%Y-%m-%d %H:%M:%S"))


BASE = _local_epoch("2026-09-21 12:00:00")
OLD = BASE - 25 * 3600  # 滞留已满 24h 的入箱时刻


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
    streams_deltas = False

    def __init__(self, content="好的") -> None:
        self.content = content

    async def chat(self, *, messages, tools, model, max_tokens, system):
        return SimpleNamespace(tool_calls=None, content=self.content)


def _ctx(bus) -> PluginContext:
    return PluginContext(bus=bus, provider=object(), model="m",
                         max_tokens=1)


def _item(title):
    return {"title": title, "url": f"https://example.com/{title}",
            "summary": "摘要"}


def _wake(tmp_path, *, bus=None, clock=lambda: BASE, cap=0, quiet="",
          keywords=None, governance=None, items=3, created_at=OLD):
    """攒好内容源的 wake 插件（默认 3 条 25h 龄中性条目 ≈1.29 过阈
    值；滞留+衰减叠加口径与 test_wake_plugin 一致）。"""

    mail = EventMailStore(tmp_path / "eventmail.db")
    for i in range(items):
        mail.submit_content("weekly", f"b{i}", [_item(f"文章{i}")],
                            now=created_at)
    state = WakeState(tmp_path / "wake.db")
    gov = governance or ProactiveGovernance(
        targets=[TARGET], cooldown_seconds=3600, clock=clock)
    plugin = WakePlugin(targets=[TARGET], governance=gov,
                        wake_state=state, eventmail=mail, clock=clock,
                        daily_cap=cap, quiet_hours=quiet,
                        keywords=keywords)
    plugin.initialize(_ctx(bus or FakeBus()))
    return plugin, gov, mail, state


# ── (a) 零回归硬门 ────────────────────────────────────────────────

def test_zero_regression_wake_absent_by_default(tmp_path, monkeypatch):
    ensure_event_loop()
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({
        "provider": "qwen", "model": "qwen-max", "api_key": "k",
        "db_path": str(tmp_path / "isla.db"),
        "schedule_targets": [TARGET],
        "schedule_db_path": str(tmp_path / "schedules.db"),
    }), encoding="utf-8")
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    loop, bus = main_module.build_agent(str(cfg))
    names = [p.name for p in loop._plugins.plugins]
    assert "wake" not in names          # 缺省不装配
    assert "scheduler" in names         # scheduler 语义原样
    assert not (tmp_path / "data" / "wake.db").exists()  # 零建库
    loop.stop()
    bus.stop()

    # alarm 链路不受 wake/治理重构影响（原语义抽样）
    bus2 = FakeBus()
    loop2 = AgentLoop(bus=bus2, provider=ScriptedProvider(),
                      tools=ToolRegistry(),
                      alarm_channel="qqbot", alarm_chat_id="c2c:o")
    alarms = [p for p in loop2._plugins.plugins
              if isinstance(p, AlarmPlugin)]
    assert len(alarms) == 1
    loop2.stop()
    bus2.stop()

    # Config 四键默认值（保守关）
    cfg2 = tmp_path / "c2.json"
    cfg2.write_text(json.dumps(
        {"provider": "qwen", "model": "m", "api_key": "k"}),
        encoding="utf-8")
    config = Config.load(cfg2)
    assert config.wake_enabled is False
    assert config.wake_daily_cap == 1
    assert config.wake_quiet_hours == ""
    assert config.wake_interest_keywords == []


# ── (b) 池阈值：低分少量新增不开口 ────────────────────────────────

def test_pool_threshold_low_interest_stays_silent(tmp_path):
    plugin, _gov, _mail, state = _wake(tmp_path, items=2,
                                       keywords=["量子计算"])
    sent = asyncio.run(plugin.tick(BASE))  # 2×0.3 兴趣 ≈0.44 < 1.0
    assert sent == 0
    assert plugin._ctx.bus.inbound == []
    assert state.last_attempt()["outcome"] == "pool_insufficient"


# ── (c) 全链路：攒够→注入→送达→seen→零重说 ───────────────────────

def test_full_chain_accumulate_share_and_dedup(tmp_path):
    plugin, gov, mail, state = _wake(tmp_path)

    assert asyncio.run(plugin.tick(BASE)) == 1
    assert len(plugin._ctx.bus.inbound) == 1
    msg = plugin._ctx.bus.inbound[0]
    assert msg.sender == "wake" and msg.metadata["programmatic"] is True
    assert "【主动分享任务】" in msg.content and "文章" in msg.content
    assert gov.last_push_at == BASE  # 送达即推进全局冷却记账
    shared_id = msg.metadata["job_id"][len("wake:"):]
    assert state.is_seen(shared_id)

    # 再评估：已说条目 seen，剩余 2 条 ≈0.86 不过阈值 → 零重说
    assert asyncio.run(plugin.tick(BASE + 300)) == 0
    assert len(plugin._ctx.bus.inbound) == 1


# ── (d) 每日上限 ──────────────────────────────────────────────────

def test_daily_cap_enforced(tmp_path):
    plugin, _gov, mail, state = _wake(tmp_path, cap=1)
    assert asyncio.run(plugin.tick(BASE)) == 1
    mail.submit_content("weekly", "extra",
                        [_item("加餐A"), _item("加餐B")], now=OLD)
    assert asyncio.run(plugin.tick(BASE + 300)) == 0  # cap=1 已用完
    assert len(plugin._ctx.bus.inbound) == 1
    assert state.last_attempt()["attempt_id"] == f"wake-{int(BASE)}"


# ── (e) 静音窗跳过 ────────────────────────────────────────────────

def test_quiet_window_skips_evaluation(tmp_path):
    late = _local_epoch("2026-09-21 23:30:00")
    plugin, _gov, _mail, state = _wake(
        tmp_path, quiet="23:00-08:00", created_at=late - 25 * 3600)
    assert asyncio.run(plugin.tick(late)) == 0
    assert plugin._ctx.bus.inbound == []
    assert state.last_attempt() is None  # 静音跳过：attempt 未开
    out = _local_epoch("2026-09-22 08:00:00")
    plugin._clock = lambda: out
    assert asyncio.run(plugin.tick(out)) == 1  # 出窗即正常开口


# ── (f) 治理共享：wake 推送推进全局冷却 → scheduler 任务延后 ──────

def test_shared_cooldown_defers_scheduler_jobs(tmp_path):
    ensure_event_loop()
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                              clock=lambda: BASE)
    wake, _gov, _mail, _state = _wake(tmp_path, governance=gov)
    scheduler = SchedulerPlugin(
        targets=[TARGET], cooldown_seconds=3600,
        db_path=str(tmp_path / "schedules.db"), clock=lambda: BASE,
        governance=gov)
    scheduler.initialize(_ctx(FakeBus()))
    scheduler.create_job(
        name="到期活", trigger="at", payload="任务内容", channel="qqbot",
        chat_id="c2c:owner",
        at_time=time.strftime("%Y-%m-%dT%H:%M:%S",
                              time.localtime(BASE + 60)),
        now=BASE)
    assert asyncio.run(wake.tick(BASE)) == 1  # wake 推送记账
    assert scheduler.governance is wake.governance  # 共享实例
    assert asyncio.run(scheduler.tick(BASE + 60)) == 0  # 冷却内延后
    job = scheduler.store.list_jobs()[0]
    assert job["last_status"] == "deferred"
    assert job["next_fire"] == BASE + 3600  # 延后到冷却结束（不丢）


# ── (g) proactive 账本行存在且 delivered ──────────────────────────

def test_proactive_ledger_row_delivered(tmp_path):
    class FakeApi:
        async def send_c2c_message(self, openid, content, msg_seq,
                                   msg_id=None):
            return {"id": "M"}

    inbox = DeliveryInbox(tmp_path / "inbox-qqbot.db")
    channel = QQBotChannel(bus=MessageBus(), api=FakeApi(),
                           allow_from=["OPENID1"], inbox=inbox)
    asyncio.run(channel._on_response(OutboundMessage(
        channel="qqbot", role="assistant", chat_id="c2c:OPENID1",
        text="主动直投")))
    rows = inbox._conn.execute(
        "SELECT delivery_id, status FROM deliveries").fetchall()
    assert len(rows) == 1
    delivery_id, status = rows[0]
    assert re.fullmatch(r"qqbot\|c2c:OPENID1\|p\d+(\.\d+)?", delivery_id)
    assert status == "delivered"


# ── (h) attempt 崩溃恢复 ──────────────────────────────────────────

def test_attempt_crash_recovery(tmp_path):
    plugin, _gov, _mail, state = _wake(tmp_path)
    state.begin_attempt("legacy", BASE - 100)  # 模拟崩溃遗留 checking
    assert asyncio.run(plugin.tick(BASE)) == 1  # 恢复后照常开口
    att = state.last_attempt()
    assert att["attempt_id"].startswith("wake-")
    assert att["outcome"] == "shared"


# ── (i) 契约 v1.1 不变（wake 无新钩子） ───────────────────────────

def test_plugin_contract_v1_1_unchanged_by_wake(tmp_path):
    # 与 NOTES/plugin-assumptions.md 第 1 节冻结清单逐项一致
    # （当前 v1.2）；wake 上线不添加任何钩子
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
    assert inspect.iscoroutinefunction(Plugin.start)
    assert not inspect.iscoroutinefunction(Plugin.terminate)
    notes = (REPO / "NOTES" / "plugin-assumptions.md").read_text(
        encoding="utf-8")
    assert "`async start(ctx: PluginContext) -> None`" in notes
    # wake 实例遵守契约：不贡献工具、不声明历史特权、名字唯一
    wake, _gov, _mail, _state = _wake(tmp_path)
    assert wake.contribute_tools() == []
    assert wake.contribute_prompt_blocks() == []
    assert wake.rewrites_history is False
    assert wake.name == "wake"
