"""night14 wake14-plugin：WakePlugin + config 四键 + 装配测试。

全离线：注入时钟（tick 直调不真 sleep，静音窗用本地时刻构造 epoch）、
tmp sqlite（eventmail/wake/schedules 三库）、假 bus（记录
inbound/outbound）。覆盖：全链路（攒够→注入含条目→seen 去重零重
说）、滞留 24h 过滤、池阈值不开口、每日上限（含跨日重置）、静音窗
（含跨夜窗）、共享冷却（wake mark_pushed 后 scheduler 任务 defer）、
崩溃恢复后继续、build_agent 装配门（默认关零装配 / 开关联动 / 共享
治理实例）。
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

import main as main_module
from agent.config import Config
from agent.eventmail import EventMailStore
from agent.loop import AgentLoop
from agent.plugins.base import PluginContext
from agent.plugins.builtin.scheduler_plugin import SchedulerPlugin
from agent.plugins.builtin.wake_plugin import WakePlugin
from agent.proactive_governance import ProactiveGovernance
from agent.tools.registry import ToolRegistry
from agent.wake import WakeState
from bus.queue import MessageBus
from conftest import ensure_event_loop

TARGET = "qqbot:c2c:owner"


def _local_epoch(spec: str) -> float:
    """本地墙钟时刻 → epoch（测试不依赖机器时区）。"""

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


def _ctx(bus) -> PluginContext:
    return PluginContext(bus=bus, provider=object(), model="m",
                         max_tokens=1)


def _item(title, summary="摘要内容"):
    return {"title": title, "url": f"https://example.com/{title}",
            "summary": summary}


def _plugin(tmp_path, *, bus=None, clock=lambda: BASE, cap=0,
            quiet="", keywords=None, governance=None, items=3,
            created_at=OLD, residence_hours=None):
    # 默认 3 条 25h 龄中性条目：单条质量 0.693×2^(-25/36)≈0.429，
    # 3 条 ≈1.29 恰过阈值 1.0（滞留+衰减叠加后的口径，全文件统一）
    mail = EventMailStore(tmp_path / "eventmail.db")
    batches = {}
    for i in range(items):
        batches[f"b{i}"] = [_item(f"文章{i}")]
    for batch, batch_items in batches.items():
        mail.submit_content("weekly", batch, batch_items, now=created_at)
    state = WakeState(tmp_path / "wake.db")
    gov = governance or ProactiveGovernance(
        targets=[TARGET], cooldown_seconds=3600, clock=clock)
    extra = ({"residence_hours": residence_hours}
             if residence_hours is not None else {})
    plugin = WakePlugin(
        targets=[TARGET], governance=gov, wake_state=state,
        eventmail=mail, clock=clock, daily_cap=cap,
        quiet_hours=quiet, keywords=keywords, **extra)
    plugin.initialize(_ctx(bus or FakeBus()))
    return plugin, gov, mail, state


# ── 全链路：攒够 → 注入含条目 → seen 去重零重说 ───────────────────

def test_full_chain_share_and_seen_dedup(tmp_path):
    plugin, gov, mail, state = _plugin(tmp_path)

    sent = asyncio.run(plugin.tick(BASE))
    assert sent == 1
    assert len(plugin._ctx.bus.inbound) == 1
    msg = plugin._ctx.bus.inbound[0]
    assert msg.channel == "qqbot" and msg.chat_id == "c2c:owner"
    assert msg.sender == "wake"
    assert msg.metadata["programmatic"] is True
    assert msg.metadata["job_id"].startswith("wake:")
    assert "【主动分享任务】" in msg.content
    assert "文章" in msg.content  # 注入含选中条目
    assert "来源：weekly" in msg.content
    assert "推送与调度类工具不可用" in msg.content  # 围栏提示（night21 sanctioned，原断言"不要调用任何工具"）
    shared_id = msg.metadata["job_id"][len("wake:"):]
    assert state.is_seen(shared_id) is True
    assert gov.last_push_at == BASE  # 全局冷却记账推进
    att = state.last_attempt()
    assert att["status"] == "finished" and att["outcome"] == "shared"

    # 再评估：剩余 2 条（2×0.429≈0.86 < 阈值 1.0）→ 池不足；已说过
    # 那条已 seen，零重说
    sent = asyncio.run(plugin.tick(BASE + 300))
    assert sent == 0
    assert len(plugin._ctx.bus.inbound) == 1  # 没有第二次注入
    assert state.last_attempt()["outcome"] == "pool_insufficient"


def test_seen_items_skipped_no_due(tmp_path):
    plugin, _gov, _mail, state = _plugin(tmp_path, items=2)
    # 预标全部未读为已说 → 评估无新增
    for item in plugin._eventmail.unsettled_content():
        state.mark_seen(item["mail_id"])
    sent = asyncio.run(plugin.tick(BASE))
    assert sent == 0
    assert plugin._ctx.bus.inbound == []
    assert state.last_attempt()["outcome"] == "no_due"


# ── 滞留 24h 与池阈值 ─────────────────────────────────────────────

def test_residence_under_24h_not_eligible(tmp_path):
    fresh = BASE - 2 * 3600
    plugin, _gov, _mail, state = _plugin(tmp_path, items=3,
                                         created_at=fresh)
    sent = asyncio.run(plugin.tick(BASE))
    assert sent == 0  # 全部 <24h 滞留 → 不合格 → no_due
    assert plugin._ctx.bus.inbound == []
    assert state.last_attempt()["outcome"] == "no_due"


def test_residence_hours_zero_shares_fresh_content(tmp_path):
    # owner 轮后调整（2026-09-29 键化）：residence_hours=0 = 不滞留，
    # 刚入箱（0h 龄）内容立即可分享（3 条中性 0.5 新条目 × 0.693
    # ≈2.08 > 阈值 1.0）
    plugin, _gov, _mail, _state = _plugin(tmp_path, items=3,
                                          created_at=BASE,
                                          residence_hours=0)
    assert asyncio.run(plugin.tick(BASE)) == 1
    assert len(plugin._ctx.bus.inbound) == 1


def test_residence_hours_default_keeps_24h_gate(tmp_path):
    # 默认参（24h）语义零回归：0h 龄新条目仍被滞留门槛拦下
    plugin, _gov, _mail, state = _plugin(tmp_path, items=3,
                                         created_at=BASE)
    assert asyncio.run(plugin.tick(BASE)) == 0
    assert state.last_attempt()["outcome"] == "no_due"


def test_pool_threshold_insufficient_low_interest(tmp_path):
    # keywords 命中 0.3 兴趣：2 条 × 0.357 ≈ 0.714 < 1.0 → 不开口
    plugin, _gov, _mail, state = _plugin(
        tmp_path, items=2, keywords=["量子计算"])
    sent = asyncio.run(plugin.tick(BASE))
    assert sent == 0
    assert plugin._ctx.bus.inbound == []
    assert state.last_attempt()["outcome"] == "pool_insufficient"


def test_keyword_hit_boosts_interest(tmp_path):
    # 命中 0.8（25h 龄质量 ≈0.995）+ 未命中 0.3（≈0.221）→ 池 1.22
    # 过阈值；注入内容选中排序最高的命中条目
    plugin, _gov, _mail, _state = _plugin(tmp_path, items=2,
                                          keywords=["文章0"])
    sent = asyncio.run(plugin.tick(BASE))
    assert sent == 1
    assert "文章0" in plugin._ctx.bus.inbound[0].content


# ── 每日上限（本地日期计数；0=不限；跨日重置） ────────────────────

def test_daily_cap_blocks_second_share_same_day(tmp_path):
    plugin, _gov, _mail, state = _plugin(tmp_path, cap=1)
    assert asyncio.run(plugin.tick(BASE)) == 1
    # 追加两条新的够格内容（池重新攒够）
    plugin._eventmail.submit_content(
        "weekly", "extra", [_item("加餐A"), _item("加餐B")],
        now=OLD)
    sent = asyncio.run(plugin.tick(BASE + 300))
    assert sent == 0  # cap=1 已用完
    assert len(plugin._ctx.bus.inbound) == 1
    # 上限检查在 attempt begin 之前：无新 attempt
    assert state.last_attempt()["outcome"] == "shared"
    assert state.last_attempt()["attempt_id"] == f"wake-{int(BASE)}"


def test_daily_cap_zero_unlimited_and_resets_next_day(tmp_path):
    plugin, _gov, _mail, _state = _plugin(tmp_path, cap=0, items=4)
    assert asyncio.run(plugin.tick(BASE)) == 1
    assert asyncio.run(plugin.tick(BASE + 300)) == 1  # cap=0 不限
    # 跨日本地日期重置：cap=1 的插件次日可再分享
    p1, _g1, _m1, _s1 = _plugin(tmp_path / "cap1", cap=1)
    tomorrow = _local_epoch("2026-09-22 00:30:00")
    old2 = tomorrow - 25 * 3600
    p1._eventmail.submit_content(
        "weekly", "late",
        [_item("晚来1"), _item("晚来2")], now=old2)
    assert asyncio.run(p1.tick(tomorrow)) == 1


# ── 静音窗（含跨夜；只约束 wake） ─────────────────────────────────

def test_quiet_window_overnight_skips(tmp_path):
    late = _local_epoch("2026-09-21 23:30:00")
    plugin, _gov, _mail, state = _plugin(
        tmp_path, quiet="23:00-08:00", created_at=late - 25 * 3600)
    assert asyncio.run(plugin.tick(late)) == 0  # 跨夜窗深夜侧
    deep = _local_epoch("2026-09-22 02:00:00")
    assert asyncio.run(plugin.tick(deep)) == 0  # 凌晨侧
    edge = _local_epoch("2026-09-22 07:59:00")
    assert asyncio.run(plugin.tick(edge)) == 0
    assert plugin._ctx.bus.inbound == []
    assert state.last_attempt() is None  # 静音跳过：attempt 未开
    # 08:00 出窗 → 正常评估并开口
    out = _local_epoch("2026-09-22 08:00:00")
    plugin._clock = lambda: out
    assert asyncio.run(plugin.tick(out)) == 1


def test_quiet_window_normal_span_and_bad_format(tmp_path):
    noon = _local_epoch("2026-09-21 13:00:00")
    plugin, _gov, _mail, _state = _plugin(
        tmp_path, quiet="12:00-14:00", created_at=noon - 25 * 3600)
    assert asyncio.run(plugin.tick(noon)) == 0
    with pytest.raises(ValueError, match="wake_quiet_hours"):
        _plugin(tmp_path / "bad", quiet="25:00-99:99")


# ── 治理共享：wake mark_pushed 后 scheduler 任务 defer ────────────

def test_shared_cooldown_scheduler_defers_after_wake(tmp_path):
    ensure_event_loop()
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                              clock=lambda: BASE)
    plugin, _gov, _mail, _state = _plugin(tmp_path, governance=gov)
    scheduler = SchedulerPlugin(
        targets=[TARGET], cooldown_seconds=3600,
        db_path=str(tmp_path / "schedules.db"), clock=lambda: BASE,
        governance=gov)
    scheduler.initialize(_ctx(FakeBus()))
    scheduler.create_job(
        name="任务", trigger="at", payload="到期活", channel="qqbot",
        chat_id="c2c:owner",
        at_time=time.strftime("%Y-%m-%dT%H:%M:%S",
                              time.localtime(BASE + 60)),
        now=BASE)
    # wake 先分享（记账推进全局冷却）
    assert asyncio.run(plugin.tick(BASE)) == 1
    assert gov.last_push_at == BASE
    # scheduler 到期任务撞上共享冷却 → defer 不丢
    sent = asyncio.run(scheduler.tick(BASE + 60))
    assert sent == 0
    job = scheduler.store.list_jobs()[0]
    assert job["last_status"] == "deferred"
    assert job["next_fire"] == BASE + 3600


# ── 崩溃恢复后继续 ────────────────────────────────────────────────

def test_crash_recovery_then_continue(tmp_path):
    plugin, _gov, _mail, state = _plugin(tmp_path)
    # 模拟上轮 tick 中途崩溃：遗留 checking attempt
    state.begin_attempt("legacy", BASE - 100)
    assert state.last_attempt()["outcome"] == "checking"
    sent = asyncio.run(plugin.tick(BASE))
    assert sent == 1  # 恢复后照常开口
    att = state.last_attempt()
    assert att["attempt_id"].startswith("wake-")  # 遗留行已被接管
    assert att["outcome"] == "shared"


# ── build_agent 装配门 ────────────────────────────────────────────

def _write_config(tmp_path: Path, wake_enabled, targets) -> str:
    config_path = tmp_path / "config.json"
    data = {
        "provider": "qwen", "model": "qwen-max", "api_key": "k",
        "db_path": str(tmp_path / "isla.db"),
    }
    if targets is not None:
        data["schedule_targets"] = targets
        data["schedule_db_path"] = str(tmp_path / "schedules.db")
    if wake_enabled is not None:
        data["wake_enabled"] = wake_enabled
    config_path.write_text(json.dumps(data), encoding="utf-8")
    return str(config_path)


def _build(tmp_path, monkeypatch, wake_enabled, targets):
    ensure_event_loop()
    config_path = _write_config(tmp_path, wake_enabled, targets)
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    loop, bus = main_module.build_agent(config_path)
    return loop, bus


def _plugin_by_name(loop, name):
    return next((p for p in loop._plugins.plugins if p.name == name),
                None)


def test_wiring_default_off_no_wake(tmp_path, monkeypatch):
    loop, bus = _build(tmp_path, monkeypatch, None, [TARGET])
    assert _plugin_by_name(loop, "wake") is None
    assert _plugin_by_name(loop, "scheduler") is not None
    assert not (tmp_path / "data" / "wake.db").exists()  # 零装配零建库
    loop.stop()
    bus.stop()


def test_wiring_enabled_registers_after_scheduler_with_shared_governance(
        tmp_path, monkeypatch):
    loop, bus = _build(tmp_path, monkeypatch, True, [TARGET])
    scheduler = _plugin_by_name(loop, "scheduler")
    wake = _plugin_by_name(loop, "wake")
    assert isinstance(wake, WakePlugin)
    assert loop._plugins.plugins[-1] is wake  # wake 在 scheduler 之后
    assert wake.governance is scheduler.governance  # 共享同一治理实例
    assert isinstance(wake.state, WakeState)
    assert isinstance(wake._eventmail, EventMailStore)
    assert wake._eventmail is scheduler._eventmail  # 共用同一信箱连接
    # 治理默认（owner 指示 2026-09-23）：冷却 0 + 每日主动上限 30
    assert scheduler.governance.cooldown_seconds == 0
    assert scheduler.governance.daily_cap == 30
    loop.stop()
    bus.stop()
    wake._eventmail.close()


def test_wiring_enabled_without_targets_registers_nothing(
        tmp_path, monkeypatch):
    loop, bus = _build(tmp_path, monkeypatch, True, None)
    assert _plugin_by_name(loop, "wake") is None
    assert _plugin_by_name(loop, "scheduler") is None
    loop.stop()
    bus.stop()


# ── config 四键读取与校验 ─────────────────────────────────────────

def test_config_four_keys_load_and_validate(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "provider": "qwen", "model": "m", "api_key": "k",
        "wake_enabled": True, "wake_daily_cap": 0,
        "wake_quiet_hours": "23:00-08:00",
        "wake_interest_keywords": ["AI", "agent"],
    }), encoding="utf-8")
    config = Config.load(config_path)
    assert config.wake_enabled is True
    assert config.wake_daily_cap == 0  # 0 = 不设上限（校验特例）
    assert config.wake_quiet_hours == "23:00-08:00"
    assert config.wake_interest_keywords == ["AI", "agent"]

    config_path.write_text(json.dumps({
        "provider": "qwen", "model": "m", "api_key": "k",
        "wake_daily_cap": -1,  # ≤0 = 不设上限（校验特例同 consolidation）
    }), encoding="utf-8")
    assert Config.load(config_path).wake_daily_cap == -1

    config_path.write_text(json.dumps({
        "provider": "qwen", "model": "m", "api_key": "k",
        "wake_daily_cap": "many",  # 类型错误照常 fail-loud
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="wake_daily_cap"):
        Config.load(config_path)


# ── 全局每日主动上限（owner 指示 2026-09-23，共享 governance 账本） ─

def test_global_daily_cap_skips_evaluation(tmp_path):
    # 3 条 25h 龄 ≈1.29 本应开口（见 full_chain 用例）；全局账本达限
    # 时跳过评估——池条目留待新账本日，不丢
    plugin, gov, mail, state = _plugin(tmp_path)
    gov.daily_cap = 1
    gov.mark_pushed(BASE)  # 模拟当日已有主动投递（如 scheduler 早报）
    assert asyncio.run(plugin.tick(BASE)) == 0
    assert plugin._ctx.bus.inbound == []
    mail.close()
    plugin.terminate()
