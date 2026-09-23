"""night14 wake14-governance：共享治理 ProactiveGovernance 测试。

全离线：零 I/O 纯记账对象 + 注入 clock。覆盖：白名单判定、缺省目标
解析（唯一自动填/多目标要求显式/空白名单报未配置）、冷却记账
（mark 后冷却内 True、过期 False）、count_targets、共享实例双消费
者记账一致（A mark_pushed 后 B 冷却内——wake 与 scheduler 共用全局
间隔的语义锚点）、Alert 豁免不经记账的原语边界。
"""
from __future__ import annotations

import pytest

from agent.proactive_governance import ProactiveGovernance

BASE = 1_700_000_000.0
TARGET = "qqbot:c2c:owner"


def _gov(targets=(TARGET,), cooldown=3600):
    return ProactiveGovernance(targets=list(targets),
                               cooldown_seconds=cooldown,
                               clock=lambda: BASE)


# ── 白名单 ────────────────────────────────────────────────────────

def test_target_allowed():
    gov = _gov()
    assert gov.target_allowed("qqbot", "c2c:owner") is True
    assert gov.target_allowed("qqbot", "c2c:stranger") is False
    assert gov.target_allowed("telegram", "c2c:owner") is False


def test_count_targets_and_empty_whitelist():
    assert _gov().count_targets() == 1
    empty = _gov(targets=[])
    assert empty.count_targets() == 0
    assert empty.target_allowed("qqbot", "c2c:owner") is False


# ── 缺省目标解析（语义随迁自 night13） ────────────────────────────

def test_resolve_target_explicit_passthrough():
    assert _gov().resolve_target("qq", "group:123") == ("qq", "group:123")


def test_resolve_target_unique_autofill():
    gov = _gov(targets=["qqbot:c2c:owner"])
    assert gov.resolve_target(None, None) == ("qqbot", "c2c:owner")
    assert gov.resolve_target("qqbot", None) == ("qqbot", "c2c:owner")
    assert gov.resolve_target(None, "c2c:owner") == ("qqbot", "c2c:owner")


def test_resolve_target_empty_whitelist_raises():
    with pytest.raises(ValueError, match="未配置"):
        _gov(targets=[]).resolve_target(None, None)


def test_resolve_target_multiple_requires_explicit():
    gov = _gov(targets=["qqbot:c2c:a", "qqbot:c2c:b"])
    with pytest.raises(ValueError, match="未明确"):
        gov.resolve_target(None, None)


# ── 冷却记账 ──────────────────────────────────────────────────────

def test_cooldown_accounting_window():
    gov = _gov(cooldown=3600)
    assert gov.cooldown_active(BASE) is False  # 从未投递，不挡首条
    gov.mark_pushed(BASE)
    assert gov.last_push_at == BASE
    assert gov.cooldown_active(BASE + 3599) is True   # 冷却内
    assert gov.cooldown_active(BASE + 3600) is False  # 恰好过期
    assert gov.cooldown_active(BASE + 3601) is False


def test_mark_pushed_overwrites_timestamp():
    gov = _gov(cooldown=60)
    gov.mark_pushed(BASE)
    gov.mark_pushed(BASE + 30)
    assert gov.cooldown_active(BASE + 89) is True
    assert gov.cooldown_active(BASE + 91) is False


# ── 共享实例：双消费者记账一致（wake + scheduler 共用全局间隔） ───

def test_shared_instance_consumers_share_accounting():
    gov = _gov(cooldown=3600)
    consumer_a = gov  # 装配方注入同一实例（等价 SchedulerPlugin/WakePlugin）
    consumer_b = gov
    assert consumer_b.cooldown_active(BASE + 1) is False
    consumer_a.mark_pushed(BASE + 1)
    # B 侧立即感知冷却（全局记账，不各记各的）
    assert consumer_b.cooldown_active(BASE + 2) is True
    assert consumer_b.last_push_at == BASE + 1


def test_distinct_instances_do_not_share():
    a = _gov(cooldown=3600)
    b = _gov(cooldown=3600)
    a.mark_pushed(BASE)
    assert b.cooldown_active(BASE + 1) is False  # 各自实例互不影响


# ── Alert 豁免的记账原语边界 ──────────────────────────────────────

def test_alert_exemption_is_caller_side():
    """豁免语义由调用方保证：本类不提供任何"告警投递记账"入口——
    不经 mark_pushed，last_push_at 恒不变（冷却不被告警推进）。"""

    gov = _gov(cooldown=3600)
    gov.mark_pushed(BASE)
    before = gov.last_push_at
    # 模拟 Alert 通道只读消费（drain_alerts 不触碰记账原语）
    assert gov.cooldown_active(BASE + 10) is True
    assert gov.last_push_at == before


# ── 每日主动发送上限记账（owner 指示 2026-09-23：冷却 0 + 上限 30） ─

def test_daily_cap_counting_and_active():
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=0,
                              daily_cap=3, clock=lambda: BASE)
    assert gov.daily_cap_active(BASE) is False   # 未记账不挡
    for i in range(3):
        gov.mark_pushed(BASE + i)
    assert gov.pushes_today(BASE + 3) == 3
    assert gov.daily_cap_active(BASE + 3) is True


def test_daily_cap_zero_means_unlimited():
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=0,
                              daily_cap=0, clock=lambda: BASE)
    for i in range(50):
        gov.mark_pushed(BASE + i)
    assert gov.pushes_today(BASE + 50) == 50
    assert gov.daily_cap_active(BASE + 50) is False


def test_daily_ledger_rolls_next_local_day():
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=0,
                              daily_cap=1, clock=lambda: BASE)
    gov.mark_pushed(BASE)
    assert gov.daily_cap_active(BASE + 60) is True    # 当日达限
    next_day = BASE + 26 * 3600                        # 跨本地日（含 DST 容差）
    assert gov.pushes_today(next_day) == 0             # 账本按日滚动清零
    assert gov.daily_cap_active(next_day) is False
    gov.mark_pushed(next_day)
    assert gov.pushes_today(next_day) == 1             # 新账本日重新计数
    assert len(gov._daily_counts) == 2                 # 两日账本并存可审计


def test_zero_cooldown_never_blocks_after_mark():
    # owner 指示：冷却 0 = 关闭全局冷却（不再有"17:20 之谜"式 defer）
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=0,
                              clock=lambda: BASE)
    gov.mark_pushed(BASE)
    assert gov.cooldown_active(BASE) is False
    assert gov.cooldown_active(BASE + 0.5) is False
