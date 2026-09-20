"""night13 sched13-alert：Alert 即时投递副通道 + 健康探针脚本。

全离线：tmp sqlite 注入 + 假 bus + 注入时钟（drain_alerts 直调）。
- due alert 投递（目标/文本逐项）与 delivered 流转；
- 超 deadline → expire + 过期通知；
- 同 event_id 幂等零重复（源重试不重复投）；
- 豁免全局冷却（冷却中告警照投）；
- 白名单空时留 pending 不丢；
- tick 每 30 轮触发一次副通道；
- health_probe.sh bash -n 语法门。
"""
from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import pytest

from agent.eventmail import EventMailStore
from agent.plugins.base import PluginContext
from agent.plugins.builtin.scheduler_plugin import (
    _ALERT_DRAIN_EVERY_TICKS,
    SchedulerPlugin,
)

BASE = 1_700_000_000.0
REPO = Path(__file__).resolve().parents[1]


class FakeBus:
    def __init__(self) -> None:
        self.outbound: list = []

    async def publish_outbound(self, msg) -> None:
        self.outbound.append(msg)


def _iso(epoch: float) -> str:
    from datetime import datetime
    return datetime.fromtimestamp(epoch).isoformat(timespec="seconds")


def _plugin(tmp_path, targets=("qqbot:c2c:owner",), eventmail=None,
            cooldown=3600):
    plugin = SchedulerPlugin(
        targets=list(targets), cooldown_seconds=cooldown,
        db_path=str(tmp_path / "schedules.db"), clock=lambda: BASE,
        eventmail=eventmail)
    plugin.initialize(PluginContext(
        bus=FakeBus(), provider=object(), model="m", max_tokens=1))
    return plugin


def test_due_alert_delivered_and_settled(tmp_path):
    em = EventMailStore(tmp_path / "eventmail.db")
    plugin = _plugin(tmp_path, eventmail=em)
    em.report_alert("health", "disk-high", {"usage": "91%"}, now=BASE)

    sent = asyncio_run(plugin.drain_alerts(BASE + 1))
    assert sent == 1
    msg = plugin._ctx.bus.outbound[0]
    assert msg.channel == "qqbot" and msg.chat_id == "c2c:owner"
    assert msg.role == "assistant"
    assert "health/disk-high" in msg.text
    assert "[Isla 告警]" in msg.text and "91%" in msg.text
    # delivered 流转：再次 drain 零重复
    assert asyncio_run(plugin.drain_alerts(BASE + 2)) == 0
    assert len(plugin._ctx.bus.outbound) == 1
    assert em.due_alerts(BASE + 2) == []
    em.close()
    plugin.terminate()


def test_expired_alert_expires_with_notice(tmp_path):
    em = EventMailStore(tmp_path / "eventmail.db")
    plugin = _plugin(tmp_path, eventmail=em)
    em.report_alert("health", "ev-dead", {}, deadline=_iso(BASE - 100),
                    now=BASE)

    sent = asyncio_run(plugin.drain_alerts(BASE + 1))
    assert sent == 1
    msg = plugin._ctx.bus.outbound[0]
    assert "已超时未处理" in msg.text and "ev-dead" in msg.text
    assert em.expired_alerts(BASE + 2) == []  # 已 expire
    assert em.due_alerts(BASE + 2) == []
    em.close()
    plugin.terminate()


def test_same_event_id_idempotent_no_duplicate(tmp_path):
    em = EventMailStore(tmp_path / "eventmail.db")
    plugin = _plugin(tmp_path, eventmail=em)
    em.report_alert("health", "dup-1", {"v": 1}, now=BASE)
    em.report_alert("health", "dup-1", {"v": 1}, now=BASE + 1)  # 源重试

    sent = asyncio_run(plugin.drain_alerts(BASE + 2))
    assert sent == 1  # 只投一次
    assert asyncio_run(plugin.drain_alerts(BASE + 3)) == 0
    assert len(plugin._ctx.bus.outbound) == 1
    em.close()
    plugin.terminate()


def test_alert_exempt_from_global_cooldown(tmp_path):
    em = EventMailStore(tmp_path / "eventmail.db")
    plugin = _plugin(tmp_path, eventmail=em, cooldown=3600)
    plugin._last_push_at = BASE  # 刚主动投递过，冷却正中
    em.report_alert("health", "urgent", {}, now=BASE)

    sent = asyncio_run(plugin.drain_alerts(BASE + 1))
    assert sent == 1  # 告警豁免冷却
    assert len(plugin._ctx.bus.outbound) == 1
    assert plugin._last_push_at == BASE  # 冷却记账不被告警推进
    em.close()
    plugin.terminate()


def test_empty_whitelist_leaves_pending(tmp_path):
    em = EventMailStore(tmp_path / "eventmail.db")
    plugin = _plugin(tmp_path, targets=(), eventmail=em)
    em.report_alert("health", "held", {}, now=BASE)

    sent = asyncio_run(plugin.drain_alerts(BASE + 1))
    assert sent == 0
    assert plugin._ctx.bus.outbound == []
    # 留 pending 待配置——不丢：配置白名单后可再投
    assert [a["event_id"] for a in em.due_alerts(BASE + 2)] == ["held"]
    em.close()
    plugin.terminate()


def test_tick_triggers_alert_drain_every_30(tmp_path):
    em = EventMailStore(tmp_path / "eventmail.db")
    plugin = _plugin(tmp_path, eventmail=em)
    em.report_alert("health", "tick29", {}, now=BASE)

    for i in range(_ALERT_DRAIN_EVERY_TICKS - 1):
        assert asyncio_run(plugin.tick(BASE + 1 + i)) == 0
    assert plugin._ctx.bus.outbound == []  # 未到 30 tick：副通道未查
    assert asyncio_run(plugin.tick(BASE + 30)) == 1  # 第 30 tick 触发投递
    assert len(plugin._ctx.bus.outbound) == 1
    em.close()
    plugin.terminate()


def test_health_probe_script_bash_syntax():
    bash = shutil.which("bash")
    assert bash, "bash 不可用（PATH）"
    r = subprocess.run([bash, "-n", str(REPO / "automation" / "health_probe.sh")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


def asyncio_run(coro):
    import asyncio
    return asyncio.run(coro)
