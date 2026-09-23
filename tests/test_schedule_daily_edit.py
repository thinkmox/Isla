"""night15 现场补丁：daily_at 逐日语义 + 任务原地编辑 + list 可诊断。

修复三件现场翻车：① daily_at 被 settle/get_due/advance_missed 当一次
性（"每天"任务只响一次即停）；② 改任务只能取消重建，payload（尤其
digest: 前缀）被盲重建冲掉；③ list 不显示锚点/上次结果，冷却延后
（16:40 → 17:20）在运行期不可诊断。全离线：注入时钟 + tmp sqlite。
"""
from __future__ import annotations

import asyncio
import time

import pytest

from agent.plugins.base import PluginContext
from agent.plugins.builtin.scheduler_plugin import (
    ListSchedulesTool,
    ScheduleTool,
    SchedulerPlugin,
)
from agent.scheduler import ScheduleStore
from bus.events import InboundMessage

TARGET = "qqbot:c2c:owner"


def _local(spec: str) -> float:
    return time.mktime(time.strptime(spec, "%Y-%m-%d %H:%M:%S"))


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(epoch))


class FakeBus:
    async def publish_outbound(self, msg) -> None:
        self.outbound = getattr(self, "outbound", []) + [msg]


def _plugin(tmp_path, clock):
    plugin = SchedulerPlugin(
        targets=[TARGET], cooldown_seconds=3600,
        db_path=str(tmp_path / "schedules.db"), clock=clock)
    plugin.initialize(PluginContext(
        bus=FakeBus(), provider=object(), model="m", max_tokens=1))
    return plugin


def _tool(plugin) -> ScheduleTool:
    return ScheduleTool(plugin)


# ── daily_at 逐日语义（真 bug 修复） ──────────────────────────────

def test_daily_at_survives_settle_and_fires_again(tmp_path):
    plugin = _plugin(tmp_path, lambda: _local("2026-09-23 10:00:00"))
    job = plugin.create_job(
        name="早报", trigger="daily_at", payload="digest:早报",
        channel="qqbot", chat_id="c2c:owner", anchor_time="16:20",
        now=_local("2026-09-23 10:00:00"))
    assert job["next_fire"] == _local("2026-09-23 16:20:00")

    # 第一天 16:20 触发并结算 → 推进到明天，仍然启用
    plugin.store.settle(job["id"], ok=True, now=_local("2026-09-23 16:20:00"))
    after1 = plugin.store.get_job(job["id"])
    assert after1["enabled"] == 1
    assert after1["next_fire"] == _local("2026-09-24 16:20:00")
    assert after1["last_status"] == "done"
    assert after1["run_count"] == 1

    # 第二天同一锚点照常到期再触发（"每天"的字面语义）
    due = plugin.store.get_due(_local("2026-09-24 16:20:00"))
    assert [j["id"] for j in due] == [job["id"]]


def test_daily_at_missed_advances_instead_of_dying(tmp_path):
    plugin = _plugin(tmp_path, lambda: _local("2026-09-23 10:00:00"))
    job = plugin.create_job(
        name="早报", trigger="daily_at", payload="digest:早报",
        channel="qqbot", chat_id="c2c:owner", anchor_time="09:00",
        now=_local("2026-09-23 10:00:00"))
    assert job["next_fire"] == _local("2026-09-24 09:00:00")

    # 超过宽限（600s）才看 → missed，但推进到后天而非停用
    plugin.store.get_due(_local("2026-09-24 09:11:00"))
    after = plugin.store.get_job(job["id"])
    assert after["enabled"] == 1
    assert after["last_status"] == "missed"
    assert after["next_fire"] == _local("2026-09-25 09:00:00")

    # advance_missed 同语义
    plugin.store.advance_missed(job["id"], _local("2026-09-25 09:11:00"))
    after2 = plugin.store.get_job(job["id"])
    assert after2["enabled"] == 1
    assert after2["next_fire"] == _local("2026-09-26 09:00:00")


# ── update_job：原地编辑，payload 不再被冲掉 ──────────────────────

def test_update_job_changes_anchor_keeps_payload(tmp_path):
    plugin = _plugin(tmp_path, lambda: _local("2026-09-23 16:25:00"))
    job = plugin.create_job(
        name="早报", trigger="daily_at", payload="digest:16点早报",
        channel="qqbot", chat_id="c2c:owner", anchor_time="16:20",
        now=_local("2026-09-23 16:25:00"))
    # 只改锚点：payload/digest: 前缀必须原样保留（现场翻车回归锚点）
    updated = plugin.modify_job(
        job["id"], anchor_time="16:40", now=_local("2026-09-23 16:25:30"))
    assert updated["payload"] == "digest:16点早报"
    assert updated["anchor_time"] == "16:40"
    assert updated["next_fire"] == _local("2026-09-23 16:40:00")
    assert updated["enabled"] == 1  # 编辑即重新启用


def test_update_job_reenables_and_validates(tmp_path):
    plugin = _plugin(tmp_path, lambda: _local("2026-09-23 10:00:00"))
    job = plugin.create_job(
        name="旧活", trigger="at", payload="一次性",
        channel="qqbot", chat_id="c2c:owner",
        at_time=_iso(_local("2026-09-23 11:00:00")),
        now=_local("2026-09-23 10:00:00"))
    plugin.cancel_job(job["id"])
    assert plugin.store.get_job(job["id"])["enabled"] == 0
    # 编辑已停任务 → 重新启用为 daily_at
    updated = plugin.modify_job(
        job["id"], trigger="daily_at", anchor_time="09:00",
        now=_local("2026-09-23 10:05:00"))
    assert updated["enabled"] == 1
    assert updated["payload"] == "一次性"  # 未给的字段保留
    assert updated["next_fire"] == _local("2026-09-24 09:00:00")
    # 不存在的 id / 非法 trigger → ValueError
    with pytest.raises(ValueError, match="任务不存在"):
        plugin.modify_job("job_nope", now=100.0)
    with pytest.raises(ValueError, match="trigger"):
        plugin.modify_job(job["id"], trigger="weekly", now=100.0)


def test_modify_rejects_target_outside_whitelist(tmp_path):
    plugin = _plugin(tmp_path, lambda: _local("2026-09-23 10:00:00"))
    job = plugin.create_job(
        name="早报", trigger="daily_at", payload="digest:早报",
        channel="qqbot", chat_id="c2c:owner", anchor_time="16:20",
        now=_local("2026-09-23 10:00:00"))
    with pytest.raises(ValueError, match="白名单"):
        plugin.modify_job(
            job["id"], channel="qqbot", chat_id="c2c:stranger", now=100.0)


# ── 工具面：job_id 修改分支 + list 锚点/状态 ──────────────────────

def test_schedule_tool_modify_branch(tmp_path):
    async def flow():
        plugin = _plugin(tmp_path, lambda: _local("2026-09-23 16:25:00"))
        tool = _tool(plugin)
        created = await tool.execute(
            trigger="daily_at", payload="digest:16点早报",
            anchor_time="16:20", name="早报",
            channel="qqbot", chat_id="c2c:owner",
            **{"job_id": ""})  # 空 job_id = 新建
        assert "已创建" in created
        job_id = plugin.store.list_jobs()[0]["id"]
        # 只改时间：回执明说 payload 保留原值
        modified = await tool.execute(
            **{"job_id": job_id}, anchor_time="16:40")
        assert "已修改" in modified and "payload 保留原值" in modified
        assert plugin.store.get_job(job_id)["payload"] == "digest:16点早报"
        # 半给目标 → 明确报错
        half = await tool.execute(**{"job_id": job_id}, channel="qqbot")
        assert "同时给出" in half
        # 白名单外目标 → 治理拒绝
        denied = await tool.execute(
            **{"job_id": job_id}, channel="qqbot", chat_id="c2c:stranger")
        assert "白名单" in denied
        return plugin, job_id

    plugin, job_id = asyncio.run(flow())
    # list 显示锚点与上次结果
    listing = plugin.list_jobs()
    assert listing[0]["anchor_time"] == "16:40"


def test_list_shows_anchor_and_last_status(tmp_path):
    async def flow():
        plugin = _plugin(tmp_path, lambda: _local("2026-09-23 10:00:00"))
        tool = _tool(plugin)
        await tool.execute(
            trigger="daily_at", payload="digest:早报",
            anchor_time="16:20", name="早报",
            channel="qqbot", chat_id="c2c:owner")
        job = plugin.store.list_jobs()[0]
        plugin.store.settle(job["id"], ok=True,
                            now=_local("2026-09-23 16:20:00"))
        return await ListSchedulesTool(plugin).execute()

    text = asyncio.run(flow())
    assert "锚点 16:20" in text
    assert "上次 done" in text
    assert "payload=digest:早报" in text
