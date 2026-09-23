"""night13 sched13-store：durable 调度存储 + next_fire + 宽限语义。

全离线：时钟经 now 参数注入（不真 sleep）、tmp sqlite 注入。
- 三种 trigger 的 next_fire 计算（at 过去拒绝 / every 对齐 / daily_at
  跨日）；
- 宽限内 due / 超宽限 missed + 推进；
- settle / every 推进 / 非 every 置 disabled；
- 持久化重开一致、同库两连接可见；
- 损坏库文件 fail-loud。
"""
from __future__ import annotations

import sqlite3
import time

import pytest

from agent.scheduler import (
    DEFAULT_GRACE_S,
    ScheduleStore,
    compute_next_fire,
)

BASE = 1_700_000_000.0  # 任意固定 epoch（本地 2023-11-14 前后），纯算术用


def _local_epoch(day_offset: int, hh: int, mm: int = 0, sec: int = 0) -> float:
    """以本地时区构造「今天+day_offset 的 hh:mm」epoch（daily_at 期望值）。"""
    lt = time.localtime(BASE)
    return time.mktime(
        (lt.tm_year, lt.tm_mon, lt.tm_mday + day_offset, hh, mm, sec, 0, 0, -1))


def _iso_at(day_offset: int, hh: int, mm: int = 0) -> str:
    return time.strftime(
        "%Y-%m-%dT%H:%M:%S", time.localtime(_local_epoch(day_offset, hh, mm)))


# ── compute_next_fire：at ─────────────────────────────────────────

def test_compute_at_future_and_past_rejected():
    future = _iso_at(1, 9)  # 明天 09:00（ISO 串）
    nf = compute_next_fire("at", at_time=future, now=BASE)
    assert nf == pytest.approx(_local_epoch(1, 9))

    past = _iso_at(-1, 9)  # 昨天 09:00
    with pytest.raises(ValueError):
        compute_next_fire("at", at_time=past, now=BASE)
    with pytest.raises(ValueError):
        compute_next_fire("at", at_time="不是时刻", now=BASE)
    with pytest.raises(ValueError):
        compute_next_fire("at", now=BASE)  # 缺 at_time


# ── compute_next_fire：every ──────────────────────────────────────

def test_compute_every_alignment_and_boundaries():
    # 无 anchor：从 now 起算下一间隔
    assert compute_next_fire(
        "every", interval_seconds=30, now=BASE) == BASE + 30
    # 有 anchor：对齐未来首个 anchor+k*interval（严格未来）。锚点取
    # BASE 当日本地时刻（ISO 串按本地时区解释，测试与实现同一解释）
    anchor = _local_epoch(0, 10, 16, 40)
    anchor_iso = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(anchor))
    assert compute_next_fire(
        "every", interval_seconds=30, anchor_time=anchor_iso,
        now=anchor + 50) == anchor + 60  # k=2 对齐
    # now 恰在对齐点上：再退一格，保证严格未来
    assert compute_next_fire(
        "every", interval_seconds=30, anchor_time=anchor_iso,
        now=anchor + 60) == anchor + 90
    # 非法间隔
    with pytest.raises(ValueError):
        compute_next_fire("every", interval_seconds=0, now=BASE)
    with pytest.raises(ValueError):
        compute_next_fire("every", interval_seconds=-5, now=BASE)


# ── compute_next_fire：daily_at ───────────────────────────────────

def test_compute_daily_at_today_tomorrow_and_validation():
    # now=今日 08:00，锚点 09:00 → 今日 09:00
    assert compute_next_fire(
        "daily_at", anchor_time="09:00", now=_local_epoch(0, 8)) \
        == pytest.approx(_local_epoch(0, 9))
    # now=今日 10:00，锚点 09:00 → 明日 09:00（跨日）
    assert compute_next_fire(
        "daily_at", anchor_time="09:00", now=_local_epoch(0, 10)) \
        == pytest.approx(_local_epoch(1, 9))
    # now=今日 23:50，锚点 00:05 → 明日 00:05（跨日进位）
    assert compute_next_fire(
        "daily_at", anchor_time="00:05", now=_local_epoch(0, 23, 50)) \
        == pytest.approx(_local_epoch(1, 0, 5))
    with pytest.raises(ValueError):
        compute_next_fire("daily_at", anchor_time="25:00", now=BASE)
    with pytest.raises(ValueError):
        compute_next_fire("daily_at", now=BASE)


def test_compute_unknown_trigger_rejected():
    with pytest.raises(ValueError):
        compute_next_fire("cron", now=BASE)


# ── ScheduleStore：due 与宽限 ─────────────────────────────────────

def _add_every(store, name="heartbeat", interval=60, now=BASE):
    return store.add_job(
        name=name, trigger="every", interval_seconds=interval,
        payload="tick", channel="qqbot", chat_id="c2c:owner", now=now)


def test_due_within_grace_returned_beyond_grace_missed(tmp_path):
    store = ScheduleStore(tmp_path / "schedules.db")
    job = _add_every(store)

    # 手工把 next_fire 拨到过去（宽限内：100s 前）
    store._conn.execute("UPDATE jobs SET next_fire = ?", (BASE - 100,))
    store._conn.commit()
    due = store.get_due(BASE)
    assert [j["id"] for j in due] == [job["id"]]

    # 超宽限（700s 前 > 600s 默认宽限）：不返回、记 missed、推进到未来
    store._conn.execute("UPDATE jobs SET next_fire = ?", (BASE - 700,))
    store._conn.commit()
    assert store.get_due(BASE) == []
    after = store.get_job(job["id"])
    assert after["last_status"] == "missed"
    assert after["enabled"] == 1  # every 记 missed 后照常存活
    assert after["next_fire"] > BASE  # 推进到未来（停机不重排语义）
    store.close()


def test_at_job_beyond_grace_disabled_not_faked(tmp_path):
    store = ScheduleStore(tmp_path / "schedules.db")
    # 以未来时刻创建，再拨到远超宽限的过去（模拟长期停机后重启；
    # add_job 本身拒绝过去时刻——那正是 at 过去拒绝语义）
    job = store.add_job(
        name="one_shot", trigger="at", at_time=_iso_at(1, 9),
        payload="早报", channel="qqbot", chat_id="c2c:owner", now=BASE)
    store._conn.execute("UPDATE jobs SET next_fire = ?", (BASE - 86400,))
    store._conn.commit()
    assert store.get_due(BASE) == []
    after = store.get_job(job["id"])
    assert after["enabled"] == 0  # 一次性错过 → disabled，不伪造补跑
    assert after["last_status"] == "missed"
    store.close()


def test_get_due_custom_grace(tmp_path):
    store = ScheduleStore(tmp_path / "schedules.db")
    job = _add_every(store)
    store._conn.execute("UPDATE jobs SET next_fire = ?", (BASE - 700,))
    store._conn.commit()
    assert store.get_due(BASE) == []  # 默认宽限 600s：错过
    store._conn.execute(
        "UPDATE jobs SET next_fire = ?, last_status = ''", (BASE - 700,))
    store._conn.commit()
    due = store.get_due(BASE, grace_s=800)
    assert [j["id"] for j in due] == [job["id"]]  # 放宽宽限：补发一次
    assert DEFAULT_GRACE_S == 600.0
    store.close()


# ── ScheduleStore：settle ─────────────────────────────────────────

def test_settle_every_advances_non_every_disables(tmp_path):
    store = ScheduleStore(tmp_path / "schedules.db")
    every = _add_every(store)
    store.settle(every["id"], ok=True, now=BASE + 5)
    settled = store.get_job(every["id"])
    assert settled["run_count"] == 1
    assert settled["last_status"] == "done"
    assert settled["enabled"] == 1
    assert settled["next_fire"] > BASE + 5  # 对齐未来的下一间隔

    # night15 现场修复（sanctioned 语义变更）：daily_at 是逐日任务，
    # settle 推进到锚点下一次而非停用（原实现把它当一次性，"每天"
    # 任务只响一次即死——生产现场 16:00/16:20 早报播完即停的根因）
    daily = store.add_job(
        name="daily", trigger="daily_at", anchor_time="09:00",
        payload="早报", channel="qqbot", chat_id="c2c:owner",
        now=_local_epoch(0, 8))
    store.settle(daily["id"], ok=True, now=_local_epoch(0, 9))
    rolled = store.get_job(daily["id"])
    assert rolled["enabled"] == 1
    assert rolled["last_status"] == "done"
    assert rolled["run_count"] == 1
    assert rolled["next_fire"] == _local_epoch(1, 9)  # 明日同一锚点

    # 不存在的 job：静默无副作用
    store.settle("job_不存在", ok=True, now=BASE)
    store.close()


def test_settle_failure_keeps_every_alive_counts_not_increased(tmp_path):
    store = ScheduleStore(tmp_path / "schedules.db")
    job = _add_every(store)
    store.settle(job["id"], ok=False, now=BASE + 5)
    after = store.get_job(job["id"])
    assert after["run_count"] == 0  # 失败不计成功次数
    assert after["last_status"] == "failed"
    assert after["enabled"] == 1
    assert after["next_fire"] > BASE + 5  # 照常推进，下个周期再试
    store.close()


# ── ScheduleStore：cancel / list ──────────────────────────────────

def test_cancel_by_name_and_id_prefix(tmp_path):
    store = ScheduleStore(tmp_path / "schedules.db")
    a = _add_every(store, name="heartbeat")
    b = _add_every(store, name="digest")
    assert store.cancel_job("heartbeat") == 1      # name 精确
    assert store.cancel_job(a["id"][:8]) == 0      # 已取消，enabled=1 过滤
    assert store.get_job(a["id"])["enabled"] == 0
    assert store.cancel_job(b["id"][:8]) == 1      # id 前缀
    assert store.list_jobs(enabled_only=True) == []
    assert len(store.list_jobs()) == 2
    store.close()


# ── 持久化与多连接 ────────────────────────────────────────────────

def test_persistence_reopen_and_second_connection(tmp_path):
    db = tmp_path / "schedules.db"
    store = ScheduleStore(db)
    job = _add_every(store)
    store.close()

    reopened = ScheduleStore(db)
    loaded = reopened.get_job(job["id"])
    assert loaded == job  # 重开逐字段一致
    # 同库第二连接立即可见
    second = ScheduleStore(db)
    assert [j["id"] for j in second.list_jobs()] == [job["id"]]
    second.close()
    reopened.close()


# ── 损坏库文件 fail-loud ──────────────────────────────────────────

def test_corrupt_db_file_fails_loud(tmp_path):
    db = tmp_path / "corrupt.db"
    db.write_bytes(b"this is definitely not a sqlite database file" * 10)
    with pytest.raises(sqlite3.DatabaseError):
        ScheduleStore(db)
