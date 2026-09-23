"""durable 调度任务存储（night13 sched13-store，纯 stdlib）。

时间驱动的主动推送存储层：任务全落 sqlite（默认 data/schedules.db），
重启必恢复；错过任务在宽限期（默认 600s）内补发一次，超宽限记
missed 并推进（every）/置 disabled（一次性），不伪造补跑（常规设计
PRO-005 语义）；停机期间不重排周期任务——next_fire 只在到期/结算时
由 compute_next_fire 对齐推进。

时钟经参数注入（now 为 epoch 秒），测试不真 sleep；损坏库文件
fail-loud 抛异常（不当空集——静默空集等于把已排定的承诺丢了）。
"""
from __future__ import annotations

import sqlite3
import time
import uuid
from datetime import datetime
from pathlib import Path

TRIGGERS = ("at", "every", "daily_at")
MODES = ("instant", "soft")

# 错过宽限（PLAN 总原则 2）：距 now <= grace 补发一次，超宽限记 missed
DEFAULT_GRACE_S = 600.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    name TEXT,
    trigger TEXT NOT NULL CHECK (trigger IN ('at','every','daily_at')),
    at_time TEXT,
    interval_seconds INTEGER,
    anchor_time TEXT,
    payload TEXT,
    mode TEXT NOT NULL DEFAULT 'instant' CHECK (mode IN ('instant','soft')),
    channel TEXT,
    chat_id TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    next_fire REAL,
    run_count INTEGER NOT NULL DEFAULT 0,
    last_status TEXT NOT NULL DEFAULT '',
    created_at TEXT,
    updated_at TEXT
)
"""

_JOB_COLUMNS = (
    "id", "name", "trigger", "at_time", "interval_seconds", "anchor_time",
    "payload", "mode", "channel", "chat_id", "enabled", "next_fire",
    "run_count", "last_status", "created_at", "updated_at",
)


def _iso(epoch: float) -> str:
    """epoch 秒 → 本地 ISO 时间串（与注入时钟一致，不偷用系统 now）。"""
    return datetime.fromtimestamp(epoch).isoformat(timespec="seconds")


def _parse_epoch(at_time: str) -> float:
    """ISO 时刻串 → epoch 秒（naive 时刻按本地时区解释）。"""
    text = str(at_time).strip().replace(" ", "T")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as e:
        raise ValueError(f"at_time 不是合法 ISO 时刻: {at_time!r}") from e
    return dt.timestamp()


def compute_next_fire(trigger: str, at_time=None, interval_seconds=None,
                      anchor_time=None, now: float = None) -> float:
    """纯函数：三种 trigger 的下一次触发时刻（epoch 秒，严格未来）。

    at → 解析 ISO 时刻（过去/现在抛 ValueError）；
    every → 对齐未来首个 now+k*interval（有 anchor_time 时以它为对齐
    基准，无则从 now 起算）；
    daily_at → anchor_time "HH:MM" 的今日/明日本地时刻中未来者
    （时区用本地 time.localtime/mktime）。
    """
    if now is None:
        now = time.time()

    if trigger == "at":
        if not at_time:
            raise ValueError("at 任务必须提供 at_time（ISO 时刻）")
        fire_at = _parse_epoch(at_time)
        if fire_at <= now:
            raise ValueError(f"at 时刻已过去: {at_time!r}（now={now}）")
        return fire_at

    if trigger == "every":
        if interval_seconds is None or int(interval_seconds) <= 0:
            raise ValueError(
                f"every 任务必须提供正整数 interval_seconds，收到 {interval_seconds!r}")
        interval = int(interval_seconds)
        if not anchor_time:
            return float(now + interval)  # 无锚点：从 now 起算下一间隔
        anchor = _parse_epoch(anchor_time)
        if now <= anchor:
            return float(anchor)
        k = int((now - anchor) // interval)
        candidate = anchor + k * interval
        if candidate <= now:  # 恰在 now 上：再退一格保证严格未来
            candidate += interval
        return float(candidate)

    if trigger == "daily_at":
        if not anchor_time:
            raise ValueError("daily_at 任务必须提供 anchor_time（\"HH:MM\"）")
        parts = str(anchor_time).split(":")
        if len(parts) != 2:
            raise ValueError(f"anchor_time 须为 \"HH:MM\"，收到 {anchor_time!r}")
        hh, mm = int(parts[0]), int(parts[1])
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            raise ValueError(f"anchor_time 时刻越界: {anchor_time!r}")
        lt = time.localtime(now)
        today = time.mktime(
            (lt.tm_year, lt.tm_mon, lt.tm_mday, hh, mm, 0, 0, 0, -1))
        if today > now:
            return today
        # mktime 自动归一化 mday+1 的进位（跨月/跨年亦然）
        return time.mktime(
            (lt.tm_year, lt.tm_mon, lt.tm_mday + 1, hh, mm, 0, 0, 0, -1))

    raise ValueError(f"trigger 必须是 {'/'.join(TRIGGERS)} 之一，收到 {trigger!r}")


class ScheduleStore:
    """sqlite 承载的 durable 调度任务存储。路径可注入（测试用 tmp）。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        # 默认 data/schedules.db，可被 config.schedule_db_path 覆盖（step3）
        self.db_path = Path(db_path) if db_path else Path("data/schedules.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # 损坏文件在首个 execute 即抛 sqlite3.DatabaseError——fail-loud
        # 上浮，绝不吞成空任务集
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    # ── 写入 ─────────────────────────────────────────────────────

    def add_job(self, *, name: str, trigger: str, payload: str,
                channel: str, chat_id: str, now: float,
                mode: str = "instant", at_time: str | None = None,
                interval_seconds: int | None = None,
                anchor_time: str | None = None, job_id: str | None = None,
                enabled: bool = True) -> dict:
        """新建任务并计算初始 next_fire（时钟经 now 注入）。非法 trigger/
        mode/参数在 compute_next_fire 或此处直接 ValueError。"""
        if trigger not in TRIGGERS:
            raise ValueError(f"trigger 必须是 {'/'.join(TRIGGERS)} 之一")
        if mode not in MODES:
            raise ValueError(f"mode 必须是 {'/'.join(MODES)} 之一")
        if not payload or not str(payload).strip():
            raise ValueError("payload 不能为空")
        if not channel or not chat_id:
            raise ValueError("channel/chat_id 不能为空")
        next_fire = compute_next_fire(
            trigger, at_time=at_time, interval_seconds=interval_seconds,
            anchor_time=anchor_time, now=now)
        job_id = job_id or f"job_{uuid.uuid4().hex[:12]}"
        ts = _iso(now)
        self._conn.execute(
            "INSERT INTO jobs (id, name, trigger, at_time, interval_seconds,"
            " anchor_time, payload, mode, channel, chat_id, enabled,"
            " next_fire, run_count, last_status, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, '', ?, ?)",
            (job_id, name, trigger, at_time, interval_seconds, anchor_time,
             payload, mode, channel, chat_id, 1 if enabled else 0,
             next_fire, ts, ts),
        )
        self._conn.commit()
        return self.get_job(job_id)

    def update_job(self, job_id: str, *, now: float, name: str | None = None,
                   payload: str | None = None, trigger: str | None = None,
                   at_time: str | None = None,
                   interval_seconds: int | None = None,
                   anchor_time: str | None = None, mode: str | None = None,
                   channel: str | None = None,
                   chat_id: str | None = None) -> dict:
        """编辑现有任务（night15 现场补丁）：只覆盖显式传入的字段，其余
        原样保留——"改时间"从此不必取消重建，payload 不会被冲掉；编辑
        即重新启用并重算 next_fire（时钟经 now 注入；trigger/mode/参数
        校验同 add_job，非法值 ValueError 且不落库）。job_id 不存在 →
        ValueError。"""
        job = self.get_job(job_id)
        if job is None:
            raise ValueError(f"任务不存在: {job_id}")
        merged = {
            "name": job["name"] if name is None else name,
            "payload": job["payload"] if payload is None else payload,
            "trigger": job["trigger"] if trigger is None else trigger,
            "mode": job["mode"] if mode is None else mode,
            "channel": job["channel"] if channel is None else channel,
            "chat_id": job["chat_id"] if chat_id is None else chat_id,
            "at_time": job["at_time"] if at_time is None else at_time,
            "interval_seconds": (job["interval_seconds"]
                                 if interval_seconds is None
                                 else interval_seconds),
            "anchor_time": (job["anchor_time"] if anchor_time is None
                            else anchor_time),
        }
        if merged["trigger"] not in TRIGGERS:
            raise ValueError(f"trigger 必须是 {'/'.join(TRIGGERS)} 之一")
        if merged["mode"] not in MODES:
            raise ValueError(f"mode 必须是 {'/'.join(MODES)} 之一")
        if not merged["payload"] or not str(merged["payload"]).strip():
            raise ValueError("payload 不能为空")
        next_fire = compute_next_fire(
            merged["trigger"], at_time=merged["at_time"],
            interval_seconds=merged["interval_seconds"],
            anchor_time=merged["anchor_time"], now=now)
        self._conn.execute(
            "UPDATE jobs SET name = ?, payload = ?, trigger = ?, at_time = ?,"
            " interval_seconds = ?, anchor_time = ?, mode = ?, channel = ?,"
            " chat_id = ?, enabled = 1, next_fire = ?, last_status = '',"
            " updated_at = ? WHERE id = ?",
            (merged["name"], merged["payload"], merged["trigger"],
             merged["at_time"], merged["interval_seconds"],
             merged["anchor_time"], merged["mode"], merged["channel"],
             merged["chat_id"], next_fire, _iso(now), job_id),
        )
        self._conn.commit()
        return self.get_job(job_id)

    def cancel_job(self, id_or_name: str) -> int:
        """按 id 精确/前缀或 name 精确匹配取消（enabled=0），返回取消数。"""
        cur = self._conn.execute(
            "UPDATE jobs SET enabled = 0, last_status = 'cancelled',"
            " updated_at = ? WHERE enabled = 1 AND"
            " (id = ? OR id LIKE ? || '%' OR name = ?)",
            (_iso(time.time()), id_or_name, id_or_name, id_or_name),
        )
        self._conn.commit()
        return cur.rowcount

    def settle(self, job_id: str, ok: bool = True,
               now: float | None = None) -> None:
        """任务结算：run_count(+ok)；every 推进 next_fire=对齐未来的下一
        间隔；非 every（一次性）置 disabled。时钟经 now 注入。"""
        if now is None:
            now = time.time()
        job = self.get_job(job_id)
        if job is None:
            return
        run_count = job["run_count"] + (1 if ok else 0)
        if job["trigger"] == "every":
            next_fire = compute_next_fire(
                "every", interval_seconds=job["interval_seconds"],
                anchor_time=job["anchor_time"], now=now)
            self._conn.execute(
                "UPDATE jobs SET run_count = ?, next_fire = ?,"
                " last_status = ?, updated_at = ? WHERE id = ?",
                (run_count, next_fire,
                 "done" if ok else "failed", _iso(now), job_id),
            )
        else:
            # at 一次性：触发过即完成置 disabled。daily_at 是逐日任务：
            # 推进到锚点下一次（原实现把 daily_at 当一次性，"每天"任务
            # 只响一次即停——night15 现场修复）
            if job["trigger"] == "daily_at":
                next_fire = compute_next_fire(
                    "daily_at", anchor_time=job["anchor_time"], now=now)
                self._conn.execute(
                    "UPDATE jobs SET run_count = ?, next_fire = ?,"
                    " last_status = ?, updated_at = ? WHERE id = ?",
                    (run_count, next_fire,
                     "done" if ok else "failed", _iso(now), job_id),
                )
            else:
                self._conn.execute(
                    "UPDATE jobs SET run_count = ?, enabled = 0,"
                    " last_status = ?, updated_at = ? WHERE id = ?",
                    (run_count, "done" if ok else "failed", _iso(now), job_id),
                )
        self._conn.commit()

    # ── 查询 ─────────────────────────────────────────────────────

    def get_job(self, job_id: str) -> dict | None:
        row = self._conn.execute(
            f"SELECT {', '.join(_JOB_COLUMNS)} FROM jobs WHERE id = ?",
            (job_id,)).fetchone()
        return dict(row) if row is not None else None

    def list_jobs(self, enabled_only: bool = False) -> list[dict]:
        query = f"SELECT {', '.join(_JOB_COLUMNS)} FROM jobs"
        if enabled_only:
            query += " WHERE enabled = 1"
        query += " ORDER BY next_fire IS NULL, next_fire, created_at"
        return [dict(r) for r in self._conn.execute(query).fetchall()]

    def get_due(self, now: float, grace_s: float = DEFAULT_GRACE_S) -> list[dict]:
        """取到期任务：enabled 且 next_fire<=now。

        宽限语义（常规设计 PRO-005）：距 now <= grace_s → 补发一次（due
        返回）；超宽限 → 记 last_status='missed' 并推进（every 对齐
        未来 / at、daily_at 置 disabled），不返回、不伪造补跑。
        """
        due: list[dict] = []
        rows = self._conn.execute(
            f"SELECT {', '.join(_JOB_COLUMNS)} FROM jobs"
            " WHERE enabled = 1 AND next_fire IS NOT NULL AND next_fire <= ?"
            " ORDER BY next_fire",
            (now,),
        ).fetchall()
        for row in rows:
            job = dict(row)
            if now - job["next_fire"] <= grace_s:
                due.append(job)
                continue
            # 超宽限：错过——记录并推进，不补跑
            if job["trigger"] == "every":
                next_fire = compute_next_fire(
                    "every", interval_seconds=job["interval_seconds"],
                    anchor_time=job["anchor_time"], now=now)
                self._conn.execute(
                    "UPDATE jobs SET next_fire = ?, last_status = 'missed',"
                    " updated_at = ? WHERE id = ?",
                    (next_fire, _iso(now), job["id"]),
                )
            elif job["trigger"] == "daily_at":
                # daily_at 逐日：错过也推进到锚点下一次（不丢任务）
                next_fire = compute_next_fire(
                    "daily_at", anchor_time=job["anchor_time"], now=now)
                self._conn.execute(
                    "UPDATE jobs SET next_fire = ?, last_status = 'missed',"
                    " updated_at = ? WHERE id = ?",
                    (next_fire, _iso(now), job["id"]),
                )
            else:
                self._conn.execute(
                    "UPDATE jobs SET enabled = 0, last_status = 'missed',"
                    " updated_at = ? WHERE id = ?",
                    (_iso(now), job["id"]),
                )
        if rows:
            self._conn.commit()
        return due

    def advance_missed(self, job_id: str, now: float) -> None:
        """显式把一次性错过任务置 disabled / 周期任务推进到未来
        （get_due 已内联同语义；本方法供清理路径复用）。"""
        job = self.get_job(job_id)
        if job is None:
            return
        if job["trigger"] == "every":
            next_fire = compute_next_fire(
                "every", interval_seconds=job["interval_seconds"],
                anchor_time=job["anchor_time"], now=now)
            self._conn.execute(
                "UPDATE jobs SET next_fire = ?, last_status = 'missed',"
                " updated_at = ? WHERE id = ?",
                (next_fire, _iso(now), job_id),
            )
        elif job["trigger"] == "daily_at":
            next_fire = compute_next_fire(
                "daily_at", anchor_time=job["anchor_time"], now=now)
            self._conn.execute(
                "UPDATE jobs SET next_fire = ?, last_status = 'missed',"
                " updated_at = ? WHERE id = ?",
                (next_fire, _iso(now), job_id),
            )
        else:
            self._conn.execute(
                "UPDATE jobs SET enabled = 0, last_status = 'missed',"
                " updated_at = ? WHERE id = ?",
                (_iso(now), job_id),
            )
        self._conn.commit()

    def defer_job(self, job_id: str, next_fire: float,
                  now: float | None = None) -> None:
        """治理延后（全局冷却等）：保持 enabled，仅把 next_fire 推后到
        指定时刻——任务不丢，到期再试（night13 sched13-instant）。"""
        if now is None:
            now = time.time()
        self._conn.execute(
            "UPDATE jobs SET next_fire = ?, last_status = 'deferred',"
            " updated_at = ? WHERE id = ?",
            (float(next_fire), _iso(now), job_id),
        )
        self._conn.commit()

    def reject_job(self, job_id: str, now: float | None = None) -> None:
        """治理拒绝（目标不在白名单）：置 disabled + last_status='rejected'
        ——拒绝的推送不重试（重试等于持续骚扰）。"""
        if now is None:
            now = time.time()
        self._conn.execute(
            "UPDATE jobs SET enabled = 0, last_status = 'rejected',"
            " updated_at = ? WHERE id = ?",
            (_iso(now), job_id),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
