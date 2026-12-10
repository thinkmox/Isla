"""eventmail 事件信箱（night13 sched13-eventmail，纯 stdlib sqlite）。

事件驱动的最小闭环的信箱本体：**只存事实，零决策**（常规设计
eventmail 产品哲学）——不可变信封 append-only，一切流转以 transition
追加日志表达，从不改写信封；提交幂等（同批次回原回执，同 id 不同
payload 报 identity conflict）；Alert 有独立投影表承载投递状态机。

toy 协议边界（挂账，见 PLAN-night13 第 3 节）：无多消费者乐观认领
（selection_token 全套）、无打分排序——单消费方（SchedulerPlugin 副通
道 + Content 摘要任务）无需并发原语。

时钟经参数注入（now → ISO 串落盘），测试不真 sleep；损坏库文件
fail-loud。默认路径 data/eventmail.db，可注入。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

KINDS = ("content", "alert", "context")
ALERT_STATUSES = ("pending", "delivered", "skipped", "expired")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS mail_envelopes (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    mail_id TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL CHECK (kind IN ('content','alert','context')),
    source_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    revision TEXT NOT NULL DEFAULT '1',
    payload_json TEXT NOT NULL,
    observed_at TEXT,
    not_before TEXT,
    expires_at TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (kind, source_id, event_id, revision)
)
"""

_TRANSITIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS mail_transitions (
    transition_id INTEGER PRIMARY KEY AUTOINCREMENT,
    mail_id TEXT NOT NULL,
    action TEXT NOT NULL,
    detail_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
)
"""

_ALERT_PROJECTION_SCHEMA = """
CREATE TABLE IF NOT EXISTS alert_projection (
    event_id TEXT PRIMARY KEY,
    mail_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending','delivered','skipped','expired')),
    not_before TEXT,
    expires_at TEXT
)
"""

_SUBMISSIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions (
    source_id TEXT NOT NULL,
    batch_id TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    receipt_json TEXT NOT NULL,
    PRIMARY KEY (source_id, batch_id)
)
"""

_CONTENT_PENDING_SCHEMA = """
CREATE TABLE IF NOT EXISTS content_pending (
    mail_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""


def _iso(now: float | None) -> str:
    if now is None:
        now = datetime.now().timestamp()
    return datetime.fromtimestamp(now).isoformat(timespec="seconds")


class EventMailStore:
    """sqlite 承载的事件信箱：信封 append-only + 流转追加 + 投影状态。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else Path("data/eventmail.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # 损坏文件首个 execute 即抛 sqlite3.DatabaseError——fail-loud
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        for schema in (_SCHEMA, _TRANSITIONS_SCHEMA, _ALERT_PROJECTION_SCHEMA,
                       _SUBMISSIONS_SCHEMA, _CONTENT_PENDING_SCHEMA):
            self._conn.execute(schema)
        self._conn.commit()

    # ── 内部 ─────────────────────────────────────────────────────

    def _envelope(self, *, kind: str, source_id: str, event_id: str,
                  payload, observed_at: str | None = None,
                  not_before: str | None = None,
                  expires_at: str | None = None,
                  created_at: str, revision: str = '1') -> str:
        """插入一封不可变信封（不做 UPDATE——唯一写路径是 INSERT）。"""
        mail_id = f"mail_{uuid.uuid4().hex[:12]}"
        self._conn.execute(
            "INSERT INTO mail_envelopes (mail_id, kind, source_id, event_id,"
            " revision, payload_json, observed_at, not_before, expires_at,"
            " created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (mail_id, kind, source_id, event_id, str(revision), json.dumps(
                payload, ensure_ascii=False), observed_at, not_before,
             expires_at, created_at),
        )
        return mail_id

    def _transition(self, mail_id: str, action: str,
                    detail: dict | None = None, now_iso: str = "") -> None:
        self._conn.execute(
            "INSERT INTO mail_transitions (mail_id, action, detail_json,"
            " created_at) VALUES (?, ?, ?, ?)",
            (mail_id, action, json.dumps(detail or {}, ensure_ascii=False),
             now_iso),
        )

    def _get_alert(self, event_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT event_id, mail_id, status, not_before, expires_at"
            " FROM alert_projection WHERE event_id = ?", (event_id,)).fetchone()
        return dict(row) if row is not None else None

    # ── Content（事实入箱，供摘要出口消费） ──────────────────────

    def submit_content(self, source_id: str, batch_id: str, items: list[dict],
                       now: float | None = None, *, revisioned: bool = False) -> dict:
        """幂等内容提交：同 (source_id, batch_id) 重复提交且指纹一致 →
        返回原回执（dedup）；指纹不一致 → identity conflict（ValueError）。
        每条 item 一封 content 信封 + content_pending 行。"""
        if not items:
            raise ValueError("submit_content 至少需要一条 item")
        now_iso = _iso(now)
        fingerprint = hashlib.sha256(json.dumps(
            items, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        row = self._conn.execute(
            "SELECT fingerprint, receipt_json FROM submissions"
            " WHERE source_id = ? AND batch_id = ?",
            (source_id, batch_id)).fetchone()
        if row is not None:
            if row["fingerprint"] != fingerprint:
                raise ValueError(
                    f"identity conflict：批次 {source_id}/{batch_id} 已存在"
                    f"但内容指纹不同（原 {row['fingerprint'][:12]}，新 "
                    f"{fingerprint[:12]}）——事实不可篡改")
            return dict(json.loads(row["receipt_json"]), dedup=True)
        mail_ids: list[str] = []
        for i, item in enumerate(items):
            title = str(item.get("title") or "").strip()
            if not title:
                raise ValueError(f"items[{i}].title 不能为空")
            event_id = str(item.get("url") or f"{batch_id}#{i}")
            mail_id = self._envelope(
                kind="content", source_id=source_id, event_id=event_id,
                payload=item, observed_at=now_iso, created_at=now_iso,
                revision=str(item.get('_material_revision') or '1') if revisioned else '1')
            self._transition(mail_id, "submitted",
                             {"batch_id": batch_id}, now_iso)
            self._conn.execute(
                "INSERT INTO content_pending (mail_id, source_id, title,"
                " created_at) VALUES (?, ?, ?, ?)",
                (mail_id, source_id, title, now_iso))
            mail_ids.append(mail_id)
        receipt = {"ok": True, "source_id": source_id,
                   "batch_id": batch_id, "count": len(items),
                   "mail_ids": mail_ids, "received_at": now_iso}
        self._conn.execute(
            "INSERT INTO submissions (source_id, batch_id, fingerprint,"
            " receipt_json) VALUES (?, ?, ?, ?)",
            (source_id, batch_id, fingerprint, json.dumps(
                receipt, ensure_ascii=False)))
        self._conn.commit()
        return dict(receipt, dedup=False)

    def unsettled_content(self) -> list[dict]:
        """未结算 Content 清单（信封 payload 合入：title/url/summary）。"""
        rows = self._conn.execute(
            "SELECT cp.mail_id, cp.source_id, cp.title, cp.created_at,"
            " e.event_id, e.payload_json"
            " FROM content_pending cp JOIN mail_envelopes e"
            " ON e.mail_id = cp.mail_id ORDER BY cp.created_at, cp.mail_id"
        ).fetchall()
        result = []
        for r in rows:
            payload = json.loads(r["payload_json"])
            result.append({
                "mail_id": r["mail_id"], "source_id": r["source_id"],
                "title": r["title"], "url": payload.get("url", ""),
                "summary": payload.get("summary", ""),
                "created_at": r["created_at"],
            })
        return result

    def settle_content(self, mail_id: str, settlement_ref: str,
                       now: float | None = None) -> bool:
        """消费结算：非未结算 mail_id 返回 False。"""
        return bool(self.settle_content_batch((mail_id,), settlement_ref, now))

    def settle_content_batch(self, mail_ids: tuple[str, ...], settlement_ref: str,
                             now: float | None = None) -> int:
        """在同一事务中移出未读条目，并为实际移出的信封记录结算。"""
        settled = 0
        now_iso = _iso(now)
        with self._conn:
            for mail_id in mail_ids:
                removed = self._conn.execute(
                    "DELETE FROM content_pending WHERE mail_id = ?", (mail_id,))
                if removed.rowcount:
                    self._transition(mail_id, "delivered",
                                     {"settlement_ref": settlement_ref}, now_iso)
                    settled += 1
        return settled

    # ── Alert（投影状态机：pending → delivered/skipped/expired） ──

    def report_alert(self, source_id: str, event_id: str, payload,
                     deadline: str | None = None,
                     not_before: str | None = None,
                     now: float | None = None) -> dict:
        """告警入箱（幂等：同 event_id 重报返回原状态——源重试不重复
        投递）。deadline → expires_at（超期未处理由 expired_alerts 捕获）。"""
        now_iso = _iso(now)
        existing = self._get_alert(event_id)
        if existing is not None:
            return dict(existing, dedup=True)
        mail_id = self._envelope(
            kind="alert", source_id=source_id, event_id=event_id,
            payload=payload, observed_at=now_iso, not_before=not_before,
            expires_at=deadline, created_at=now_iso)
        self._transition(mail_id, "submitted", {"source_id": source_id},
                         now_iso)
        self._conn.execute(
            "INSERT INTO alert_projection (event_id, mail_id, status,"
            " not_before, expires_at) VALUES (?, ?, 'pending', ?, ?)",
            (event_id, mail_id, not_before, deadline))
        self._conn.commit()
        return {"ok": True, "mail_id": mail_id, "event_id": event_id,
                "status": "pending", "dedup": False}

    def _settle_alert(self, event_id: str, action: str,
                      detail: dict, now: float | None = None,
                      to_status: str | None = None) -> bool:
        alert = self._get_alert(event_id)
        if alert is None or alert["status"] != "pending":
            return False
        if to_status is not None:
            self._conn.execute(
                "UPDATE alert_projection SET status = ? WHERE event_id = ?",
                (to_status, event_id))
        self._transition(alert["mail_id"], action, detail, _iso(now))
        self._conn.commit()
        return True

    def defer_alert(self, event_id: str, not_before: str,
                    now: float | None = None) -> bool:
        """延后（保持 pending，推后 not_before；投影表更新不触信封）。"""
        alert = self._get_alert(event_id)
        if alert is None or alert["status"] != "pending":
            return False
        self._conn.execute(
            "UPDATE alert_projection SET not_before = ? WHERE event_id = ?",
            (not_before, event_id))
        self._transition(alert["mail_id"], "deferred",
                         {"not_before": not_before}, _iso(now))
        self._conn.commit()
        return True

    def deliver_alert(self, event_id: str, settlement_ref: str,
                      now: float | None = None) -> bool:
        """投递结算（settlement_ref=投递日志/消息标识，事实与决策分离）。"""
        return self._settle_alert(event_id, "delivered",
                                  {"settlement_ref": settlement_ref},
                                  now=now, to_status="delivered")

    def expire_alert(self, event_id: str, now: float | None = None) -> bool:
        return self._settle_alert(event_id, "expired", {},
                                  now=now, to_status="expired")

    def skip_alert(self, event_id: str, reason: str = "",
                   now: float | None = None) -> bool:
        return self._settle_alert(event_id, "skipped", {"reason": reason},
                                  now=now, to_status="skipped")

    # due/expired 查询带出信封 source 与 payload（投递文本构造用；
    # 增列对既有按键取用方向后兼容）
    _ALERT_SELECT = (
        "SELECT a.event_id, a.mail_id, a.status, a.not_before,"
        " a.expires_at, e.source_id AS source_id,"
        " e.payload_json AS payload_json"
        " FROM alert_projection a JOIN mail_envelopes e"
        " ON e.mail_id = a.mail_id"
    )

    def due_alerts(self, now: float | None = None) -> list[dict]:
        """待投递告警：pending 且 not_before<=now（NULL 视为立即到期），
        且未超 deadline——超期者归 expired_alerts 走过期路径（两查询
        不相交，投递与过期不会双重处理）。"""
        now_iso = _iso(now)
        rows = self._conn.execute(
            self._ALERT_SELECT +
            " WHERE a.status = 'pending'"
            " AND (a.not_before IS NULL OR a.not_before <= ?)"
            " AND (a.expires_at IS NULL OR a.expires_at >= ?)"
            " ORDER BY a.event_id", (now_iso, now_iso)).fetchall()
        return [dict(r) for r in rows]

    def expired_alerts(self, now: float | None = None) -> list[dict]:
        """超期未处理告警：pending 且 expires_at < now（ deadline 已过）。"""
        now_iso = _iso(now)
        rows = self._conn.execute(
            self._ALERT_SELECT +
            " WHERE a.status = 'pending'"
            " AND a.expires_at IS NOT NULL AND a.expires_at < ?"
            " ORDER BY a.event_id", (now_iso,)).fetchall()
        return [dict(r) for r in rows]

    # ── Context（当前事实，新替旧 supersede） ────────────────────

    def report_context(self, source_id: str, event_id: str, payload,
                       now: float | None = None,
                       expires_at: str | None = None) -> dict:
        """事实上报：同 source 的旧 context 打 superseded transition
        （信封不动），新信封成为 active 事实。"""
        now_iso = _iso(now)
        old_rows = self._conn.execute(
            "SELECT e.mail_id FROM mail_envelopes e"
            " WHERE e.kind = 'context' AND e.source_id = ?"
            " AND NOT EXISTS (SELECT 1 FROM mail_transitions t"
            "  WHERE t.mail_id = e.mail_id AND t.action = 'superseded')",
            (source_id,)).fetchall()
        mail_id = self._envelope(
            kind="context", source_id=source_id, event_id=event_id,
            payload=payload, observed_at=now_iso, expires_at=expires_at,
            created_at=now_iso)
        self._transition(mail_id, "submitted", {}, now_iso)
        for old in old_rows:
            self._transition(old["mail_id"], "superseded",
                             {"by": mail_id}, now_iso)
        self._conn.commit()
        return {"ok": True, "mail_id": mail_id, "superseded": len(old_rows)}

    def active_context(self, now: float | None = None) -> list[dict]:
        """当前有效事实：未被 superseded 且未过期的 context 信封。"""
        now_iso = _iso(now)
        rows = self._conn.execute(
            "SELECT e.mail_id, e.source_id, e.event_id, e.payload_json,"
            " e.created_at, e.expires_at FROM mail_envelopes e"
            " WHERE e.kind = 'context'"
            " AND NOT EXISTS (SELECT 1 FROM mail_transitions t"
            "  WHERE t.mail_id = e.mail_id AND t.action = 'superseded')"
            " ORDER BY e.created_at").fetchall()
        result = []
        for r in rows:
            if r["expires_at"] is not None and r["expires_at"] < now_iso:
                continue  # 过期事实不算 active（信封不动，仅查询过滤）
            result.append({
                "mail_id": r["mail_id"], "source_id": r["source_id"],
                "event_id": r["event_id"],
                "payload": json.loads(r["payload_json"]),
                "created_at": r["created_at"],
            })
        return result

    # ── 审计查询 ─────────────────────────────────────────────────

    def transitions_for(self, mail_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT action, detail_json, created_at FROM mail_transitions"
            " WHERE mail_id = ? ORDER BY transition_id", (mail_id,)).fetchall()
        return [{"action": r["action"],
                 "detail": json.loads(r["detail_json"]),
                 "created_at": r["created_at"]} for r in rows]

    def envelope_count(self) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) FROM mail_envelopes").fetchone()[0]

    def close(self) -> None:
        self._conn.close()
