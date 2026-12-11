"""Runtime telemetry and read-only queries for the personal dashboard."""

from __future__ import annotations

import logging
import re
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)
_PREVIEW_CHARS = 240
_TURN_FIELDS = (
    "session_key", "channel", "chat_id", "started_at", "finished_at",
    "latency_ms", "prompt_tokens", "completion_tokens", "total_tokens",
    "recalled_count", "recalled_preview", "compaction_generation", "status",
    "error_text", "user_preview", "reply_preview",
)
_ERROR_FIELDS = ("created_at", "channel", "session_key", "error_type", "message")
_SCHEMA = """
    CREATE TABLE IF NOT EXISTS turn_traces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_key TEXT, channel TEXT, chat_id TEXT, started_at TEXT,
        finished_at TEXT, latency_ms INTEGER, prompt_tokens INTEGER,
        completion_tokens INTEGER, total_tokens INTEGER, recalled_count INTEGER,
        recalled_preview TEXT, compaction_generation INTEGER, status TEXT,
        error_text TEXT, user_preview TEXT, reply_preview TEXT
    );
    CREATE TABLE IF NOT EXISTS error_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT, channel TEXT, session_key TEXT, error_type TEXT, message TEXT
    );
"""
_DB_NAMES = (
    "observability.db", "isla.db", "memory.db", "compaction.db", "eventmail.db",
    "schedules.db", "wake.db", "exploration.db", "affect.db",
    "expression_delivery.db", "feed_watermark.db",
)
_USAGE_LINE = re.compile(
    r"llm usage: model=(?P<model>\S+) finish=(?P<finish>\S+) "
    r"prompt=(?P<prompt_tokens>[0-9]{1,20}|None) completion=(?P<completion_tokens>[0-9]{1,20}|None) "
    r"total=(?P<total_tokens>[0-9]{1,20}|None)(?=\s|$)"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _preview(value) -> str | None:
    if value is None:
        return None
    return str(value)[:_PREVIEW_CHARS].encode("utf-8", errors="replace").decode("utf-8")


class ObservabilityStore:
    """Append telemetry and prune each table within the same transaction."""

    def __init__(self, db_path: str | Path, max_rows: int = 1000):
        self.db_path = Path(db_path)
        self.max_rows = max(1, int(max_rows))
        self._ready = False
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.db_path, timeout=0.2)
            try:
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript(_SCHEMA)
                self._ready = True
            finally:
                db.close()
        except (OSError, sqlite3.Error, ValueError) as exc:
            logger.warning("Observability telemetry unavailable at %s: %s", self.db_path, exc)

    def _append(self, table: str, fields: tuple[str, ...], values: dict) -> None:
        if not self._ready:
            return
        try:
            db = sqlite3.connect(self.db_path, timeout=0.2)
            try:
                with db:
                    db.execute(
                        f"INSERT INTO {table} ({', '.join(fields)}) "
                        f"VALUES ({', '.join('?' for _ in fields)})",
                        tuple(values.get(field) for field in fields),
                    )
                    db.execute(
                        f"DELETE FROM {table} WHERE id <= ("
                        f"SELECT id FROM {table} ORDER BY id DESC LIMIT 1 OFFSET ?)",
                        (self.max_rows,),
                    )
            finally:
                db.close()
        except (OSError, sqlite3.Error, ValueError, OverflowError) as exc:
            logger.warning("Could not record observability telemetry in %s: %s", table, exc)

    def record_turn(self, **trace) -> None:
        for field in ("recalled_preview", "error_text", "user_preview", "reply_preview"):
            trace[field] = _preview(trace.get(field))
        trace.setdefault("status", "ok")
        self._append("turn_traces", _TURN_FIELDS, trace)

    def record_error(
        self, *, channel: str, session_key: str, error_type: str,
        message: str, created_at: str | None = None,
    ) -> None:
        self._append("error_events", _ERROR_FIELDS, {
            "created_at": created_at or utc_now(),
            "channel": channel,
            "session_key": session_key,
            "error_type": error_type,
            "message": _preview(message),
        })


def _limit(value: int) -> int:
    return max(1, min(int(value), 200))


class ObservabilityReader:
    """Query existing runtime databases without initializing any stores."""

    def __init__(
        self, data_dir: str | Path, service_name: str = "isla-qqbot", include_journal: bool = True,
    ):
        self.data_dir = Path(data_dir).resolve()
        self.service_name = service_name
        self.include_journal = include_journal

    def _rows(self, name: str, query: str, params: tuple = ()) -> list[dict]:
        path = self.data_dir / name
        try:
            if not path.is_file():
                return []
            uri = f"{path.as_uri()}?mode=ro"
            if not all(path.with_name(name + suffix).is_file() for suffix in ("-wal", "-shm")):
                # Even a read-only connection can create missing WAL sidecars.
                # Read the checkpointed file directly when there is no live WAL pair.
                with path.open("rb") as file:
                    header = file.read(20)
                if header[18:20] == b"\x02\x02":
                    uri += "&immutable=1"
            db = sqlite3.connect(uri, uri=True, timeout=2.0)
            try:
                db.row_factory = sqlite3.Row
                return [dict(row) for row in db.execute(query, params)]
            finally:
                db.close()
        except (OSError, sqlite3.Error, ValueError) as exc:
            logger.debug("Could not read observability data from %s: %s", name, exc)
            return []

    def _count(self, name: str, query: str) -> int:
        rows = self._rows(name, query)
        return rows[0]["count"] if rows else 0

    def _inbox_names(self) -> list[str]:
        try:
            return sorted(path.name for path in self.data_dir.glob("inbox-*.db") if path.is_file())
        except OSError:
            return []

    def _journal(self, *args: str) -> list[str]:
        if not self.include_journal or sys.platform != "linux":
            return []
        try:
            journalctl = shutil.which("journalctl")
            if journalctl is None:
                return []
            result = subprocess.run(
                [journalctl, "-u", self.service_name, *args, "--no-pager"],
                capture_output=True, encoding="utf-8", errors="replace", timeout=2.0, check=True,
            )
        except (OSError, subprocess.SubprocessError, ValueError):
            return []
        return [line for line in result.stdout.splitlines() if line.strip() and line != "-- No entries --"]

    def _journal_usage(self, limit: int) -> list[dict]:
        usage = []
        for line in reversed(self._journal("-n", "300")):
            match = _USAGE_LINE.search(line)
            if match is None:
                continue
            row = match.groupdict()
            for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                row[field] = None if row[field] == "None" else int(row[field])
            row["line"] = line
            usage.append(row)
            if len(usage) == limit:
                break
        return usage

    def get_turns(self, limit: int = 30) -> dict:
        limit = _limit(limit)
        return {
            "traces": self._rows(
                "observability.db", "SELECT * FROM turn_traces ORDER BY id DESC LIMIT ?", (limit,)),
            "events": self._rows("isla.db", """
                SELECT id, seq, channel, role, substr(content, 1, 240) AS content,
                       delivery_status, created_at, chat_id, event_kind, expression_id, delivered_at
                FROM events ORDER BY id DESC LIMIT ?
            """, (limit,)),
            "memory_recalls": self._rows("memory.db", """
                SELECT usage.*, substr(nodes.user_text, 1, 240) AS user_text,
                       substr(nodes.assistant_text, 1, 240) AS assistant_text
                FROM memory_usage AS usage LEFT JOIN turn_nodes AS nodes USING (node_id)
                WHERE usage.event = 'recall' ORDER BY usage.id DESC LIMIT ?
            """, (limit,)),
            "compactions": self._rows("compaction.db", """
                SELECT channel, generation, substr(summary, 1, 240) AS summary_preview,
                       substr(summary, 1, 600) AS summary, source_from_seq, created_at,
                       threshold_tokens, session_key, covered_seqs, covered_expression_ids,
                       coverage_version
                FROM checkpoints ORDER BY created_at DESC, generation DESC LIMIT ?
            """, (limit,)),
            "journal_usage": self._journal_usage(limit),
        }

    def get_eventmail_and_schedules(self, limit: int = 30) -> dict:
        limit = _limit(limit)
        mail = "eventmail.db"
        return {
            "unread_content": self._rows(mail, """
                SELECT * FROM content_pending ORDER BY created_at DESC, mail_id DESC LIMIT ?
            """, (limit,)),
            "unread_content_count": self._count(mail, "SELECT count(*) AS count FROM content_pending"),
            "pending_alerts": self._rows(mail, """
                SELECT * FROM alert_projection WHERE status = 'pending'
                ORDER BY not_before ASC, event_id ASC LIMIT ?
            """, (limit,)),
            "pending_alerts_count": self._count(
                mail, "SELECT count(*) AS count FROM alert_projection WHERE status = 'pending'"),
            "recent_transitions": self._rows(mail, """
                SELECT t.*, e.kind, e.source_id, e.event_id, e.revision
                FROM mail_transitions AS t LEFT JOIN mail_envelopes AS e USING (mail_id)
                ORDER BY t.transition_id DESC LIMIT ?
            """, (limit,)),
            "transition_counts": {
                row["action"]: row["count"] for row in self._rows(
                    mail, "SELECT action, count(*) AS count FROM mail_transitions GROUP BY action")
            },
            "jobs": self._rows("schedules.db", """
                SELECT * FROM jobs ORDER BY enabled DESC, next_fire ASC, id ASC LIMIT ?
            """, (limit,)),
        }

    def get_proactive(self, limit: int = 30) -> dict:
        limit = _limit(limit)
        exploration = "exploration.db"
        decisions = self._rows(
            exploration, "SELECT * FROM share_decisions ORDER BY decision_id DESC LIMIT ?", (limit,))
        for decision in decisions:
            decision["shared"] = bool(decision["share"])
        counts = {"shared": 0, "silenced": 0}
        for row in self._rows(exploration, "SELECT share, count(*) AS count FROM share_decisions GROUP BY share"):
            counts["shared" if row["share"] else "silenced"] = row["count"]
        state = self._rows("wake.db", "SELECT * FROM wake_state WHERE singleton = 1")
        attempt = self._rows("wake.db", "SELECT * FROM attempt_state WHERE singleton = 1")
        return {
            "wake_state": state[0] if state else None,
            "wake_attempt": attempt[0] if attempt else None,
            "wake_scores": self._rows("wake.db", """
                SELECT * FROM content_scores ORDER BY scored_at DESC, source_id, item_id, revision LIMIT ?
            """, (limit,)),
            "share_decisions": decisions,
            "decision_counts": counts,
            "self_states": self._rows(exploration, """
                SELECT * FROM self_states ORDER BY first_seen_at DESC, state_id DESC LIMIT ?
            """, (limit,)),
            "intents": self._rows(exploration, """
                SELECT * FROM exploration_intents ORDER BY created_at DESC, intent_id DESC LIMIT ?
            """, (limit,)),
            "reactions": self._rows("affect.db", """
                SELECT * FROM reactions ORDER BY created_at DESC, reaction_id DESC LIMIT ?
            """, (limit,)),
            "suppressions": self._rows("affect.db", "SELECT * FROM suppression ORDER BY kind LIMIT ?", (limit,)),
            "push_count": self._count("affect.db", "SELECT count(*) AS count FROM push_log"),
        }

    def _delivery_counts(self, name: str, table: str) -> dict:
        return {
            row["status"] or "unknown": row["count"]
            for row in self._rows(name, f"SELECT status, count(*) AS count FROM {table} GROUP BY status")
        }

    def get_health(self, limit: int = 30) -> dict:
        limit = _limit(limit)
        channel_deliveries = []
        channel_counts = {}
        for name in self._inbox_names():
            channel_deliveries.extend(self._rows(name, """
                SELECT ? AS db_file, delivery_id, channel, substr(text, 1, 240) AS text,
                       status, created_at, updated_at
                FROM deliveries ORDER BY coalesce(updated_at, created_at) DESC, delivery_id DESC LIMIT ?
            """, (name, limit)))
            for status, count in self._delivery_counts(name, "deliveries").items():
                channel_counts[status] = channel_counts.get(status, 0) + count
        channel_deliveries.sort(
            key=lambda row: row["updated_at"] or row["created_at"] or "", reverse=True)
        expression = "expression_delivery.db"
        return {
            "expression_delivery_counts": self._delivery_counts(expression, "expression_deliveries"),
            "expression_deliveries": self._rows(expression, """
                SELECT * FROM expression_deliveries
                ORDER BY updated_at DESC, expression_id DESC LIMIT ?
            """, (limit,)),
            "channel_deliveries": channel_deliveries[:limit],
            "channel_delivery_counts": channel_counts,
            "feed_sources": self._rows("feed_watermark.db", """
                SELECT * FROM source_state ORDER BY fail_count DESC, source LIMIT ?
            """, (limit,)),
            "error_events": self._rows(
                "observability.db", "SELECT * FROM error_events ORDER BY id DESC LIMIT ?", (limit,)),
            "journal_warnings": self._journal("-p", "warning..emerg", "-n", str(limit))[-limit:],
        }

    def _db_file(self, name: str) -> dict:
        path = self.data_dir / name
        try:
            if path.is_file():
                return {"name": name, "exists": True, "size_bytes": path.stat().st_size}
        except OSError:
            pass
        return {"name": name, "exists": False, "size_bytes": 0}

    def get_overview(self, limit: int = 30) -> dict:
        limit = _limit(limit)
        turns = self.get_turns(limit)
        eventmail = self.get_eventmail_and_schedules(limit)
        proactive = self.get_proactive(limit)
        health = self.get_health(limit)
        return {
            "summary": {
                "generated_at": utc_now(),
                "data_dir": str(self.data_dir),
                "db_files": [self._db_file(name) for name in (*_DB_NAMES, *self._inbox_names())],
                "unread_content_count": eventmail["unread_content_count"],
                "pending_alerts_count": eventmail["pending_alerts_count"],
                "active_jobs_count": self._count("schedules.db", "SELECT count(*) AS count FROM jobs WHERE enabled = 1"),
                "shared_decisions_count": proactive["decision_counts"]["shared"],
                "silenced_decisions_count": proactive["decision_counts"]["silenced"],
                "recent_error_count": len(health["error_events"]),
                "expression_delivery_counts": health["expression_delivery_counts"],
            },
            "turns": turns,
            "eventmail": eventmail,
            "proactive": proactive,
            "health": health,
        }
