"""SQLite storage for persona notes, their LFU tiers, and exploration state."""

from __future__ import annotations

import json
import math
import sqlite3
import uuid
from array import array
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

LFU_INIT = 5.0
LFU_MAX = 50.0
LFU_DECAY_DAYS = 3.0
LFU_LOG_ALPHA = 0.25
CORE_TRAIT_CAP = 8
ACTIVE_FOCUS_CAP = 3
MIN_INDEPENDENT_FOCUS_SLOTS = 1
NOTE_MAX_CHARS = 120
CURIOSITY_QUEUE_CAP = 6
TIERS = ("core_trait", "active_focus", "warm")
ORIGINS = ("conversation", "exploration", "synthesis")
NOTE_STATUSES = ("active", "archived")
CURIOSITY_ORIGINS = ("conversation", "serendipity")
CURIOSITY_STATUSES = ("pending", "done", "dropped")

_DAY_SECONDS = 86_400.0
_SEARCH_RESERVATION = "search_reserved"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS self_notes (
    note_id TEXT PRIMARY KEY NOT NULL,
    topic TEXT NOT NULL,
    content TEXT NOT NULL,
    tier TEXT NOT NULL,
    origin TEXT NOT NULL,
    confirmed_in_chat INTEGER NOT NULL,
    lfu_score REAL NOT NULL,
    lfu_updated_at REAL NOT NULL,
    embedding BLOB,
    expires_at REAL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS persona_notes_status_tier ON self_notes(status, tier);

CREATE TABLE IF NOT EXISTS curiosities (
    curiosity_id TEXT PRIMARY KEY NOT NULL,
    question TEXT NOT NULL,
    context TEXT NOT NULL,
    origin TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS curiosity_queue ON curiosities(status, created_at);

CREATE TABLE IF NOT EXISTS persona_snapshots (
    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
    reason TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS exploration_log (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL,
    kind TEXT NOT NULL,
    query TEXT NOT NULL,
    url TEXT NOT NULL,
    outcome TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS exploration_daily_kind ON exploration_log(day, kind);
CREATE INDEX IF NOT EXISTS exploration_recent_kind ON exploration_log(kind, created_at);
CREATE INDEX IF NOT EXISTS exploration_recent_queries ON exploration_log(created_at)
    WHERE query <> '';

CREATE TABLE IF NOT EXISTS persona_meta (
    key TEXT PRIMARY KEY NOT NULL,
    value TEXT NOT NULL
);
"""

_INSERT_NOTE = """
INSERT INTO self_notes (
    note_id, topic, content, tier, origin, confirmed_in_chat, lfu_score,
    lfu_updated_at, embedding, expires_at, status, created_at, updated_at
) VALUES (
    :note_id, :topic, :content, :tier, :origin, :confirmed_in_chat, :lfu_score,
    :lfu_updated_at, :embedding, :expires_at, :status, :created_at, :updated_at
)
"""


def effective_lfu(
    score: float, updated_at: float, now: float, *, decay_days: float = LFU_DECAY_DAYS
) -> float:
    elapsed_days = max(0.0, now - updated_at) / _DAY_SECONDS
    return max(0.0, score - elapsed_days / decay_days)


def reinforce_lfu(
    score: float,
    updated_at: float,
    now: float,
    gain: float = 2.0,
    *,
    decay_days: float = LFU_DECAY_DAYS,
    alpha: float = LFU_LOG_ALPHA,
    init_val: float = LFU_INIT,
    max_val: float = LFU_MAX,
) -> float:
    decayed = effective_lfu(score, updated_at, now, decay_days=decay_days)
    return min(max_val, decayed + gain / (1.0 + alpha * max(0.0, decayed - init_val)))


def cool_down_lfu(
    score: float, updated_at: float, now: float, *, factor: float = 0.5,
    decay_days: float = LFU_DECAY_DAYS,
) -> float:
    return effective_lfu(score, updated_at, now, decay_days=decay_days) * factor


def pack_embedding(vec) -> bytes | None:
    if vec is None:
        return None
    return array("f", vec).tobytes() or None


def unpack_embedding(blob) -> tuple[float, ...] | None:
    if not blob:
        return None
    vector = array("f")
    vector.frombytes(blob)
    return tuple(vector)


def cosine_similarity(a, b) -> float:
    if a is None or b is None or len(a) != len(b):
        return 0.0
    norm_a, norm_b = math.hypot(*a), math.hypot(*b)
    if not norm_a or not norm_b or not math.isfinite(norm_a) or not math.isfinite(norm_b):
        return 0.0
    similarity = math.fsum((x / norm_a) * (y / norm_b) for x, y in zip(a, b))
    return max(-1.0, min(1.0, similarity))


def _timestamp(now: float | None) -> float:
    return datetime.now(timezone.utc).timestamp() if now is None else float(now)


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _validate_note(topic: str, content: str, tier: str, origin: str) -> None:
    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("note topic must be non-empty")
    if not isinstance(content, str) or not content.strip() or len(content) > NOTE_MAX_CHARS:
        raise ValueError(f"note content must contain 1 to {NOTE_MAX_CHARS} characters")
    if tier not in TIERS:
        raise ValueError(f"invalid note tier: {tier!r}")
    if origin not in ORIGINS:
        raise ValueError(f"invalid note origin: {origin!r}")


def _note_dict(row, now: float | None = None) -> dict:
    note = dict(row)
    note["embedding"] = unpack_embedding(note["embedding"])
    if now is not None:
        note["effective_lfu"] = effective_lfu(note["lfu_score"], note["lfu_updated_at"], now)
    return note


class PersonaStore:
    def __init__(self, db_path: str | Path = "data/persona.db"):
        self.db_path = Path(db_path)
        self._memory_uri = None
        self._memory_db = None
        if str(self.db_path) == ":memory:":
            self._memory_uri = f"file:persona-{uuid.uuid4().hex}?mode=memory&cache=shared"
            self._memory_db = sqlite3.connect(self._memory_uri, uri=True)
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA)

    def close(self) -> None:
        """Release the in-memory database. File connections are scoped to each operation."""
        if self._memory_db is not None:
            self._memory_db.close()
            self._memory_db = None

    @contextmanager
    def connect(self):
        """Open a connection and commit or roll back work when the context exits."""
        if self._memory_uri is not None and self._memory_db is None:
            raise sqlite3.ProgrammingError("in-memory persona store is closed")
        db = sqlite3.connect(
            self._memory_uri or self.db_path, uri=self._memory_uri is not None, timeout=30.0,
        )
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @contextmanager
    def _write(self):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def _get_meta(db, key, default=None):
        row = db.execute("SELECT value FROM persona_meta WHERE key = ?", (key,)).fetchone()
        return default if row is None else json.loads(row["value"])

    @staticmethod
    def _set_meta(db, key, value) -> None:
        db.execute(
            "INSERT INTO persona_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(value, ensure_ascii=False)),
        )

    def get_meta(self, key, default=None):
        with self.connect() as db:
            return self._get_meta(db, key, default)

    def set_meta(self, key, value) -> None:
        with self._write() as db:
            self._set_meta(db, key, value)

    def is_share_stopped(self) -> bool:
        return bool(self.get_meta("share_stopped", False))

    def set_share_stopped(self, stopped: bool) -> None:
        self.set_meta("share_stopped", bool(stopped))

    def _increment_activity(self, db) -> None:
        count = self._get_meta(db, "activity_since_consolidation", 0)
        self._set_meta(db, "activity_since_consolidation", count + 1)

    @staticmethod
    def _require_active_note(db, note_id):
        row = db.execute(
            "SELECT * FROM self_notes WHERE note_id = ? AND status = 'active'", (note_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"no active note: {note_id!r}")
        return row

    @staticmethod
    def _demote(db, note_id, now) -> None:
        db.execute(
            "UPDATE self_notes SET tier = 'warm', expires_at = NULL, updated_at = ? "
            "WHERE note_id = ?", (now, note_id),
        )

    def _make_room(self, db, tier, origin, now) -> None:
        cap = CORE_TRAIT_CAP if tier == "core_trait" else ACTIVE_FOCUS_CAP
        occupants = db.execute(
            "SELECT note_id, origin, lfu_score, lfu_updated_at FROM self_notes "
            "WHERE status = 'active' AND tier = ? ORDER BY created_at, rowid", (tier,)
        ).fetchall()
        if len(occupants) < cap:
            return
        candidates = occupants
        if tier == "active_focus" and origin != "exploration":
            # Protect the last independent focus once exploration has filled its slot.
            independent = sum(row["origin"] == "exploration" for row in occupants)
            if independent <= MIN_INDEPENDENT_FOCUS_SLOTS:
                candidates = [row for row in occupants if row["origin"] != "exploration"]
        victim = min(
            candidates, key=lambda row: effective_lfu(row["lfu_score"], row["lfu_updated_at"], now),
        )
        self._demote(db, victim["note_id"], now)

    def _insert_note(
        self, db, topic, content, *, tier, origin, confirmed_in_chat, embedding,
        expires_at, lfu_score, now,
    ) -> dict:
        _validate_note(topic, content, tier, origin)
        if tier == "core_trait" and not confirmed_in_chat:
            raise ValueError("core traits require confirmation in chat")
        lfu_score = float(lfu_score)
        if not 0.0 <= lfu_score <= LFU_MAX:
            raise ValueError(f"lfu_score must be between 0 and {LFU_MAX}")
        if tier == "active_focus":
            self._expire_focuses(db, now)
        if tier != "warm":
            self._make_room(db, tier, origin, now)
        row = {
            "note_id": uuid.uuid4().hex,
            "topic": topic,
            "content": content,
            "tier": tier,
            "origin": origin,
            "confirmed_in_chat": int(bool(confirmed_in_chat)),
            "lfu_score": lfu_score,
            "lfu_updated_at": now,
            "embedding": pack_embedding(embedding),
            "expires_at": None if expires_at is None else float(expires_at),
            "status": "active",
            "created_at": now,
            "updated_at": now,
        }
        db.execute(_INSERT_NOTE, row)
        return _note_dict(row)

    def add_note(
        self, topic, content, *, tier="warm", origin="conversation", confirmed_in_chat=False,
        embedding=None, expires_at=None, lfu_score=LFU_INIT, now: float | None = None,
    ) -> dict:
        now = _timestamp(now)
        with self._write() as db:
            note = self._insert_note(
                db, topic, content, tier=tier, origin=origin, confirmed_in_chat=confirmed_in_chat,
                embedding=embedding, expires_at=expires_at, lfu_score=lfu_score, now=now,
            )
            self._increment_activity(db)
            return note

    def get_note(self, note_id) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM self_notes WHERE note_id = ?", (note_id,)).fetchone()
        return None if row is None else _note_dict(row)

    def touch_note(
        self, note_id, *, gain=2.0, confirm_in_chat=False, now: float | None = None,
    ) -> dict:
        now = _timestamp(now)
        with self._write() as db:
            note = _note_dict(self._require_active_note(db, note_id))
            score = reinforce_lfu(note["lfu_score"], note["lfu_updated_at"], now, gain)
            confirmed = int(bool(note["confirmed_in_chat"] or confirm_in_chat))
            db.execute(
                "UPDATE self_notes SET lfu_score = ?, lfu_updated_at = ?, updated_at = ?, "
                "confirmed_in_chat = ? WHERE note_id = ?", (score, now, now, confirmed, note_id),
            )
            self._increment_activity(db)
            note.update(lfu_score=score, lfu_updated_at=now, updated_at=now, confirmed_in_chat=confirmed)
            return note

    def cool_down_note(self, note_id, *, factor=0.5, now: float | None = None) -> dict:
        now = _timestamp(now)
        with self._write() as db:
            note = _note_dict(self._require_active_note(db, note_id))
            score = cool_down_lfu(note["lfu_score"], note["lfu_updated_at"], now, factor=factor)
            db.execute(
                "UPDATE self_notes SET lfu_score = ?, lfu_updated_at = ?, updated_at = ? "
                "WHERE note_id = ?", (score, now, now, note_id),
            )
            note.update(lfu_score=score, lfu_updated_at=now, updated_at=now)
            return note

    @staticmethod
    def _expire_focuses(db, now) -> int:
        return db.execute(
            "UPDATE self_notes SET tier = 'warm', expires_at = NULL, updated_at = ? "
            "WHERE tier = 'active_focus' AND expires_at <= ?",
            (now, now),
        ).rowcount

    def expire_focuses(self, now: float | None = None) -> int:
        with self._write() as db:
            return self._expire_focuses(db, _timestamp(now))

    def set_active_focus(
        self, topic, content, *, origin, embedding=None, ttl_days=7.0,
        confirmed_in_chat=False, now: float | None = None,
    ) -> dict:
        now = _timestamp(now)
        return self.add_note(
            topic, content, tier="active_focus", origin=origin, embedding=embedding,
            expires_at=now + ttl_days * _DAY_SECONDS, confirmed_in_chat=confirmed_in_chat, now=now,
        )

    def list_hot(self, now: float | None = None) -> dict:
        now = _timestamp(now)
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM self_notes WHERE status = 'active' AND tier IN ('core_trait', 'active_focus') "
                "ORDER BY created_at, rowid"
            ).fetchall()
        notes = sorted((_note_dict(row, now) for row in rows), key=lambda note: -note["effective_lfu"])
        return {
            "core_traits": [note for note in notes if note["tier"] == "core_trait"],
            "active_focuses": [note for note in notes if note["tier"] == "active_focus"],
        }

    def list_active_notes(self, tier=None, now: float | None = None) -> list[dict]:
        if tier is not None and tier not in TIERS:
            raise ValueError(f"invalid note tier: {tier!r}")
        now = _timestamp(now)
        query = "SELECT * FROM self_notes WHERE status = 'active'"
        params = ()
        if tier is not None:
            query += " AND tier = ?"
            params = (tier,)
        with self.connect() as db:
            return [_note_dict(row, now) for row in db.execute(query + " ORDER BY created_at, rowid", params)]

    def count_active_notes(self) -> int:
        with self.connect() as db:
            return db.execute("SELECT COUNT(*) FROM self_notes WHERE status = 'active'").fetchone()[0]

    def search_warm(
        self, query_embedding, *, limit=3, min_similarity=0.35, now: float | None = None,
    ) -> list[dict]:
        if query_embedding is None or limit <= 0:
            return []
        query_embedding = tuple(query_embedding)
        if not query_embedding:
            return []
        now = _timestamp(now)
        matches = []
        with self.connect() as db:
            for row in db.execute(
                "SELECT * FROM self_notes WHERE tier = 'warm' AND status = 'active' "
                "AND embedding IS NOT NULL ORDER BY created_at, rowid"
            ):
                note = _note_dict(row, now)
                similarity = cosine_similarity(query_embedding, note["embedding"])
                if similarity >= min_similarity:
                    note["similarity"] = similarity
                    matches.append(note)
        matches.sort(key=lambda note: (-note["similarity"], -note["effective_lfu"]))
        return matches[:limit]

    @staticmethod
    def _create_snapshot(db, reason, now) -> int:
        notes = []
        for row in db.execute("SELECT * FROM self_notes ORDER BY rowid"):
            note = dict(row)
            if note["embedding"] is not None:
                note["embedding"] = note["embedding"].hex()
            notes.append(note)
        return db.execute(
            "INSERT INTO persona_snapshots (reason, payload_json, created_at) VALUES (?, ?, ?)",
            (reason, json.dumps(notes, ensure_ascii=False), now),
        ).lastrowid

    def create_snapshot(self, reason, now: float | None = None) -> int:
        with self._write() as db:
            return self._create_snapshot(db, reason, _timestamp(now))

    def rollback_snapshot(self, snapshot_id, now: float | None = None) -> dict:
        """Restore the saved rows, including their original timestamps and embedding bytes."""
        with self._write() as db:
            row = db.execute(
                "SELECT payload_json FROM persona_snapshots WHERE snapshot_id = ?", (snapshot_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"unknown persona snapshot: {snapshot_id!r}")
            notes = json.loads(row["payload_json"])
            for note in notes:
                if note["embedding"] is not None:
                    note["embedding"] = bytes.fromhex(note["embedding"])
            db.execute("DELETE FROM self_notes")
            db.executemany(_INSERT_NOTE, notes)
            return {"snapshot_id": snapshot_id, "restored": len(notes)}

    def _merge_notes(self, db, merge, embedder, now) -> None:
        if not isinstance(merge, dict) or not {"source_ids", "topic", "content", "tier"} <= merge.keys():
            raise ValueError("merge requires source_ids, topic, content and tier")
        source_ids = merge["source_ids"]
        if (not isinstance(source_ids, list) or len(source_ids) < 2
                or any(not isinstance(note_id, str) for note_id in source_ids)
                or len(set(source_ids)) != len(source_ids)):
            raise ValueError("merge requires at least two distinct source IDs")
        topic, content, tier = merge["topic"], merge["content"], merge["tier"]
        if tier not in ("warm", "core_trait"):
            raise ValueError(f"invalid merge tier: {tier!r}")
        _validate_note(topic, content, tier, "synthesis")
        sources = [self._require_active_note(db, note_id) for note_id in source_ids]
        confirmed = any(row["confirmed_in_chat"] for row in sources)
        if tier == "core_trait" and not confirmed:
            raise ValueError("a core trait merge requires a source confirmed in chat")
        score = max(effective_lfu(row["lfu_score"], row["lfu_updated_at"], now) for row in sources)
        embedding = None
        if embedder is not None:
            embed = getattr(embedder, "embed", embedder)
            embedding = embed(content)
        db.executemany(
            "UPDATE self_notes SET status = 'archived', updated_at = ? WHERE note_id = ?",
            ((now, note_id) for note_id in source_ids),
        )
        self._insert_note(
            db, topic, content, tier=tier, origin="synthesis", confirmed_in_chat=confirmed,
            embedding=embedding, expires_at=None, lfu_score=score, now=now,
        )

    def apply_consolidation_patch(self, patch: dict, *, embedder=None, now: float | None = None) -> dict:
        now = _timestamp(now)
        operations = ("promote", "merge", "demote", "retire")
        if not isinstance(patch, dict) or patch.keys() - set(operations):
            raise ValueError("invalid consolidation patch operations")
        for operation in operations:
            entries = patch.get(operation, [])
            if not isinstance(entries, list) or (
                operation != "merge" and any(not isinstance(note_id, str) for note_id in entries)
            ):
                raise ValueError(f"invalid {operation} entries")

        with self._write() as db:
            snapshot_id = self._create_snapshot(db, "consolidation", now)
            promoted = demoted = 0
            for note_id in patch.get("promote", []):
                row = self._require_active_note(db, note_id)
                if not row["confirmed_in_chat"]:
                    raise ValueError(f"promotion requires confirmation in chat: {note_id!r}")
                if row["tier"] != "core_trait":
                    self._make_room(db, "core_trait", row["origin"], now)
                    db.execute(
                        "UPDATE self_notes SET tier = 'core_trait', expires_at = NULL, updated_at = ? "
                        "WHERE note_id = ?", (now, note_id),
                    )
                    promoted += 1
            for merge in patch.get("merge", []):
                self._merge_notes(db, merge, embedder, now)
            for note_id in patch.get("demote", []):
                row = self._require_active_note(db, note_id)
                if row["tier"] != "warm":
                    self._demote(db, note_id, now)
                    demoted += 1
            for note_id in patch.get("retire", []):
                self._require_active_note(db, note_id)
                db.execute(
                    "UPDATE self_notes SET status = 'archived', updated_at = ? WHERE note_id = ?",
                    (now, note_id),
                )
            if db.execute("SELECT 1 FROM self_notes WHERE length(content) > ? LIMIT 1",
                          (NOTE_MAX_CHARS,)).fetchone():
                raise ValueError(f"note content exceeds {NOTE_MAX_CHARS} characters")
            for tier, cap in (("core_trait", CORE_TRAIT_CAP), ("active_focus", ACTIVE_FOCUS_CAP)):
                count = db.execute(
                    "SELECT COUNT(*) FROM self_notes WHERE tier = ? AND status = 'active'", (tier,)
                ).fetchone()[0]
                if count > cap:
                    raise ValueError(f"active {tier} count exceeds {cap}")
            self._set_meta(db, "last_consolidated_at", now)
            self._set_meta(db, "activity_since_consolidation", 0)
            return {
                "snapshot_id": snapshot_id, "promoted": promoted, "merged": len(patch.get("merge", [])),
                "demoted": demoted, "retired": len(patch.get("retire", [])),
            }

    def needs_consolidation(
        self, now: float | None = None, *, interval_days=3.0, min_activity=5,
    ) -> bool:
        now = _timestamp(now)
        with self.connect() as db:
            meta = dict(db.execute(
                "SELECT key, value FROM persona_meta "
                "WHERE key IN ('activity_since_consolidation', 'last_consolidated_at')"
            ))
        activity = json.loads(meta.get("activity_since_consolidation", "0"))
        last = json.loads(meta.get("last_consolidated_at", "null"))
        return activity >= min_activity and (last is None or now - last >= interval_days * _DAY_SECONDS)

    def add_curiosity(
        self, question, *, context="", origin="conversation", now: float | None = None,
    ) -> dict:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("curiosity question must be non-empty")
        if origin not in CURIOSITY_ORIGINS:
            raise ValueError(f"invalid curiosity origin: {origin!r}")
        question = question.strip()
        normalized = _normalize(question)
        now = _timestamp(now)
        with self._write() as db:
            pending = db.execute(
                "SELECT * FROM curiosities WHERE status = 'pending' ORDER BY created_at, rowid"
            ).fetchall()
            for row in pending:
                if _normalize(row["question"]) == normalized:
                    return dict(row)
            curiosity_id = uuid.uuid4().hex
            db.execute(
                "INSERT INTO curiosities (curiosity_id, question, context, origin, status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'pending', ?, ?)",
                (curiosity_id, question, context, origin, now, now),
            )
            overflow = len(pending) + 1 - CURIOSITY_QUEUE_CAP
            if overflow > 0:
                db.execute(
                    "UPDATE curiosities SET status = 'dropped', updated_at = ? WHERE curiosity_id IN ("
                    "SELECT curiosity_id FROM curiosities WHERE status = 'pending' ORDER BY created_at, rowid LIMIT ?)",
                    (now, overflow),
                )
            return dict(db.execute(
                "SELECT * FROM curiosities WHERE curiosity_id = ?", (curiosity_id,)
            ).fetchone())

    def list_curiosities(self, status="pending") -> list[dict]:
        if status not in CURIOSITY_STATUSES:
            raise ValueError(f"invalid curiosity status: {status!r}")
        with self.connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT * FROM curiosities WHERE status = ? ORDER BY created_at, rowid", (status,)
            )]

    def pop_next_curiosity(self, origin=None) -> dict | None:
        """Select the oldest pending item. Finish it after processing so work can be retried."""
        if origin is not None and origin not in CURIOSITY_ORIGINS:
            raise ValueError(f"invalid curiosity origin: {origin!r}")
        query = "SELECT * FROM curiosities WHERE status = 'pending'"
        params = ()
        if origin is not None:
            query += " AND origin = ?"
            params = (origin,)
        with self.connect() as db:
            row = db.execute(query + " ORDER BY created_at, rowid LIMIT 1", params).fetchone()
        return None if row is None else dict(row)

    def finish_curiosity(self, curiosity_id, status="done", now: float | None = None) -> dict:
        if status not in ("done", "dropped"):
            raise ValueError(f"invalid terminal curiosity status: {status!r}")
        with self._write() as db:
            row = db.execute(
                "UPDATE curiosities SET status = ?, updated_at = ? WHERE curiosity_id = ? RETURNING *",
                (status, _timestamp(now), curiosity_id),
            ).fetchone()
            if row is None:
                raise ValueError(f"unknown curiosity: {curiosity_id!r}")
            return dict(row)

    @staticmethod
    def _record_log(db, day, kind, query, url, outcome, now) -> int:
        return db.execute(
            "INSERT INTO exploration_log (day, kind, query, url, outcome, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (day, kind, query, url, outcome, now),
        ).lastrowid

    def reserve_search_budget(self, day: str, daily_cap: int, now: float | None = None) -> bool:
        if daily_cap <= 0:
            return False
        with self._write() as db:
            used = db.execute(
                "SELECT COUNT(*) FROM exploration_log WHERE day = ? AND kind = ?", (day, _SEARCH_RESERVATION)
            ).fetchone()[0]
            if used >= daily_cap:
                return False
            self._record_log(db, day, _SEARCH_RESERVATION, "", "", "", _timestamp(now))
            return True

    def is_recent_query(self, query: str, *, within_hours=72.0, now: float | None = None) -> bool:
        normalized = _normalize(query)
        if not normalized:
            return False
        now = _timestamp(now)
        with self.connect() as db:
            rows = db.execute(
                "SELECT query FROM exploration_log WHERE query <> '' AND created_at BETWEEN ? AND ?",
                (now - within_hours * 3600.0, now),
            )
            return any(_normalize(row["query"]) == normalized for row in rows)

    def record_exploration_log(
        self, day: str, kind: str, *, query="", url="", outcome="", now: float | None = None,
    ) -> int:
        with self._write() as db:
            return self._record_log(db, day, kind, query, url, outcome, _timestamp(now))

    def can_share_now(self, day: str, *, daily_cap: int, cooldown_seconds: float, now: float | None = None) -> bool:
        if daily_cap <= 0:
            return False
        now = _timestamp(now)
        with self.connect() as db:
            db.execute("BEGIN")
            if self._get_meta(db, "share_stopped", False):
                return False
            row = db.execute(
                "SELECT (SELECT COUNT(*) FROM exploration_log WHERE day = ? AND kind = 'share') AS daily_count, "
                "(SELECT MAX(created_at) FROM exploration_log WHERE kind = 'share') AS last_share",
                (day,),
            ).fetchone()
        last_share = row["last_share"]
        return row["daily_count"] < daily_cap and (last_share is None or now - last_share >= cooldown_seconds)

    def record_share(self, day: str, *, summary="", now: float | None = None) -> int:
        return self.record_exploration_log(day, "share", outcome=summary, now=now)
