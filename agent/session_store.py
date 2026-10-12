"""append-only 会话事件存储（sqlite3）。

这是事件日志模型，不是聊天线程模型：一行即一条事件，
seq 为渠道内单调递增序号，delivery_status 记录投递状态。
只追加、不更新、不删除（E5 的投递状态机在此日志之上演化）。
"""
from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from agent.outbound import OutboundMessage

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    seq INTEGER,
    channel TEXT,
    role TEXT,
    content TEXT,
    delivery_status TEXT,
    created_at TEXT
)
"""


class SessionStore:
    """单个 sqlite 库承载全部渠道的事件日志。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        # 默认 ./data/isla.db，可被 agent/config.py 的 db_path 配置覆盖
        self.db_path = Path(db_path) if db_path else Path("./data/isla.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    def next_seq(self, channel: str) -> int:
        """返回该渠道下一个可用序号（从 1 开始单调递增）。"""
        row = self._conn.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE channel = ?",
            (channel,),
        ).fetchone()
        return int(row[0])

    def append_event(self, msg: OutboundMessage) -> OutboundMessage:
        """追加一条事件，分配 seq，返回带 seq 的新 OutboundMessage。"""
        seq = self.next_seq(msg.channel)
        created_at = datetime.now().isoformat(timespec="milliseconds")
        self._conn.execute(
            "INSERT INTO events (seq, channel, role, content, delivery_status, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (seq, msg.channel, msg.role, msg.text, msg.delivery_status, created_at),
        )
        self._conn.commit()
        return replace(msg, seq=seq)

    def load_history(self, channel: str, limit: int = 100,
                     since_seq: int | None = None) -> list[OutboundMessage]:
        """按 seq 升序返回该渠道最近 limit 条事件。

        since_seq 非空时只取 seq > since_seq 的事件（compaction 恢复用），
        None 时行为不变。created_at 随读路径回填（night32-time-anchor：
        时间锚基准恢复用，写路径 append_event 不设）。
        """
        query = (
            "SELECT seq, channel, role, content, delivery_status, created_at"
            " FROM events WHERE channel = ?"
        )
        params: list[object] = [channel]
        if since_seq is not None:
            query += " AND seq > ?"
            params.append(since_seq)
        query += " ORDER BY seq DESC LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(query, params).fetchall()
        return [
            OutboundMessage(
                channel=row[1], role=row[2], text=row[3],
                seq=row[0], delivery_status=row[4], created_at=row[5],
            )
            for row in reversed(rows)
        ]

    def delete_last_turn(self, channel: str) -> "tuple[int, int] | None":
        """删除末尾 assistant 事件与其前最近 user 事件（night25-commands
        /undo 的存储面，语义同原版 _find_last_passive_turn 的 toy 版：
        Isla 事件表只含 user/assistant，无 context 帧）。

        返回 (user_seq, assistant_seq)；空历史、末尾非 assistant、或其
        前无 user 时返回 None。只动 events 表（投递账本在独立
        inbox-*.db，不受影响）。
        """
        rows = self._conn.execute(
            "SELECT seq, role FROM events WHERE channel = ? ORDER BY seq",
            (channel,),
        ).fetchall()
        if not rows or rows[-1][1] != "assistant":
            return None
        assistant_seq = rows[-1][0]
        user_seq = None
        for seq, role in reversed(rows[:-1]):
            if role == "user":
                user_seq = seq
                break
        if user_seq is None:
            return None
        self._conn.execute(
            "DELETE FROM events WHERE channel = ? AND seq IN (?, ?)",
            (channel, user_seq, assistant_seq),
        )
        self._conn.commit()
        return (user_seq, assistant_seq)

    def close(self) -> None:
        self._conn.close()
