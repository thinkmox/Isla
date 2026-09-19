"""durable inbox lite：sqlite 待投递账本 + 重放（E5）。

语义等价重建（决策 0016 第 4 条 durable event 与 0045 第 1/2 条
『先提交后通知』的简化版）——Isla 版：SessionStore 事件日志已是唯一
提交点，inbox 只是渠道侧投递账本；不含 binding lease /
recovery port / 分设备 cursor。纯 stdlib sqlite3，单库单表。
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

STATUS_PENDING = "pending"
STATUS_DELIVERED = "delivered"
STATUS_FAILED = "failed"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS deliveries (
    delivery_id TEXT PRIMARY KEY,
    channel TEXT,
    text TEXT,
    status TEXT CHECK (status IN ('pending', 'delivered', 'failed')),
    created_at TEXT,
    updated_at TEXT
)
"""

_FIELDS = ("delivery_id", "channel", "text", "status", "created_at", "updated_at")


def _now() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


def _to_dict(row: tuple) -> dict:
    return dict(zip(_FIELDS, row))


class DeliveryInbox:
    """单个 sqlite 库承载全部渠道的投递账本（重启后续投的凭据）。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        # 默认 data/inbox.db（gitignored：*.db；测试一律 tmp_path 注入）
        self.db_path = Path(db_path) if db_path else Path("data/inbox.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    def append(self, delivery_id: str, channel: str, text: str) -> bool:
        """幂等登记为 pending。

        新行返回 True；同 delivery_id 已存在（任意状态）返回 False，
        且不改写任何字段（INSERT OR IGNORE 语义）。
        """
        cur = self._conn.execute(
            "INSERT OR IGNORE INTO deliveries"
            " (delivery_id, channel, text, status, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (delivery_id, channel, text, STATUS_PENDING, _now(), _now()),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def mark(self, delivery_id: str, status: str) -> None:
        """推进投递状态。

        pending→delivered、pending→failed、failed→pending 均合法；
        delivered 为终态不可逆，再改抛 ValueError。
        """
        if status not in (STATUS_PENDING, STATUS_DELIVERED, STATUS_FAILED):
            raise ValueError(f"未知投递状态: {status!r}")
        row = self._conn.execute(
            "SELECT status FROM deliveries WHERE delivery_id = ?",
            (delivery_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"delivery_id 不存在: {delivery_id!r}")
        if row[0] == STATUS_DELIVERED:
            raise ValueError(f"delivered 为终态不可逆: {delivery_id!r}")
        self._conn.execute(
            "UPDATE deliveries SET status = ?, updated_at = ? WHERE delivery_id = ?",
            (status, _now(), delivery_id),
        )
        self._conn.commit()

    def requeue_failed(self, channel: str | None = None) -> int:
        """failed → pending（显式重投入口），返回重排条数。"""
        query = "UPDATE deliveries SET status = ?, updated_at = ? WHERE status = ?"
        params: list[object] = [STATUS_PENDING, _now(), STATUS_FAILED]
        if channel is not None:
            query += " AND channel = ?"
            params.append(channel)
        cur = self._conn.execute(query, params)
        self._conn.commit()
        return cur.rowcount

    def load_pending(self, channel: str | None = None) -> list[dict]:
        """取待投递行，按 created_at、delivery_id 升序。"""
        query = (
            f"SELECT {', '.join(_FIELDS)} FROM deliveries WHERE status = ?"
        )
        params: list[object] = [STATUS_PENDING]
        if channel is not None:
            query += " AND channel = ?"
            params.append(channel)
        query += " ORDER BY created_at, delivery_id"
        rows = self._conn.execute(query, params).fetchall()
        return [_to_dict(row) for row in rows]

    def get(self, delivery_id: str) -> dict | None:
        row = self._conn.execute(
            f"SELECT {', '.join(_FIELDS)} FROM deliveries WHERE delivery_id = ?",
            (delivery_id,),
        ).fetchone()
        return _to_dict(row) if row is not None else None

    def prune_delivered(self, keep_days: int = 7) -> int:
        """删除 delivered 且 created_at 早于 now-keep_days 的过期行，
        返回删除数（night11 r11-data-retention）。

        安全边界：只物理清理 delivered 终态过期行——pending/failed 永不
        删；created_at 为 NULL 的存量行保守不清理（NULL 比较恒假，显式
        写明）。delivered 终态不可逆语义不变，这只是过期行的磁盘卫生。
        """
        cutoff = (datetime.now() - timedelta(days=keep_days)).isoformat(
            timespec="milliseconds",
        )
        cur = self._conn.execute(
            "DELETE FROM deliveries"
            " WHERE status = ? AND created_at IS NOT NULL AND created_at < ?",
            (STATUS_DELIVERED, cutoff),
        )
        self._conn.commit()
        return cur.rowcount

    def count(self, channel: str | None = None) -> int:
        query = "SELECT COUNT(*) FROM deliveries"
        params: list[object] = []
        if channel is not None:
            query += " WHERE channel = ?"
            params.append(channel)
        return int(self._conn.execute(query, params).fetchone()[0])
