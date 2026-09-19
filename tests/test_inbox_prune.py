"""night11 r11-data-retention：inbox prune_delivered 过期清理。

直插新旧 delivered/pending/failed 与 NULL 存量行 → prune_delivered(7)
恰好删除过期 delivered、pending/failed/新鲜 delivered/NULL 行保留、
返回值=删除数。全部离线（tmp sqlite）。
"""
from __future__ import annotations

from datetime import datetime, timedelta

from agent.dispatch.inbox import DeliveryInbox


def _insert(inbox: DeliveryInbox, delivery_id: str, status: str,
            created_at: str) -> None:
    inbox._conn.execute(
        "INSERT INTO deliveries"
        " (delivery_id, channel, text, status, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (delivery_id, "qqbot", "hello", status, created_at, created_at),
    )
    inbox._conn.commit()


def test_prune_only_removes_expired_delivered(tmp_path):
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    old = (datetime.now() - timedelta(days=8)).isoformat(
        timespec="milliseconds")
    fresh = datetime.now().isoformat(timespec="milliseconds")

    _insert(inbox, "old-delivered", "delivered", old)     # 过期 → 删
    _insert(inbox, "fresh-delivered", "delivered", fresh)  # 新鲜 → 留
    _insert(inbox, "old-pending", "pending", old)          # pending → 永不删
    _insert(inbox, "old-failed", "failed", old)            # failed → 永不删
    _insert(inbox, "null-delivered", "delivered", None)    # 存量 NULL → 保守不清理

    removed = inbox.prune_delivered(7)
    assert removed == 1
    assert inbox.get("old-delivered") is None
    assert inbox.get("fresh-delivered") is not None
    assert inbox.get("old-pending") is not None
    assert inbox.get("old-failed") is not None
    assert inbox.get("null-delivered") is not None


def test_prune_default_keep_days_is_7(tmp_path):
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    now = datetime.now()
    _insert(inbox, "d6", "delivered",
            (now - timedelta(days=6)).isoformat(timespec="milliseconds"))
    _insert(inbox, "d8", "delivered",
            (now - timedelta(days=8)).isoformat(timespec="milliseconds"))
    assert inbox.prune_delivered() == 1  # 默认 keep_days=7
    assert inbox.get("d6") is not None
    assert inbox.get("d8") is None


def test_prune_empty_inbox_returns_zero(tmp_path):
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    assert inbox.prune_delivered(7) == 0
