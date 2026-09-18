"""e5-inbox-durable：durable inbox lite 离线测试（tmp_path 注入）。"""
from __future__ import annotations

import pytest

from agent.dispatch.inbox import (
    STATUS_DELIVERED,
    STATUS_FAILED,
    STATUS_PENDING,
    DeliveryInbox,
)


def test_constants():
    assert STATUS_PENDING == "pending"
    assert STATUS_DELIVERED == "delivered"
    assert STATUS_FAILED == "failed"


def test_append_idempotent(tmp_path):
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    assert inbox.append("web:1", "web", "第一条") is True
    assert inbox.append("web:1", "web", "第一条") is False  # 任意状态重复登记

    assert inbox.count() == 1
    row = inbox.get("web:1")
    assert row["status"] == STATUS_PENDING
    assert row["channel"] == "web"
    assert row["text"] == "第一条"
    # 二次 append 不改写任何字段
    again = inbox.get("web:1")
    assert again == row


def test_delivered_is_terminal(tmp_path):
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    inbox.append("d1", "web", "正文")
    inbox.mark("d1", STATUS_DELIVERED)
    assert inbox.get("d1")["status"] == STATUS_DELIVERED

    with pytest.raises(ValueError):
        inbox.mark("d1", STATUS_FAILED)
    with pytest.raises(ValueError):
        inbox.mark("d1", STATUS_PENDING)
    # 终态未被破坏
    assert inbox.get("d1")["status"] == STATUS_DELIVERED


def test_failed_then_requeue(tmp_path):
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    inbox.append("d1", "web", "正文")
    inbox.mark("d1", STATUS_FAILED)
    assert inbox.get("d1")["status"] == STATUS_FAILED

    assert inbox.requeue_failed() == 1
    assert inbox.get("d1")["status"] == STATUS_PENDING
    assert inbox.requeue_failed() == 0  # 无 failed 可重排


def test_restart_same_db_loads_pending(tmp_path):
    db = tmp_path / "inbox.db"
    first = DeliveryInbox(db)
    first.append("web:1", "web", "重启前登记")
    first.append("cli:1", "cli", "另一渠道")

    # 模拟重启：同库新建实例
    reopened = DeliveryInbox(db)
    pending = reopened.load_pending()
    assert [row["delivery_id"] for row in pending] == ["web:1", "cli:1"]
    assert pending[0]["text"] == "重启前登记"
    assert reopened.count() == 2


def test_channel_filter(tmp_path):
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    inbox.append("web:1", "web", "w1")
    inbox.append("web:2", "web", "w2")
    inbox.append("cli:1", "cli", "c1")
    inbox.mark("cli:1", STATUS_DELIVERED)

    web_pending = inbox.load_pending(channel="web")
    assert [row["delivery_id"] for row in web_pending] == ["web:1", "web:2"]
    assert inbox.load_pending(channel="cli") == []
    assert inbox.count(channel="web") == 2
    assert inbox.count(channel="cli") == 1
    assert inbox.count() == 3


def test_load_pending_ordering(tmp_path):
    db = tmp_path / "inbox.db"
    inbox = DeliveryInbox(db)
    for did in ("web:3", "web:1", "web:2"):
        inbox.append(did, "web", did)
    rows = inbox.load_pending()
    # created_at 升序（顺序插入即插入序），且时间戳非降
    assert [row["delivery_id"] for row in rows] == ["web:3", "web:1", "web:2"]
    created = [row["created_at"] for row in rows]
    assert created == sorted(created)

    # 同一 created_at 时按 delivery_id 升序兜底（测试侧置同值验证）
    import sqlite3
    conn = sqlite3.connect(str(db))
    conn.execute(
        "UPDATE deliveries SET created_at = '2026-01-01T00:00:00.000'"
        " WHERE delivery_id IN ('web:1', 'web:2')"
    )
    conn.commit()
    conn.close()
    assert [row["delivery_id"] for row in inbox.load_pending()] == [
        "web:1", "web:2", "web:3",
    ]


def test_get_missing_returns_none(tmp_path):
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    assert inbox.get("nope") is None


def test_mark_unknown_id_or_status_raises(tmp_path):
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    with pytest.raises(ValueError):
        inbox.mark("ghost", STATUS_DELIVERED)
    inbox.append("d1", "web", "正文")
    with pytest.raises(ValueError):
        inbox.mark("d1", "sending")  # 表 CHECK 三态之外的值
