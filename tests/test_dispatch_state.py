"""e5-dispatch-state：渠道分发器离线测试（tmp inbox + 可计数伪 send）。"""
from __future__ import annotations

import asyncio

import pytest

from agent.dispatch import RECEIPT_FAILED, RECEIPT_SUCCESS
from agent.dispatch.dispatcher import ChannelDispatcher
from agent.dispatch.inbox import (
    STATUS_DELIVERED,
    STATUS_FAILED,
    STATUS_PENDING,
    DeliveryInbox,
)


class RecordingSend:
    """可计数 async 伪 send；fail_once=True 时抛一次异常。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.fail = False

    async def __call__(self, channel: str, text: str) -> None:
        if self.fail:
            raise RuntimeError("send 炸了")
        self.calls.append((channel, text))


def _run(coro):
    return asyncio.run(coro)


def test_success_path_marks_delivered(tmp_path):
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    dispatcher = ChannelDispatcher(inbox)
    send = RecordingSend()

    receipt = _run(dispatcher.dispatch("web", "web:1", "回复全文", send))

    assert receipt.status == RECEIPT_SUCCESS
    assert receipt.detail == ""
    assert send.calls == [("web", "回复全文")]
    row = inbox.get("web:1")
    assert row["status"] == STATUS_DELIVERED


def test_send_failure_returns_failed_receipt_no_leak(tmp_path):
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    dispatcher = ChannelDispatcher(inbox)
    send = RecordingSend()
    send.fail = True

    # 异常不外泄：dispatch 正常返回 failed 回执
    receipt = _run(dispatcher.dispatch("web", "web:1", "回复全文", send))

    assert receipt.status == RECEIPT_FAILED
    assert "send 炸了" in receipt.detail
    assert inbox.get("web:1")["status"] == STATUS_FAILED


def test_duplicate_delivery_suppressed(tmp_path):
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    dispatcher = ChannelDispatcher(inbox)
    send = RecordingSend()

    _run(dispatcher.dispatch("web", "web:1", "第一条", send))
    receipt = _run(dispatcher.dispatch("web", "web:1", "第一条", send))

    assert send.calls == [("web", "第一条")]  # send 计数不增
    assert receipt.status == RECEIPT_SUCCESS
    assert receipt.detail == "duplicate-suppressed"
    assert inbox.count() == 1                 # 账本行数不变
    assert inbox.get("web:1")["status"] == STATUS_DELIVERED


def test_failed_then_requeue_then_replay(tmp_path):
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    dispatcher = ChannelDispatcher(inbox)
    send = RecordingSend()
    send.fail = True
    _run(dispatcher.dispatch("web", "web:1", "要重投的一条", send))
    assert inbox.get("web:1")["status"] == STATUS_FAILED

    send.fail = False
    assert inbox.requeue_failed() == 1
    receipts = _run(dispatcher.replay("web", send))

    assert [r.status for r in receipts] == [RECEIPT_SUCCESS]
    assert send.calls == [("web", "要重投的一条")]  # send 计数恰好 +1
    assert inbox.get("web:1")["status"] == STATUS_DELIVERED


def test_crash_simulation_replay_delivers_pending_once(tmp_path):
    db = tmp_path / "inbox.db"

    # 「崩溃前」：落账成功后、send 前进程消失 → 留下 pending 行
    crashed_inbox = DeliveryInbox(db)
    crashed_inbox.append("web:9", "web", "崩溃时未送达的一条")

    # 重启：同库新建 DeliveryInbox + ChannelDispatcher
    rebooted_inbox = DeliveryInbox(db)
    dispatcher = ChannelDispatcher(rebooted_inbox)
    send = RecordingSend()

    pending = rebooted_inbox.load_pending("web")
    assert len(pending) == 1
    assert pending[0]["status"] == STATUS_PENDING

    receipts = _run(dispatcher.replay("web", send))

    assert [r.status for r in receipts] == [RECEIPT_SUCCESS]
    assert send.calls == [("web", "崩溃时未送达的一条")]  # 恰好投递一次
    assert rebooted_inbox.get("web:9")["status"] == STATUS_DELIVERED

    # 再 replay：无 pending，不再发送
    assert _run(dispatcher.replay("web", send)) == []
    assert len(send.calls) == 1


def test_replay_channel_isolation(tmp_path):
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    inbox.append("cli:1", "cli", "cli 的一条")
    dispatcher = ChannelDispatcher(inbox)
    send = RecordingSend()

    receipts = _run(dispatcher.replay("web", send))

    assert receipts == []          # web 无 pending
    assert send.calls == []        # cli 行不被误投
    assert inbox.get("cli:1")["status"] == STATUS_PENDING
