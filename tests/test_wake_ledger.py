"""night14 wake14-ledger：proactive 直投写 qqbot 出站账本测试。

离线渠道手法（同 test_qqbot_channel）：FakeApi（发送调用记录 + 可注
入失败）+ 真 DeliveryInbox（tmp sqlite）+ 直接调 _on_response。覆盖：
定向发送后账本出现 p 行且 delivered、发送失败路径 failed、同秒冲突
序号后缀、被动 seq 路径账本行为零变化（不产生 p 行）、delivery_id
格式断言。
"""
from __future__ import annotations

import asyncio
import re

import pytest

from agent.dispatch.inbox import DeliveryInbox
from agent.outbound import OutboundMessage
from bus.queue import MessageBus
from channels.qqbot import CHANNEL, QQBotChannel
from channels import qqbot as qqbot_module


class FakeApi:
    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.fail_next_send: Exception | None = None

    async def send_c2c_message(self, openid, content, msg_seq, msg_id=None):
        if self.fail_next_send is not None:
            err = self.fail_next_send
            self.fail_next_send = None
            raise err
        self.sent.append({"openid": openid, "content": content,
                          "msg_seq": msg_seq, "msg_id": msg_id})
        return {"id": "M"}


def _channel(tmp_path, api=None) -> tuple[QQBotChannel, DeliveryInbox]:
    inbox = DeliveryInbox(tmp_path / "inbox-qqbot.db")
    channel = QQBotChannel(
        bus=MessageBus(), api=api or FakeApi(), allow_from=["OPENID1"],
        inbox=inbox,
    )
    return channel, inbox


def _push(text="主动直投内容", chat_id="c2c:OPENID1"):
    return OutboundMessage(channel=CHANNEL, role="assistant",
                           chat_id=chat_id, text=text)


# ── 定向发送：账本出现 p 行且 delivered ───────────────────────────

def test_proactive_push_writes_ledger_delivered(tmp_path):
    api = FakeApi()
    channel, inbox = _channel(tmp_path, api)

    asyncio.run(channel._on_response(_push()))

    assert len(api.sent) == 1
    assert api.sent[0]["openid"] == "OPENID1"
    assert api.sent[0]["content"] == "主动直投内容"
    # 直接查表：恰一行，p 格式，delivered
    con = inbox._conn
    raw = con.execute(
        "SELECT delivery_id, channel, status FROM deliveries"
    ).fetchall()
    assert len(raw) == 1
    delivery_id, ch, status = raw[0]
    assert re.fullmatch(r"qqbot\|c2c:OPENID1\|p\d+(\.\d+)?", delivery_id)
    assert ch == CHANNEL and status == "delivered"


def _all_ids(inbox):
    con = inbox._conn
    return [r[0] for r in con.execute(
        "SELECT delivery_id FROM deliveries").fetchall()]


# ── 发送失败：status failed ───────────────────────────────────────

def test_proactive_push_failure_marks_failed(tmp_path):
    api = FakeApi()
    channel, inbox = _channel(tmp_path, api)
    api.fail_next_send = RuntimeError("API 500")

    with pytest.raises(RuntimeError, match="投递失败"):
        asyncio.run(channel._on_response(_push()))

    raw = inbox._conn.execute(
        "SELECT status FROM deliveries").fetchall()
    assert len(raw) == 1
    assert raw[0][0] == "failed"


def test_same_second_pushes_get_unique_ids(tmp_path, monkeypatch):
    channel, inbox = _channel(tmp_path)
    monkeypatch.setattr(qqbot_module.time, "time", lambda: 5000.0)

    asyncio.run(channel._on_response(_push("第一条")))
    asyncio.run(channel._on_response(_push("第二条")))

    ids = _all_ids(inbox)
    assert len(ids) == 2
    assert ids[0] == "qqbot|c2c:OPENID1|p5000"
    assert ids[1] == "qqbot|c2c:OPENID1|p5000.1"  # 同秒序号后缀
    statuses = [inbox.get(i)["status"] for i in ids]
    assert statuses == ["delivered", "delivered"]


# ── 被动路径零变化 ────────────────────────────────────────────────

def test_passive_seq_path_ledger_unchanged_no_p_rows(tmp_path):
    api = FakeApi()
    channel, inbox = _channel(tmp_path, api)
    channel._reply_chat_id = "c2c:OPENID1"
    channel._last_c2c_msg_id["OPENID1"] = "MSG1"

    passive = OutboundMessage(channel=CHANNEL, role="assistant",
                              text="被动回复", seq=42)
    asyncio.run(channel._on_response(passive))

    assert len(api.sent) == 1
    assert api.sent[0]["msg_id"] == "MSG1"  # 被动带 msg_id 语义不变
    row = inbox.get("qqbot|c2c:OPENID1|42")
    assert row is not None and row["status"] == "delivered"  # 原语义
    assert all("p" not in i.rsplit("|", 1)[1]
               for i in _all_ids(inbox))  # 无 p 行
