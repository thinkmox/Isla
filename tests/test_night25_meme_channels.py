"""night25-meme-channels：渠道出站 media 面。

telegram sendPhoto（transport 注入假钉调用形态）+ 失败/缺失降级；
qq CQ 码逐字符拼接（send 闭包尾接，账本不感知 media）；qqbot/cli/web
降级面；final/delta 界面（media 只随 final 投递，delta 分片不涉及）。
"""
from __future__ import annotations

import asyncio

from agent.dispatch.inbox import DeliveryInbox
from agent.outbound import OutboundMessage
from bus.events import DeltaMessage
from bus.queue import MessageBus
from channels.cli import CLIChannel
from channels.qq import CHANNEL as QQ_CHANNEL, QQChannel, _cq_image_suffix
from channels.qqbot import QQBotChannel
from channels.telegram import TelegramChannel
from channels.telegram_api import (
    RetryAfter,
    TelegramApi,
    TelegramApiError,
)
from channels.telegram_utils import TelegramRateLimiter
from channels.web import to_frame


# ── fakes ─────────────────────────────────────────────────────────

class TgApi:
    """记录 send_message/send_photo 调用；可注入发送失败。"""

    def __init__(self, fail_photo: bool = False) -> None:
        self.sent: list[tuple] = []
        self.photos: list[tuple] = []
        self.fail_photo = fail_photo

    async def send_message(self, chat_id, text, parse_mode=None):
        self.sent.append((str(chat_id), text, parse_mode))
        return {"message_id": 1}

    async def send_photo(self, chat_id, photo_path):
        if self.fail_photo:
            raise RuntimeError("PhotoInvalid: 坏图")
        self.photos.append((str(chat_id), photo_path))
        return {"message_id": 2}


class QqClient:
    def __init__(self) -> None:
        self.private: list[tuple] = []
        self.group: list[tuple] = []

    async def send_private_msg(self, user_id, message):
        self.private.append((user_id, message))
        return {}

    async def send_group_msg(self, group_id, message):
        self.group.append((group_id, message))
        return {}


class QqBotApi:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send_c2c_message(self, openid, content, msg_seq, msg_id=None):
        self.sent.append({"openid": openid, "content": content,
                          "msg_seq": msg_seq, "msg_id": msg_id})
        return {"id": "M"}

    async def send_input_notify(self, openid, msg_id, msg_seq):
        return {}


def _tg_channel(api, inbox=None) -> TelegramChannel:
    channel = TelegramChannel(bus=MessageBus(), api=api, inbox=inbox)
    channel._limiter = TelegramRateLimiter(
        send_interval_s=0.001, global_interval_s=0.0)
    channel._reply_chat_id = "1001"
    return channel


# ── telegram：send_photo 调用形态（transport 注入假） ─────────────

def test_send_photo_transport_call_shape():
    recorded: list[tuple] = []

    async def transport(method, payload):
        recorded.append((method, payload))
        return {"ok": True, "result": {"message_id": 7}}

    api = TelegramApi(token="T", transport=transport)
    result = asyncio.run(api.send_photo("1001", "/tmp/x/a.png"))
    assert result == {"message_id": 7}
    assert recorded == [("sendPhoto", {"chat_id": "1001", "photo": "/tmp/x/a.png"})]


def test_send_photo_error_classification():
    async def transport_429(method, payload):
        return {"ok": False, "error_code": 429,
                "parameters": {"retry_after": 3.5},
                "description": "Too Many Requests"}

    api = TelegramApi(token="T", transport=transport_429)
    try:
        asyncio.run(api.send_photo("1001", "/tmp/x/a.png"))
        raise AssertionError("应当抛 RetryAfter")
    except RetryAfter as exc:
        assert exc.retry_after == 3.5

    async def transport_bad(method, payload):
        return {"ok": False, "error_code": 400, "description": "Bad Request"}

    api2 = TelegramApi(token="T", transport=transport_bad)
    try:
        asyncio.run(api2.send_photo("1001", "/tmp/x/a.png"))
        raise AssertionError("应当抛 TelegramApiError")
    except TelegramApiError:
        pass


# ── telegram 渠道出站：先图后文 + 缺失/失败降级 ───────────────────

def test_telegram_media_photo_first_then_text(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(b"png")
    api = TgApi()
    channel = _tg_channel(api)
    asyncio.run(channel._on_response(OutboundMessage(
        channel="telegram", role="assistant", text="好的",
        media=[str(image)],
    )))
    assert api.photos == [("1001", str(image))]   # 先图
    assert api.sent[-1][1] == "好的"              # 后文


def test_telegram_missing_file_degrades(tmp_path, caplog):
    import logging
    api = TgApi()
    channel = _tg_channel(api)
    with caplog.at_level(logging.WARNING, logger="channels.telegram"):
        asyncio.run(channel._on_response(OutboundMessage(
            channel="telegram", role="assistant", text="好的",
            media=[str(tmp_path / "ghost.png")],
        )))
    assert api.photos == []                       # 缺图不发
    assert api.sent[-1][1] == "好的"              # 纯文本照常
    assert any("缺失" in r.message for r in caplog.records)


def test_telegram_send_failure_degrades_not_raises(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(b"png")
    api = TgApi(fail_photo=True)
    channel = _tg_channel(api)
    # 图发送失败不炸渠道（不上抛），纯文本照常
    asyncio.run(channel._on_response(OutboundMessage(
        channel="telegram", role="assistant", text="好的",
        media=[str(image)],
    )))
    assert api.photos == []
    assert api.sent[-1][1] == "好的"


def test_telegram_no_media_zero_change():
    api = TgApi()
    channel = _tg_channel(api)
    asyncio.run(channel._on_response(OutboundMessage(
        channel="telegram", role="assistant", text="好的",
    )))
    assert api.photos == []
    assert api.sent[-1][1] == "好的"


# ── qq：CQ 码逐字符 + 账本不感知 media ───────────────────────────

def _qq_channel(client=None, inbox=None) -> QQChannel:
    return QQChannel(bus=MessageBus(), client=client or QqClient(),
                     bot_uin="10000", inbox=inbox)


def test_cq_suffix_exact_chars():
    assert _cq_image_suffix(["/abs/shy/a.png"]) == (
        "[CQ:image,file=file:///abs/shy/a.png]")
    assert _cq_image_suffix(["/a.png", "/b.gif"]) == (
        "[CQ:image,file=file:///a.png][CQ:image,file=file:///b.gif]")
    assert _cq_image_suffix(None) == ""
    assert _cq_image_suffix([]) == ""


def test_qq_appends_cq_code(tmp_path):
    image = tmp_path / "shy" / "a.png"
    image.parent.mkdir()
    image.write_bytes(b"png")
    client = QqClient()
    channel = _qq_channel(client)
    channel._reply_chat_id = "42"
    asyncio.run(channel._on_response(OutboundMessage(
        channel=QQ_CHANNEL, role="assistant", text="好的",
        media=[str(image)],
    )))
    assert client.private == [(42, f"好的[CQ:image,file=file://{image}]")]


def test_qq_ledger_stores_text_without_cq(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(b"png")
    client = QqClient()
    inbox = DeliveryInbox(tmp_path / "inbox-qq.db")
    channel = _qq_channel(client, inbox)
    channel._reply_chat_id = "42"
    asyncio.run(channel._on_response(OutboundMessage(
        channel=QQ_CHANNEL, role="assistant", text="好的",
        seq=5, delivery_status="delivered", media=[str(image)],
    )))
    # 账本存原文（切片器/账本不感知 media），发送侧带 CQ 码；
    # 投递成功后行为 delivered（status 列），直查库验证 content 原文
    rows = inbox._conn.execute(
        "SELECT text, status FROM deliveries WHERE channel = ?",
        (QQ_CHANNEL,),
    ).fetchall()
    assert rows == [("好的", "delivered")]
    assert client.private == [(42, f"好的[CQ:image,file=file://{image}]")]


def test_qq_no_media_zero_change():
    client = QqClient()
    channel = _qq_channel(client)
    channel._reply_chat_id = "42"
    asyncio.run(channel._on_response(OutboundMessage(
        channel=QQ_CHANNEL, role="assistant", text="好的",
    )))
    assert client.private == [(42, "好的")]


# ── qqbot / cli / web 降级面 ─────────────────────────────────────

def test_qqbot_ignores_media_pure_text():
    api = QqBotApi()
    channel = QQBotChannel(bus=MessageBus(), api=api,
                           allow_from=["OPENID1"])
    channel._reply_chat_id = "c2c:OPENID1"
    asyncio.run(channel._on_response(OutboundMessage(
        channel="qqbot", role="assistant", text="好的",
        media=["/tmp/x/a.png"],
    )))
    assert api.sent[-1]["content"] == "好的"  # 纯文本，无 CQ 码


def test_cli_prints_meme_hint_line():
    class _Stop(Exception):
        pass

    cli = CLIChannel(bus=MessageBus())
    asyncio.run(cli._on_response(OutboundMessage(
        channel="cli", role="assistant", text="好的",
        media=["/repo/memes/shy/a.png"],
    )))
    assert cli._last_response == "好的\n[表情:shy]"
    asyncio.run(cli._on_response(OutboundMessage(
        channel="cli", role="assistant", text="普通",
    )))
    assert cli._last_response == "普通"           # 无 media 零变化


def test_web_ignores_media():
    msg = OutboundMessage(channel="web", role="assistant", text="好的",
                          seq=3, media=["/tmp/x/a.png"])
    frame = to_frame(msg)
    assert frame["text"] == "好的"               # 帧只含文本，media 不进 web 帧
    assert "media" not in frame


# ── final/delta 界面：media 不入分片 ─────────────────────────────

def test_delta_has_no_media_concept():
    delta = DeltaMessage(channel="telegram", text="分片")
    assert not hasattr(delta, "media")
    assert delta.kind == "content"
