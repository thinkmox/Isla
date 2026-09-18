"""opt9-im-delivery：telegram/qq/qqbot 出站 durable 账本 + 重启续投。

每渠道一组：出站落账 delivered / send 抛错账本 failed 且事件仍置位 /
新建实例 replay_pending 续投且 delivered 幂等不重发 / inbox=None 零回归
/ 无 seq 跳过落账直发。dispatcher/inbox 复用 agent/dispatch 既有实现，
全离线（tmp 注入 inbox 路径）。
"""
from __future__ import annotations

import asyncio

from agent.dispatch.inbox import STATUS_DELIVERED, STATUS_FAILED, DeliveryInbox
from agent.outbound import OutboundMessage
from bus.queue import MessageBus
from channels.qq import QQChannel
from channels.qqbot import QQBotChannel
from channels.telegram import TelegramChannel
from channels.telegram_utils import TelegramRateLimiter


# ── fakes ─────────────────────────────────────────────────────────

class TgApi:
    def __init__(self, fail_times: int = 0) -> None:
        self.sent: list[tuple] = []
        self.fail_times = fail_times

    async def get_updates(self, offset=0, timeout=50):
        await asyncio.sleep(0)
        return []

    async def send_message(self, chat_id, text, parse_mode=None):
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("发送失败")
        self.sent.append((str(chat_id), text, parse_mode))
        return {"message_id": 1}


class QqClient:
    def __init__(self, fail_times: int = 0) -> None:
        self.private: list[tuple] = []
        self.group: list[tuple] = []
        self.fail_times = fail_times

    async def send_private_msg(self, user_id, message):
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("发送失败")
        self.private.append((user_id, message))
        return {}

    async def send_group_msg(self, group_id, message):
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("发送失败")
        self.group.append((group_id, message))
        return {}


class QqBotApi:
    def __init__(self, fail_times: int = 0) -> None:
        self.sent: list[dict] = []
        self.fail_times = fail_times

    async def send_c2c_message(self, openid, content, msg_seq, msg_id=None):
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("发送失败")
        self.sent.append({"openid": openid, "content": content,
                          "msg_seq": msg_seq, "msg_id": msg_id})
        return {"id": "M"}

    async def send_input_notify(self, openid, msg_id, msg_seq):
        return {}


def _msg(channel, text, seq):
    return OutboundMessage(channel=channel, role="assistant", text=text,
                           seq=seq, delivery_status="delivered")


def _make_tg(api, inbox, **kwargs):
    channel = TelegramChannel(bus=MessageBus(), api=api, inbox=inbox, **kwargs)
    channel._limiter = TelegramRateLimiter(
        send_interval_s=0.001, global_interval_s=0.0,
    )
    return channel


async def _await_response(channel, msg):
    """驱动 _on_response 并等 finally 置位事件（断言不卡渠道）。"""
    channel._response_ready.clear()
    task = asyncio.create_task(channel._on_response(msg))
    await asyncio.sleep(0.01)
    try:
        await asyncio.wait_for(task, timeout=5.0)
        return False  # 未抛错
    except Exception:
        return True   # 已上抛


# ── telegram ──────────────────────────────────────────────────────

def test_tg_delivery_records_and_sends(tmp_path):
    async def flow():
        inbox = DeliveryInbox(tmp_path / "tg.db")
        api = TgApi()
        channel = _make_tg(api, inbox)
        channel._reply_chat_id = "777"
        await channel._on_response(_msg("telegram", "你好呀", 3))
        return api, inbox

    api, inbox = asyncio.run(flow())
    assert api.sent == [("777", "你好呀", None)]
    row = inbox.get("telegram|777|3")
    assert row is not None and row["status"] == STATUS_DELIVERED
    assert row["text"] == "你好呀"


def test_tg_send_failure_marks_failed_event_still_set(tmp_path):
    async def flow():
        inbox = DeliveryInbox(tmp_path / "tg.db")
        api = TgApi(fail_times=1)
        channel = _make_tg(api, inbox)
        channel._reply_chat_id = "777"
        raised = await _await_response(channel, _msg("telegram", "回复", 1))
        return api, inbox, raised, channel._response_ready.is_set()

    api, inbox, raised, event_set = asyncio.run(flow())
    assert raised is True  # 失败照旧上抛（bus 侧记 error）
    assert event_set is True  # finally 置事件：不卡渠道
    assert inbox.get("telegram|777|1")["status"] == STATUS_FAILED
    assert api.sent == []


def test_tg_replay_pending_recovers_and_idempotent(tmp_path):
    async def flow():
        inbox = DeliveryInbox(tmp_path / "tg.db")
        broken = _make_tg(TgApi(fail_times=1), inbox)
        broken._reply_chat_id = "777"
        await _await_response(broken, _msg("telegram", "第一条", 1))

        # 重启：新 inbox 实例（同库路径）+ 新渠道实例
        inbox2 = DeliveryInbox(tmp_path / "tg.db")
        revived = _make_tg(TgApi(), inbox2)
        delivered = await revived.replay_pending()
        again = await revived.replay_pending()
        return revived, delivered, again

    _channel, delivered, again = asyncio.run(flow())
    assert delivered == 1
    assert _channel.api.sent == [("777", "第一条", None)]
    assert again == 0  # delivered 终态幂等，不重发


def test_tg_seq_none_skips_ledger(tmp_path):
    async def flow():
        inbox = DeliveryInbox(tmp_path / "tg.db")
        channel = _make_tg(TgApi(), inbox)
        channel._reply_chat_id = "777"
        await channel._on_response(_msg("telegram", "无 seq", None))
        return inbox

    inbox = asyncio.run(flow())
    assert inbox.count() == 0


def test_tg_inbox_none_zero_regression(tmp_path):
    async def flow():
        api = TgApi()
        channel = _make_tg(api, None)
        channel._reply_chat_id = "777"
        await channel._on_response(_msg("telegram", "直发", 9))
        return api

    api = asyncio.run(flow())
    assert api.sent == [("777", "直发", None)]


# ── qq ────────────────────────────────────────────────────────────

def test_qq_delivery_records_and_routes(tmp_path):
    async def flow():
        inbox = DeliveryInbox(tmp_path / "qq.db")
        client = QqClient()
        channel = QQChannel(bus=MessageBus(), client=client, bot_uin="1",
                            inbox=inbox)
        channel._reply_chat_id = "gqq:100200300"
        await channel._on_response(_msg("qq", "群公告", 5))
        return client, inbox

    client, inbox = asyncio.run(flow())
    assert client.group == [(100200300, "群公告")]
    row = inbox.get("qq|gqq:100200300|5")
    assert row is not None and row["status"] == STATUS_DELIVERED


def test_qq_send_failure_failed_and_not_stuck(tmp_path):
    async def flow():
        inbox = DeliveryInbox(tmp_path / "qq.db")
        client = QqClient(fail_times=1)
        channel = QQChannel(bus=MessageBus(), client=client, bot_uin="1",
                            inbox=inbox)
        channel._reply_chat_id = "42"
        raised = await _await_response(channel, _msg("qq", "私聊", 2))
        return inbox, raised, channel._response_ready.is_set()

    inbox, raised, event_set = asyncio.run(flow())
    assert raised is True and event_set is True
    assert inbox.get("qq|42|2")["status"] == STATUS_FAILED


def test_qq_replay_pending_routes_group_target(tmp_path):
    async def flow():
        inbox = DeliveryInbox(tmp_path / "qq.db")
        broken = QQChannel(bus=MessageBus(), client=QqClient(fail_times=1),
                           bot_uin="1", inbox=inbox)
        broken._reply_chat_id = "gqq:100200300"
        await _await_response(broken, _msg("qq", "群消息", 7))

        inbox2 = DeliveryInbox(tmp_path / "qq.db")
        revived = QQChannel(bus=MessageBus(), client=QqClient(),
                            bot_uin="1", inbox=inbox2)
        delivered = await revived.replay_pending()
        return revived, delivered

    channel, delivered = asyncio.run(flow())
    assert delivered == 1
    # chat 段含冒号（gqq:），rsplit('|', 2) 解析正确路由群发
    assert channel.client.group == [(100200300, "群消息")]


def test_qq_inbox_none_zero_regression(tmp_path):
    async def flow():
        client = QqClient()
        channel = QQChannel(bus=MessageBus(), client=client, bot_uin="1")
        channel._reply_chat_id = "42"
        await channel._on_response(_msg("qq", "直发", 1))
        return client

    client = asyncio.run(flow())
    assert client.private == [(42, "直发")]


# ── qqbot ─────────────────────────────────────────────────────────

def test_qqbot_delivery_records_and_sends(tmp_path):
    async def flow():
        inbox = DeliveryInbox(tmp_path / "qqbot.db")
        api = QqBotApi()
        channel = QQBotChannel(bus=MessageBus(), api=api, inbox=inbox)
        channel._reply_chat_id = "c2c:OPEN1"
        await channel._on_response(_msg("qqbot", "被动回复", 2))
        return api, inbox

    api, inbox = asyncio.run(flow())
    assert api.sent and api.sent[0]["openid"] == "OPEN1"
    row = inbox.get("qqbot|c2c:OPEN1|2")
    assert row is not None and row["status"] == STATUS_DELIVERED


def test_qqbot_send_failure_failed_and_not_stuck(tmp_path):
    async def flow():
        inbox = DeliveryInbox(tmp_path / "qqbot.db")
        api = QqBotApi(fail_times=1)
        channel = QQBotChannel(bus=MessageBus(), api=api, inbox=inbox)
        channel._reply_chat_id = "c2c:OPEN1"
        raised = await _await_response(channel, _msg("qqbot", "回复", 4))
        return inbox, raised, channel._response_ready.is_set()

    inbox, raised, event_set = asyncio.run(flow())
    assert raised is True and event_set is True
    assert inbox.get("qqbot|c2c:OPEN1|4")["status"] == STATUS_FAILED


def test_qqbot_replay_pending_strips_prefix(tmp_path):
    async def flow():
        inbox = DeliveryInbox(tmp_path / "qqbot.db")
        broken = QQBotChannel(bus=MessageBus(), api=QqBotApi(fail_times=1),
                              inbox=inbox)
        broken._reply_chat_id = "c2c:OPEN9"
        await _await_response(broken, _msg("qqbot", "续投我", 6))

        inbox2 = DeliveryInbox(tmp_path / "qqbot.db")
        revived = QQBotChannel(bus=MessageBus(), api=QqBotApi(), inbox=inbox2)
        delivered = await revived.replay_pending()
        again = await revived.replay_pending()
        return revived, delivered, again

    channel, delivered, again = asyncio.run(flow())
    assert delivered == 1 and again == 0
    assert channel.api.sent and channel.api.sent[0]["openid"] == "OPEN9"
    assert channel.api.sent[0]["content"] == "续投我"


def test_qqbot_inbox_none_zero_regression(tmp_path):
    async def flow():
        api = QqBotApi()
        channel = QQBotChannel(bus=MessageBus(), api=api)
        channel._reply_chat_id = "c2c:OPEN1"
        await channel._on_response(_msg("qqbot", "直发", 1))
        return api

    api = asyncio.run(flow())
    assert api.sent and api.sent[0]["content"] == "直发"
