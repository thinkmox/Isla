"""e7-qq-channel：QQ 渠道离线测试。

FakeClient 脚本化事件队列 + 记录 send_private_msg/send_group_msg 调用
（参数原样记录）；真 MessageBus；回复侧直接调用 _on_response 置事件，
不经 AgentLoop。全部离线，ensure_event_loop 垫片由 conftest 提供。
"""
from __future__ import annotations

import asyncio

import pytest

from agent.outbound import OutboundMessage
from bus.queue import MessageBus
from channels.qq import CHANNEL, QQChannel
from channels.qq_api import OneBotApiError


class FakeClient:
    """脚本化事件队列 + 记录发送调用。"""

    def __init__(self, events=None) -> None:
        self.events = list(events or [])
        self.connected = True
        self.private_sent: list[tuple] = []
        self.group_sent: list[tuple] = []

    async def connect(self) -> None:
        self.connected = True

    async def next_event(self, timeout=None):
        await asyncio.sleep(0)  # 让出控制权，模拟真实网络 await
        if not self.events:
            return None
        return self.events.pop(0)

    async def send_private_msg(self, user_id, message):
        self.private_sent.append((user_id, message))
        return {}

    async def send_group_msg(self, group_id, message):
        self.group_sent.append((group_id, message))
        return {}


def _private_event(user_id=42, raw="你好"):
    return {"post_type": "message", "message_type": "private",
            "user_id": user_id, "raw_message": raw}


def _group_event(group_id=9, user_id=42, raw="群里好"):
    return {"post_type": "message", "message_type": "group",
            "group_id": group_id, "user_id": user_id, "raw_message": raw}


def _channel(client=None, **kwargs) -> QQChannel:
    return QQChannel(
        bus=kwargs.pop("bus", MessageBus()),
        client=client or FakeClient(),
        bot_uin=kwargs.pop("bot_uin", "10000"),
        **kwargs,
    )


async def _run_handle(channel: QQChannel, bus: MessageBus, event: dict):
    """后台跑 handle_event，取到投递的 inbound 后回一条回复解锁。

    事件被忽略（未投递）时取消任务并返回 (None, False)。"""
    task = asyncio.create_task(channel.handle_event(event))
    for _ in range(200):
        if bus.inbound_size:
            break
        await asyncio.sleep(0.01)
    if not bus.inbound_size:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return None, False
    msg = await asyncio.wait_for(bus.consume_inbound(), timeout=1)
    await channel._on_response(OutboundMessage(channel=CHANNEL, text="好的"))
    handled = await asyncio.wait_for(task, timeout=1)
    return msg, handled


# ── 白名单（原 _is_allowed 语义） ────────────────────────────────

def test_allowlist_empty_allows_all():
    async def flow():
        bus = MessageBus()
        channel = _channel(bus=bus)
        msg, handled = await _run_handle(channel, bus, _private_event(user_id=12345))
        return handled, msg

    handled, msg = asyncio.run(flow())
    assert handled is True
    assert msg.chat_id == "12345"
    assert msg.session_key == "qq:12345"


def test_allowlist_numeric_id_exact_match():
    channel = _channel(allow_from=["42"])
    assert channel.is_allowed(42) is True
    assert channel.is_allowed("42") is True
    assert channel.is_allowed(999) is False
    assert channel.is_allowed(420) is False


def test_allowlist_rejects_silently_without_inbound():
    async def flow():
        bus = MessageBus()
        client = FakeClient()
        channel = _channel(client, bus=bus, allow_from=["42"])
        handled = await channel.handle_event(_private_event(user_id=999))
        return handled, bus.inbound_size, client.private_sent

    handled, inbound, sent = asyncio.run(flow())
    assert handled is False
    assert inbound == 0
    assert sent == []


# ── 非 message 事件与空文本忽略 ──────────────────────────────────

def test_non_message_and_empty_text_ignored():
    async def flow():
        bus = MessageBus()
        channel = _channel(bus=bus)
        meta = {"post_type": "meta_event", "meta_event_type": "heartbeat"}
        other = {"post_type": "message", "message_type": "other",
                 "user_id": 1, "raw_message": "x"}
        empty = _private_event(raw="")
        cq_only = _private_event(raw="[CQ:image,file=a.png]")
        results = [
            await channel.handle_event(e) for e in (meta, other, empty, cq_only)
        ]
        return results, bus.inbound_size

    results, inbound = asyncio.run(flow())
    assert results == [False, False, False, False]
    assert inbound == 0


# ── 群聊三态 + gqq: chat_id ─────────────────────────────────────

def test_group_unconfigured_ignored():
    async def flow():
        bus = MessageBus()
        channel = _channel(bus=bus)  # 未配置任何群
        return await channel.handle_event(_group_event())

    assert asyncio.run(flow()) is False


def test_group_require_at_blocks_without_at():
    async def flow():
        bus = MessageBus()
        channel = _channel(bus=bus, groups=[{"group_id": "9"}])  # require_at 默认 True
        return await channel.handle_event(_group_event(raw="没人 @ 我"))

    assert asyncio.run(flow()) is False


def test_group_at_bot_processed_with_gqq_chat_id():
    async def flow():
        bus = MessageBus()
        channel = _channel(bus=bus, groups=[{"group_id": "9"}])
        msg, handled = await _run_handle(
            channel, bus, _group_event(raw="[CQ:at,qq=10000] 在吗"),
        )
        return msg, handled

    msg, handled = asyncio.run(flow())
    assert handled is True
    assert msg.chat_id == "gqq:9"
    assert msg.sender == "42"
    assert msg.content == "在吗"  # AT 码已从正文剥离


def test_group_session_shared_within_group():
    async def flow():
        bus = MessageBus()
        channel = _channel(bus=bus, groups=[{"group_id": "9"}, {"group_id": "10"}])
        m1, _ = await _run_handle(
            channel, bus, _group_event(group_id=9, raw="[CQ:at,qq=10000] 一"))
        m2, _ = await _run_handle(
            channel, bus, _group_event(group_id=9, user_id=77,
                                       raw="[CQ:at,qq=10000] 二"))
        m3, _ = await _run_handle(
            channel, bus, _group_event(group_id=10, raw="[CQ:at,qq=10000] 三"))
        return m1, m2, m3

    m1, m2, m3 = asyncio.run(flow())
    assert m1.session_key == m2.session_key  # 同群共享（不同 sender 同会话）
    assert m1.session_key != m3.session_key  # 跨群不同


# ── 出站路由：整条发送，逐字符精确比对 ──────────────────────────

def test_outbound_private_routes_send_private_msg_full_text():
    async def flow():
        bus = MessageBus()
        client = FakeClient()
        channel = _channel(client, bus=bus)
        long_reply = "x" * 10000  # 长正文：QQ 语义不切分
        task = asyncio.create_task(channel.handle_event(_private_event(user_id=42)))
        for _ in range(200):
            if bus.inbound_size:
                break
            await asyncio.sleep(0.01)
        await bus.consume_inbound()
        await channel._on_response(OutboundMessage(channel=CHANNEL, text=long_reply))
        await asyncio.wait_for(task, timeout=1)
        return client

    client = asyncio.run(flow())
    assert client.private_sent == [(42, "x" * 10000)]  # 单次整条，逐字符相等
    assert client.group_sent == []


_GROUP_REPLY = "群聊回复全文，含换行\n和表情 🦊"


def test_outbound_group_routes_send_group_msg_full_text():
    async def flow():
        bus = MessageBus()
        client = FakeClient()
        channel = _channel(client, bus=bus, groups=[{"group_id": "9"}])
        task = asyncio.create_task(channel.handle_event(
            _group_event(group_id=9, raw="[CQ:at,qq=10000] 说句话")))
        for _ in range(200):
            if bus.inbound_size:
                break
            await asyncio.sleep(0.01)
        await bus.consume_inbound()
        await channel._on_response(OutboundMessage(channel=CHANNEL, text=_GROUP_REPLY))
        await asyncio.wait_for(task, timeout=1)
        return client

    client = asyncio.run(flow())
    assert client.group_sent == [(9, _GROUP_REPLY)]  # int 群号 + 整条正文
    assert client.private_sent == []


def test_on_response_ignores_other_channel_but_sets_event():
    async def flow():
        channel = _channel()
        await channel._on_response(OutboundMessage(channel="web", text="hi"))
        return channel._response_ready.is_set()

    assert asyncio.run(flow()) is True


def test_on_response_sets_event_even_when_send_raises():
    class ExplodingClient(FakeClient):
        async def send_private_msg(self, user_id, message):
            raise OneBotApiError(retcode=1200, description="failed")

    async def flow():
        channel = _channel(ExplodingClient())
        channel._reply_chat_id = "42"
        with pytest.raises(OneBotApiError):
            await channel._on_response(OutboundMessage(channel=CHANNEL, text="hi"))
        return channel._response_ready.is_set()  # finally 置事件：不卡渠道

    assert asyncio.run(flow()) is True


# ── 订阅与单步驱动 ───────────────────────────────────────────────

def test_constructor_subscribes_outbound():
    bus = MessageBus()
    channel = _channel(bus=bus)
    assert channel._on_response in bus._subscribers[CHANNEL]


def test_recv_once_returns_0_on_timeout_and_1_on_event():
    async def flow():
        bus = MessageBus()
        client = FakeClient()  # 初始队列空
        channel = _channel(client, bus=bus)
        empty = await channel.recv_once(timeout=0.01)  # 队列空 → 0
        client.events.append(_private_event(user_id=42))
        task = asyncio.create_task(channel.recv_once())
        for _ in range(200):
            if bus.inbound_size:
                break
            await asyncio.sleep(0.01)
        await channel._on_response(OutboundMessage(channel=CHANNEL, text="好"))
        got = await asyncio.wait_for(task, timeout=1)
        return empty, got

    assert asyncio.run(flow()) == (0, 1)
