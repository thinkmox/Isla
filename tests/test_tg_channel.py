"""e6-tg-channel：Telegram 渠道离线测试。

fake api = 脚本化 get_updates 序列 + 记录 send_message 调用；真
MessageBus；回复侧直接调用 _on_response 置事件，不经 AgentLoop。
全部离线，ensure_event_loop 垫片由 conftest 提供。
"""
from __future__ import annotations

import asyncio

from agent.outbound import OutboundMessage
from bus.queue import MessageBus
from channels.telegram import CHANNEL, TelegramChannel
from channels.telegram_api import TelegramApiError


class FakeApi:
    """脚本化 get_updates（list[update] 或异常，按序消费）+ 记录发送。"""

    def __init__(self, script=None) -> None:
        self.script = list(script or [])
        self.offsets: list[int] = []
        self.timeouts: list[int] = []
        self.sent: list[tuple] = []

    async def get_updates(self, offset: int = 0, timeout: int = 50) -> list[dict]:
        # 让出控制权：模拟真实网络 await，否则脚本耗尽后轮询循环
        # 会以纯同步方式空转、霸占事件循环
        await asyncio.sleep(0)
        self.offsets.append(offset)
        self.timeouts.append(timeout)
        if not self.script:
            return []
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def send_message(self, chat_id, text: str) -> dict:
        self.sent.append((chat_id, text))
        return {"message_id": len(self.sent)}


def _channel(api, bus=None, **kwargs) -> TelegramChannel:
    kwargs.setdefault("send_interval_s", 0.001)
    return TelegramChannel(bus=bus or MessageBus(), api=api, **kwargs)


def _private_update(update_id=1, user_id=42, username="Alice", chat_id=42, text="你好"):
    return {
        "update_id": update_id,
        "message": {
            "message_id": update_id,
            "from": {"id": user_id, "username": username},
            "chat": {"id": chat_id, "type": "private"},
            "text": text,
        },
    }


# ── 白名单（原 _is_allowed 语义） ────────────────────────────────

def test_allowlist_empty_allows_all():
    channel = _channel(FakeApi(), allow_from=None)
    assert channel.is_allowed({"id": 1}) is True
    assert channel.is_allowed({"id": 999, "username": "Anyone"}) is True


def test_allowlist_hits_id_and_username_case_insensitive():
    channel = _channel(FakeApi(), allow_from=["42", "Alice"])
    assert channel.is_allowed({"id": 42}) is True
    assert channel.is_allowed({"id": 1, "username": "alice"}) is True
    assert channel.is_allowed({"id": 1, "username": "ALICE"}) is True


def test_allowlist_rejects_silently_without_inbound():
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        channel = _channel(api, bus=bus, allow_from=["alice"])
        update = _private_update(user_id=999, username="Mallory")
        handled = await channel.handle_update(update)
        return handled, bus.inbound_size, api.sent

    handled, inbound, sent = asyncio.run(flow())
    assert handled is False
    assert inbound == 0
    assert sent == []


# ── 非 private / 无 text 忽略 ────────────────────────────────────

def test_non_private_and_missing_text_ignored():
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        channel = _channel(api, bus=bus)
        group = {
            "update_id": 2,
            "message": {
                "message_id": 2,
                "from": {"id": 42, "username": "Alice"},
                "chat": {"id": -100, "type": "group"},
                "text": "群里说话",
            },
        }
        no_text = {
            "update_id": 3,
            "message": {
                "message_id": 3,
                "from": {"id": 42, "username": "Alice"},
                "chat": {"id": 42, "type": "private"},
            },
        }
        empty_text = _private_update(update_id=4, text="")
        no_message = {"update_id": 5}
        results = [
            await channel.handle_update(u)
            for u in (group, no_text, empty_text, no_message)
        ]
        return results, bus.inbound_size

    results, inbound = asyncio.run(flow())
    assert results == [False, False, False, False]
    assert inbound == 0


# ── 轮询 offset 推进 ─────────────────────────────────────────────

def test_poll_once_advances_offset_and_empty_batch_keeps_it():
        async def flow():
            # 纯 offset 探针 update（无 message）：handle_update 直接忽略，
            # 不触发一问一答等待
            api = FakeApi(script=[[{"update_id": 10}, {"update_id": 11}], []])
            channel = _channel(api)
            first = await channel._poll_once()
            offsets_after_first = list(api.offsets)
            second = await channel._poll_once()
            return first, second, offsets_after_first, channel._offset, api.offsets

        first, second, offsets, offset, all_offsets = asyncio.run(flow())
        assert first == 2
        assert second == 0
        # 第二次 get_updates 收到的 offset == 前批 max(update_id)+1
        assert offsets == [0]
        assert offset == 12
        assert all_offsets == [0, 12]  # 空批后不推进


def test_constructor_subscribes_outbound():
    bus = MessageBus()
    channel = _channel(FakeApi(), bus=bus)
    assert channel._on_response in bus._subscribers[CHANNEL]


def test_poll_timeout_passthrough_to_run_polling():
    async def flow():
        api = FakeApi()  # 空脚本：每批空 updates，但 timeout 仍透传
        channel = _channel(api, poll_timeout_s=7)
        task = asyncio.create_task(channel.run_polling())
        await asyncio.sleep(0.05)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return api.timeouts

    timeouts = asyncio.run(flow())
    assert timeouts and timeouts[-1] == 7


def test_on_response_splits_and_sends_in_order():
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        channel = _channel(api, bus=bus)
        update = _private_update()
        task = asyncio.create_task(channel.handle_update(update))
        while bus.inbound_size == 0:
            await asyncio.sleep(0)
        reply = OutboundMessage(channel=CHANNEL, role="assistant", text="x" * 5000)
        await channel._on_response(reply)
        handled = await task
        return handled, api.sent

    handled, sent = asyncio.run(flow())
    assert handled is True
    assert [c for c, _ in sent] == ["42", "42"]
    assert "".join(t for _, t in sent) == "x" * 5000
    assert all(len(t) <= 4096 for _, t in sent)
    assert len(sent[0][1]) == 4096 and len(sent[1][1]) == 904


def test_on_response_ignores_other_channels_and_sets_event():
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        channel = _channel(api, bus=bus)
        await channel._on_response(OutboundMessage(channel="web", text="hi"))
        return api.sent, channel._response_ready.is_set()

    sent, event_set = asyncio.run(flow())
    assert sent == []
    assert event_set is True


# ── 轮询容错 ─────────────────────────────────────────────────────

def test_run_polling_recovers_after_api_errors():
    async def flow():
        bus = MessageBus()
        script = [
            TelegramApiError(500, "boom"),
            TelegramApiError(409, "conflict: terminated by other getUpdates request"),
            # 恢复后的一批：group 消息被忽略，但 update_id 仍计入 offset
            [{
                "update_id": 5,
                "message": {
                    "message_id": 5,
                    "from": {"id": 42, "username": "Alice"},
                    "chat": {"id": -100, "type": "group"},
                    "text": "群里说话",
                },
            }],
        ]
        api = FakeApi(script=script)
        channel = _channel(api, bus=bus, poll_backoff_s=0.01)
        task = asyncio.create_task(channel.run_polling())
        for _ in range(500):
            if len(api.offsets) >= 3 and channel._offset == 6:
                break
            await asyncio.sleep(0.01)
        offsets = list(api.offsets)
        inbound = bus.inbound_size
        offset = channel._offset
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return offsets, inbound, offset

    offsets, inbound, offset = asyncio.run(flow())
    # 前三次调用：两次报错 + 一次成功拿批（取消前可能多拉了空批，不计）
    assert len(offsets) >= 3
    assert offsets[0] == offsets[1] == offsets[2] == 0
    assert inbound == 0        # group 消息静默忽略
    assert offset == 6         # 恢复后照常推进 offset
