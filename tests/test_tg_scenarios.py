"""e6-tg-e2e：PLAN.md E6 验收六场景全链路离线测试。

白名单 / 切分还原 / 限速重试 / offset 推进 / 轮询容错 / bus 全链路。
全部离线：fake api（脚本化 get_updates + 记录 send_message）+
FakeProvider AgentLoop + 真 MessageBus + 真 TelegramChannel，
_poll_once 单步驱动（不起真实无限轮询），不发任何真实 API 调用。
切分断言一律逐字符 / utf16_len 精确比对。

注意：handle_update 等到 _on_response 置事件才返回，故 _poll_once
返回时该 update 的回复必已发送完毕——发送断言无需额外等待。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agent.loop import AgentLoop
from agent.tools.registry import ToolRegistry
from bus.queue import MessageBus
from channels.telegram import TelegramChannel
from channels.telegram_api import RetryAfter, TelegramApiError
from channels.telegram_utils import utf16_len


class FakeApi:
    """脚本化 get_updates（list[update] 或异常，按序消费，耗尽返回
    空批）+ 记录 send_message 调用。"""

    def __init__(self, script=None) -> None:
        self.script = list(script or [])
        self.offsets: list[int] = []
        self.sent: list[tuple] = []

    async def get_updates(self, offset: int = 0, timeout: int = 50) -> list[dict]:
        # 让出控制权：模拟真实网络 await（否则空转会霸占事件循环）
        await asyncio.sleep(0)
        self.offsets.append(offset)
        if not self.script:
            return []
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def send_message(self, chat_id, text: str) -> dict:
        self.sent.append((str(chat_id), text))
        return {"message_id": len(self.sent)}


class FlakyApi(FakeApi):
    """第一次 sendMessage 抛 RetryAfter，之后正常。"""

    def __init__(self, script=None) -> None:
        super().__init__(script)
        self.retried = False

    async def send_message(self, chat_id, text: str) -> dict:
        if not self.retried:
            self.retried = True
            raise RetryAfter(retry_after=0.01, error_code=429)
        return await super().send_message(chat_id, text)


class FakeProvider:
    """固定回复，不触网。"""

    def __init__(self, reply: str) -> None:
        self.reply = reply

    async def chat(self, *, messages, tools, model, max_tokens, system):
        return SimpleNamespace(tool_calls=None, content=self.reply)


def _private_update(update_id, text, user_id=777, username="Owner", chat_id=777):
    return {
        "update_id": update_id,
        "message": {
            "message_id": update_id,
            "from": {"id": user_id, "username": username},
            "chat": {"id": chat_id, "type": "private"},
            "text": text,
        },
    }


def _reply_of(api: FakeApi) -> str:
    return "".join(t for _, t in api.sent)


# ── 场景 (a) · 端到端：update → AgentLoop → 切分发送 ─────────────

def test_scenario_a_end_to_end_split_roundtrip():
    original = "a你🦊好\n" * 1200  # utf16_len = 8*1200 = 9600 > 4096
    reply = f"回复：{original}"

    async def flow():
        bus = MessageBus()
        api = FakeApi(script=[[_private_update(1, original)]])
        channel = TelegramChannel(bus=bus, api=api, send_interval_s=0.001)
        agent_loop = AgentLoop(
            bus=bus, provider=FakeProvider(reply), tools=ToolRegistry(),
        )
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
        ]
        count = await channel._poll_once()
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return api, bus, channel, count

    api, bus, channel, count = asyncio.run(flow())

    assert count == 1
    # 回复 chat_id == 入站 chat.id
    assert all(c == "777" for c, _ in api.sent)
    # 依序多段，各段 utf16_len <= 4096，拼接逐字符 == 回复全文
    assert len(api.sent) >= 2
    assert "".join(t for _, t in api.sent) == reply
    assert all(utf16_len(t) <= 4096 for _, t in api.sent)
    assert channel._offset == 2
    assert bus.inbound_size == 0  # 全链路走完，无积压


# ── 场景 (b) · 白名单外静默忽略 ──────────────────────────────────

def test_scenario_b_outsider_silently_ignored():
    async def flow():
        bus = MessageBus()
        api = FakeApi(script=[[_private_update(1, "偷偷问一句", user_id=999, username="Mallory")]])
        channel = TelegramChannel(
            bus=bus, api=api, send_interval_s=0.001, allow_from=["777"],
        )
        agent_loop = AgentLoop(
            bus=bus, provider=FakeProvider("回复"), tools=ToolRegistry(),
        )
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
        ]
        count = await channel._poll_once()
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return api, bus, channel, count

    api, bus, channel, count = asyncio.run(flow())
    assert count == 1
    assert bus.inbound_size == 0   # 无 inbound
    assert api.sent == []          # 无 send_message
    assert channel._offset == 2    # 但 update_id 仍确认


# ── 场景 (c) · group 与无 text 忽略且 offset 语义正确 ────────────

def test_scenario_c_group_and_textless_ignored_offset_correct():
    group = {
        "update_id": 5,
        "message": {
            "message_id": 5,
            "from": {"id": 777, "username": "Owner"},
            "chat": {"id": -100, "type": "group"},
            "text": "群里说话",
        },
    }
    no_text = {
        "update_id": 6,
        "message": {
            "message_id": 6,
            "from": {"id": 777, "username": "Owner"},
            "chat": {"id": 777, "type": "private"},
        },
    }

    async def flow():
        bus = MessageBus()
        api = FakeApi(script=[[group, no_text]])
        channel = TelegramChannel(bus=bus, api=api, send_interval_s=0.001)
        agent_loop = AgentLoop(
            bus=bus, provider=FakeProvider("回复"), tools=ToolRegistry(),
        )
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
        ]
        count = await channel._poll_once()
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return api, bus, channel, count

    api, bus, channel, count = asyncio.run(flow())
    assert count == 2
    assert bus.inbound_size == 0
    assert api.sent == []
    # 被忽略的 update_id 仍计入 max：offset 推进到 7
    assert channel._offset == 7


# ── 场景 (d) · 轮询 offset 推进 ──────────────────────────────────

def test_scenario_d_offset_advances_between_batches():
    async def flow():
        bus = MessageBus()
        api = FakeApi(script=[[{"update_id": 10}, {"update_id": 11}], [{"update_id": 12}]])
        channel = TelegramChannel(bus=bus, api=api, send_interval_s=0.001)
        counts = [await channel._poll_once() for _ in range(2)]
        return api, channel, counts

    api, channel, counts = asyncio.run(flow())
    assert counts == [2, 1]
    # 第二批 get_updates 收到的 offset == 前批 max(update_id)+1
    assert api.offsets[0] == 0
    assert api.offsets[1] == 12
    assert channel._offset == 13


# ── 场景 (e) · 轮询容错：连续报错后恢复继续处理 ──────────────────

def test_scenario_e_polling_recovers_after_errors():
    async def flow():
        bus = MessageBus()
        script = [
            TelegramApiError(500, "boom"),
            TelegramApiError(409, "conflict: terminated by other getUpdates request"),
            [_private_update(1, "恢复了吗")],
        ]
        api = FakeApi(script=script)
        channel = TelegramChannel(
            bus=bus, api=api, send_interval_s=0.001, poll_backoff_s=0.01,
        )
        agent_loop = AgentLoop(
            bus=bus, provider=FakeProvider("已恢复"), tools=ToolRegistry(),
        )
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
            asyncio.create_task(channel.run_polling()),
        ]
        ok = False
        for _ in range(500):
            if _reply_of(api) == "已恢复":
                ok = True
                break
            await asyncio.sleep(0.02)
        # run_polling 是无限循环，须显式取消，否则 gather 永不返回
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return ok, api, channel

    ok, api, channel = asyncio.run(flow())
    assert ok                      # 渠道未退出，恢复后继续处理后续批
    assert len(api.offsets) >= 3
    assert api.offsets[0] == api.offsets[1] == 0
    assert channel._offset == 2
    assert api.sent == [("777", "已恢复")]


# ── 场景 (f) · 出站 RetryAfter 一次后重试成功 ────────────────────

def test_scenario_f_outbound_retry_after_once():
    async def flow():
        bus = MessageBus()
        api = FlakyApi(script=[[_private_update(1, "在吗")]])
        channel = TelegramChannel(bus=bus, api=api, send_interval_s=0.001)
        agent_loop = AgentLoop(
            bus=bus, provider=FakeProvider("在的"), tools=ToolRegistry(),
        )
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
        ]
        count = await channel._poll_once()
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return count, api

    count, api = asyncio.run(flow())
    assert count == 1
    # 短回复 1 段：send_message 总调用 = 1 次失败 + 1 次成功，恰好
    assert api.retried is True
    assert api.sent == [("777", "在的")]
