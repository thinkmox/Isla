"""opt9-tg-groups：telegram 群聊（群白名单 + @bot + tggroup: 会话共享）。

三态（未配置群忽略/配置群无 @ 忽略/@bot 处理且正文剥除）、群内白名单
外用户拒绝、同群不同 sender 会话共享、跨群不同、出站按 tggroup: 路由、
allow_groups 空时群消息忽略（现状回归）。handle_update 直调 + 事件
解锁沿用 test_tg_channel 既有手法，全离线。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agent.loop import AgentLoop
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus
from channels.telegram import TelegramChannel
from channels.telegram_utils import TelegramRateLimiter


class FakeApi:
    def __init__(self) -> None:
        self.sent: list[tuple] = []

    async def get_updates(self, offset=0, timeout=50):
        await asyncio.sleep(0)
        return []

    async def send_message(self, chat_id, text, parse_mode=None):
        self.sent.append((str(chat_id), text, parse_mode))
        return {"message_id": 1}


class FakeProvider:
    def __init__(self, reply: str = "群回复") -> None:
        self.reply = reply

    async def chat(self, *, messages, tools, model, max_tokens, system):
        return SimpleNamespace(tool_calls=None, content=self.reply)


def _group_update(text, chat_id=-100200300, user_id=42, username="alice",
                  chat_type="supergroup"):
    return {
        "update_id": 1,
        "message": {
            "message_id": 1,
            "from": {"id": user_id, "username": username},
            "chat": {"id": chat_id, "type": chat_type},
            "text": text,
        },
    }


def _make_channel(bus, api, **kwargs):
    channel = TelegramChannel(bus=bus, api=api, send_interval_s=0.001, **kwargs)
    channel._limiter = TelegramRateLimiter(
        send_interval_s=0.001, global_interval_s=0.0,
    )
    return channel


async def _drain_inbound(bus, sink):
    while True:
        sink.append(await bus.consume_inbound())


def _run_handle(channel, update):
    """直调 handle_update 并解锁（后台任务 + sleep 让出，照既有手法）。"""

    async def flow():
        task = asyncio.create_task(channel.handle_update(update))
        await asyncio.sleep(0.01)
        channel._response_ready.set()
        return await asyncio.wait_for(task, timeout=5.0)

    return asyncio.run(flow())


# ── 三态与拒绝 ────────────────────────────────────────────────────

def test_group_ignored_when_allow_groups_empty():
    """allow_groups 空：群消息一律忽略（现状回归）。"""
    api = FakeApi()
    bus = MessageBus()
    channel = _make_channel(bus, api, bot_username="mybot")
    assert _run_handle(channel, _group_update("@mybot 你好")) is False
    assert api.sent == []


def test_group_ignored_when_not_in_allow_list():
    api = FakeApi()
    bus = MessageBus()
    channel = _make_channel(bus, api, allow_groups=["-100999"],
                            bot_username="mybot")
    assert _run_handle(channel, _group_update("@mybot 你好")) is False
    assert api.sent == []


def test_group_ignored_without_at_mention():
    """配置了群但未 @bot：忽略。"""
    api = FakeApi()
    bus = MessageBus()
    channel = _make_channel(bus, api, allow_groups=["-100200300"],
                            bot_username="mybot")
    assert _run_handle(channel, _group_update("普通群聊")) is False
    assert channel._reply_chat_id is None


def test_group_ignored_when_bot_username_unconfigured():
    """未配置 bot_username：群消息一律忽略。"""
    api = FakeApi()
    bus = MessageBus()
    channel = _make_channel(bus, api, allow_groups=["-100200300"])
    assert _run_handle(channel, _group_update("@mybot 你好")) is False


def test_group_denies_user_outside_whitelist():
    """群内白名单外用户拒绝。"""
    api = FakeApi()
    bus = MessageBus()
    channel = _make_channel(bus, api, allow_from=["42"],
                            allow_groups=["-100200300"],
                            bot_username="mybot")
    assert _run_handle(channel, _group_update("@mybot 你好", user_id=999)) is False
    assert channel._reply_chat_id is None


# ── @bot 处理与正文剥除 ───────────────────────────────────────────

def test_group_at_bot_processes_and_strips_at_segment():
    """@bot 命中：投递 inbound，@ 段剥除、正文 strip。"""
    api = FakeApi()
    seen = []

    async def flow():
        bus = MessageBus()
        channel = _make_channel(bus, api, allow_groups=["-100200300"],
                                bot_username="mybot")
        drainer = asyncio.create_task(_drain_inbound(bus, seen))
        task = asyncio.create_task(
            channel.handle_update(_group_update("@mybot   帮我查天气  ")))
        await asyncio.sleep(0.01)
        channel._response_ready.set()
        await asyncio.wait_for(task, timeout=5.0)
        drainer.cancel()
        await asyncio.gather(drainer, return_exceptions=True)

    asyncio.run(flow())
    assert seen and seen[0].content == "帮我查天气"  # @ 段剥除 + strip
    assert seen[0].chat_id == "tggroup:-100200300"
    assert seen[0].sender == "42"
    assert seen[0].session_key == "telegram:tggroup:-100200300"


# ── 会话共享 ──────────────────────────────────────────────────────

def test_same_group_different_senders_share_session():
    """同群不同 sender：session_key 相同（会话按群共享）。"""
    m1 = InboundMessage(channel="telegram", sender="42",
                        chat_id="tggroup:-100200300", content="a")
    m2 = InboundMessage(channel="telegram", sender="43",
                        chat_id="tggroup:-100200300", content="b")
    assert m1.session_key == m2.session_key


def test_different_groups_have_different_sessions():
    m1 = InboundMessage(channel="telegram", sender="42",
                        chat_id="tggroup:-100200300", content="a")
    m2 = InboundMessage(channel="telegram", sender="42",
                        chat_id="tggroup:-100300400", content="b")
    assert m1.session_key != m2.session_key


# ── 出站按 tggroup: 路由 ──────────────────────────────────────────

def test_outbound_routes_to_group_chat():
    """群回合回复发往群 chat id（剥 tggroup: 前缀）。"""
    api = FakeApi()

    async def flow():
        bus = MessageBus()
        channel = _make_channel(bus, api, allow_groups=["-100200300"],
                                bot_username="mybot")
        agent_loop = AgentLoop(bus=bus, provider=FakeProvider("群回复"),
                               tools=ToolRegistry())
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
        ]
        task = asyncio.create_task(
            channel.handle_update(_group_update("@mybot 在吗")))
        await asyncio.wait_for(task, timeout=5.0)
        await asyncio.sleep(0.05)  # 留出出站泵消费时间
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return channel

    channel = asyncio.run(flow())
    assert api.sent == [("-100200300", "群回复", None)]
    assert channel._reply_chat_id == "tggroup:-100200300"


def test_private_outbound_unaffected_by_prefix_helper():
    """私聊 chat_id（纯数字）经 _api_chat_id 原样。"""
    assert TelegramChannel._api_chat_id("777") == "777"
    assert TelegramChannel._api_chat_id("tggroup:-100") == "-100"
