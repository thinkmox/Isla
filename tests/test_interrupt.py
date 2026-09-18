"""opt9-stop：/stop 中断控制器 + 三渠道命令接入。

全部离线：Fake provider/api/client 注入，不发真实请求。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agent.interrupt import INTERRUPT_ACK, INTERRUPT_MARK, InterruptController
from agent.loop import AgentLoop
from agent.tools.base import Tool
from agent.tools.registry import ToolRegistry
from bus.queue import MessageBus
from channels.qq import QQChannel
from channels.qqbot import QQBotChannel
from channels.telegram import TelegramChannel
from channels.telegram_utils import TelegramRateLimiter


class NoopTool(Tool):
    @property
    def name(self) -> str:
        return "noop"

    @property
    def description(self) -> str:
        return "空操作"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    async def execute(self) -> str:
        await asyncio.sleep(0)
        return "工具完成"


class ToolThenFinalProvider:
    """首轮返回 tool_call，之后返回正文（记录调用次数）。"""

    def __init__(self) -> None:
        self.calls = 0

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls += 1
        if self.calls == 1:
            tc = SimpleNamespace(id="t1", name="noop", arguments={})
            return SimpleNamespace(tool_calls=[tc], content="开始干活")
        return SimpleNamespace(tool_calls=None, content="干完了")


# ── InterruptController 单元 ──────────────────────────────────────

def test_controller_request_consume_roundtrip():
    ic = InterruptController()
    assert ic.consume("s1") is False
    ack = ic.request("s1")
    assert ack == INTERRUPT_ACK
    assert ic.consume("s1") is True
    assert ic.consume("s1") is False  # 一次性消费


def test_controller_session_isolation():
    ic = InterruptController()
    ic.request("s1")
    assert ic.consume("s2") is False
    assert ic.consume("s1") is True


# ── loop 中断 ─────────────────────────────────────────────────────

def test_loop_interrupt_after_tool_execution():
    """工具执行后 consume 命中：返回含（已中断）且不再二次 provider 调用。"""
    provider = ToolThenFinalProvider()
    tools = ToolRegistry()
    tools.register(NoopTool())

    class ConsumeOnceInterrupt:
        def __init__(self) -> None:
            self.consumed = 0

        def consume(self, session_key):
            # 第一次检查在 provider 调用前（未请求，放行）；
            # 工具执行后第二次检查命中
            self.consumed += 1
            return self.consumed >= 2

    async def flow():
        bus = MessageBus()
        ic = ConsumeOnceInterrupt()
        agent_loop = AgentLoop(
            bus=bus, provider=provider, tools=tools, interrupt=ic,
        )
        from bus.events import InboundMessage

        reply = await agent_loop.handle_message(InboundMessage(
            channel="cli", sender="u", chat_id="c", content="干活",
        ))
        return reply.text

    text = asyncio.run(flow())
    assert provider.calls == 1  # 不再有后续 provider 调用
    assert text == "开始干活" + INTERRUPT_MARK
    assert INTERRUPT_MARK in text


def test_loop_interrupt_before_provider_call_returns_empty_mark():
    """provider 调用前命中：返回（已中断）标记本身。"""

    class AlwaysInterrupt:
        def consume(self, session_key):
            return True

    provider = ToolThenFinalProvider()
    async def flow():
        bus = MessageBus()
        agent_loop = AgentLoop(
            bus=bus, provider=provider, tools=ToolRegistry(),
            interrupt=AlwaysInterrupt(),
        )
        from bus.events import InboundMessage

        reply = await agent_loop.handle_message(InboundMessage(
            channel="cli", sender="u", chat_id="c", content="你好",
        ))
        return reply.text

    assert asyncio.run(flow()) == INTERRUPT_MARK
    assert provider.calls == 0


def test_loop_without_interrupt_zero_regression():
    """interrupt=None：行为与现状一致（provider 正常两轮调用）。"""
    provider = ToolThenFinalProvider()
    tools = ToolRegistry()
    tools.register(NoopTool())

    async def flow():
        bus = MessageBus()
        agent_loop = AgentLoop(bus=bus, provider=provider, tools=tools)
        from bus.events import InboundMessage

        reply = await agent_loop.handle_message(InboundMessage(
            channel="cli", sender="u", chat_id="c", content="干活",
        ))
        return reply.text

    assert asyncio.run(flow()) == "干完了"
    assert provider.calls == 2


# ── 三渠道 /stop 接入 ─────────────────────────────────────────────

def _tg_update(text, chat_id=777):
    return {
        "update_id": 1,
        "message": {
            "message_id": 1,
            "from": {"id": chat_id, "username": "Owner"},
            "chat": {"id": chat_id, "type": "private"},
            "text": text,
        },
    }


class TgFakeApi:
    def __init__(self) -> None:
        self.sent: list[tuple] = []

    async def get_updates(self, offset=0, timeout=50):
        await asyncio.sleep(0)
        return []

    async def send_message(self, chat_id, text, parse_mode=None):
        self.sent.append((str(chat_id), text))
        return {"message_id": 1}


def test_telegram_stop_requests_and_replies_directly():
    ic = InterruptController()
    api = TgFakeApi()

    async def flow():
        bus = MessageBus()
        channel = TelegramChannel(bus=bus, api=api, send_interval_s=0.001,
                                  interrupt=ic)
        channel._limiter = TelegramRateLimiter(
            send_interval_s=0.001, global_interval_s=0.0,
        )
        return await channel.handle_update(_tg_update("/stop"))

    handled = asyncio.run(flow())
    assert handled is False  # 不进入一问一答计数
    assert api.sent == [("777", INTERRUPT_ACK)]  # 直接发出结果文案
    assert ic.consume("telegram:777") is True  # 请求已入队（待 loop 消费）


def test_telegram_normal_text_not_stop():
    """普通文本不命中 /stop（投递 bus 一问一答）。"""
    ic = InterruptController()
    api = TgFakeApi()

    async def flow():
        bus = MessageBus()
        channel = TelegramChannel(bus=bus, api=api, send_interval_s=0.001,
                                  interrupt=ic)
        channel._limiter = TelegramRateLimiter(
            send_interval_s=0.001, global_interval_s=0.0,
        )
        channel._reply_chat_id = "777"
        task = asyncio.create_task(channel.handle_update(_tg_update("普通消息")))
        await asyncio.sleep(0.01)  # 让 handle_update 先 clear 并挂起等待
        channel._response_ready.set()  # 解锁（模拟回复完成）
        return await task

    assert asyncio.run(flow()) is True
    assert api.sent == []  # 未直接发送任何东西（回复走 bus 出站）
    assert ic.consume("telegram:777") is False


def test_telegram_stop_without_interrupt_normal_path():
    """interrupt=None：/stop 按普通消息处理（现状回归）。"""
    api = TgFakeApi()

    async def flow():
        bus = MessageBus()
        channel = TelegramChannel(bus=bus, api=api, send_interval_s=0.001)
        channel._reply_chat_id = "777"
        handled = channel.handle_update is not None
        task = asyncio.create_task(channel.handle_update(_tg_update("/stop")))
        await asyncio.sleep(0.01)
        channel._response_ready.set()
        result = await task
        return result

    assert asyncio.run(flow()) is True  # 进入了一问一答（投递 inbound）


class QqFakeClient:
    def __init__(self) -> None:
        self.private: list[tuple] = []
        self.group: list[tuple] = []

    async def send_private_msg(self, user_id, message):
        self.private.append((user_id, message))
        return {}

    async def send_group_msg(self, group_id, message):
        self.group.append((group_id, message))
        return {}


def _qq_private_event(text, user_id=42):
    return {"post_type": "message", "message_type": "private",
            "user_id": user_id, "raw_message": text}


def test_qq_stop_requests_and_replies_directly():
    ic = InterruptController()
    client = QqFakeClient()

    async def flow():
        bus = MessageBus()
        channel = QQChannel(bus=bus, client=client, bot_uin="1",
                            interrupt=ic)
        return await channel.handle_event(_qq_private_event("/stop"))

    assert asyncio.run(flow()) is False
    assert client.private == [(42, INTERRUPT_ACK)]
    assert ic.consume("qq:42") is True  # 请求已入队（待 loop 消费）


def test_qq_stop_without_interrupt_normal_path():
    """interrupt=None：/stop 投递 inbound（现状回归）。"""
    client = QqFakeClient()
    got = []

    async def flow():
        bus = MessageBus()

        async def consume():
            got.append(await bus.consume_inbound())

        t = asyncio.create_task(consume())
        channel = QQChannel(bus=bus, client=client, bot_uin="1")
        task = asyncio.create_task(channel.handle_event(_qq_private_event("/stop")))
        await asyncio.sleep(0.01)
        channel._response_ready.set()
        result = await task
        t.cancel()
        return result

    assert asyncio.run(flow()) is True
    assert got and got[0].content == "/stop"


class QqBotFakeApi:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send_c2c_message(self, openid, content, msg_seq, msg_id=None):
        self.sent.append({"openid": openid, "content": content,
                          "msg_seq": msg_seq, "msg_id": msg_id})
        return {"id": "M"}

    async def send_input_notify(self, openid, msg_id, msg_seq):
        return {}


def _c2c_data(content, msg_id="MSG1", openid="OPEN1"):
    return {"id": msg_id, "author": {"user_openid": openid}, "content": content}


def test_qqbot_stop_requests_and_replies_directly():
    ic = InterruptController()
    api = QqBotFakeApi()

    async def flow():
        bus = MessageBus()
        channel = QQBotChannel(bus=bus, api=api, interrupt=ic)
        return await channel.handle_dispatch("C2C_MESSAGE_CREATE",
                                             _c2c_data("/stop"))

    assert asyncio.run(flow()) is False
    assert api.sent == [{"openid": "OPEN1", "content": INTERRUPT_ACK,
                         "msg_seq": 1, "msg_id": "MSG1"}]
    assert ic.consume("qqbot:OPEN1") is True  # 请求已入队（待 loop 消费）


def test_qqbot_stop_without_interrupt_normal_path():
    """interrupt=None：/stop 投递 inbound（现状回归）。"""
    api = QqBotFakeApi()
    got = []

    async def flow():
        bus = MessageBus()

        async def consume():
            got.append(await bus.consume_inbound())

        t = asyncio.create_task(consume())
        channel = QQBotChannel(bus=bus, api=api)
        task = asyncio.create_task(channel.handle_dispatch(
            "C2C_MESSAGE_CREATE", _c2c_data("/stop")))
        await asyncio.sleep(0.01)
        channel._response_ready.set()
        result = await task
        t.cancel()
        return result

    assert asyncio.run(flow()) is True
    assert got and got[0].content == "/stop"
