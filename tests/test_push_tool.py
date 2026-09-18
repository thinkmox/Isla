"""opt9-push-tool：主动推送（OutboundMessage.chat_id 路由 + PushTool）。

工具单测（发布形状逐字段、非法参数返回错误串不发布）+ 三渠道路由单测
（msg.chat_id 指定→发往该目标而非 _reply_chat_id；非法格式丢弃）+
build_agent 开关（False 不注册/True 注册）。全部离线。
"""
from __future__ import annotations

import asyncio
import json

import main as main_module
from agent.outbound import OutboundMessage
from agent.tools.message_push import PushTool
from agent.tools.registry import ToolRegistry
from bus.queue import MessageBus
from channels.qq import QQChannel
from channels.qqbot import QQBotChannel
from channels.telegram import TelegramChannel
from channels.telegram_utils import TelegramRateLimiter
from conftest import ensure_event_loop


# ── PushTool 单元 ─────────────────────────────────────────────────

def _drain(bus, sink):
    """订阅出站并跑分发泵（bus 出站的既有消费方式）。"""

    async def cb(msg):
        sink.append(msg)

    bus.subscribe_outbound("qq", cb)
    return asyncio.create_task(bus.dispatch_outbound())


def test_push_tool_publishes_valid_message():
    got = []

    async def flow():
        bus = MessageBus()
        tool = PushTool(bus)

        async def cb(msg):
            got.append(msg)

        bus.subscribe_outbound("qq", cb)
        d = asyncio.create_task(bus.dispatch_outbound())
        await asyncio.sleep(0.01)  # 泵先进入循环（_running 覆盖教训）
        result = await tool.execute(channel="qq", chat_id="42", text="你好")
        for _ in range(50):
            if got:
                break
            await asyncio.sleep(0.01)
        bus.stop()
        d.cancel()
        await asyncio.gather(d, return_exceptions=True)
        return result

    result = asyncio.run(flow())
    assert "已发送" in result
    assert len(got) == 1
    msg = got[0]
    assert msg.channel == "qq"
    assert msg.chat_id == "42"
    assert msg.text == "你好"
    assert msg.role == "assistant"


def test_push_tool_rejects_invalid_channel():
    got = []

    async def flow():
        bus = MessageBus()
        tool = PushTool(bus)
        result = await tool.execute(channel="slack", chat_id="x", text="hi")
        await asyncio.sleep(0.01)
        return result

    result = asyncio.run(flow())
    assert "错误" in result and "未推送" in result
    assert got == []  # 未发布


def test_push_tool_rejects_empty_chat_id_and_text():
    async def flow():
        bus = MessageBus()
        tool = PushTool(bus)
        r1 = await tool.execute(channel="qq", chat_id=" ", text="hi")
        r2 = await tool.execute(channel="qq", chat_id="42", text="  ")
        return r1, r2

    r1, r2 = asyncio.run(flow())
    assert "错误" in r1 and "错误" in r2


def test_push_tool_schema_shape():
    tool = PushTool(MessageBus())
    schema = tool.to_schema()
    assert schema["function"]["name"] == "push_message"
    props = schema["function"]["parameters"]["properties"]
    assert set(props) == {"channel", "chat_id", "text"}
    assert props["channel"]["enum"] == ["telegram", "qq", "qqbot"]


# ── 三渠道 chat_id 路由 ───────────────────────────────────────────

def test_telegram_chat_id_routes_to_push_target():
    api_sent = []

    class Api:
        async def get_updates(self, offset=0, timeout=50):
            await asyncio.sleep(0)
            return []

        async def send_message(self, chat_id, text, parse_mode=None):
            api_sent.append((str(chat_id), text, parse_mode))
            return {"message_id": 1}

    async def flow():
        channel = TelegramChannel(bus=MessageBus(), api=Api())
        channel._limiter = TelegramRateLimiter(
            send_interval_s=0.001, global_interval_s=0.0,
        )
        channel._reply_chat_id = "777"  # 串行回合目标
        await channel._on_response(
            OutboundMessage(channel="telegram", text="推送", seq=2,
                            chat_id="999"),
        )
        return channel

    channel = asyncio.run(flow())
    assert api_sent == [("999", "推送", None)]  # 发往 chat_id 而非 777
    assert channel._reply_chat_id == "777"      # 串行状态不被改写


def test_telegram_invalid_chat_id_dropped():
    api_sent = []

    class Api:
        async def get_updates(self, offset=0, timeout=50):
            await asyncio.sleep(0)
            return []

        async def send_message(self, chat_id, text, parse_mode=None):
            api_sent.append((str(chat_id), text, parse_mode))
            return {"message_id": 1}

    async def flow():
        channel = TelegramChannel(bus=MessageBus(), api=Api())
        channel._reply_chat_id = "777"
        await channel._on_response(
            OutboundMessage(channel="telegram", text="x", seq=1,
                            chat_id="gqq:123"),  # telegram 无 gqq: 语义
        )

    asyncio.run(flow())
    assert api_sent == []  # 非法格式丢弃不发送


def test_telegram_group_push_target_routes():
    api_sent = []

    class Api:
        async def get_updates(self, offset=0, timeout=50):
            await asyncio.sleep(0)
            return []

        async def send_message(self, chat_id, text, parse_mode=None):
            api_sent.append((str(chat_id), text, parse_mode))
            return {"message_id": 1}

    async def flow():
        channel = TelegramChannel(bus=MessageBus(), api=Api())
        channel._limiter = TelegramRateLimiter(
            send_interval_s=0.001, global_interval_s=0.0,
        )
        channel._reply_chat_id = "777"
        await channel._on_response(
            OutboundMessage(channel="telegram", text="群推", seq=3,
                            chat_id="tggroup:-100"),
        )

    asyncio.run(flow())
    assert api_sent == [("-100", "群推", None)]  # tggroup: 前缀剥离路由


def test_qq_chat_id_routes_group_and_private():
    sent = {"private": [], "group": []}

    class Client:
        async def send_private_msg(self, user_id, message):
            sent["private"].append((user_id, message))
            return {}

        async def send_group_msg(self, group_id, message):
            sent["group"].append((group_id, message))
            return {}

    async def flow():
        channel = QQChannel(bus=MessageBus(), client=Client(), bot_uin="1")
        channel._reply_chat_id = "42"
        await channel._on_response(
            OutboundMessage(channel="qq", text="群推", seq=1,
                            chat_id="gqq:300"))
        await channel._on_response(
            OutboundMessage(channel="qq", text="私推", seq=2,
                            chat_id="43"))
        # 非法格式：丢弃
        await channel._on_response(
            OutboundMessage(channel="qq", text="坏", seq=3, chat_id="abc"))
        return channel

    channel = asyncio.run(flow())
    assert sent["group"] == [(300, "群推")]
    assert sent["private"] == [(43, "私推")]
    assert channel._reply_chat_id == "42"


def test_qqbot_chat_id_routes_openid():
    api_sent = []

    class Api:
        async def send_c2c_message(self, openid, content, msg_seq, msg_id=None):
            api_sent.append({"openid": openid, "content": content})
            return {"id": "M"}

        async def send_input_notify(self, openid, msg_id, msg_seq):
            return {}

    async def flow():
        channel = QQBotChannel(bus=MessageBus(), api=Api())
        channel._reply_chat_id = "c2c:OPEN1"
        await channel._on_response(
            OutboundMessage(channel="qqbot", text="推", seq=1,
                            chat_id="c2c:OPEN2"))
        await channel._on_response(
            OutboundMessage(channel="qqbot", text="裸推", seq=2,
                            chat_id="OPEN3"))

    asyncio.run(flow())
    assert [m["openid"] for m in api_sent] == ["OPEN2", "OPEN3"]
    assert [m["content"] for m in api_sent] == ["推", "裸推"]


def test_outbound_chat_id_positional_compat():
    """位置调用兼容：既有测试的构造方式不受新字段影响。"""
    m = OutboundMessage(channel="cli", role="assistant", text="t", seq=1,
                        delivery_status="delivered")
    assert m.chat_id is None
    m2 = OutboundMessage("cli", "user", "你好")
    assert m2.seq is None and m2.chat_id is None


# ── build_agent 开关 ──────────────────────────────────────────────

def _write_config(tmp_path, **extra):
    config_path = tmp_path / "config.json"
    data = {"provider": "qwen", "model": "qwen-max", "api_key": "k"}
    data.update(extra)
    config_path.write_text(json.dumps(data), encoding="utf-8")
    return config_path


def test_build_agent_push_tool_disabled_by_default(tmp_path, monkeypatch):
    config_path = _write_config(tmp_path, db_path=str(tmp_path / "isla.db"))
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()

    agent_loop, bus = main_module.build_agent(str(config_path))
    bus.stop()
    assert "push_message" not in agent_loop.tools._tools


def test_build_agent_push_tool_registered_when_enabled(tmp_path, monkeypatch):
    config_path = _write_config(tmp_path, db_path=str(tmp_path / "isla.db"),
                                enable_push_tool=True)
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()

    agent_loop, bus = main_module.build_agent(str(config_path))
    bus.stop()
    assert "push_message" in agent_loop.tools._tools
