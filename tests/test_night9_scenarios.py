"""opt9-e2e-docs：night9 组合场景 e2e + Config 默认值硬门。

(a) telegram live-edit 全链路（占位→编辑→final 全文逐字符）
(b) qqbot preview 全链路（stream 帧序 + 终帧全文）
(c) /stop 全链路（渠道命中→loop 工具执行后被中断→不再 provider 调用）
(d) delta+delivery 组合（qqbot preview 与 delivery 同开，终帧落账 delivered）
(e) Config 默认值与 PLAN-night9 第 1 节表格一致（零回归硬门）

全部离线：FakeStreamingProvider/FakeApi 注入，后台 task 先让出再收停。
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import fields
from types import SimpleNamespace

from agent.config import Config
from agent.interrupt import INTERRUPT_ACK, InterruptController
from agent.loop import AgentLoop
from agent.outbound import OutboundMessage
from agent.tools.base import Tool
from agent.tools.registry import ToolRegistry
from bus.queue import MessageBus
from channels.qq import QQChannel
from channels.qqbot import QQBotChannel
from channels.telegram import TelegramChannel
from channels.telegram_utils import TelegramRateLimiter
from agent.session_store import SessionStore
from agent.dispatch.inbox import STATUS_DELIVERED, DeliveryInbox


# ── 公共 fakes ────────────────────────────────────────────────────

class FakeStreamingProvider:
    """流式 provider：逐块回调 on_delta，稍候让 delta 泵排空。"""

    streams_deltas = True

    def __init__(self, chunks) -> None:
        self.chunks = list(chunks)

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   on_delta=None):
        for chunk in self.chunks:
            if on_delta is not None:
                await on_delta(chunk)
        await asyncio.sleep(0.05)
        return SimpleNamespace(tool_calls=None, content="".join(self.chunks))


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


class SlowNoopTool(Tool):
    """慢工具：给 /stop 留出在工具执行期间到达的窗口。"""

    name = "noop"
    description = "慢空操作"
    parameters = {"type": "object", "properties": {}}

    async def execute(self) -> str:
        await asyncio.sleep(0.2)
        return "工具完成"


# ── (a) telegram live-edit 全链路 ─────────────────────────────────

class TgApi:
    def __init__(self, script=None) -> None:
        self.script = list(script or [])
        self.sent: list[tuple] = []
        self.edits: list[tuple] = []

    async def get_updates(self, offset=0, timeout=50):
        await asyncio.sleep(0)
        if not self.script:
            return []
        return self.script.pop(0)

    async def send_message(self, chat_id, text, parse_mode=None):
        self.sent.append((str(chat_id), text, parse_mode))
        return {"message_id": 101}

    async def edit_message_text(self, chat_id, message_id, text,
                                parse_mode=None):
        self.edits.append((str(chat_id), message_id, text, parse_mode))
        return {"message_id": message_id}


def test_scenario_a_telegram_live_edit_full_chain():
    chunks = ["第一段。", "第二段。", "第三段。"]
    reply = "".join(chunks)
    update = {
        "update_id": 1,
        "message": {
            "message_id": 1,
            "from": {"id": 777, "username": "Owner"},
            "chat": {"id": 777, "type": "private"},
            "text": "讲个故事",
        },
    }

    async def flow():
        bus = MessageBus()
        api = TgApi(script=[[update]])
        channel = TelegramChannel(bus=bus, api=api, send_interval_s=0.001,
                                  live_edit=True)
        channel._limiter = TelegramRateLimiter(
            send_interval_s=0.001, global_interval_s=0.0,
        )
        agent_loop = AgentLoop(bus=bus,
                               provider=FakeStreamingProvider(chunks),
                               tools=ToolRegistry())
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
            asyncio.create_task(bus.dispatch_deltas()),
        ]
        await asyncio.sleep(0.01)  # 泵先进入循环
        await asyncio.wait_for(channel._poll_once(), timeout=5.0)
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return api

    api = asyncio.run(flow())
    # 占位消息已发（无 parse_mode）
    assert api.sent == [("777", "…", None)]
    # final 编辑为全文，逐字符，落在占位消息上
    assert len(api.edits) == 1
    chat_id, message_id, text, parse_mode = api.edits[0]
    assert (chat_id, message_id, parse_mode) == ("777", 101, None)
    assert text == reply  # 全文逐字符


# ── (b) qqbot preview 全链路 ──────────────────────────────────────

class QqBotApi:
    def __init__(self) -> None:
        self.streams: list[dict] = []
        self.sent: list[dict] = []

    async def send_stream_message(self, openid, content, msg_seq, msg_id,
                                  index, is_final, stream_msg_id=None):
        self.streams.append({
            "openid": openid, "content": content, "index": index,
            "is_final": is_final, "stream_msg_id": stream_msg_id,
            "msg_id": msg_id,
        })
        return {"id": f"S{len(self.streams)}"}

    async def send_c2c_message(self, openid, content, msg_seq, msg_id=None):
        self.sent.append({"openid": openid, "content": content})
        return {"id": "M"}

    async def send_input_notify(self, openid, msg_id, msg_seq):
        return {}


def _c2c_data(content, msg_id="MSG1", openid="OPEN1"):
    return {"id": msg_id, "author": {"user_openid": openid}, "content": content}


def test_scenario_b_qqbot_preview_full_chain():
    chunks = ["A" * 130, "B" * 10, "C" * 5]
    reply = "".join(chunks)

    async def flow():
        bus = MessageBus()
        api = QqBotApi()
        channel = QQBotChannel(bus=bus, api=api, stream_preview=True)
        agent_loop = AgentLoop(bus=bus,
                               provider=FakeStreamingProvider(chunks),
                               tools=ToolRegistry())
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
            asyncio.create_task(bus.dispatch_deltas()),
        ]
        await asyncio.sleep(0.01)
        await asyncio.wait_for(
            channel.handle_dispatch("C2C_MESSAGE_CREATE",
                                    _c2c_data("写长文")), timeout=5.0)
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return api

    api = asyncio.run(flow())
    # 帧序：首帧（≥120 字符，is_final=False）→ 终帧（is_final=True 全文）
    assert len(api.streams) == 2
    first, final = api.streams
    assert first["is_final"] is False and first["index"] == 0
    assert first["content"] == "A" * 130
    assert first["stream_msg_id"] is None
    assert final["is_final"] is True and final["index"] == 1
    assert final["content"] == reply  # 终帧全文逐字符
    assert final["stream_msg_id"] == "S1"  # stream_msg_id 串接
    assert api.sent == []  # 无普通发送


# ── (c) /stop 全链路 ──────────────────────────────────────────────

class QqClient:
    def __init__(self) -> None:
        self.private: list[tuple] = []

    async def send_private_msg(self, user_id, message):
        self.private.append((user_id, message))
        return {}

    async def send_group_msg(self, group_id, message):
        return {}


def test_scenario_c_stop_full_chain():
    async def flow():
        bus = MessageBus()
        ic = InterruptController()
        client = QqClient()
        channel = QQChannel(bus=bus, client=client, bot_uin="1", interrupt=ic)
        provider = ToolThenFinalProvider()
        tools = ToolRegistry()
        tools.register(SlowNoopTool())
        agent_loop = AgentLoop(bus=bus, provider=provider, tools=tools,
                               interrupt=ic)
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
        ]
        await asyncio.sleep(0.01)
        # 正常消息开轮：provider 首轮返回 tool_call → 慢工具执行中
        t1 = asyncio.create_task(channel.handle_event({
            "post_type": "message", "message_type": "private",
            "user_id": 42, "raw_message": "干活",
        }))
        await asyncio.sleep(0.05)  # 工具执行窗口内
        # 渠道 /stop 命中：不投递 inbound、直接回执
        stop_result = await channel.handle_event({
            "post_type": "message", "message_type": "private",
            "user_id": 42, "raw_message": "/stop",
        })
        await asyncio.wait_for(t1, timeout=5.0)
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return stop_result, client, provider

    stop_result, client, provider = asyncio.run(flow())
    assert stop_result is False  # /stop 不进入一问一答计数
    assert provider.calls == 1  # 不再有后续 provider 调用
    # 回执 + partial 回复（含「（已中断）」）
    assert client.private[0] == (42, INTERRUPT_ACK)
    assert client.private[1] == (42, "开始干活（已中断）")


# ── (d) delta + delivery 组合 ─────────────────────────────────────

def test_scenario_d_delta_with_delivery(tmp_path):
    chunks = ["A" * 130, "B" * 5]
    reply = "".join(chunks)

    async def flow():
        bus = MessageBus()
        api = QqBotApi()
        inbox = DeliveryInbox(tmp_path / "qqbot-inbox.db")
        store = SessionStore(tmp_path / "isla.db")
        channel = QQBotChannel(bus=bus, api=api, stream_preview=True,
                               inbox=inbox)
        agent_loop = AgentLoop(bus=bus,
                               provider=FakeStreamingProvider(chunks),
                               tools=ToolRegistry(), session_store=store)
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
            asyncio.create_task(bus.dispatch_deltas()),
        ]
        await asyncio.sleep(0.01)
        await asyncio.wait_for(
            channel.handle_dispatch("C2C_MESSAGE_CREATE",
                                    _c2c_data("长文")), timeout=5.0)
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return api, inbox, store

    api, inbox, store = asyncio.run(flow())
    # 终帧经 preview 发出（全文）
    assert api.streams[-1]["is_final"] is True
    assert api.streams[-1]["content"] == reply
    # assistant 事件有 seq（session_store 分配）→ 终帧经账本落账 delivered
    stored = [e for e in store.load_history("qqbot") if e.role == "assistant"]
    assert stored and stored[-1].seq is not None
    delivery_id = f"qqbot|c2c:OPEN1|{stored[-1].seq}"
    row = inbox.get(delivery_id)
    assert row is not None and row["status"] == STATUS_DELIVERED
    assert row["text"] == reply


# ── (e) Config 默认值硬门（PLAN-night9 第 1 节表格）───────────────

def test_night9_config_defaults_match_plan_table():
    """默认配置零回归：全部 night9 开关默认值与计划表格一致。"""
    defaults = {f.name: getattr(Config("qwen", "m", "k", ""), f.name)
                for f in fields(Config)}
    expected = {
        # 唯一默认开：web 真 delta（非流式路径天然无 delta 帧）
        "web_stream_delta": True,
        # 默认关的新能力开关
        "telegram_live_edit": False,
        "telegram_markdown": False,
        "telegram_allow_groups": [],
        "telegram_bot_username": "",
        "telegram_delivery": False,
        "qq_images": False,
        "qq_delivery": False,
        "qqbot_stream_preview": False,
        "qqbot_delivery": False,
        "enable_push_tool": False,
        "memory": {},
    }
    for key, value in expected.items():
        assert defaults[key] == value, key
    # 既有开关维持 v0.9.0 默认
    assert defaults["delivery_sharded"] is False
    assert defaults["delivery_delta_bytes"] == 4096
