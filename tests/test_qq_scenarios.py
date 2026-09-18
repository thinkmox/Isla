"""e7-qq-e2e：PLAN.md E7 验收场景全链路离线测试。

(a) 私聊端到端（整条正文逐字符还原）/ (b) 白名单外静默忽略 /
(c) 群聊三态（未配置群、require_at 无 @、@bot 处理 + gqq: 会话共享）/
(d) 出站私群路由 / (e) 断线重连容错 / (f) 出站 OneBotApiError 一次
不卡渠道。

全链路离线：FakeClient / 注入 FakeConnection 的真 OneBotClient +
EchoProvider AgentLoop + 真 MessageBus + 真 QQChannel，handle_event
单步驱动（重连场景 run() 以后台 task 驱动），不发真实 WS、不绑端口。
长正文不断言切分——QQ 语义整条发送。
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from agent.loop import AgentLoop
from agent.outbound import OutboundMessage
from agent.tools.registry import ToolRegistry
from bus.queue import MessageBus
from channels.qq import CHANNEL, QQChannel
from channels.qq_api import OneBotApiError, OneBotClient
from test_qq_api import FakeConnection
from websockets.exceptions import ConnectionClosed


class EchoProvider:
    """回复 = f"回复：{最后一条用户消息}"，不触网。"""

    async def chat(self, *, messages, tools, model, max_tokens, system):
        user_text = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_text = m.get("content") or ""
                break
        return SimpleNamespace(tool_calls=None, content=f"回复：{user_text}")


class FakeClient:
    """脚本化事件队列 + 记录 send_private_msg/send_group_msg 调用。"""

    def __init__(self) -> None:
        self.private_sent: list[tuple] = []
        self.group_sent: list[tuple] = []

    async def connect(self) -> None:
        self.connected = True

    connected = True

    async def next_event(self, timeout=None):
        await asyncio.sleep(0)
        return None

    async def send_private_msg(self, user_id, message):
        self.private_sent.append((user_id, message))

    async def send_group_msg(self, group_id, message):
        self.group_sent.append((group_id, message))


class FlakyClient(FakeClient):
    """第一次 send_private_msg 抛 OneBotApiError，之后正常。"""

    def __init__(self) -> None:
        super().__init__()
        self.failed = False

    async def send_private_msg(self, user_id, message):
        if not self.failed:
            self.failed = True
            raise OneBotApiError(retcode=1200, description="failed")
        self.private_sent.append((user_id, message))


class AutoActionConnection(FakeConnection):
    """send 时自动回一个 ok 响应帧（模拟 NapCat 处理 action），
    使真实 OneBotClient 的 call() 走通全链路。"""

    async def send(self, payload: str) -> None:
        await asyncio.sleep(0)
        self.sent.append(payload)
        frame = json.loads(payload)
        self.frames.append({
            "status": "ok", "retcode": 0,
            "data": {"message_id": len(self.sent)},
            "echo": frame["echo"],
        })


def _private_event(user_id=42, raw="你好"):
    return {"post_type": "message", "message_type": "private",
            "user_id": user_id, "raw_message": raw}


def _group_event(group_id=111222333, user_id=42, raw="群里好"):
    return {"post_type": "message", "message_type": "group",
            "group_id": group_id, "user_id": user_id, "raw_message": raw}


def _sent_messages(conn) -> list[str]:
    """连接上发出的 action 中的 message 参数（按序）。"""
    out = []
    for payload in conn.sent:
        frame = json.loads(payload)
        if frame["action"] in ("send_private_msg", "send_group_msg"):
            out.append(frame["params"]["message"])
    return out


async def _handle_via_bus(channel: QQChannel, bus: MessageBus, event: dict):
    """单步驱动一条事件：取到 inbound 后直接 _on_response 解锁（等价
    dispatch_outbound 路径）。事件被忽略时返回 (None, False)。"""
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


# ── 场景 (a) · 私聊端到端：handle_event → AgentLoop → 整条发送 ──

def test_scenario_a_private_end_to_end_full_text_roundtrip():
    original = "你好，这是很长的一段话，带换行\n和 emoji 🦊，" * 300
    reply = f"回复：{original}"

    async def flow():
        bus = MessageBus()
        client = FakeClient()
        channel = QQChannel(bus=bus, client=client, bot_uin="10000")
        agent_loop = AgentLoop(bus=bus, provider=EchoProvider(), tools=ToolRegistry())
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
        ]
        # 让后台 task 先跑起来（run/dispatch 开头会置 _running=True，
        # 必须发生在 stop() 之前，否则停止标志被覆盖、gather 永不返回）
        await asyncio.sleep(0.01)
        handled = await channel.handle_event(_private_event(42, original))
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return handled, client

    handled, client = asyncio.run(flow())
    assert handled is True
    # 回复 user_id == 入站 user_id；整条发送，逐字符 == 回复全文（不切分）
    assert client.private_sent == [(42, reply)]
    assert client.group_sent == []


# ── 场景 (b) · 白名单外用户静默忽略 ──────────────────────────────

def test_scenario_b_outsider_silently_ignored():
    async def flow():
        bus = MessageBus()
        client = FakeClient()
        channel = QQChannel(bus=bus, client=client, bot_uin="10000",
                            allow_from=["42"])
        agent_loop = AgentLoop(bus=bus, provider=EchoProvider(), tools=ToolRegistry())
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
        ]
        # 让后台 task 先跑起来（run/dispatch 开头会置 _running=True，
        # 必须发生在 stop() 之前，否则停止标志被覆盖、gather 永不返回）
        await asyncio.sleep(0.01)
        handled = await channel.handle_event(_private_event(999, "偷偷问一句"))
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return handled, bus, client

    handled, bus, client = asyncio.run(flow())
    assert handled is False
    assert bus.inbound_size == 0   # 无 inbound
    assert client.private_sent == []  # 无 send


# ── 场景 (c) · 群聊三态 + gqq: 会话按群共享 ──────────────────────

def test_scenario_c_group_three_states_and_shared_session():
    groups = [{"group_id": "111222333"}, {"group_id": "444555"}]  # require_at 默认 True

    async def flow():
        bus = MessageBus()
        client = FakeClient()
        channel = QQChannel(bus=bus, client=client, bot_uin="10000",
                            groups=groups)
        # 本场景焦点是渠道语义（三态过滤/gqq 会话共享/群聊出站路由），
        # 按"直接 await _on_response 等价路径"驱动，不并跑 AgentLoop
        # （否则它会抢先消费 inbound，单步观察不到投递）。
        # 三态：未配置群忽略 / 配置群无 @ 忽略 / @bot 处理
        unconfigured = await channel.handle_event(
            _group_event(group_id=777999, raw="[CQ:at,qq=10000] 陌生群"))
        no_at = await channel.handle_event(
            _group_event(group_id=111222333, raw="没人 @ 我"))
        at_msg, at_handled = await _handle_via_bus(
            channel, bus,
            _group_event(group_id=111222333, raw="[CQ:at,qq=10000] 在吗"),
        )
        # 同群第二条（不同 sender）与跨群会话对比
        same_group, _ = await _handle_via_bus(
            channel, bus,
            _group_event(group_id=111222333, user_id=77,
                         raw="[CQ:at,qq=10000] 我也问"),
        )
        other_group, _ = await _handle_via_bus(
            channel, bus,
            _group_event(group_id=444555, raw="[CQ:at,qq=10000] 另一群"),
        )
        return (unconfigured, no_at, at_msg, at_handled,
                same_group, other_group, client)

    (unconfigured, no_at, at_msg, at_handled,
     same_group, other_group, client) = asyncio.run(flow())
    assert unconfigured is False            # 未配置群忽略
    assert no_at is False                   # require_at=true 无 @ 忽略
    assert at_handled is True
    assert at_msg.content == "在吗"          # AT 码已从正文剥离
    assert at_msg.chat_id == "gqq:111222333"
    assert at_msg.session_key == "qq:gqq:111222333"
    # 同群第二条 session_key 相同（跨 sender 也共享）；跨群不同
    assert same_group.session_key == at_msg.session_key
    assert other_group.session_key == "qq:gqq:444555"
    # @bot 后回复经 send_group_msg 且 group_id 正确（各回复路由到各自群）
    assert client.group_sent == [(111222333, "好的"), (111222333, "好的"),
                                 (444555, "好的")]


# ── 场景 (d) · 出站路由：私聊/群聊各走各的 action ────────────────

def test_scenario_d_outbound_routing_private_and_group():
    async def flow():
        bus = MessageBus()
        client = FakeClient()
        channel = QQChannel(bus=bus, client=client, bot_uin="10000",
                            groups=[{"group_id": "111222333"}])
        agent_loop = AgentLoop(bus=bus, provider=EchoProvider(), tools=ToolRegistry())
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
        ]
        # 让后台 task 先跑起来（run/dispatch 开头会置 _running=True，
        # 必须发生在 stop() 之前，否则停止标志被覆盖、gather 永不返回）
        await asyncio.sleep(0.01)
        await channel.handle_event(_private_event(42, "私聊问"))
        await channel.handle_event(
            _group_event(group_id=111222333, raw="[CQ:at,qq=10000] 群聊问"))
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return client

    client = asyncio.run(flow())
    assert client.private_sent == [(42, "回复：私聊问")]
    assert client.group_sent == [(111222333, "回复：群聊问")]


# ── 场景 (e) · 断线重连容错（真 OneBotClient + 注入 FakeConnection）──

def test_scenario_e_reconnect_keeps_channel_alive():
    async def flow():
        bus = MessageBus()
        conns: list[AutoActionConnection] = []

        async def connect(url: str) -> AutoActionConnection:
            conn = AutoActionConnection()
            conns.append(conn)
            return conn

        client = OneBotClient("ws://x", connect=connect)
        channel = QQChannel(bus=bus, client=client, bot_uin="10000",
                            reconnect_backoff_s=0.01)
        agent_loop = AgentLoop(bus=bus, provider=EchoProvider(), tools=ToolRegistry())
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
            asyncio.create_task(channel.run()),
        ]
        # 让后台 task 先跑起来（run/dispatch 开头会置 _running=True，
        # 必须发生在 stop() 之前，否则停止标志被覆盖、gather 永不返回）
        await asyncio.sleep(0.01)
        # 第一次连接：私聊消息正常处理并回复
        for _ in range(250):
            if len(conns) >= 1:
                break
            await asyncio.sleep(0.02)
        conns[0].frames.append(_private_event(42, "断线前"))
        for _ in range(250):
            if any("回复：断线前" in t for c in conns for t in _sent_messages(c)):
                break
            await asyncio.sleep(0.02)
        # 断线（recv 抛 ConnectionClosed → receive 循环终止）
        conns[0].frames.append(ConnectionClosed(None, None))
        for _ in range(250):
            if len(conns) >= 2:
                break
            await asyncio.sleep(0.02)
        # 重连后的连接上继续处理后续消息
        conns[1].frames.append(_private_event(42, "恢复后"))
        ok = False
        for _ in range(250):
            if any("回复：恢复后" in t for c in conns for t in _sent_messages(c)):
                ok = True
                break
            await asyncio.sleep(0.02)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return ok, conns

    ok, conns = asyncio.run(flow())
    assert ok is True                       # 断线重连后不退出，继续处理
    assert len(conns) == 2                  # 恰好重连一次（新连接建立）
    assert conns[0].closed is True          # 旧连接已关闭
    all_msgs = [t for c in conns for t in _sent_messages(c)]
    assert all_msgs == ["回复：断线前", "回复：恢复后"]


# ── 场景 (f) · 出站 OneBotApiError 一次不卡渠道 ──────────────────

def test_scenario_f_outbound_api_error_once_does_not_block():
    async def flow():
        bus = MessageBus()
        client = FlakyClient()
        channel = QQChannel(bus=bus, client=client, bot_uin="10000")
        agent_loop = AgentLoop(bus=bus, provider=EchoProvider(), tools=ToolRegistry())
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
        ]
        # 让后台 task 先跑起来（run/dispatch 开头会置 _running=True，
        # 必须发生在 stop() 之前，否则停止标志被覆盖、gather 永不返回）
        await asyncio.sleep(0.01)
        h1 = await channel.handle_event(_private_event(42, "第一条"))
        h2 = await channel.handle_event(_private_event(42, "第二条"))
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return h1, h2, client

    h1, h2, client = asyncio.run(flow())
    assert h1 is True and h2 is True        # _on_response finally 置事件，不卡
    assert client.failed is True            # 第一次发送确实抛了 OneBotApiError
    # 该条丢失（无重投），下一条消息仍正常处理
    assert client.private_sent == [(42, "回复：第二条")]
