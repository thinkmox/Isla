"""e8-qqbot-e2e：PLAN.md E8 验收场景全链路离线测试。

(a) 私聊端到端（整条正文逐字符还原 + 被动 msg_id + msg_seq 单调）/
(b) 白名单外静默忽略 / (c) GROUP_* 忽略 / (d) 出站 QQBotApiError 一次
不卡渠道 / (e) gateway 容错（recv 异常与 op7 重连后继续处理）。

全链路离线：FakeApi + FakeWs + EchoProvider AgentLoop + 真 MessageBus +
真 QQBotChannel（channel 步骤测试复用 FakeApi/FakeWs）。AgentLoop 回复
经 bus.publish_outbound 由 dispatch_outbound 分发；handle_dispatch 单步
驱动（重连场景 run() 以后台 task 驱动）。后台 task 创建后先
await asyncio.sleep(0.01) 让出调度槽再 stop（_running 覆盖教训）。
不发真实请求、不连 wss 网关、不绑端口。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agent.loop import AgentLoop
from agent.tools.registry import ToolRegistry
from bus.queue import MessageBus
from channels.qqbot import CHANNEL, QQBotChannel
from channels.qqbot_api import QQBotApiError
from test_qqbot_channel import FakeApi, FakeWs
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


def _hello(s=1, heartbeat_interval=30000) -> dict:
    return {"op": 10, "d": {"heartbeat_interval": heartbeat_interval}, "s": s}


def _c2c_data(openid="OPENID1", content="你好", msg_id="MSG1") -> dict:
    return {"id": msg_id, "author": {"user_openid": openid}, "content": content}


def _channel(bus, api, **kwargs) -> QQBotChannel:
    return QQBotChannel(bus=bus, api=api, **kwargs)


# ── 场景 (a) · 私聊端到端：handle_dispatch → AgentLoop → 整条发送 ─

def test_scenario_a_private_end_to_end_full_text_roundtrip():
    original = "你好，这是很长的一段话，带换行\n和 emoji 🦊，" * 300
    reply1 = f"回复：{original}"

    async def flow():
        bus = MessageBus()
        api = FakeApi()
        channel = _channel(bus, api)
        agent_loop = AgentLoop(bus=bus, provider=EchoProvider(), tools=ToolRegistry())
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
        ]
        # 让后台 task 先跑起来（run/dispatch 开头会置 _running=True，
        # 必须发生在 stop() 之前，否则停止标志被覆盖、gather 永不返回）
        await asyncio.sleep(0.01)
        h1 = await channel.handle_dispatch(
            "C2C_MESSAGE_CREATE", _c2c_data(content=original, msg_id="MSG1"))
        h2 = await channel.handle_dispatch(
            "C2C_MESSAGE_CREATE", _c2c_data(content="第二条", msg_id="MSG2"))
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return h1, h2, api

    h1, h2, api = asyncio.run(flow())
    assert h1 is True and h2 is True
    assert len(api.sent) == 2                     # 依序调用
    first, second = api.sent
    assert first["openid"] == "OPENID1"           # openid == 入站 user_openid
    assert first["msg_id"] == "MSG1"              # 被动回复带入站消息 id
    assert first["content"] == reply1             # 整条，逐字符 == 回复全文（不切分）
    assert second == {"openid": "OPENID1", "content": "回复：第二条",
                      "msg_id": "MSG2", "msg_seq": second["msg_seq"]}
    assert first["msg_seq"] < second["msg_seq"]   # msg_seq 单调递增
    # 每条消息各带一次「输入中」提示（msg_id 对应入站 id）
    assert api.notifies == [("OPENID1", "MSG1", 1), ("OPENID1", "MSG2", 3)]


# ── 场景 (b) · 白名单外用户静默忽略 ──────────────────────────────

def test_scenario_b_outsider_silently_ignored():
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        channel = _channel(bus, api, allow_from=["OPENID1"])
        agent_loop = AgentLoop(bus=bus, provider=EchoProvider(), tools=ToolRegistry())
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
        ]
        await asyncio.sleep(0.01)
        handled = await channel.handle_dispatch(
            "C2C_MESSAGE_CREATE", _c2c_data(openid="OUTSIDER", content="偷偷问一句"))
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return handled, bus, api

    handled, bus, api = asyncio.run(flow())
    assert handled is False
    assert bus.inbound_size == 0        # 无 inbound
    assert api.sent == []               # 无 send
    assert api.notifies == []           # 连「输入中」提示也不发


# ── 场景 (c) · GROUP_AT_MESSAGE_CREATE 忽略 ──────────────────────

def test_scenario_c_group_event_ignored():
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        channel = _channel(bus, api)
        agent_loop = AgentLoop(bus=bus, provider=EchoProvider(), tools=ToolRegistry())
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
        ]
        await asyncio.sleep(0.01)
        handled = await channel.handle_dispatch(
            "GROUP_AT_MESSAGE_CREATE",
            {"id": "G1", "author": {"user_openid": "OPENID1"}, "content": "群里说"},
        )
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return handled, bus, api

    handled, bus, api = asyncio.run(flow())
    assert handled is False             # 官方平台当前仅启用私聊，群事件忽略
    assert bus.inbound_size == 0
    assert api.sent == []


# ── 场景 (d) · 出站 QQBotApiError 一次不卡渠道 ───────────────────

def test_scenario_d_outbound_api_error_once_does_not_block():
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        api.fail_next_send = QQBotApiError(status_code=404, description="msg_id 超窗")
        channel = _channel(bus, api)
        agent_loop = AgentLoop(bus=bus, provider=EchoProvider(), tools=ToolRegistry())
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
        ]
        await asyncio.sleep(0.01)
        h1 = await channel.handle_dispatch(
            "C2C_MESSAGE_CREATE", _c2c_data(content="第一条", msg_id="MSG1"))
        h2 = await channel.handle_dispatch(
            "C2C_MESSAGE_CREATE", _c2c_data(content="第二条", msg_id="MSG2"))
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return h1, h2, api

    h1, h2, api = asyncio.run(flow())
    assert h1 is True and h2 is True    # _on_response finally 置事件，不卡
    # 第一条发送确实抛了 QQBotApiError 且丢失（无重试），第二条正常处理
    assert api.sent == [{"openid": "OPENID1", "content": "回复：第二条",
                         "msg_id": "MSG2", "msg_seq": api.sent[0]["msg_seq"]}]


# ── 场景 (e) · gateway 容错：recv 异常 / op7 重连后继续处理 ──────

def test_scenario_e_recv_error_reconnects_and_continues():
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        ws1 = FakeWs([_hello(), ConnectionClosed(None, None)])
        ws2 = FakeWs([])
        scripted = iter([ws1, ws2])

        async def connect(url):
            try:
                ws = next(scripted)
            except StopIteration:
                raise ConnectionError("脚本连接已耗尽")
            ws.url = url
            return ws

        channel = _channel(bus, api, reconnect_backoff_s=0.01, connect=connect)
        agent_loop = AgentLoop(bus=bus, provider=EchoProvider(), tools=ToolRegistry())
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
            asyncio.create_task(channel.run()),
        ]
        await asyncio.sleep(0.01)
        # recv 抛 ConnectionClosed → run() 不退出，退避后重连
        # （重走 get_gateway，换新 FakeWs）
        reconnected = False
        for _ in range(300):
            if api.gateways >= 2 and ws1.closed:
                reconnected = True
                break
            await asyncio.sleep(0.02)
        # 重连后的连接上继续处理后续消息
        ws2.push({"op": 0, "t": "C2C_MESSAGE_CREATE", "s": 9,
                  "d": _c2c_data(content="恢复后", msg_id="MSG9")})
        replied = False
        for _ in range(300):
            if any(m["content"] == "回复：恢复后" for m in api.sent):
                replied = True
                break
            await asyncio.sleep(0.02)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return reconnected, replied, ws2, api

    reconnected, replied, ws2, api = asyncio.run(flow())
    assert reconnected is True                # 重连发生（get_gateway 至少两次）
    assert ws2.url == "wss://fake/gateway"    # 新连接用的是重新取的网关地址
    assert replied is True                    # 重连后继续处理消息
    reply = api.sent[0]
    assert reply["content"] == "回复：恢复后" and reply["msg_id"] == "MSG9"


def test_scenario_e_op7_reconnects_and_continues():
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        ws1 = FakeWs([_hello(), {"op": 7, "d": None, "s": 2}])
        ws2 = FakeWs([])
        scripted = iter([ws1, ws2])

        async def connect(url):
            try:
                ws = next(scripted)
            except StopIteration:
                raise ConnectionError("脚本连接已耗尽")
            ws.url = url
            return ws

        channel = _channel(bus, api, reconnect_backoff_s=0.01, connect=connect)
        agent_loop = AgentLoop(bus=bus, provider=EchoProvider(), tools=ToolRegistry())
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
            asyncio.create_task(channel.run()),
        ]
        await asyncio.sleep(0.01)
        # op7 服务器要求重连 → ConnectionError → 退避后重连不退出
        reconnected = False
        for _ in range(300):
            if api.gateways >= 2 and ws1.closed:
                reconnected = True
                break
            await asyncio.sleep(0.02)
        ws2.push({"op": 0, "t": "C2C_MESSAGE_CREATE", "s": 9,
                  "d": _c2c_data(content="op7 恢复后", msg_id="MSG7")})
        replied = False
        for _ in range(300):
            if any(m["content"] == "回复：op7 恢复后" for m in api.sent):
                replied = True
                break
            await asyncio.sleep(0.02)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return reconnected, replied, api

    reconnected, replied, api = asyncio.run(flow())
    assert reconnected is True
    assert replied is True
    assert api.sent[0]["content"] == "回复：op7 恢复后"
