"""night31-net-tolerance：run() 容错清单加宽 httpx.HTTPError 离线测试。

背景：生产 journal（night30 周期 7 天）2 次 get_access_token 处
httpx.ConnectTimeout 逃逸 _NET_ERRORS 穿透 run() 顶层进程死——httpx
异常树挂 Exception 不挂 OSError，旧清单（OSError/ConnectionError/
TimeoutError/asyncio.TimeoutError/QQBotApiError）接不住。本轮在 run()
内分支 import httpx 并加宽 httpx.HTTPError（覆盖 ConnectError/
ConnectTimeout/ReadTimeout/RemoteProtocolError 全家），语义零变化：
warning + 退避重连。

FakeApi 变体 FlakyNetApi（首抛指定 httpx 异常次轮成功）复用
test_qqbot_channel 的 FakeWs。不发真实请求、不连 wss 网关。
"""
from __future__ import annotations

import asyncio
import json

import httpx

from bus.queue import MessageBus
from channels.qqbot import CHANNEL, QQBotChannel
from agent.outbound import OutboundMessage
from test_qqbot_channel import FakeApi, FakeWs, _c2c_dispatch, _hello
from websockets.exceptions import ConnectionClosed


class FlakyNetApi(FakeApi):
    """注入 httpx 网络异常的 FakeApi 变体：get_access_token /
    get_gateway 首次调用抛指定异常（调用计数照常累加），此后正常。"""

    def __init__(self, token_exc=None, gateway_exc=None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._token_exc = token_exc
        self._gateway_exc = gateway_exc

    async def get_access_token(self) -> str:
        self.tokens += 1
        if self._token_exc is not None:
            exc, self._token_exc = self._token_exc, None
            raise exc
        return "TOKEN"

    async def get_gateway(self) -> str:
        self.gateways += 1
        if self._gateway_exc is not None:
            exc, self._gateway_exc = self._gateway_exc, None
            raise exc
        if len(self.gateway_urls) > 1:
            return self.gateway_urls.pop(0)
        return self.gateway_urls[0]


def _channel(api, **kwargs) -> QQBotChannel:
    return QQBotChannel(bus=kwargs.pop("bus", MessageBus()), api=api, **kwargs)


async def _wait(predicate, n=300):
    for _ in range(n):
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return False


# ── 异常树归属：httpx 族不在旧清单内、在加宽后的 httpx.HTTPError 内 ──

def test_httpx_error_family_outside_legacy_net_errors():
    """httpx 异常挂 Exception 不挂 OSError——旧 _NET_ERRORS 接不住的
    根因；httpx.HTTPError 全覆盖（httpcore 异常经 map_exceptions 包装）。"""
    legacy = tuple(QQBotChannel._NET_ERRORS)
    for exc_cls in (httpx.ConnectTimeout, httpx.ConnectError,
                    httpx.ReadTimeout, httpx.RemoteProtocolError):
        assert not isinstance(exc_cls("x"), legacy)
        assert isinstance(exc_cls("x"), httpx.HTTPError)


# ── get_access_token 首抛 ConnectTimeout：run() 存活次轮成功 ──────

def test_get_access_token_connect_timeout_survives_and_retries():
    async def flow():
        api = FlakyNetApi(token_exc=httpx.ConnectTimeout("token 超时"))
        ws = FakeWs([_hello()])

        async def connect(url):
            ws.url = url
            return ws

        channel = _channel(api, connect=connect, reconnect_backoff_s=0.01)
        task = asyncio.create_task(channel.run())
        identified = await _wait(lambda: bool(ws.sent) and api.tokens >= 2)
        identify = json.loads(ws.sent[0]) if identified else None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return identified, identify, api.tokens

    identified, identify, tokens = asyncio.run(flow())
    assert identified is True          # run() 未退出：恢复后完成 IDENTIFY
    assert identify is not None and identify["op"] == 2
    assert tokens >= 2                 # 首轮失败 + 次轮成功


# ── get_gateway 首抛 ConnectError：同上 ──────────────────────────

def test_get_gateway_connect_error_survives_and_retries():
    async def flow():
        api = FlakyNetApi(gateway_exc=httpx.ConnectError("gateway 连接失败"))
        ws = FakeWs([_hello()])

        async def connect(url):
            ws.url = url
            return ws

        channel = _channel(api, connect=connect, reconnect_backoff_s=0.01)
        task = asyncio.create_task(channel.run())
        identified = await _wait(lambda: bool(ws.sent) and api.gateways >= 2)
        identify = json.loads(ws.sent[0]) if identified else None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return identified, identify, api.gateways

    identified, identify, gateways = asyncio.run(flow())
    assert identified is True
    assert identify is not None and identify["op"] == 2
    assert gateways >= 2


# ── 恢复后收发照常：C2C 投递 + 被动回复 ──────────────────────────

def test_after_httpx_recovery_c2c_roundtrip():
    async def flow():
        bus = MessageBus()
        api = FlakyNetApi(gateway_exc=httpx.ConnectError("gateway 连接失败"))
        ws = FakeWs([_hello()])

        async def connect(url):
            ws.url = url
            return ws

        channel = _channel(api, bus=bus, connect=connect,
                           reconnect_backoff_s=0.01)
        task = asyncio.create_task(channel.run())
        connected = await _wait(lambda: bool(ws.sent))  # 恢复：IDENTIFY 已发
        ws.push(_c2c_dispatch())  # 恢复后 C2C 正常投递
        got_inbound = await _wait(lambda: bus.inbound_size == 1)
        msg = await asyncio.wait_for(bus.consume_inbound(), timeout=1)
        await channel._on_response(OutboundMessage(channel=CHANNEL, text="好的"))
        replied = await _wait(lambda: bool(api.sent))
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return connected, got_inbound, msg, replied, api.sent

    connected, got_inbound, msg, replied, sent = asyncio.run(flow())
    assert connected is True
    assert got_inbound is True
    assert msg.content == "你好"
    assert replied is True
    assert sent[0]["content"] == "好的"
    assert sent[0]["msg_id"] == "MSG1"   # 被动回复语义零变化


# ── night31-gateway-resume：READY 记会话 / op6 RESUME / RESUMED / op9 ──

def test_ready_records_session_id_without_dispatch():
    """READY（op0）记 session_id 且不进 dispatch；缺/空 session_id → None。"""
    async def flow():
        bus = MessageBus()
        channel = _channel(api=FakeApi(), bus=bus)
        await channel._handle_frame(
            {"op": 0, "t": "READY", "d": {"session_id": "S1"}, "s": 2},
            ws=None, token="TOKEN")
        with_session = channel._session_id
        await channel._handle_frame(
            {"op": 0, "t": "READY", "d": {}, "s": 3}, ws=None, token="TOKEN")
        after_empty = channel._session_id
        return with_session, after_empty, bus.inbound_size

    with_session, after_empty, inbound = asyncio.run(flow())
    assert with_session == "S1"
    assert after_empty is None            # 空/缺 session_id 不残留旧值
    assert inbound == 0                   # READY 不进 dispatch


def test_op7_reconnect_sends_resume_with_session_and_seq():
    """op7 重连后 ws2 首帧 == op6 RESUME 三字段精确断言（token/
    session_id/seq）；心跳 task 两路径同代码启动。"""
    async def flow():
        ws1 = FakeWs([_hello(s=1),
                      {"op": 0, "t": "READY", "d": {"session_id": "S1"}},
                      {"op": 7, "d": None}])
        ws2 = FakeWs([_hello()])   # 重连握手：Hello s=1 → op6 seq=1
        scripted = iter([ws1, ws2])

        async def connect(url):
            try:
                w = next(scripted)
            except StopIteration:
                raise ConnectionError("脚本连接已耗尽")
            w.url = url
            return w

        channel = _channel(api=FakeApi(), reconnect_backoff_s=0.01,
                           connect=connect)
        task = asyncio.create_task(channel.run())
        ok = await _wait(lambda: ws2.url is not None and bool(ws2.sent))
        resume = json.loads(ws2.sent[0]) if ok else None
        heartbeat_alive = channel._heartbeat_task is not None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return resume, heartbeat_alive, channel._session_id

    resume, heartbeat_alive, session_id = asyncio.run(flow())
    assert resume == {"op": 6, "d": {"token": "QQBot TOKEN",
                                     "session_id": "S1", "seq": 1}}
    assert heartbeat_alive is True        # resume 路径心跳照常启动
    assert session_id == "S1"             # 会话跨重连存活


def test_resumed_replay_c2c_replied_with_original_msg_id():
    """消息不丢产品锚：断线→resume 重连→平台重推窗口内消息→既有
    _handle_c2c 零改动投递→被动回复携带原 msg_id（_last_c2c_msg_id
    进程内存态在 ws 重连间存活）。"""
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        ws1 = FakeWs([_hello(s=1),
                      {"op": 0, "t": "READY", "d": {"session_id": "S1"}},
                      ConnectionClosed(None, None)])
        ws2 = FakeWs([_hello(s=2),
                      {"op": 0, "t": "RESUMED", "d": {}},
                      _c2c_dispatch(msg_id="MISSED1", content="断线时说的话")])
        scripted = iter([ws1, ws2])

        async def connect(url):
            try:
                w = next(scripted)
            except StopIteration:
                raise ConnectionError("脚本连接已耗尽")
            w.url = url
            return w

        channel = _channel(api, bus=bus, reconnect_backoff_s=0.01,
                           connect=connect)
        task = asyncio.create_task(channel.run())
        resumed = await _wait(lambda: bool(ws2.sent))  # ws2 首帧 op6 已发
        got_inbound = await _wait(lambda: bus.inbound_size == 1)
        msg = await asyncio.wait_for(bus.consume_inbound(), timeout=1)
        await channel._on_response(OutboundMessage(channel=CHANNEL, text="补上了"))
        replied = await _wait(lambda: bool(api.sent))
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return resumed, got_inbound, msg, replied, api.sent

    resumed, got_inbound, msg, replied, sent = asyncio.run(flow())
    assert resumed is True
    assert got_inbound is True
    assert msg.content == "断线时说的话"
    assert replied is True
    assert sent[0]["msg_id"] == "MISSED1"  # 重推消息带原 msg_id 被动回复
    assert sent[0]["content"] == "补上了"


def test_op9_clears_session_and_falls_back_to_identify():
    """op9 Invalid Session：清会话 + ConnectionError → 外层重连下一轮
    首帧为 op2 IDENTIFY（回退即现状，自愈有界无死循环）。"""
    async def flow():
        ws1 = FakeWs([_hello(s=1),
                      {"op": 0, "t": "READY", "d": {"session_id": "S1"}},
                      {"op": 9, "d": False}])
        ws2 = FakeWs([_hello()])   # 重连握手：无会话 → op2 回退
        scripted = iter([ws1, ws2])

        async def connect(url):
            try:
                w = next(scripted)
            except StopIteration:
                raise ConnectionError("脚本连接已耗尽")
            w.url = url
            return w

        channel = _channel(api=FakeApi(), reconnect_backoff_s=0.01,
                           connect=connect)
        task = asyncio.create_task(channel.run())
        ok = await _wait(lambda: ws2.url is not None and bool(ws2.sent))
        first = json.loads(ws2.sent[0]) if ok else None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return first, channel._session_id

    first, session_id = asyncio.run(flow())
    assert first is not None and first["op"] == 2   # 回退全新识别
    assert session_id is None                        # 会话已清


def test_first_connect_without_ready_always_identifies():
    """首连（无 READY，会话凭据不存在）恒为 op2 IDENTIFY——resume 不
    误触发（旧路径零回归；既有 test_op7_reconnects 等零改动全绿为硬
    证据）。"""
    async def flow():
        ws1 = FakeWs([_hello(s=1), ConnectionClosed(None, None)])
        ws2 = FakeWs([_hello()])   # 首连无 READY：第二次连接仍 op2
        scripted = iter([ws1, ws2])

        async def connect(url):
            try:
                w = next(scripted)
            except StopIteration:
                raise ConnectionError("脚本连接已耗尽")
            w.url = url
            return w

        channel = _channel(api=FakeApi(), reconnect_backoff_s=0.01,
                           connect=connect)
        task = asyncio.create_task(channel.run())
        ok = await _wait(lambda: ws2.url is not None and bool(ws2.sent))
        first = json.loads(ws2.sent[0]) if ok else None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return first, channel._session_id

    first, session_id = asyncio.run(flow())
    assert first is not None and first["op"] == 2
    assert session_id is None
