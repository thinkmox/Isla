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
