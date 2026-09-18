"""e8-qqbot-api：官方 QQBot REST 客户端离线测试。

FakeTransport 记录每次 (method, url, body, auth) 并按 URL 脚本化响应；
clock 用可变变量伪造供推进过期。不发真实网络请求。
"""
from __future__ import annotations

import asyncio

import pytest

from channels.qqbot_api import (
    API_BASE,
    TOKEN_URL,
    QQBotApi,
    QQBotApiError,
    _build_headers,
)


class FakeTransport:
    """记录调用 + 按 URL 脚本化 (status, data)；缺失 URL 默认 (200, {})。"""

    def __init__(self, responses=None) -> None:
        self.calls: list[tuple] = []
        self.responses = dict(responses or {})

    async def __call__(self, method, url, body, auth):
        self.calls.append((method, url, body, auth))
        if url in self.responses:
            item = self.responses[url]
            if isinstance(item, Exception):
                raise item
            return item
        return 200, {}


def _api(transport=None, clock=None) -> QQBotApi:
    """app123/sec456 + 注入 transport；clock 缺省恒为 1000.0。"""
    return QQBotApi(
        app_id="app123",
        client_secret="sec456",
        transport=transport or FakeTransport(),
        clock=clock or (lambda: 1000.0),
    )


# ── token：请求形状 + auth=False ─────────────────────────────────

def test_token_request_url_body_and_no_auth():
    async def flow():
        transport = FakeTransport({TOKEN_URL: (200, {"access_token": "T1", "expires_in": 7200})})
        api = _api(transport)
        token = await api.get_access_token()
        return token, transport.calls

    token, calls = asyncio.run(flow())
    assert token == "T1"
    assert calls == [("POST", TOKEN_URL,
                      {"appId": "app123", "clientSecret": "sec456"}, False)]


def test_token_cached_no_second_request():
    async def flow():
        transport = FakeTransport({TOKEN_URL: (200, {"access_token": "T1"})})
        api = _api(transport)
        t1 = await api.get_access_token()
        t2 = await api.get_access_token()  # 缓存命中：不再发请求
        t3 = await api.request("GET", "/gateway")  # request 复用缓存 token
        return t1, t2, t3, transport.calls

    t1, t2, t3, calls = asyncio.run(flow())
    assert t1 == t2 == "T1"
    assert t3 == {}
    # 只有最初的 token 请求 + 一次 gateway API 调用（auth=True）
    assert [c[:2] for c in calls] == [("POST", TOKEN_URL), ("GET", API_BASE + "/gateway")]
    assert calls[1] == ("GET", API_BASE + "/gateway", None, True)


def test_token_refreshed_after_margin():
    """expires_in=7200 → expires_at=8200；now>=7900（提前 5 分钟）重取。"""
    now = {"v": 1000.0}

    async def flow():
        transport = FakeTransport({TOKEN_URL: (200, {"access_token": "T1", "expires_in": 7200})})
        api = _api(transport, clock=lambda: now["v"])
        await api.get_access_token()
        now["v"] = 7899.9
        await api.get_access_token()  # 仍在宽限内：缓存
        now["v"] = 7900.0
        transport.responses[TOKEN_URL] = (200, {"access_token": "T2", "expires_in": 7200})
        t2 = await api.get_access_token()  # 到达刷新边界：重取
        return t2, len(transport.calls), transport.calls[-1][3]

    t2, n_calls, last_auth = asyncio.run(flow())
    assert t2 == "T2"
    assert n_calls == 2          # 恰好重取一次
    assert last_auth is False    # token 请求不走 Authorization


# ── request：auth + API_BASE 拼接 / 非 2xx / 空响应 ──────────────

def test_request_uses_api_base_and_auth_flag():
    async def flow():
        transport = FakeTransport({
            TOKEN_URL: (200, {"access_token": "T1"}),
            API_BASE + "/v2/users/O1/messages": (200, {"id": "M1"}),
        })
        api = _api(transport)
        result = await api.request("POST", "/v2/users/O1/messages", {"a": 1})
        return result, transport.calls[1]

    result, api_call = asyncio.run(flow())
    assert result == {"id": "M1"}
    assert api_call == ("POST", API_BASE + "/v2/users/O1/messages", {"a": 1}, True)


def test_request_non_2xx_raises_with_status_code():
    async def flow():
        transport = FakeTransport({
            TOKEN_URL: (200, {"access_token": "T1"}),
            API_BASE + "/gateway": (403, {"message": "forbidden"}),
        })
        api = _api(transport)
        try:
            await api.request("GET", "/gateway")
        except QQBotApiError as e:
            return e
        raise AssertionError("未抛 QQBotApiError")

    err = asyncio.run(flow())
    assert err.status_code == 403
    assert "forbidden" in err.description


def test_request_empty_body_returns_empty_dict():
    async def flow():
        transport = FakeTransport({
            TOKEN_URL: (200, {"access_token": "T1"}),
            API_BASE + "/ok": (200, None),       # 空响应体
            API_BASE + "/list": (200, [1, 2]),   # 非 dict 响应
        })
        api = _api(transport)
        empty = await api.request("GET", "/ok")
        nondict = await api.request("GET", "/list")
        return empty, nondict

    empty, nondict = asyncio.run(flow())
    assert empty == {}
    assert nondict == {}


# ── get_gateway ──────────────────────────────────────────────────

def test_get_gateway_extracts_url():
    async def flow():
        transport = FakeTransport({
            TOKEN_URL: (200, {"access_token": "T1"}),
            API_BASE + "/gateway": (200, {"url": "wss://api.sgroup.qq.com/websocket"}),
        })
        api = _api(transport)
        return await api.get_gateway()

    assert asyncio.run(flow()) == "wss://api.sgroup.qq.com/websocket"


def test_get_gateway_missing_url_raises():
    async def flow():
        transport = FakeTransport({
            TOKEN_URL: (200, {"access_token": "T1"}),
            API_BASE + "/gateway": (200, {}),
        })
        api = _api(transport)
        try:
            await api.get_gateway()
        except QQBotApiError as e:
            return e
        raise AssertionError("未抛 QQBotApiError")

    err = asyncio.run(flow())
    assert "url" in err.description


# ── token 失败：非 200 / 缺 access_token，且不缓存 ────────────────

@pytest.mark.parametrize("status,data", [
    (500, None),
    (200, {"expires_in": 7200}),  # 200 但缺 access_token
])
def test_token_failure_raises_and_not_cached(status, data):
    async def flow():
        transport = FakeTransport({TOKEN_URL: (status, data)})
        api = _api(transport)
        try:
            await api.get_access_token()
        except QQBotApiError as e:
            err = e
        assert api._token is None  # 半成品不缓存
        transport.responses[TOKEN_URL] = (200, {"access_token": "T1"})
        recovered = await api.get_access_token()  # 下次重试成功
        return err, recovered

    err, recovered = asyncio.run(flow())
    assert err.status_code == status
    assert recovered == "T1"


# ── send_c2c_message / send_input_notify 的 body 形状 ────────────

def test_send_c2c_message_body_shape_with_passive_msg_id():
    async def flow():
        transport = FakeTransport({
            TOKEN_URL: (200, {"access_token": "T1"}),
        })
        api = _api(transport)
        await api.send_c2c_message("OPENID1", "你好", 7, msg_id="MSG1")
        return transport.calls[1]

    call = asyncio.run(flow())
    method, url, body, auth = call
    assert (method, url, auth) == ("POST", API_BASE + "/v2/users/OPENID1/messages", True)
    assert body == {"msg_type": 2, "markdown": {"content": "你好"},
                    "msg_seq": 7, "msg_id": "MSG1"}


def test_send_c2c_message_without_msg_id_omits_field():
    async def flow():
        transport = FakeTransport({TOKEN_URL: (200, {"access_token": "T1"})})
        api = _api(transport)
        await api.send_c2c_message("OPENID1", "主动消息", 8)
        return transport.calls[1]

    call = asyncio.run(flow())
    assert call[2] == {"msg_type": 2, "markdown": {"content": "主动消息"}, "msg_seq": 8}


def test_send_input_notify_body_shape():
    async def flow():
        transport = FakeTransport({TOKEN_URL: (200, {"access_token": "T1"})})
        api = _api(transport)
        await api.send_input_notify("OPENID1", "MSG1", 9)
        return transport.calls[1]

    call = asyncio.run(flow())
    method, url, body, auth = call
    assert (method, url, auth) == ("POST", API_BASE + "/v2/users/OPENID1/messages", True)
    assert body == {"msg_type": 6,
                    "input_notify": {"input_type": 1, "input_second": 60},
                    "msg_seq": 9, "msg_id": "MSG1"}


# ── 默认 httpx transport 的请求头构造（纯函数） ──────────────────

def test_default_transport_headers():
    assert _build_headers("T1", auth=True) == {
        "Content-Type": "application/json",
        "Authorization": "QQBot T1",
    }
    assert _build_headers("T1", auth=False) == {"Content-Type": "application/json"}
    assert _build_headers(None, auth=True) == {"Content-Type": "application/json"}
