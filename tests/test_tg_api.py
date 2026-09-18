"""e6-tg-api：Telegram Bot API 薄客户端离线测试。

全部注入 fake transport，不发真实 API 调用、不访问 api.telegram.org。
"""
from __future__ import annotations

import asyncio

from channels.telegram_api import (
    RetryAfter,
    TelegramApi,
    TelegramApiError,
    build_url,
)


def _run(coro):
    return asyncio.run(coro)


def _ok_transport(result=None, response=None):
    """ok=true 的 fake transport，记录 method/payload。"""
    calls = []

    async def transport(method: str, payload: dict) -> dict:
        calls.append((method, payload))
        if response is not None:
            return response
        return {"ok": True, "result": result}

    return transport, calls


def test_build_url_shape():
    assert build_url("https://api.telegram.org", "TOKEN123", "getUpdates") == (
        "https://api.telegram.org/botTOKEN123/getUpdates"
    )
    # 尾部斜杠不产生双斜杠
    assert build_url("https://example.com/", "t", "sendMessage") == (
        "https://example.com/bott/sendMessage"
    )


def test_call_passes_method_and_payload_to_transport():
    transport, calls = _ok_transport(result=[])
    api = TelegramApi(token="t", transport=transport)

    out = _run(api.call("getUpdates", offset=7, timeout=5))

    assert out == []
    assert calls == [("getUpdates", {"offset": 7, "timeout": 5})]


def test_call_ok_true_unwraps_result():
    result = [{"update_id": 1}]
    transport, _ = _ok_transport(result=result)
    api = TelegramApi(token="t", transport=transport)

    assert _run(api.call("getUpdates")) == result


def test_call_ok_false_raises_api_error_with_code_and_description():
    response = {"ok": False, "error_code": 400, "description": "Bad Request: chat not found"}
    transport, _ = _ok_transport(response=response)
    api = TelegramApi(token="t", transport=transport)

    try:
        _run(api.call("sendMessage", chat_id=1, text="hi"))
        raise AssertionError("应当抛出 TelegramApiError")
    except TelegramApiError as e:
        assert e.error_code == 400
        assert e.description == "Bad Request: chat not found"


def test_call_429_with_retry_after_raises_retry_after():
    response = {
        "ok": False,
        "error_code": 429,
        "description": "Too Many Requests: retry after 3",
        "parameters": {"retry_after": 3},
    }
    transport, _ = _ok_transport(response=response)
    api = TelegramApi(token="t", transport=transport)

    try:
        _run(api.call("sendMessage", chat_id=1, text="hi"))
        raise AssertionError("应当抛出 RetryAfter")
    except RetryAfter as e:
        assert e.retry_after == 3.0
        assert e.error_code == 429
        assert isinstance(e, TelegramApiError)


def test_call_429_without_parameters_defaults_retry_after():
    response = {"ok": False, "error_code": 429, "description": "Too Many Requests"}
    transport, _ = _ok_transport(response=response)
    api = TelegramApi(token="t", transport=transport)

    try:
        _run(api.call("sendMessage", chat_id=1, text="hi"))
        raise AssertionError("应当抛出 RetryAfter")
    except RetryAfter as e:
        assert e.retry_after == 1.0


def test_call_ok_false_without_retry_after_is_not_retry_after():
    """400 类错误归 TelegramApiError，不得误判为 RetryAfter。"""
    response = {"ok": False, "error_code": 400, "description": "Bad Request"}
    transport, _ = _ok_transport(response=response)
    api = TelegramApi(token="t", transport=transport)

    try:
        _run(api.call("sendMessage", chat_id=1, text="hi"))
        raise AssertionError("应当抛出 TelegramApiError")
    except TelegramApiError as e:
        assert not isinstance(e, RetryAfter)
        assert e.error_code == 400


def test_call_parameters_retry_without_429_is_retry_after():
    """响应含 parameters.retry_after（即使 error_code 非 429）也归 RetryAfter。"""
    response = {
        "ok": False,
        "error_code": 420,
        "parameters": {"retry_after": 5},
    }
    transport, _ = _ok_transport(response=response)
    api = TelegramApi(token="t", transport=transport)

    try:
        _run(api.call("sendMessage", chat_id=1, text="hi"))
        raise AssertionError("应当抛出 RetryAfter")
    except RetryAfter as e:
        assert e.retry_after == 5.0


def test_transport_network_error_propagates_unchanged():
    class Boom(Exception):
        pass

    async def transport(method: str, payload: dict) -> dict:
        raise Boom("网络炸了")

    api = TelegramApi(token="t", transport=transport)

    try:
        _run(api.call("getUpdates"))
        raise AssertionError("应当原样上抛")
    except Boom:
        pass


def test_get_updates_and_send_message_convenience():
    transport, calls = _ok_transport(result={"message_id": 9})
    api = TelegramApi(token="t", transport=transport)

    updates = _run(api.get_updates(offset=11, timeout=1))
    sent = _run(api.send_message(42, "你好"))

    assert updates == {"message_id": 9}  # result 原样
    assert sent == {"message_id": 9}
    assert calls == [
        ("getUpdates", {"offset": 11, "timeout": 1}),
        ("sendMessage", {"chat_id": 42, "text": "你好"}),
    ]


def test_defaults_offline_shape():
    """默认 base_url 与构造参数次序冒烟（token 必填，transport 可注入）。"""
    api = TelegramApi(token="abc")
    assert api.token == "abc"
    assert api.base_url == "https://api.telegram.org"
    assert api._request_timeout is None  # 缺省 = httpx 默认超时

    assert TelegramApi(token="t", request_timeout=60.0)._request_timeout == 60.0
