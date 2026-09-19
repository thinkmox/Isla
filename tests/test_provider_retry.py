"""night11 r11-provider-retry：provider 请求建立阶段瞬态错误重试。

断言：RateLimitError 两次后第三次成功（恰好 3 次调用、退避序列
[1.0, 2.0]、返回正常）；连续 RateLimitError 耗尽（恰好 3 次调用、
上抛最后一次异常）；BadRequestError（不可重试）恰好 1 次调用立即
上抛；InternalServerError / APIConnectionError / APITimeoutError
归入可重试。全部离线：假 client 经 LLMProvider 构造末尾 keyword
参数注入，sleep 注入记录器不真睡，不发真实请求。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import openai
import pytest

from agent.provider import LLMProvider

_URL = "https://api.test/v1/chat/completions"


# ── 假件构造 ──────────────────────────────────────────────────

def _status_error(cls, status: int):
    request = httpx.Request("POST", _URL)
    response = httpx.Response(status, request=request)
    return cls("boom", response=response, body=None)


def _conn_error():
    return openai.APIConnectionError(request=httpx.Request("POST", _URL))


def _timeout_error():
    return openai.APITimeoutError(request=httpx.Request("POST", _URL))


class _FakeCompletions:
    """按脚本逐项弹出：异常则抛出，否则返回（假流）。记录调用次数。"""

    def __init__(self, script) -> None:
        self.script = list(script)
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeClient:
    def __init__(self, script) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(script))


class _FakeStream:
    """async for 兼容的假流：一个正文 chunk 后结束（delta 含 tool_calls
    字段——provider 对每个 delta 都读 `delta.tool_calls or []`）。"""

    def __init__(self, text="好的") -> None:
        self._chunks = [
            SimpleNamespace(choices=[SimpleNamespace(
                delta=SimpleNamespace(content=text, tool_calls=None),
            )]),
        ]

    def __aiter__(self):
        async def _gen():
            for chunk in self._chunks:
                yield chunk
        return _gen()


def _make(script):
    provider = LLMProvider(api_key="test-key", client=_FakeClient(script))
    return provider, provider._client.chat.completions


async def _chat(provider, sleep):
    return await provider.chat(
        messages=[{"role": "user", "content": "hi"}],
        tools=[], model="test-model", max_tokens=16, sleep=sleep,
    )


# ── 用例 ─────────────────────────────────────────────────────

def test_rate_limit_twice_then_success():
    sleeps: list[float] = []

    async def fake_sleep(s):
        sleeps.append(s)

    completions = _FakeCompletions([
        _status_error(openai.RateLimitError, 429),
        _status_error(openai.RateLimitError, 429),
        _FakeStream("回复正常"),
    ])
    provider = LLMProvider(api_key="test-key", client=_FakeClient([]))
    provider._client.chat.completions = completions

    resp = asyncio.run(_chat(provider, fake_sleep))
    assert resp.content == "回复正常"
    assert completions.calls == 3          # 恰好 3 次调用
    assert sleeps == [1.0, 2.0]            # 指数退避序列


def test_rate_limit_exhausted_raises_last():
    sleeps: list[float] = []

    async def fake_sleep(s):
        sleeps.append(s)

    last = _status_error(openai.RateLimitError, 429)
    completions = _FakeCompletions([
        _status_error(openai.RateLimitError, 429),
        _status_error(openai.RateLimitError, 429),
        last,
    ])
    provider = LLMProvider(api_key="test-key", client=_FakeClient([]))
    provider._client.chat.completions = completions

    with pytest.raises(openai.RateLimitError) as ei:
        asyncio.run(_chat(provider, fake_sleep))
    assert ei.value is last                # 上抛最后一次异常
    assert completions.calls == 3          # 恰好 3 次调用后耗尽
    assert sleeps == [1.0, 2.0]


def test_bad_request_not_retried():
    sleeps: list[float] = []

    async def fake_sleep(s):
        sleeps.append(s)

    bad = _status_error(openai.BadRequestError, 400)
    completions = _FakeCompletions([bad])
    provider = LLMProvider(api_key="test-key", client=_FakeClient([]))
    provider._client.chat.completions = completions

    with pytest.raises(openai.BadRequestError) as ei:
        asyncio.run(_chat(provider, fake_sleep))
    assert ei.value is bad
    assert completions.calls == 1          # 不可重试：立即上抛
    assert sleeps == []


def test_internal_server_error_is_retryable():
    sleeps: list[float] = []

    async def fake_sleep(s):
        sleeps.append(s)

    completions = _FakeCompletions([
        _status_error(openai.InternalServerError, 500),
        _FakeStream("已恢复"),
    ])
    provider = LLMProvider(api_key="test-key", client=_FakeClient([]))
    provider._client.chat.completions = completions

    resp = asyncio.run(_chat(provider, fake_sleep))
    assert resp.content == "已恢复"
    assert completions.calls == 2
    assert sleeps == [1.0]


def test_connection_error_and_timeout_are_retryable():
    sleeps: list[float] = []

    async def fake_sleep(s):
        sleeps.append(s)

    completions = _FakeCompletions([
        _conn_error(),
        _timeout_error(),
        _FakeStream("好的"),
    ])
    provider = LLMProvider(api_key="test-key", client=_FakeClient([]))
    provider._client.chat.completions = completions

    resp = asyncio.run(_chat(provider, fake_sleep))
    assert resp.content == "好的"
    assert completions.calls == 3
    assert sleeps == [1.0, 2.0]
