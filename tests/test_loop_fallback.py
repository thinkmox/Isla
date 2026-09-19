"""night11 r11-empty-retry-fallback：loop fallback 模型机制。

主模型 provider.chat 抛异常（此处假 provider 直接抛——等价于第 1 步
provider 瞬态重试耗尽形态）且 fallback_model 配置时，以 fallback 模型
重调一次且回复正常；未配置 fallback_model → 异常照旧上抛；fallback
也失败 → 上抛 fallback 异常且 __cause__ 链到原始异常。全部离线。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import openai
import pytest

import agent.loop as loop_module
from agent.loop import AgentLoop
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus


def _rate_limit_error():
    request = httpx.Request("POST", "https://api.test/v1/chat/completions")
    response = httpx.Response(429, request=request)
    return openai.RateLimitError("boom", response=response, body=None)


class FlakyProvider:
    """model == fail_model 时抛 RateLimitError，否则返回正常回复；
    记录每次调用收到的 model 名。"""

    streams_deltas = False

    def __init__(self, fail_models) -> None:
        self.fail_models = set(fail_models)
        self.models: list[str] = []

    async def chat(self, *, messages, tools, model, max_tokens, system, **_kw):
        self.models.append(model)
        if model in self.fail_models:
            raise _rate_limit_error()
        return SimpleNamespace(tool_calls=None, content="fallback 回复正常")


def _loop(provider, **kwargs) -> AgentLoop:
    bus = MessageBus()
    return AgentLoop(
        bus=bus, provider=provider, tools=ToolRegistry(),
        model="main-model", **kwargs,
    )


def _handle(loop, text="你好"):
    return asyncio.run(loop.handle_message(InboundMessage(
        channel="cli", sender="u", chat_id="c", content=text)))


def test_fallback_called_and_replies():
    provider = FlakyProvider(fail_models=["main-model"])
    loop = _loop(provider, fallback_model="backup-model")

    reply = _handle(loop)
    assert reply.text == "fallback 回复正常"
    assert provider.models == ["main-model", "backup-model"]


def test_no_fallback_configured_raises():
    provider = FlakyProvider(fail_models=["main-model"])
    loop = _loop(provider)  # 未配置 fallback_model

    with pytest.raises(openai.RateLimitError):
        _handle(loop)
    assert provider.models == ["main-model"]  # 只调主模型一次


def test_fallback_failure_raises_with_original_cause():
    provider = FlakyProvider(fail_models=["main-model", "backup-model"])
    loop = _loop(provider, fallback_model="backup-model")

    with pytest.raises(openai.RateLimitError) as ei:
        _handle(loop)
    assert provider.models == ["main-model", "backup-model"]
    # 上抛的是 fallback 的异常，__cause__ 链到主模型的原始异常
    assert ei.value.__cause__ is not None
    assert ei.value.__cause__ is not ei.value


def test_fallback_with_base_url_uses_dedicated_provider(monkeypatch):
    class FakeFallbackLLM:
        """替身 agent.loop.LLMProvider：记录构造参数与调用。"""

        instances: list["FakeFallbackLLM"] = []

        def __init__(self, api_key="", base_url=None):
            self.api_key = api_key
            self.base_url = base_url
            self.kwargs: list[dict] = []
            FakeFallbackLLM.instances.append(self)

        async def chat(self, **kwargs):
            self.kwargs.append(kwargs)
            return SimpleNamespace(tool_calls=None, content="独立端点回复")

    FakeFallbackLLM.instances.clear()
    monkeypatch.setattr(loop_module, "LLMProvider", FakeFallbackLLM)

    provider = FlakyProvider(fail_models=["main-model"])
    loop = _loop(
        provider, fallback_model="backup-model",
        fallback_base_url="https://alt.example/v1",
    )
    reply = _handle(loop)

    assert reply.text == "独立端点回复"
    assert provider.models == ["main-model"]  # fallback 不经主 provider
    fb = FakeFallbackLLM.instances[0]
    assert fb.base_url == "https://alt.example/v1"
    assert fb.kwargs and fb.kwargs[0]["model"] == "backup-model"
