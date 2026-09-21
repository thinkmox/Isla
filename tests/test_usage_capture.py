"""night16-usage：provider usage/finish_reason 捕获 + extra_body 恒含
stream_options。

全部离线：假 openai client 流（正文 chunk + choices 为空的 usage
chunk / 无 usage 属性的 legacy chunk），不发真实请求。断言面：
① 正文+usage 终帧 → usage 三键与 finish_reason 捕获；② extra_body
恒含 stream_options（关态也含）；③ thinking_enabled 合并不覆盖；
④ 无 usage 假流两字段 None（零回归，legacy chunk 无 usage 属性）；
⑤ finish_reason=length 截断；⑥ "llm usage:" 日志行。
"""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

from agent.provider import LLMProvider

# ── 假件构造 ──────────────────────────────────────────────────────


class _CaptureCompletions:
    """返回注入的假流并记录每次 create(**kwargs)。"""

    def __init__(self, stream) -> None:
        self.stream = stream
        self.kwargs: list[dict] = []

    async def create(self, **kwargs):
        self.kwargs.append(kwargs)
        return self.stream


class _FakeStream:
    """async for 兼容假流：chunks 按序吐出。"""

    def __init__(self, chunks) -> None:
        self._chunks = list(chunks)

    def __aiter__(self):
        self._it = iter(self._chunks)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration from None


def _content_chunk(text, finish_reason=None, with_usage_attr=False):
    """正文 chunk：choices 非空；with_usage_attr 模拟真实 SDK 的
    chunk.usage=None 属性，缺省连属性都没有（legacy 假流零回归面）。"""
    ns = SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=None))
    if finish_reason is not None:
        ns.finish_reason = finish_reason
    chunk = SimpleNamespace(choices=[ns])
    if with_usage_attr:
        chunk.usage = None
    return chunk


def _usage_chunk(prompt=10, completion=5, total=15):
    """usage 终帧：choices 为空、只有 usage（include_usage 语义）。"""
    return SimpleNamespace(
        choices=[],
        usage=SimpleNamespace(
            prompt_tokens=prompt, completion_tokens=completion,
            total_tokens=total,
        ),
    )


def _make(chunks) -> tuple[LLMProvider, _CaptureCompletions]:
    completions = _CaptureCompletions(_FakeStream(chunks))
    provider = LLMProvider(
        api_key="k", client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
    )
    return provider, completions


def _chat(provider, **kw):
    async def flow():
        return await provider.chat(
            messages=[{"role": "user", "content": "q"}], tools=[],
            model="test-model", max_tokens=10, **kw,
        )
    return asyncio.run(flow())


# ── 捕获 ─────────────────────────────────────────────────────────


def test_capture_usage_and_finish_reason():
    """正文 chunk（末帧 finish_reason=stop）+ 空 choices usage 终帧 →
    usage 三键与 finish_reason 全捕获，正文不受影响。"""
    provider, _ = _make([
        _content_chunk("答案"),
        _content_chunk("42", finish_reason="stop"),
        _usage_chunk(prompt=10, completion=5, total=15),
    ])
    resp = _chat(provider)
    assert resp.content == "答案42"
    assert resp.usage == {
        "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
    }
    assert resp.finish_reason == "stop"


def test_usage_chunk_must_be_read_before_choices_continue():
    """usage 分片在流开头也能捕获（实现锚：取 usage 先于
    `if not chunk.choices: continue`——漏取即本测试红）。"""
    provider, _ = _make([
        _usage_chunk(prompt=1, completion=2, total=3),
        _content_chunk("好", finish_reason="stop"),
    ])
    resp = _chat(provider)
    assert resp.usage == {
        "prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3,
    }
    assert resp.finish_reason == "stop"


def test_last_usage_wins():
    """多份 usage 分片：最后一份非 None 者胜。"""
    provider, _ = _make([
        _usage_chunk(prompt=1, completion=1, total=2),
        _content_chunk("好", finish_reason="stop"),
        _usage_chunk(prompt=7, completion=8, total=15),
    ])
    resp = _chat(provider)
    assert resp.usage == {
        "prompt_tokens": 7, "completion_tokens": 8, "total_tokens": 15,
    }


def test_finish_reason_length_truncation():
    """finish_reason=length：截断场景可见（成本异常排查面）。"""
    provider, _ = _make([
        _content_chunk("说到一半被", finish_reason="length"),
        _usage_chunk(),
    ])
    resp = _chat(provider)
    assert resp.finish_reason == "length"
    assert resp.usage is not None


# ── 请求侧 ───────────────────────────────────────────────────────


def test_extra_body_always_has_stream_options():
    """extra_body 恒含 stream_options（关态也含）；stream_options 不上
    顶层 kwargs。"""
    provider, cap = _make([_content_chunk("好")])
    _chat(provider)
    kw = cap.kwargs[0]
    assert kw.get("extra_body") == {"stream_options": {"include_usage": True}}
    assert "stream_options" not in kw
    assert "enable_thinking" not in kw


def test_thinking_merge_does_not_overwrite():
    """thinking_enabled=True：enable_thinking 与 stream_options 并存
    同一 extra_body dict，合并不覆盖（15:02 教训）。"""
    provider, cap = _make([_content_chunk("好")])
    _chat(provider, thinking_enabled=True)
    assert cap.kwargs[0].get("extra_body") == {
        "enable_thinking": True,
        "stream_options": {"include_usage": True},
    }


# ── 零回归 ───────────────────────────────────────────────────────


def test_legacy_stream_without_usage_zero_regression():
    """无 usage 属性、无 finish_reason 属性的 legacy 假流：两字段
    None、正文照常（既有套件假 provider 路径零回归）。"""
    provider, cap = _make([
        _content_chunk("普通"), _content_chunk("回复"),
    ])
    resp = _chat(provider)
    assert resp.content == "普通回复"
    assert resp.usage is None
    assert resp.finish_reason is None
    # 请求侧恒新增的只有 extra_body.stream_options 一键
    assert cap.kwargs[0].get("extra_body") == {"stream_options": {"include_usage": True}}


# ── 日志行 ───────────────────────────────────────────────────────


def test_usage_logged_as_info_line(caplog):
    """usage 非 None 时返回前打一行 INFO（model/finish/三键）。"""
    provider, _ = _make([
        _content_chunk("好", finish_reason="stop"),
        _usage_chunk(prompt=3, completion=4, total=7),
    ])
    with caplog.at_level(logging.INFO, logger="agent.provider"):
        _chat(provider)
    lines = [r.message for r in caplog.records if "llm usage:" in r.message]
    assert len(lines) == 1
    assert "model=test-model" in lines[0]
    assert "finish=stop" in lines[0]
    assert "prompt=3" in lines[0] and "completion=4" in lines[0] and "total=7" in lines[0]


def test_no_usage_no_log(caplog):
    """legacy 流（无 usage）：不打 usage 日志行（零回归）。"""
    provider, _ = _make([_content_chunk("好")])
    with caplog.at_level(logging.INFO, logger="agent.provider"):
        _chat(provider)
    assert not [r for r in caplog.records if "llm usage:" in r.message]
