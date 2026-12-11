"""night16 收尾场景硬门（全离线）。

(a) e2e usage：真 LLMProvider + 假 client（正文 chunk + 空 choices
    usage chunk + finish_reason）经 AgentLoop.handle_message——请求
    extra_body 含 stream_options、usage/finish_reason 捕获生效、
    "llm usage:" 日志行；
(b) golden 评测集套件内全绿（evalset.build_engine + run_eval）；
(c) memory_eval CLI fake 模式 + memory_audit hitrate 离线 JSON；
(d) 契约 v1.1 inspect 不变（冻结期望集合比对，本轮零新钩子零新工具）；
(e) 零回归抽样——无 usage 属性且 thinking 关的假流请求 kwargs 仅新
    增 extra_body.stream_options 一键，其余逐字节等价。

真实语义测量（memory_eval --embedder real）触网，不进 pytest——
归 owner 手动执行（全离线纪律，PLAN-night16 第 0.1 条）。
"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
from types import SimpleNamespace

from agent.loop import AgentLoop
from agent.memory import evalset
from agent.memory.store import MemoryStore
from agent.plugins.base import Plugin
from agent.provider import LLMProvider
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus
from tools import memory_audit, memory_eval

# ── 假件构造（provider 层）────────────────────────────────────────


class _CaptureCompletions:
    def __init__(self, stream) -> None:
        self.stream = stream
        self.kwargs: list[dict] = []

    async def create(self, **kwargs):
        self.kwargs.append(kwargs)
        return self.stream


class _FakeStream:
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


def _content_chunk(text, finish_reason=None):
    ns = SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=None))
    if finish_reason is not None:
        ns.finish_reason = finish_reason
    return SimpleNamespace(choices=[ns], usage=None)


def _usage_chunk(prompt=10, completion=5, total=15):
    return SimpleNamespace(
        choices=[],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total),
    )


def _provider_with(chunks) -> tuple[LLMProvider, _CaptureCompletions]:
    completions = _CaptureCompletions(_FakeStream(chunks))
    provider = LLMProvider(
        api_key="k", client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
    )
    return provider, completions


# ── (a) e2e usage ────────────────────────────────────────────────


def test_a_e2e_usage_capture_through_loop(caplog):
    """真 provider + 假 client 经 AgentLoop.handle_message：capture 生效。"""
    provider, completions = _provider_with([
        _content_chunk("答案是"),
        _content_chunk("42", finish_reason="stop"),
        _usage_chunk(prompt=10, completion=5, total=15),
    ])

    async def flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        return await loop.handle_message(InboundMessage(
            channel="cli", sender="u", chat_id="c", content="讲个答案",
        ))

    with caplog.at_level(logging.INFO, logger="agent.provider"):
        reply = asyncio.run(flow())
    assert reply.text == "答案是42"
    # 请求侧：usage 恒请求进 extra_body（usage 恒请求 = wire 参数新增）
    kwargs = completions.kwargs[0]
    assert kwargs["extra_body"] == {"stream_options": {"include_usage": True}}
    # 捕获面：统一日志行（主对话路径实证；compaction/consolidation
    # 同经 provider.chat，见 tests/test_usage_capture.py）
    lines = [r.message for r in caplog.records if "llm usage:" in r.message]
    assert len(lines) == 1
    assert "finish=stop" in lines[0] and "total=15" in lines[0]


# ── (b) golden 评测套件内全绿 ────────────────────────────────────


def test_b_golden_eval_green_in_suite(tmp_path):
    store = MemoryStore(tmp_path / "eval.db")
    engine = evalset.build_engine(store)
    result = evalset.run_eval(engine)
    assert result["hit_at_1"] == 1.0
    assert result["hit_at_3"] == 1.0
    assert result["mean_rank"] <= 2.0


# ── (c) eval CLI fake 模式 + hitrate 离线 JSON ───────────────────


def test_c_eval_cli_fake_and_hitrate(tmp_path, capsys):
    db = tmp_path / "eval.db"
    MemoryStore(db).close()

    rc = memory_eval.main(["--db", str(db), "--embedder", "fake"])
    assert rc == 0
    out = json_loads_last(capsys)
    assert out["hit_at_3"] == 1.0 and out["mean_rank"] <= 2.0
    assert out["meta"]["mode"] == "fake" and out["meta"]["db"] == str(db)

    # hitrate：构造 recall/cited 事件后转化率可观测
    store = MemoryStore(db)
    store.record_usage("recall", 1)
    store.record_usage("recall", 2)
    store.record_usage("cited", 1)
    store.close()
    rc = memory_audit.main(["--db", str(db), "hitrate"])
    assert rc == 0
    out = json_loads_last(capsys)
    assert out["recall_nodes"] == 2 and out["cited_nodes"] == 1
    assert out["conversion_rate"] == 0.5
    assert out["zero_cited_nodes"] == 1


def json_loads_last(capsys) -> dict:
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


# ── (d) 契约 v1.1 不变 ───────────────────────────────────────────


def test_d_plugin_contract_v1_1_unchanged():
    expected = {
        "name",
        "initialize", "start", "terminate",
        "before_turn", "transform_history", "after_turn", "post_turn",
        "on_inbound", "before_tool_call", "after_tool_call",
        "before_outbound", "on_delivery_receipt",
        "on_error", "on_restore",
        "on_session_evicted",
        "contribute_tools",
        "contribute_prompt_blocks",
        "rewrites_history",
    }
    public = {n for n, _ in inspect.getmembers(Plugin)
              if not n.startswith("_")}
    assert public == expected, f"契约漂移: {public ^ expected}"
    assert inspect.iscoroutinefunction(Plugin.start)
    # night16 三件（usage 面/golden 评测/测量 CLI）零新钩子零新工具：
    # 本轮不触碰插件面，MemoryPlugin 工具贡献仍为空
    from agent.plugins.builtin.memory_plugin import MemoryPlugin
    memory_plugin = MemoryPlugin(engine=SimpleNamespace())
    assert memory_plugin.contribute_tools() == []
    assert memory_plugin.contribute_prompt_blocks() == []
    assert memory_plugin.rewrites_history is False


# ── (e) 零回归抽样 ───────────────────────────────────────────────


def test_e_zero_regression_kwargs_exact():
    """无 usage 属性且 thinking 关的假流：请求 kwargs 仅新增
    extra_body.stream_options 一键，其余逐字节等价（night15 关态路径）。"""
    legacy = SimpleNamespace(
        choices=[SimpleNamespace(
            delta=SimpleNamespace(content="好的", tool_calls=None),
        )],
    )
    provider, completions = _provider_with([legacy])

    async def flow():
        return await provider.chat(
            messages=[{"role": "user", "content": "q"}], tools=[],
            model="test-model", max_tokens=10,
        )

    resp = asyncio.run(flow())
    assert resp.content == "好的"
    assert resp.usage is None and resp.finish_reason is None
    # 逐字节等价：唯一差异 = extra_body.stream_options（sanctioned 新增）
    assert completions.kwargs[0] == {
        "model": "test-model",
        "max_tokens": 10,
        "messages": [{"role": "user", "content": "q"}],
        "extra_body": {"stream_options": {"include_usage": True}},
        "stream": True,
    }
