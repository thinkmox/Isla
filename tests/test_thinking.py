"""night15-cot：CoT 捕获与展示（reasoning_content → thinking delta）。

全部离线：假 openai client 流 / 假流式 provider / 真 bus / TestClient ws。
关态（三键缺省）路径与既有套件逐字节零回归是隐含硬门。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent.config import Config, _validate
from agent.loop import AgentLoop
from agent.provider import LLMProvider
from agent.tools.registry import ToolRegistry
from bus.events import DeltaMessage
from bus.queue import MessageBus
from channels import qqbot as qqbot_module
from channels.qqbot import QQBotChannel

# ── provider 层假件 ───────────────────────────────────────────────


class _CaptureCompletions:
    """返回注入的假流并记录每次 create(**kwargs)。"""

    def __init__(self, stream) -> None:
        self.stream = stream
        self.kwargs: list[dict] = []

    async def create(self, **kwargs):
        self.kwargs.append(kwargs)
        return self.stream


class _FakeStream:
    """async for 兼容假流：chunks 为 delta SimpleNamespace 列表。"""

    def __init__(self, deltas) -> None:
        self._deltas = list(deltas)

    def __aiter__(self):
        self._it = iter(self._deltas)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration from None


def _delta(content=None, reasoning_content=None, reasoning=None) -> SimpleNamespace:
    """构造一个流式 delta；reasoning_content/reasoning 缺省不设该属性。"""
    fields = {"content": content, "tool_calls": None}
    if reasoning_content is not None:
        fields["reasoning_content"] = reasoning_content
    if reasoning is not None:
        fields["reasoning"] = reasoning
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(**fields))],
    )


def _provider_with_stream(deltas) -> tuple[LLMProvider, _CaptureCompletions]:
    completions = _CaptureCompletions(_FakeStream(deltas))
    provider = LLMProvider(
        api_key="k", client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
    )
    return provider, completions


def test_provider_on_thinking_pieces_and_accumulation():
    """reasoning_content 分片逐片回调 + LLMResponse.thinking 全文累积。"""
    provider, _cap = _provider_with_stream([
        _delta(reasoning_content="让我想"),
        _delta(reasoning_content="一下"),
        _delta(content="答案是"),
        _delta(content="42"),
    ])
    pieces: list[str] = []
    content_pieces: list[str] = []

    async def on_thinking(p):
        pieces.append(p)

    async def on_delta(c):
        content_pieces.append(c)

    async def flow():
        return await provider.chat(
            messages=[{"role": "user", "content": "q"}], tools=[],
            model="m", max_tokens=10,
            on_delta=on_delta, on_thinking=on_thinking,
        )

    resp = asyncio.run(flow())
    assert pieces == ["让我想", "一下"]  # 逐片回调
    assert "".join(content_pieces) == "答案是42"  # on_delta 正文语义零变化
    assert resp.content == "答案是42"
    assert resp.thinking == "让我想一下"  # 全文累积


def test_provider_reasoning_fallback_field():
    """无 reasoning_content 时回退 reasoning 字段（常规设计语义锚点）。"""
    provider, _cap = _provider_with_stream([_delta(reasoning="琢磨中"), _delta(content="好")])
    pieces: list[str] = []

    async def on_thinking(p):
        pieces.append(p)

    async def flow():
        return await provider.chat(
            messages=[{"role": "user", "content": "q"}], tools=[],
            model="m", max_tokens=10, on_thinking=on_thinking,
        )

    resp = asyncio.run(flow())
    assert pieces == ["琢磨中"]
    assert resp.thinking == "琢磨中"


def test_provider_no_reasoning_thinking_none():
    """无思考分片：零回调、thinking=None（普通模型路径）。"""
    provider, _cap = _provider_with_stream([_delta(content="正文")])
    pieces: list[str] = []

    async def on_thinking(p):
        pieces.append(p)

    async def flow():
        return await provider.chat(
            messages=[{"role": "user", "content": "q"}], tools=[],
            model="m", max_tokens=10, on_thinking=on_thinking,
        )

    resp = asyncio.run(flow())
    assert pieces == []
    assert resp.thinking is None


def test_provider_thinking_enabled_request_passthrough():
    """thinking_enabled=True 请求经 extra_body 附加 enable_thinking=True；
    False 不附加。（直接传 kwarg 会被 openai SDK 的 create() 签名拒绝
    ——2026-09-21 服务器实测 TypeError，故走 extra_body 通道。）"""
    provider, cap = _provider_with_stream([_delta(content="好")])

    async def flow(enabled):
        await provider.chat(
            messages=[{"role": "user", "content": "q"}], tools=[],
            model="m", max_tokens=10, thinking_enabled=enabled,
        )

    asyncio.run(flow(True))
    asyncio.run(flow(False))
    assert cap.kwargs[0].get("extra_body") == {"enable_thinking": True}
    assert "enable_thinking" not in cap.kwargs[0]
    assert "extra_body" not in cap.kwargs[1]


# ── bus 层 ────────────────────────────────────────────────────────


def test_delta_message_kind_default_content():
    """DeltaMessage kind 默认 content（既有构造点零回归）。"""
    assert DeltaMessage(channel="cli", text="x").kind == "content"


def test_publish_delta_kind_passthrough():
    """publish_delta kind 透传到 DeltaMessage。"""

    async def flow():
        bus = MessageBus()
        got: list[DeltaMessage] = []

        async def cb(delta):
            got.append(delta)

        bus.subscribe_delta("cli", cb)
        pump = asyncio.create_task(bus.dispatch_deltas())
        await asyncio.sleep(0.01)  # 泵先入循环（_running 覆盖教训）
        await bus.publish_delta("cli", "正文", kind="content")
        await bus.publish_delta("cli", "思考", kind="thinking")
        await asyncio.sleep(0.15)  # 泵 tick 0.05s，留出消费时间
        bus.stop()
        await asyncio.wait_for(pump, timeout=2.0)
        return got

    got = asyncio.run(flow())
    assert [(d.text, d.kind) for d in got] == [("正文", "content"), ("思考", "thinking")]


# ── loop 层 ───────────────────────────────────────────────────────


class _ProbeThinkProvider:
    """流式假 provider：记录收到的 chat kwargs；思考/正文分片回调。

    linger>0 时发完分片稍候——给 bus 泵留消费时间（手法同
    test_qqbot_preview 的流内 sleep）。"""

    streams_deltas = True

    def __init__(self, thinking=None, content=("回", "复"), linger=0.0) -> None:
        self._thinking = list(thinking or [])
        self._content = list(content)
        self._linger = linger
        self.kwargs_list: list[dict] = []

    async def chat(self, *, messages, tools, model, max_tokens, system, **kwargs):
        self.kwargs_list.append(kwargs)
        on_delta = kwargs.get("on_delta")
        on_thinking = kwargs.get("on_thinking")
        if on_thinking is not None:
            for p in self._thinking:
                await on_thinking(p)
        if on_delta is not None:
            for c in self._content:
                await on_delta(c)
        if self._linger:
            await asyncio.sleep(self._linger)
        return SimpleNamespace(tool_calls=None, content="".join(self._content))


def _inbound(programmatic=False):
    from bus.events import InboundMessage
    return InboundMessage(
        channel="cli", sender="u", chat_id="c", content="你好",
        metadata={"programmatic": True} if programmatic else {},
    )


def _drain(bus) -> list[DeltaMessage]:
    """确定性排空 bus 内部 delta 队列（不经泵，无时序抖动）。"""
    out = []
    while not bus._deltas.empty():
        out.append(bus._deltas.get_nowait())
    return out


def _run_loop(provider, show_thinking=False, thinking_enabled=False,
              programmatic=False):
    """跑一轮 handle_message，返回 (reply, 收到的 bus delta 列表)。"""

    async def flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         show_thinking=show_thinking,
                         thinking_enabled=thinking_enabled)
        reply = await loop.handle_message(_inbound(programmatic=programmatic))
        return reply, _drain(bus)

    return asyncio.run(flow())


def test_loop_default_off_no_thinking_kwargs_no_deltas():
    """默认关：provider 不收到思考 kwargs，bus 无 thinking 分片。"""
    provider = _ProbeThinkProvider(thinking=[" secretly"])
    _reply, deltas = _run_loop(provider)
    kwargs = provider.kwargs_list[0]
    assert "on_thinking" not in kwargs
    assert "thinking_enabled" not in kwargs
    assert [(d.text, d.kind) for d in deltas] == [("回", "content"), ("复", "content")]


def test_loop_show_thinking_dispatches_kind_thinking():
    """show_thinking 开：思考分片经 bus 分发 kind=thinking，正文帧原样。"""
    provider = _ProbeThinkProvider(thinking=["思", "考"])
    _reply, deltas = _run_loop(provider, show_thinking=True)
    kinds = [(d.text, d.kind) for d in deltas]
    assert ("思", "thinking") in kinds and ("考", "thinking") in kinds
    assert ("回", "content") in kinds and ("复", "content") in kinds
    assert "on_thinking" in provider.kwargs_list[0]
    assert "thinking_enabled" not in provider.kwargs_list[0]


def test_loop_programmatic_thinking_never_outbound():
    """programmatic 回合：思考只 debug 不出站（bus 无 thinking 分片）。"""
    provider = _ProbeThinkProvider(thinking=["偷偷想"])
    _reply, deltas = _run_loop(provider, show_thinking=True, programmatic=True)
    assert all(d.kind != "thinking" for d in deltas)
    assert any(d.kind == "content" for d in deltas)


def test_loop_thinking_enabled_passes_request_flag():
    """thinking_enabled 开：provider 收到 thinking_enabled=True 与回调。"""
    provider = _ProbeThinkProvider()
    _run_loop(provider, thinking_enabled=True)
    kwargs = provider.kwargs_list[0]
    assert kwargs.get("thinking_enabled") is True
    assert "on_thinking" in kwargs


# ── 渠道层 ────────────────────────────────────────────────────────


class _FakeApi:
    def __init__(self) -> None:
        self.streams: list[dict] = []
        self.sent: list[dict] = []

    async def send_c2c_message(self, openid, content, msg_seq, msg_id=None):
        self.sent.append({"content": content})
        return {"id": "M"}

    async def send_input_notify(self, openid, msg_id, msg_seq):
        return {}

    async def send_stream_message(self, openid, content, msg_seq, msg_id,
                                  index, is_final, stream_msg_id=None):
        self.streams.append({"content": content, "is_final": is_final})
        return {"id": f"S{len(self.streams)}"}

    async def delete_message(self, openid, message_id):
        return {}


def test_qqbot_out_of_turn_thinking_ignored():
    """回合外（无被动窗口）：thinking 帧不产生 preview 状态与帧。"""

    async def flow():
        bus = MessageBus()
        api = _FakeApi()
        channel = QQBotChannel(bus=bus, api=api, stream_preview=True)
        thinking = DeltaMessage(channel="qqbot", text="思考片段", kind="thinking")
        await channel._on_delta(thinking)
        late = DeltaMessage(channel="qqbot", text="正文片段")
        await channel._on_delta(late)
        return api.streams, channel._live

    streams, live = asyncio.run(flow())
    assert streams == []
    assert live is None


def test_qqbot_thinking_preview_then_clean_final():
    """开态整轮（owner 2026-09-21 指示开启）：思考阶段预览帧带 💭 标
    记与思考片段；终帧为纯正文全文（思考不进正式消息）。"""
    provider = _ProbeThinkProvider(
        thinking=["需" * 130, "考" * 130], content=["A" * 130, "B" * 5],
        linger=0.3,
    )

    async def flow():
        bus = MessageBus()
        api = _FakeApi()
        channel = QQBotChannel(bus=bus, api=api, stream_preview=True)
        agent_loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                               show_thinking=True)
        old_interval = qqbot_module._LIVE_STREAM_MIN_INTERVAL_S
        qqbot_module._LIVE_STREAM_MIN_INTERVAL_S = 0.0
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
            asyncio.create_task(bus.dispatch_deltas()),
        ]
        try:
            await channel.handle_dispatch("C2C_MESSAGE_CREATE", {
                "id": "MSG1", "author": {"user_openid": "O1"}, "content": "写一段",
            })
        finally:
            qqbot_module._LIVE_STREAM_MIN_INTERVAL_S = old_interval
            agent_loop.stop()
            bus.stop()
            await asyncio.gather(*tasks, return_exceptions=True)
        return api

    api = asyncio.run(flow())
    assert api.streams, "应有 preview 帧"
    final = api.streams[-1]
    assert final["is_final"] is True
    assert final["content"] == "A" * 130 + "B" * 5  # 终帧纯正文全文
    # 思考阶段至少出现过一帧 💭 预览（260 字思考 > 120 字节流阈值）
    think_frames = [f for f in api.streams[:-1] if f["content"].startswith("💭")]
    assert think_frames, "思考阶段应有 💭 预览帧"
    assert any("需" in f["content"] for f in think_frames)


def test_qqbot_thinking_preview_truncated():
    """思考超长：预览帧展示尾部截断（不超过 前缀+上限 的量级）。"""
    provider = _ProbeThinkProvider(
        thinking=["x" * 300, "y" * 300, "z" * 300], content=["A" * 130],
        linger=0.3,
    )

    async def flow():
        bus = MessageBus()
        api = _FakeApi()
        channel = QQBotChannel(bus=bus, api=api, stream_preview=True)
        agent_loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                               show_thinking=True)
        old_interval = qqbot_module._LIVE_STREAM_MIN_INTERVAL_S
        qqbot_module._LIVE_STREAM_MIN_INTERVAL_S = 0.0
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
            asyncio.create_task(bus.dispatch_deltas()),
        ]
        try:
            await channel.handle_dispatch("C2C_MESSAGE_CREATE", {
                "id": "MSG1", "author": {"user_openid": "O1"}, "content": "想",
            })
        finally:
            qqbot_module._LIVE_STREAM_MIN_INTERVAL_S = old_interval
            agent_loop.stop()
            bus.stop()
            await asyncio.gather(*tasks, return_exceptions=True)
        return api

    api = asyncio.run(flow())
    think_frames = [f for f in api.streams if f["content"].startswith("💭")]
    assert think_frames
    cap = len(qqbot_module._LIVE_THINK_PREFIX) + qqbot_module._LIVE_THINK_MAX_CHARS
    for frame in think_frames:
        assert len(frame["content"]) <= cap


def test_web_delta_payload_has_kind(tmp_path):
    """web ws delta payload 携带 kind 字段（正文帧 kind=content）。"""
    import sqlite3

    from channels.web import create_app
    from fastapi.testclient import TestClient

    class _WebStreamProvider:
        streams_deltas = True

        async def chat(self, *, messages, tools, model, max_tokens, system,
                       on_delta=None):
            for chunk in ("你", "好"):
                if on_delta is not None:
                    await on_delta(chunk)
            return SimpleNamespace(tool_calls=None, content="你好")

    store_path = tmp_path / "isla.db"
    from agent.session_store import SessionStore
    store = SessionStore(store_path)
    store._conn.close()
    store._conn = sqlite3.connect(str(store_path), check_same_thread=False)
    agent_loop = AgentLoop(bus=MessageBus(), provider=_WebStreamProvider(),
                           tools=ToolRegistry(), session_store=store)
    app = create_app(agent_loop, inbox=None, sharded=False, delta_bytes=8,
                     stream_deltas=True)
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text("在吗")
        frames = []
        while True:
            frame = ws.receive_json()
            frames.append(frame)
            if frame["type"] != "delta":
                break
    deltas = [f for f in frames if f["type"] == "delta"]
    assert deltas and all(d["kind"] == "content" for d in deltas)


# ── config 两键 ───────────────────────────────────────────────────


def test_config_thinking_keys_validation():
    """两键非 bool 报错且消息含键名。"""
    for key in ("thinking_enabled", "show_thinking"):
        with pytest.raises(ValueError) as ei:
            _validate({"provider": "qwen", "model": "m", key: "yes"})
        assert f"config.{key}" in str(ei.value)


def test_config_thinking_keys_default_false(tmp_path):
    """缺省两键均为 False。"""
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        '{"provider": "qwen", "model": "m", "api_key": "k"}',
        encoding="utf-8",
    )
    cfg = Config.load(cfg_path)
    assert cfg.thinking_enabled is False
    assert cfg.show_thinking is False


def test_config_example_json_contains_disabled_keys():
    """config.example.json 含两键且均为 false，JSON 合法。"""
    import json
    data = json.load(open("config.example.json", encoding="utf-8"))
    assert data["thinking_enabled"] is False
    assert data["show_thinking"] is False
