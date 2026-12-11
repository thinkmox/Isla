"""night15 收尾场景硬门：感知与可观测四件（loopguard/CoT/vision/
citation）+ 三键缺省零回归 + night13/14 语义抽样 + 契约 v1.1 不变。

全离线（假 bus/provider/api、tmp db、monkeypatch 下载、fixture 事件）。
子断言编号对应 step instruction (a)-(h)。
"""
from __future__ import annotations

import asyncio
import inspect
import json
import time
from pathlib import Path
from types import SimpleNamespace

import main as main_module
import agent.multimodal as multimodal_module
from agent.config import Config
from agent.eventmail import EventMailStore
from agent.loop import AgentLoop
from agent.memory.engine import MemoryEngine
from agent.memory.model import MemoryConfig
from agent.memory.store import MemoryStore
from agent.multimodal import build_user_content
from agent.plugins.base import Plugin
from agent.plugins.builtin.scheduler_plugin import SchedulerPlugin
from agent.plugins.builtin.wake_plugin import WakePlugin
from agent.proactive_governance import ProactiveGovernance
from agent.tools.base import Tool
from agent.tools.registry import ToolRegistry
from agent.wake import WakeState
from bus.events import DeltaMessage, InboundMessage
from bus.queue import MessageBus
from channels.qqbot import QQBotChannel
from conftest import ensure_event_loop

REPO = Path(__file__).resolve().parents[1]
TARGET = "qqbot:c2c:owner"


def _local_epoch(spec: str) -> float:
    return time.mktime(time.strptime(spec, "%Y-%m-%d %H:%M:%S"))


BASE = _local_epoch("2026-09-21 12:00:00")


class FakeBus:
    def __init__(self) -> None:
        self.outbound: list = []
        self.inbound: list = []

    async def publish_outbound(self, msg) -> None:
        self.outbound.append(msg)

    async def publish_inbound(self, msg) -> None:
        self.inbound.append(msg)

    def stop(self) -> None:
        pass


class ScriptedProvider:
    streams_deltas = False

    def __init__(self, content="好的") -> None:
        self.content = content
        self.messages: list[list[dict]] = []

    async def chat(self, *, messages, tools, model, max_tokens, system, **kwargs):
        self.messages.append([dict(m) for m in messages])
        return SimpleNamespace(tool_calls=None, content=self.content)


def _ctx(bus) -> PluginContext:
    return PluginContext(bus=bus, provider=object(), model="m", max_tokens=1)


from agent.plugins.base import PluginContext  # noqa: E402


# ── (a) loopguard：同参熔断与不误伤抽样 ──────────────────────────


class CountingTool(Tool):
    """记录 execute 次数的假工具。"""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def name(self) -> str:
        return "noop"

    @property
    def description(self) -> str:
        return "计数"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs) -> str:
        self.calls += 1
        return f"ok#{self.calls}"


class ToolScriptProvider:
    streams_deltas = False

    def __init__(self, script) -> None:
        self.script = list(script)
        self.calls = 0

    async def chat(self, *, messages, tools, model, max_tokens, system, **kwargs):
        self.calls += 1
        step = self.script[self.calls - 1]
        if step is None:
            return SimpleNamespace(tool_calls=None, content="收尾")
        tc = SimpleNamespace(id=f"t{self.calls}", name="noop", arguments=step)
        return SimpleNamespace(tool_calls=[tc], content="")


def _scenario_msg(content="刷"):
    return InboundMessage(channel="cli", sender="u", chat_id="c", content=content)


def test_a_loopguard_trips_same_args_only():
    tool = CountingTool()
    registry = ToolRegistry()
    registry.register(tool)
    provider = ToolScriptProvider([{"q": 1}, {"q": 1}, {"q": 1}, None])

    async def flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=provider, tools=registry)
        reply = await loop.handle_message(_scenario_msg())
        loop.stop()
        return reply

    reply = asyncio.run(flow())
    assert tool.calls == 2  # 第 3 次同参被熔断
    assert reply.text == "收尾"

    # 不同参数不误伤：三连不同参数全部执行
    tool2 = CountingTool()
    registry2 = ToolRegistry()
    registry2.register(tool2)
    provider2 = ToolScriptProvider([{"q": 1}, {"q": 2}, {"q": 3}, None])

    async def flow2():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=provider2, tools=registry2)
        reply = await loop.handle_message(_scenario_msg())
        loop.stop()
        return reply

    reply2 = asyncio.run(flow2())
    assert tool2.calls == 3
    assert reply2.text == "收尾"


# ── (b) CoT 两态 ─────────────────────────────────────────────────


class ThinkProbeProvider:
    streams_deltas = True

    def __init__(self) -> None:
        self.kwargs_list: list[dict] = []

    async def chat(self, *, messages, tools, model, max_tokens, system, **kwargs):
        self.kwargs_list.append(kwargs)
        on_thinking = kwargs.get("on_thinking")
        on_delta = kwargs.get("on_delta")
        if on_thinking is not None:
            await on_thinking("暗中思考")
        if on_delta is not None:
            await on_delta("正文")
        return SimpleNamespace(tool_calls=None, content="正文")


def _drain(bus) -> list[DeltaMessage]:
    out = []
    while not bus._deltas.empty():
        out.append(bus._deltas.get_nowait())
    return out


def test_b_thinking_default_off_and_on_states():
    # 默认关：零思考 kwargs、零 thinking 分片（三键缺省零回归）
    provider = ThinkProbeProvider()

    async def off_flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        await loop.handle_message(_scenario_msg("在吗"))
        loop.stop()
        return _drain(bus)

    deltas = asyncio.run(off_flow())
    assert "on_thinking" not in provider.kwargs_list[0]
    assert "thinking_enabled" not in provider.kwargs_list[0]
    assert all(d.kind != "thinking" for d in deltas)

    # 开态：thinking 帧经 bus 分发 kind=thinking，且 qqbot preview 跳过
    provider_on = ThinkProbeProvider()

    async def on_flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=provider_on, tools=ToolRegistry(),
                         show_thinking=True)
        await loop.handle_message(_scenario_msg("在吗"))
        loop.stop()
        return _drain(bus)

    deltas_on = asyncio.run(on_flow())
    assert any(
        d.kind == "thinking" and d.text == "暗中思考" for d in deltas_on)

    async def skip_flow():
        bus = MessageBus()
        channel = QQBotChannel(bus=bus, api=SimpleNamespace(), stream_preview=True)
        thinking = DeltaMessage(channel="qqbot", text="暗中思考", kind="thinking")
        await channel._on_delta(thinking)
        return channel._live

    assert asyncio.run(skip_flow()) is None  # 思考帧不产生 preview 状态


# ── (c) citation 全链 ────────────────────────────────────────────


class KeywordEmbedder:
    DIM = 4

    def embed(self, text: str) -> tuple[float, ...]:
        if "苹果" in text:
            return (1.0, 0.0, 0.0, 0.0)
        return (0.0, 0.0, 1.0, 0.0)

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        return [self.embed(t) for t in texts]


def test_c_citation_full_chain(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    engine = MemoryEngine(store, KeywordEmbedder(), MemoryConfig())
    engine.commit_turn("cli", "苹果很甜", "好的",
                       started_at="2026-09-01T10:00:00+08:00")
    provider = ScriptedProvider(content="我记得 <mem:0> 苹果的事")

    async def flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         memory=engine)
        await loop.handle_message(_scenario_msg("苹果甜吗"))
        loop.stop()

    asyncio.run(flow())
    events = store.list_recent(100)
    recall_nodes = {e["node_id"] for e in events if e["event"] == "recall"}
    cited_nodes = {e["node_id"] for e in events if e["event"] == "cited"}
    assert 0 in recall_nodes  # 召回曝光已记录
    assert 0 in cited_nodes  # 回复标注已记录
    assert store.count_by_node().get(0) == 1  # 审计查询命中


# ── (d) vision 内核两态 ──────────────────────────────────────────


def test_d_vision_kernel_assemble_and_degrade():
    def fake_download(url):
        return b"\x89PNG", "image/png"

    out = build_user_content("看", ["https://e/a.png"], multimodal=True,
                             download=fake_download)
    assert isinstance(out, list) and out[0]["type"] == "image_url"
    assert out[-1] == {"type": "text", "text": "看"}

    def broken_download(url):
        return None

    degraded = build_user_content("看", ["https://e/a.png"], multimodal=True,
                                  download=broken_download)
    assert isinstance(degraded, str) and "下载失败" in degraded


# ── (e) qqbot 图文全链（视觉块已启用）───────────────────────────


def test_e_qqbot_attachment_full_chain(monkeypatch):
    monkeypatch.setattr(
        multimodal_module, "_download_with_urllib",
        lambda url: (b"\x89PNG", "image/png"))

    async def flow():
        bus = MessageBus()
        api_calls: list[dict] = []

        class FakeApi:
            async def send_c2c_message(self, openid, content, msg_seq, msg_id=None):
                api_calls.append({"content": content})
                return {"id": "M"}

            async def send_input_notify(self, openid, msg_id, msg_seq):
                return {}

        provider = ScriptedProvider(content="看到了")
        channel = QQBotChannel(bus=bus, api=FakeApi(), stream_preview=False)
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         vision_enabled=True)
        tasks = [asyncio.create_task(loop.run()),
                 asyncio.create_task(bus.dispatch_outbound())]
        try:
            await asyncio.wait_for(channel.handle_dispatch(
                "C2C_MESSAGE_CREATE",
                {"id": "M1", "author": {"user_openid": "O1"}, "content": "",
                 "attachments": [
                     {"content_type": "image/png",
                      "url": "https://cdn.example/a.png"}]}), 10)
        finally:
            loop.stop()
            bus.stop()
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return provider

    provider = asyncio.run(flow())
    user_msg = provider.messages[0][-1]
    assert isinstance(user_msg["content"], list)
    assert any(p.get("type") == "image_url" for p in user_msg["content"])
    assert user_msg["content"][-1]["text"] == "[图片]"


# ── (f) 三键缺省 build_agent 零回归 ──────────────────────────────


def test_f_build_agent_default_keys_absent(tmp_path, monkeypatch):
    ensure_event_loop()
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({
        "provider": "qwen", "model": "qwen-max", "api_key": "k",
        "db_path": str(tmp_path / "isla.db"),
    }), encoding="utf-8")
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    loop, bus = main_module.build_agent(str(cfg))
    # 三键缺省 = 全关
    assert loop._thinking_enabled is False
    assert loop._show_thinking is False
    assert loop._vision_enabled is False
    # 装配面原样：无 scheduler/wake（保守关），内置件在册
    names = [p.name for p in loop._plugins.plugins]
    assert "scheduler" not in names and "wake" not in names
    assert "compaction" in names and "consolidation" in names
    # Config 三键默认 False
    config = Config.load(cfg)
    assert config.thinking_enabled is False
    assert config.show_thinking is False
    assert config.vision_enabled is False
    loop.stop()
    bus.stop()


# ── (g) night13/night14 语义抽样 ─────────────────────────────────


def _item(title):
    return {"title": title, "url": f"https://example.com/{title}",
            "summary": "摘要"}


def test_g_scheduler_and_wake_semantics_sampled(tmp_path):
    ensure_event_loop()
    # wake tick：攒满 3 条 25h 龄中性条目 → 过阈开口一次，再 tick 沉默
    mail = EventMailStore(tmp_path / "eventmail.db")
    for i in range(3):
        mail.submit_content("weekly", f"b{i}", [_item(f"文章{i}")],
                            now=BASE - 25 * 3600)
    state = WakeState(tmp_path / "wake.db")
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                              clock=lambda: BASE)
    wake = WakePlugin(targets=[TARGET], governance=gov, wake_state=state,
                      eventmail=mail, clock=lambda: BASE)
    wake.initialize(_ctx(FakeBus()))
    assert asyncio.run(wake.tick(BASE)) == 1       # night14：过阈开口
    assert asyncio.run(wake.tick(BASE + 300)) == 0  # 冷却内沉默

    # night13：scheduler 到期任务在共享冷却内被 defer（不丢不重发）
    scheduler = SchedulerPlugin(
        targets=[TARGET], cooldown_seconds=3600,
        db_path=str(tmp_path / "schedules.db"), clock=lambda: BASE,
        governance=gov)
    scheduler.initialize(_ctx(FakeBus()))
    scheduler.create_job(
        name="到期活", trigger="at", payload="任务内容", channel="qqbot",
        chat_id="c2c:owner",
        at_time=time.strftime("%Y-%m-%dT%H:%M:%S",
                              time.localtime(BASE + 60)),
        now=BASE)
    assert scheduler.governance is wake.governance  # 共享治理实例
    assert asyncio.run(scheduler.tick(BASE + 60)) == 0
    job = scheduler.store.list_jobs()[0]
    assert job["last_status"] == "deferred"
    assert job["next_fire"] == BASE + 3600


# ── (h) 契约 v1.1 不变 ───────────────────────────────────────────


def test_h_plugin_contract_v1_1_unchanged():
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
    # night15 四件零新工具零新钩子：本轮触碰的插件不贡献工具
    from agent.plugins.builtin.memory_plugin import MemoryPlugin
    memory_plugin = MemoryPlugin(engine=SimpleNamespace())
    assert memory_plugin.contribute_tools() == []
    assert memory_plugin.contribute_prompt_blocks() == []
    assert memory_plugin.rewrites_history is False
