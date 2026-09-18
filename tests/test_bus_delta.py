"""opt9-bus-delta：bus delta 通道 + provider on_delta 开口 + loop 接线。

全部离线：Fake 流式/非流式 provider 注入，不发真实请求。
"""
import asyncio
from types import SimpleNamespace

from bus.events import DeltaMessage, InboundMessage
from bus.queue import MessageBus
from agent.loop import AgentLoop
from agent.tools.registry import ToolRegistry


def _inbound(content="你好", channel="cli", chat_id="default"):
    return InboundMessage(channel=channel, sender="user", chat_id=chat_id,
                          content=content)


class FakeStreamingProvider:
    """流式 provider：逐块回调 on_delta 后返回全文。"""

    streams_deltas = True

    def __init__(self, chunks=None):
        self.chunks = chunks if chunks is not None else ["你", "好", "呀"]
        self.calls = 0

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   on_delta=None):
        self.calls += 1
        for chunk in self.chunks:
            if on_delta is not None:
                await on_delta(chunk)
        return SimpleNamespace(tool_calls=None, content="".join(self.chunks))


class FakePlainProvider:
    """既有非流式 FakeProvider 同款：签名里没有 on_delta。"""

    async def chat(self, *, messages, tools, model, max_tokens, system):
        return SimpleNamespace(tool_calls=None, content="还好")


# ── DeltaMessage 形状 ─────────────────────────────────────────────

def test_delta_message_shape():
    d = DeltaMessage(channel="telegram", text="你")
    assert d.channel == "telegram" and d.text == "你"


# ── publish_delta：满队列丢弃不阻塞 ───────────────────────────────

def test_publish_delta_full_queue_drops_without_blocking():
    bus = MessageBus()
    for i in range(MessageBus.DELTA_QUEUE_MAXSIZE):
        asyncio.run(bus.publish_delta("telegram", f"m{i}"))
    assert bus._deltas.qsize() == MessageBus.DELTA_QUEUE_MAXSIZE

    async def overflow():
        # 队列已满：再发若干条，应丢弃且不阻塞、不抛
        for i in range(3):
            await asyncio.wait_for(bus.publish_delta("telegram", f"x{i}"), timeout=1.0)
        await asyncio.wait_for(bus.publish_delta("telegram", "溢出"), timeout=1.0)

    asyncio.run(overflow())
    assert bus._deltas.qsize() == MessageBus.DELTA_QUEUE_MAXSIZE


# ── subscribe_delta + dispatch_deltas 泵 ──────────────────────────

def test_dispatch_deltas_delivers_to_subscribers():
    got_a, got_b = [], []

    async def cb_a(delta):
        got_a.append(delta.text)

    async def cb_b(delta):
        got_b.append(delta.text)

    async def flow():
        bus = MessageBus()
        bus.subscribe_delta("telegram", cb_a)
        bus.subscribe_delta("telegram", cb_b)
        # 只发给订阅渠道
        bus.subscribe_delta("qq", cb_a)

        async def boom(delta):
            raise RuntimeError("订阅者异常")

        bus.subscribe_delta("telegram", boom)  # 异常订阅者不得炸泵

        pump = asyncio.create_task(bus.dispatch_deltas())
        await asyncio.sleep(0.01)  # 让泵先进入循环（_running 覆盖教训）
        await bus.publish_delta("telegram", "你")
        await bus.publish_delta("telegram", "好")
        await bus.publish_delta("cli", "不转发")  # 无订阅者
        await asyncio.sleep(0.15)  # 泵 tick 0.05s，留出消费时间
        bus.stop()
        await asyncio.wait_for(pump, timeout=2.0)

    asyncio.run(flow())
    assert got_a == ["你", "好"]
    assert got_b == ["你", "好"]


def test_pump_start_stop_lifecycle():
    async def flow():
        bus = MessageBus()
        got = []

        async def cb(delta):
            got.append(delta)

        bus.subscribe_delta("cli", cb)
        pump = asyncio.create_task(bus.dispatch_deltas())
        await asyncio.sleep(0.01)  # 先让出调度槽再 stop，否则 _running 被覆盖
        bus.stop()
        await asyncio.wait_for(pump, timeout=2.0)
        assert bus._running is False

    asyncio.run(flow())


def test_stop_stops_both_pumps_shared_flag():
    async def flow():
        bus = MessageBus()
        out_pump = asyncio.create_task(bus.dispatch_outbound())
        delta_pump = asyncio.create_task(bus.dispatch_deltas())
        await asyncio.sleep(0.01)
        bus.stop()
        await asyncio.wait_for(out_pump, timeout=2.0)
        await asyncio.wait_for(delta_pump, timeout=2.0)

    asyncio.run(flow())


# ── loop 接线：流式 provider 经 bus 收分片 ────────────────────────

def test_loop_streaming_publishes_deltas_via_bus_and_final_unchanged():
    async def flow():
        bus = MessageBus()
        provider = FakeStreamingProvider(["今", "天", "天", "气", "好"])
        got = []

        async def cb(delta):
            got.append(delta.text)

        bus.subscribe_delta("cli", cb)
        agent_loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        pump = asyncio.create_task(bus.dispatch_deltas())
        await asyncio.sleep(0.01)  # 让泵先进入循环（_running 覆盖教训）
        reply = await agent_loop.handle_message(_inbound())
        await asyncio.sleep(0.15)  # 留出泵消费时间
        bus.stop()
        await asyncio.wait_for(pump, timeout=2.0)

        # 终态 OutboundMessage 照旧（全文、结构不变）
        assert reply.channel == "cli"
        assert reply.role == "assistant"
        assert reply.text == "今天天气好"
        # 分片经 bus 按序到达，拼接等于全文
        assert "".join(got) == "今天天气好"
        assert provider.calls == 1

    asyncio.run(flow())


def test_loop_direct_on_delta_bypasses_bus():
    async def flow():
        bus = MessageBus()
        got_bus = []

        async def cb(delta):
            got_bus.append(delta.text)

        bus.subscribe_delta("cli", cb)
        agent_loop = AgentLoop(bus=bus, provider=FakeStreamingProvider(), tools=ToolRegistry())
        direct = []

        async def on_delta(text):
            direct.append(text)

        reply = await agent_loop.handle_message(_inbound(), on_delta=on_delta)

        assert reply.text == "你好呀"
        assert direct == ["你", "好", "呀"]
        assert got_bus == []  # 直传时 bus 无 delta

    asyncio.run(flow())


def test_loop_non_streaming_provider_gets_no_kwarg_and_no_delta():
    async def flow():
        bus = MessageBus()
        got_bus = []

        async def cb(delta):
            got_bus.append(delta.text)

        bus.subscribe_delta("cli", cb)
        provider = FakePlainProvider()
        agent_loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        reply = await agent_loop.handle_message(_inbound())

        # FakePlainProvider.chat 不接受 on_delta kwarg：
        # 若 loop 误传会 TypeError，能走到这里即证明未传
        assert reply.text == "还好"
        assert got_bus == []

    asyncio.run(flow())
