import asyncio
import logging
from collections.abc import Awaitable, Callable

from bus.events import DeltaMessage, InboundMessage, OutboundMessage

logger = logging.getLogger(__name__)


class MessageBus:
    """agent 与各 channel 之间的异步消息总线"""

    #: delta 队列上限：满即丢（照原限频丢帧精神，任何情况下不得因
    #: 无人消费 delta 而阻塞 turn 或无限膨胀）
    DELTA_QUEUE_MAXSIZE = 256

    def __init__(self) -> None:
        self._inbound: asyncio.Queue[InboundMessage] = asyncio.Queue()
        self._outbound: asyncio.Queue[OutboundMessage] = asyncio.Queue()
        self._subscribers: dict[str, list[Callable[[OutboundMessage], Awaitable[None]]]] = {}
        self._deltas: asyncio.Queue[DeltaMessage] = asyncio.Queue(
            maxsize=self.DELTA_QUEUE_MAXSIZE,
        )
        self._delta_subscribers: dict[
            str, list[Callable[[DeltaMessage], Awaitable[None]]]
        ] = {}
        self._running = False

    async def publish_inbound(self, msg: InboundMessage) -> None:
        """channel → agent"""
        await self._inbound.put(msg)

    async def consume_inbound(self) -> InboundMessage:
        """阻塞直到有消息可消费"""
        return await self._inbound.get()

    async def publish_outbound(self, msg: OutboundMessage) -> None:
        """agent → channel"""
        await self._outbound.put(msg)

    def subscribe_outbound(
        self,
        channel: str,
        callback: Callable[[OutboundMessage], Awaitable[None]],
    ) -> None:
        """订阅某 channel 的出站消息"""
        self._subscribers.setdefault(channel, []).append(callback)

    async def dispatch_outbound(self) -> None:
        """后台任务：将出站消息分发给对应 channel 的订阅者"""
        self._running = True
        while self._running:
            try:
                msg = await asyncio.wait_for(self._outbound.get(), timeout=1.0)
                for cb in self._subscribers.get(msg.channel, []):
                    try:
                        await cb(msg)
                    except Exception as e:
                        logger.error(f"分发消息到 {msg.channel} 出错: {e}")
            except asyncio.TimeoutError:
                continue

    async def publish_delta(self, channel: str, text: str, kind: str = "content") -> None:
        """agent → 渠道的流式分片。队列满即丢并记 debug（不阻塞 turn）。
        kind 透传（night15-cot）：content/thinking。"""
        delta = DeltaMessage(channel=channel, text=text, kind=kind)
        try:
            self._deltas.put_nowait(delta)
        except asyncio.QueueFull:
            logger.debug(f"delta 队列已满（{self._deltas.maxsize}），丢弃分片")

    def subscribe_delta(
        self,
        channel: str,
        callback: Callable[[DeltaMessage], Awaitable[None]],
    ) -> None:
        """订阅某 channel 的流式分片"""
        self._delta_subscribers.setdefault(channel, []).append(callback)

    async def dispatch_deltas(self) -> None:
        """后台泵：将流式分片分发给对应 channel 的订阅者（_running
        与出站泵共享，stop() 同时收停两者）。"""
        self._running = True
        while self._running:
            try:
                delta = await asyncio.wait_for(self._deltas.get(), timeout=0.05)
                for cb in self._delta_subscribers.get(delta.channel, []):
                    try:
                        await cb(delta)
                    except Exception as e:
                        logger.error(f"分发 delta 到 {delta.channel} 出错: {e}")
            except asyncio.TimeoutError:
                continue

    def stop(self) -> None:
        self._running = False

    @property
    def inbound_size(self) -> int:
        return self._inbound.qsize()

    @property
    def outbound_size(self) -> int:
        return self._outbound.qsize()
