from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from agent.expression_delivery import (
    STATUS_DELIVERED,
    STATUS_DELIVERY_FAILED,
    STATUS_GENERATED,
    STATUS_GENERATION_FAILED,
)
from agent.outbound import OutboundMessage
from bus.events import DeltaMessage, InboundMessage

logger = logging.getLogger(__name__)


class MessageBus:
    """agent 与各 channel 之间的异步消息总线"""

    #: delta 队列上限：满即丢（照原限频丢帧精神，任何情况下不得因
    #: 无人消费 delta 而阻塞 turn 或无限膨胀）
    DELTA_QUEUE_MAXSIZE = 256

    def __init__(self) -> None:
        self._inbound: asyncio.Queue[InboundMessage] = asyncio.Queue()
        self._outbound: asyncio.Queue[OutboundMessage] = asyncio.Queue()
        self._subscribers: dict[str, list[Callable[[OutboundMessage], Awaitable[bool | None]]]] = {}
        # 表达投递回执订阅（PLAN-subjectivity-audit-fix P1）：出站消息
        # metadata 携带 expression_id 时，分发器按「生成成功 → 渠道真实
        # 发送成功/失败」产生统一回执，结算归订阅方（wake/exploration
        # 插件——只有 delivered 才 mark_expressed/治理记账）
        self._receipt_subscribers: list[
            Callable[[str, str], Awaitable[None]]] = []
        self._delivery_waiters: dict[str, asyncio.Future[bool]] = {}
        self._deltas: asyncio.Queue[DeltaMessage] = asyncio.Queue(
            maxsize=self.DELTA_QUEUE_MAXSIZE,
        )
        self._delta_subscribers: dict[
            str, list[Callable[[DeltaMessage], Awaitable[None]]]
        ] = {}
        self._running = False
        self._outbound_guards = []

    def subscribe_outbound_guard(self, callback) -> None:
        """Final transport admission; a false result suppresses the send."""
        self._outbound_guards.append(callback)

    async def publish_inbound(self, msg: InboundMessage) -> None:
        """channel → agent"""
        await self._inbound.put(msg)

    async def publish_inbound_confirmed(
        self, msg: InboundMessage, *, timeout: float = 180.0,
    ) -> bool:
        """Wait for the agent turn's generation failure or transport result."""
        expression_id = (msg.metadata or {}).get("expression_id")
        if not expression_id or expression_id in self._delivery_waiters:
            raise ValueError("confirmed delivery needs a unique expression_id")
        waiter: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._delivery_waiters[expression_id] = waiter
        try:
            await self.publish_inbound(msg)
            return await asyncio.wait_for(waiter, timeout=timeout)
        except asyncio.TimeoutError:
            return False
        finally:
            self._delivery_waiters.pop(expression_id, None)

    async def consume_inbound(self) -> InboundMessage:
        """阻塞直到有消息可消费"""
        return await self._inbound.get()

    async def publish_outbound(self, msg: OutboundMessage) -> None:
        """agent → channel"""
        await self._outbound.put(msg)

    async def publish_outbound_confirmed(self, msg: OutboundMessage) -> bool:
        """Wait for this message's terminal transport result."""
        expression_id = (msg.metadata or {}).get("expression_id")
        if not expression_id or expression_id in self._delivery_waiters:
            raise ValueError("confirmed delivery needs a unique expression_id")
        waiter = asyncio.get_running_loop().create_future()
        self._delivery_waiters[expression_id] = waiter
        try:
            await self.publish_outbound(msg)
            return await asyncio.wait_for(waiter, timeout=90)
        except asyncio.TimeoutError:
            return False
        finally:
            self._delivery_waiters.pop(expression_id, None)

    def subscribe_outbound(
        self,
        channel: str,
        callback: Callable[[OutboundMessage], Awaitable[bool | None]],
    ) -> None:
        """订阅某 channel 的出站消息"""
        self._subscribers.setdefault(channel, []).append(callback)

    def subscribe_receipt(
        self,
        callback: Callable[[str, str], Awaitable[None]],
    ) -> None:
        """订阅表达投递回执（expression_id, status）——结算归订阅方，
        总线只产生不结算（幂等锚在账本）"""
        self._receipt_subscribers.append(callback)

    async def emit_delivery_receipt(self, expression_id: str,
                                    status: str) -> None:
        """向全部订阅方广播一条投递回执（顺序、fail-open——单个订阅
        方故障不影响其余结算，也不炸分发循环）"""
        waiter = self._delivery_waiters.get(expression_id)
        if waiter is not None and not waiter.done() and status in (
            STATUS_DELIVERED, STATUS_DELIVERY_FAILED, STATUS_GENERATION_FAILED,
        ):
            waiter.set_result(status == STATUS_DELIVERED)
        for cb in list(self._receipt_subscribers):
            try:
                await cb(str(expression_id), str(status))
            except Exception as e:
                logger.error(f"投递回执处理出错（expression_id="
                             f"{expression_id} status={status}）: {e}")

    async def dispatch_outbound(self) -> None:
        """后台任务：将出站消息分发给对应 channel 的订阅者"""
        self._running = True
        while self._running:
            try:
                msg = await asyncio.wait_for(self._outbound.get(), timeout=1.0)
                # P1 投递回执：出站携带 expression_id → 生成成功
                # （generated）；渠道订阅方存在且全部无异常 → delivered
                # （真实投递），任一异常 → delivery_failed。无订阅方的
                # 消息不产生 delivered（未投递不说已投递，留痕停在
                # generated）
                expr_id = (getattr(msg, "metadata", None) or {}).get(
                    "expression_id")
                allowed = True
                for guard in self._outbound_guards:
                    try:
                        if not guard(msg):
                            allowed = False
                            break
                    except Exception:
                        logger.exception("outbound admission failed")
                        allowed = False
                        break
                if not allowed:
                    if expr_id:
                        await self.emit_delivery_receipt(expr_id, STATUS_DELIVERY_FAILED)
                    continue
                if expr_id:
                    await self.emit_delivery_receipt(expr_id, STATUS_GENERATED)
                subscribers = self._subscribers.get(msg.channel, [])
                failed = False
                for cb in subscribers:
                    try:
                        if await cb(msg) is False:
                            failed = True
                    except Exception as e:
                        failed = True
                        logger.error(f"分发消息到 {msg.channel} 出错: {e}")
                if expr_id and (subscribers or expr_id in self._delivery_waiters):
                    await self.emit_delivery_receipt(
                        expr_id,
                        STATUS_DELIVERY_FAILED if failed or not subscribers
                        else STATUS_DELIVERED)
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
