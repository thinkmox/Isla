"""渠道分发器：提交先于通知 + 去重 + 简化投递状态机（E5）。

语义等价重建（决策 0016 第 2/3 条结构化 receipt、0045 第 1/2/5 条
『Session 提交即逻辑投递成功，adapter 通知失败只影响即时可见性』的
简化版）。无自动重试风暴——重投只由显式 requeue + replay 驱动；
不含 binding lease / recovery port 的状态机形态。

去重语义：delivered 是终态，账本已 delivered 的 delivery_id 再来
dispatch 直接抑制（不调用 send）；账本在 pending/failed（崩溃残留或
失败重投）时继续投递并推进状态——这正是 replay 能续投的前提。
"""
from __future__ import annotations

import collections.abc

from agent.dispatch.events import (
    RECEIPT_FAILED,
    RECEIPT_SUCCESS,
    Receipt,
)
from agent.dispatch.inbox import (
    STATUS_DELIVERED,
    STATUS_FAILED,
    DeliveryInbox,
)


class ChannelDispatcher:
    """单渠道投递状态机：inbox 落账先于任何通知。"""

    def __init__(self, inbox: DeliveryInbox) -> None:
        self._inbox = inbox

    async def dispatch(self, channel: str, delivery_id: str, text: str,
                       send: collections.abc.Callable) -> Receipt:
        """投递一条完整逻辑消息，返回结构化回执（异常不外泄）。

        第一步落账（提交先于通知）；send 失败只把账本推进到 failed，
        回执 failed（detail 为简要原因）。重复 delivery_id 且账本已
        delivered 时去重抑制，回执 success/duplicate-suppressed。
        """
        if not self._inbox.append(delivery_id, channel, text):
            existing = self._inbox.get(delivery_id)
            if existing is not None and existing["status"] == STATUS_DELIVERED:
                return Receipt(
                    delivery_id=delivery_id,
                    status=RECEIPT_SUCCESS,
                    detail="duplicate-suppressed",
                )
            # pending / failed：账本已登记但未送达，继续投递路径

        try:
            await send(channel, text)
        except Exception as e:
            self._inbox.mark(delivery_id, STATUS_FAILED)
            return Receipt(
                delivery_id=delivery_id,
                status=RECEIPT_FAILED,
                detail=str(e).strip() or type(e).__name__,
            )
        self._inbox.mark(delivery_id, STATUS_DELIVERED)
        return Receipt(delivery_id=delivery_id, status=RECEIPT_SUCCESS)

    async def replay(self, channel: str,
                     send: collections.abc.Callable) -> list[Receipt]:
        """把账本中的 pending 行逐条重投（去重天然生效），返回回执列表。"""
        receipts: list[Receipt] = []
        for row in self._inbox.load_pending(channel):
            receipts.append(await self.dispatch(
                row["channel"], row["delivery_id"], row["text"], send,
            ))
        return receipts
