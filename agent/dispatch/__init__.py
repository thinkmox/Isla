"""agent/dispatch：渠道分发语义（E5）。

语义等价重建（决策 0016/0019/0045），原实现焊在常规设计 mobile WSS 栈。
"""
from agent.dispatch.events import (
    RECEIPT_FAILED,
    RECEIPT_PARTIAL,
    RECEIPT_SUCCESS,
    FinalEvent,
    Receipt,
    TextDelta,
)

__all__ = [
    "RECEIPT_SUCCESS",
    "RECEIPT_PARTIAL",
    "RECEIPT_FAILED",
    "TextDelta",
    "FinalEvent",
    "Receipt",
]
