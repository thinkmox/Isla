"""分发事件模型：typed delta/final + 结构化回执（E5）。

语义等价重建（决策 0016/0019/0045）——原实现焊在常规设计 mobile WSS 栈，
不照搬代码。纯 stdlib dataclass：

- TextDelta / FinalEvent 对应决策 0019 的『有界正文事件 + 紧凑终态』；
- Receipt 与三个状态常量对应决策 0016 第 2 条『结构化 receipt，禁止解析
  人类可读字符串作为提交证据』。
"""
from __future__ import annotations

from dataclasses import dataclass

# 结构化回执终态（0016 第 2 条：至少区分 success/partial/failed）
RECEIPT_SUCCESS = "success"
RECEIPT_PARTIAL = "partial"
RECEIPT_FAILED = "failed"

_ALLOWED_RECEIPT_STATUS = (RECEIPT_SUCCESS, RECEIPT_PARTIAL, RECEIPT_FAILED)


@dataclass
class TextDelta:
    """一条有界正文增量：可追加到进行中消息的正文片段（0019 第 1 条）。"""

    delivery_id: str
    ordinal: int
    text: str

    def __post_init__(self) -> None:
        if not self.text or not self.text.strip():
            raise ValueError("TextDelta.text 为空或全空白")


@dataclass
class FinalEvent:
    """紧凑终态：只承载未被增量表达的纠正正文（0019 第 1/2 条）。

    text 为空表示全部正文已由 delta 序列表达；非空即显式纠正（整体替换，
    不与已收 delta 拼接）。status 为提交终态标记（默认 delivered）。
    """

    delivery_id: str
    text: str = ""
    seq: int | None = None
    status: str = "delivered"


@dataclass
class Receipt:
    """结构化投递回执（0016 第 2 条）。

    status 仅允许三个常量值；其他值在构造时抛 ValueError——调用方
    不得解析人类可读字符串判成功。
    """

    delivery_id: str
    status: str
    detail: str = ""

    def __post_init__(self) -> None:
        if self.status not in _ALLOWED_RECEIPT_STATUS:
            raise ValueError(
                "Receipt.status 仅允许 "
                f"{'/'.join(_ALLOWED_RECEIPT_STATUS)}，得到 {self.status!r}"
            )
