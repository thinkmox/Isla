"""/stop 中断控制器（opt9-stop）。

语义来源：agent/looping/interrupt.py 的
InterruptController（request_interrupt/consume），Isla toy 化：仅保留
session_key 维度的请求/消费原语。渠道与 loop 可能跨 task 但同一事件
循环，普通 threading.Lock 足够。
"""
from __future__ import annotations

import threading

# /stop 命中的固定回执文案（沿来源渠道直接发出）
INTERRUPT_ACK = "已收到停止请求，正在中断当前任务。"

# loop 侧命中中断时拼接在已累积正文之后的标记
INTERRUPT_MARK = "（已中断）"


class InterruptController:
    """session_key 维度的中断请求/消费。

    request(session_key) 记录请求并返回回执文案；consume(session_key)
    命中则移除并返回 True（loop 在 provider 调用前与每次工具执行后
    检查）。
    """

    def __init__(self) -> None:
        self._requested: set[str] = set()
        self._lock = threading.Lock()

    def request(self, session_key: str) -> str:
        """记录中断请求，返回沿渠道发出的回执文案。"""
        with self._lock:
            self._requested.add(session_key)
        return INTERRUPT_ACK

    def consume(self, session_key: str) -> bool:
        """命中该会话的中断请求则移除并返回 True。"""
        with self._lock:
            if session_key in self._requested:
                self._requested.discard(session_key)
                return True
            return False
