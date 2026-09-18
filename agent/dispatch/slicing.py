"""长消息切片：字节边界 delta + 前缀补齐 + 紧凑 final 规划（E5）。

语义等价重建（决策 0019 第 1~3 条简化版）：

- slice_text 按 UTF-8 字节边界切分，多字节字符不劈开（0019 第 1 条）；
- plan_delivery：已发送正文是权威终稿前缀时只补缺失后缀、final 不重复
  正文；无前缀关系（分歧）时第一阶段保留完整 final 作为显式纠正，
  纠正超预算 fail-loud，不把两份正文错误拼接（0019 第 2/3 条）；
- DELTA_BYTES=4096 为 Isla 自定默认预算（常规设计为单 delta ≤65536 字符、
  应用帧上限 256KiB，不移植）。
"""
from __future__ import annotations

from agent.dispatch.events import FinalEvent, TextDelta

DELTA_BYTES = 4096  # 单个 delta 的 UTF-8 字节预算（Isla 自定默认值）


def slice_text(text: str, budget: int = DELTA_BYTES) -> list[str]:
    """按 UTF-8 字节边界切分为若干分片。

    保证：每片 encode('utf-8') 不超 budget；多字节字符不劈开（放不下
    整体挪到下一片）；保序且 ''.join(分片) == text；空文本返回 []。
    单个字符本身超过 budget 时抛 ValueError（fail-loud）。
    """
    if budget <= 0:
        raise ValueError("budget 必须为正整数")
    if not text:
        return []
    data = text.encode("utf-8")
    total = len(data)
    if total <= budget:
        return [text]

    slices: list[str] = []
    start = 0
    while start < total:
        end = min(start + budget, total)
        # 端点落在多字节字符中间（continuation byte 0b10xxxxxx）时回退，
        # 把整个字符挪到下一片
        while end < total and (data[end] & 0xC0) == 0x80:
            end -= 1
        if end == start:
            raise ValueError("budget 小于单个 UTF-8 字符的字节数")
        slices.append(data[start:end].decode("utf-8"))
        start = end
    return slices


def plan_delivery(
    delivery_id: str,
    sent: str,
    final_text: str,
    budget: int = DELTA_BYTES,
) -> tuple[list[TextDelta], FinalEvent]:
    """为一次投递规划 delta 序列与紧凑 final（0019 第 2/3 条）。

    - sent 是 final_text 的前缀：仅为缺失后缀生成 delta（ordinal 从 0
      递增），final 正文为空（不再重复已发送正文）；
    - sent 与 final_text 无前缀关系（分歧）：不生成 delta，final 承载
      完整正文作为显式纠正；纠正正文超 budget 抛 ValueError（fail-loud）。
    """
    if final_text.startswith(sent):
        missing = final_text[len(sent):]
        deltas = [
            TextDelta(delivery_id=delivery_id, ordinal=i, text=part)
            for i, part in enumerate(slice_text(missing, budget))
        ]
        final = FinalEvent(delivery_id=delivery_id, text="")
        return deltas, final

    # 分歧：完整正文走 final 显式纠正（整体替换语义，不拼接）
    if len(final_text.encode("utf-8")) > budget:
        raise ValueError(
            "分歧纠正正文超过单 delta 预算，fail-loud（禁止把两份正文错误拼接）"
        )
    final = FinalEvent(delivery_id=delivery_id, text=final_text)
    return [], final


class Reassembler:
    """接收侧乱序重组：按 ordinal 缓冲 delta，产出当前连续段。"""

    def __init__(self) -> None:
        self._pending: dict[int, str] = {}
        self._next_ordinal = 0  # 下一个待产出的 ordinal

    def add(self, delta: TextDelta) -> bool:
        """缓冲一个 delta；同 ordinal 重复帧丢弃（幂等）。

        返回是否被接受（新 ordinal 为 True，重复帧为 False）。
        """
        if delta.ordinal in self._pending:
            return False
        self._pending[delta.ordinal] = delta.text
        return True

    def pop_ready(self) -> list[str]:
        """按 ordinal 升序产出当前连续段（从上个断点继续）。"""
        ready: list[str] = []
        while self._next_ordinal in self._pending:
            ready.append(self._pending.pop(self._next_ordinal))
            self._next_ordinal += 1
        return ready

    def finish(self, final: FinalEvent) -> str:
        """返回权威全文。

        final.text 为空：全部正文已由 delta 表达，取已收 delta 按 ordinal
        拼接；final.text 非空：显式纠正，整体替换（不与 delta 拼接）。
        """
        if final.text:
            return final.text
        return "".join(self._pending[k] for k in sorted(self._pending))
