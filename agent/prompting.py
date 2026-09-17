"""system prompt 的有序组装块机制。

参照常规设计 prompt_block.py 的 priority 思路做简化实现：
每个块声明 label 与 priority（数值越小越靠前），渲染时按 priority
升序拼接所有非空块，得到最终 system prompt。

预置块：
- behavior_rules      基本行为规范（自拟简短版）
- session_context     当前渠道与时间
- veda                为 VEDA 人格预留的空位（未接入时渲染为空）
- memory              图记忆注入位（priority 50）
- long_term_memory    MEMORY/SELF 长期档案注入位（priority 30）
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable


@dataclass
class PromptBlock:
    """一个 system prompt 组装块。render(ctx) 返回块文本，空串表示本块缺席。"""

    label: str
    priority: int
    render: Callable[[dict], str]

    def render_block(self, ctx: dict) -> str:
        text = self.render(ctx) or ""
        return text.strip()


class PromptAssembler:
    """按 priority 升序组装全部非空块。"""

    def __init__(self) -> None:
        self._blocks: list[PromptBlock] = []

    def add(self, block: PromptBlock) -> "PromptAssembler":
        self._blocks.append(block)
        return self

    def render_system(self, ctx: dict | None = None) -> str:
        ctx = ctx if ctx is not None else {}
        parts = [
            text for text in
            (b.render_block(ctx) for b in sorted(self._blocks, key=lambda b: b.priority))
            if text
        ]
        return "\n\n".join(parts)


# ── 预置块 ────────────────────────────────────────────────────────

def behavior_rules_block(text: str = "", priority: int = 100) -> PromptBlock:
    """基本行为规范。text 非空时用它（如来自 config.system_prompt），否则用内置简短版。"""
    default = (
        "基本行为规范：\n"
        "- 先弄清用户意图，直接回应，不堆砌套话。\n"
        "- 需要外部信息或执行动作时使用提供的工具，不编造结果。\n"
        "- 工具失败就如实说明原因，不假装成功。\n"
        "- 不确定就说不确定，用用户的语言回复。"
    )
    return PromptBlock("behavior_rules", priority, lambda ctx: text or default)


def session_context_block(priority: int = 200) -> PromptBlock:
    """当前渠道与时间。ctx 需含 channel（缺省省略该行）。"""
    def render(ctx: dict) -> str:
        lines = ["会话上下文："]
        if ctx.get("channel"):
            lines.append(f"- 渠道：{ctx['channel']}")
        lines.append(f"- 当前时间：{datetime.now():%Y-%m-%d %H:%M}")
        return "\n".join(lines)
    return PromptBlock("session_context", priority, render)


def veda_slot_block(priority: int = 10) -> PromptBlock:
    """为 VEDA 人格预留的最高优先级空位；内容未接入时渲染为空。"""
    return PromptBlock("veda", priority, lambda ctx: "")


def memory_block(priority: int = 50) -> PromptBlock:
    """图记忆注入位（priority 介于 veda=10 与 behavior_rules=100 之间）。

    ctx['memory_block'] 由 AgentLoop 在调用 LLM 前召回预取放入；
    无召回（键缺失或空串）时本块渲染为空。
    """
    return PromptBlock("memory", priority, lambda ctx: ctx.get("memory_block") or "")


def long_term_memory_block(priority: int = 30) -> PromptBlock:
    """长期档案注入位（priority 位于 veda=10 与 memory memory=50 之间）。

    ctx['long_term_memory'] 由 AgentLoop 预取放入（MEMORY/SELF 拼接文本，
    首行 '# 长期档案'）；键缺失或为空时本块渲染为空。
    """
    return PromptBlock(
        "long_term_memory", priority, lambda ctx: ctx.get("long_term_memory") or "",
    )
