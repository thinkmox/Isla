"""兴趣画像解析器（night26-interest-wake）：SELF 兴趣节 → wake 读端。

纯函数零 IO；fail-open——节缺失/无条目/解析异常一律返回 []（wake
读端失败降级为 config 种子关键词或中性 0.5，绝不炸 tick）。
条目格式与 validate_self 兴趣节正则、整理 prompt 要求行三处一致：
`- 关键词：一句描述`（全角冒号，关键词 1~12 字不含冒号）。
"""
from __future__ import annotations

import re

from agent.consolidation import SELF_INTEREST_HEADING

# 与 agent/consolidation.py 的 _INTEREST_BULLET_RE 同源（格式约定一处定义
# 语义两处声明，改动须同步）
_INTEREST_BULLET_RE = re.compile(r"^- [^：]{1,12}：.+$")


def parse_interest_keywords(self_text: str, cap: int = 12) -> list[str]:
    """从 SELF 兴趣节提取关键词列表。

    节范围 = SELF_INTEREST_HEADING 之后至下一标题或文末；只取匹配
    `- 关键词：一句描述` 格式的条目，取关键词部分 strip、去重保序、
    截 cap。节缺失/无条目/格式坏条目跳过/任何异常 → []（fail-open）。
    """
    try:
        lines = (self_text or "").splitlines()
        start = None
        for index, line in enumerate(lines):
            if line.strip() == SELF_INTEREST_HEADING:
                start = index + 1
                break
        if start is None:
            return []
        keywords: list[str] = []
        seen: set[str] = set()
        for line in lines[start:]:
            stripped = line.strip()
            if stripped.startswith("#"):
                break  # 下一标题：兴趣节结束
            if not stripped.startswith("- "):
                continue
            if not _INTEREST_BULLET_RE.match(stripped):
                continue  # 格式坏条目跳过
            keyword = stripped[2:].split("：", 1)[0].strip()
            if keyword and keyword not in seen:
                seen.add(keyword)
                keywords.append(keyword)
            if len(keywords) >= cap:
                break
        return keywords
    except Exception:
        return []


def merge_keywords(base, extra) -> list[str]:
    """并集语义（night26-interest-wake 装配面）：config 种子关键词恒为
    基础 + 兴趣节解析关键词，去重保序，跳过空词。"""
    merged: list[str] = []
    seen: set[str] = set()
    for keyword in list(base or []) + list(extra or []):
        text = str(keyword).strip()
        if text and text not in seen:
            seen.add(text)
            merged.append(text)
    return merged
