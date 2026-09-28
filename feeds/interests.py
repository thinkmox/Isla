"""兴趣关键词读端（night27-feed-kernel）：SELF 兴趣节 → feeds 查询词。

单一实现来源纪律：关键词解析只 import agent.persona_interests（仓库
根进 sys.path），**不复制正则**——格式约定改动只落 agent 一处。
fail-open：SELF 缺失/解析异常 → []（查询词面宁可不搜，不炸抓取）。
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from agent.persona_interests import parse_interest_keywords  # noqa: E402

# 生产 SELF 路径（workspace 固定仓库根，同 main.py WORKSPACE 惯例）
DEFAULT_SELF_PATH = REPO / "memory" / "SELF.md"


def self_keywords(self_text: str, cap: int = 12) -> list[str]:
    """SELF 全文 → 兴趣节关键词（透传单一实现；异常吞为 []）。"""
    try:
        return parse_interest_keywords(self_text, cap=cap)
    except Exception:
        return []


def self_keywords_from_file(path: str | Path = DEFAULT_SELF_PATH,
                            cap: int = 12) -> list[str]:
    """从 SELF 文件提取（文件缺失/读失败 → []）。"""
    try:
        return self_keywords(Path(path).read_text(encoding="utf-8"),
                             cap=cap)
    except OSError:
        return []
