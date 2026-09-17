"""简化 compaction 内核：水位估算 + 摘要 + checkpoint 落盘。

参照 isla-core@baseline 的 plugins/compaction/engine.py 移植
（照搬常量 SOFT_LIMIT_RATIO=0.74、KEEP_RECENT_TOKENS=20_000、
SUMMARY_MAX_TOKENS=8192 与 checkpoint 载荷字段 generation/summary/
source_from_seq/threshold_tokens）。

偏离原实现之处（详见 NOTES/long-context-assumptions.md，E3 收尾落盘）：
- estimate_tokens 为字符启发式，原实现委托 provider 精确估算与 usage 回填；
- checkpoint 只保留每渠道最新一代，原实现为 generation 链 + receipts 逐代确认。
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Callable

# 以下三个常量参考 plugins/compaction/engine.py
SOFT_LIMIT_RATIO = 0.74
KEEP_RECENT_TOKENS = 20_000
SUMMARY_MAX_TOKENS = 8192

# 摘要固定标题（对话版四节）。常规设计为任务版九节（SUMMARY_HEADINGS），
# 照搬其摘要纪律：只记录已出现的事实、不补充猜测、保留数值/名称/承诺、
# 省略寒暄。标题不得增删。
SUMMARY_HEADINGS = (
    "## 用户画像",
    "## 关键事实",
    "## 进行中的话题",
    "## 待办与未决",
)

_SUMMARY_PROMPT = """压缩长对话历史为上下文摘要。

摘要将替代被压缩的旧对话历史。只记录输入中已经出现的事实，不补充猜测；保留数值、名称、承诺，省略寒暄。

必须严格使用以下标题，不得增加或删减：
## 用户画像
## 关键事实
## 进行中的话题
## 待办与未决

只输出摘要正文。"""


@dataclass
class CompactionConfig:
    """compaction 水位参数（字段与默认值参考）。"""

    context_window_tokens: int = 32768
    soft_limit_ratio: float = SOFT_LIMIT_RATIO
    keep_recent_tokens: int = KEEP_RECENT_TOKENS
    summary_max_tokens: int = SUMMARY_MAX_TOKENS


@dataclass
class CompactionCheckpoint:
    """一次压缩的落盘凭证（字段对应原 checkpoint 载荷的核心五元组）。"""

    channel: str
    generation: int = 0
    summary: str = ""
    source_from_seq: int = 0
    created_at: str = ""
    threshold_tokens: int = 0


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF      # CJK 统一表意文字
        or 0x3400 <= code <= 0x4DBF   # CJK 扩展 A
        or 0x3040 <= code <= 0x30FF   # 平假名/片假名
        or 0xAC00 <= code <= 0xD7AF   # 谚文
    )


def estimate_tokens(text: str) -> int:
    """字符启发式：CJK 字符计 1 token/字，其余计 1 token/4 字符。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if _is_cjk(ch))
    other = len(text) - cjk
    return cjk + (other + 3) // 4


def estimate_messages_tokens(messages: list[dict]) -> int:
    """对 messages 的 role+content 逐条估算求和。"""
    total = 0
    for message in messages:
        total += estimate_tokens(str(message.get("role", "")))
        total += estimate_tokens(str(message.get("content") or ""))
    return total


def should_compact(messages: list[dict], config: CompactionConfig) -> bool:
    """估算水位 >= soft_limit_ratio × context_window_tokens 时触发。"""
    threshold = config.soft_limit_ratio * config.context_window_tokens
    return estimate_messages_tokens(messages) >= threshold


_SCHEMA = """
CREATE TABLE IF NOT EXISTS checkpoints (
    channel TEXT,
    generation INTEGER,
    summary TEXT,
    source_from_seq INTEGER,
    created_at TEXT,
    threshold_tokens INTEGER,
    UNIQUE(channel, generation)
)
"""


class CompactionStore:
    """checkpoint 落盘（sqlite3）。

    默认 data/compaction.db，路径可注入（.db 已被 gitignore，测试一律 tmp 注入）。
    只保留每渠道的最新一代即可恢复；generation 仍单调自增以保留代次语义。
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else Path("./data/compaction.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    def save(self, checkpoint: CompactionCheckpoint) -> CompactionCheckpoint:
        """写入一代 checkpoint；generation 自增（该渠道当前最大 + 1）。

        返回补齐 generation / created_at 后的 checkpoint。
        """
        row = self._conn.execute(
            "SELECT COALESCE(MAX(generation), 0) FROM checkpoints WHERE channel = ?",
            (checkpoint.channel,),
        ).fetchone()
        generation = int(row[0]) + 1
        created_at = checkpoint.created_at or datetime.now().isoformat(
            timespec="milliseconds"
        )
        self._conn.execute(
            "INSERT INTO checkpoints (channel, generation, summary, source_from_seq,"
            " created_at, threshold_tokens) VALUES (?, ?, ?, ?, ?, ?)",
            (
                checkpoint.channel,
                generation,
                checkpoint.summary,
                checkpoint.source_from_seq,
                created_at,
                checkpoint.threshold_tokens,
            ),
        )
        self._conn.commit()
        return replace(checkpoint, generation=generation, created_at=created_at)

    def latest(self, channel: str) -> CompactionCheckpoint | None:
        """返回该渠道最新一代 checkpoint；无则 None。"""
        row = self._conn.execute(
            "SELECT channel, generation, summary, source_from_seq, created_at,"
            " threshold_tokens FROM checkpoints WHERE channel = ?"
            " ORDER BY generation DESC LIMIT 1",
            (channel,),
        ).fetchone()
        if row is None:
            return None
        return CompactionCheckpoint(
            channel=row[0],
            generation=row[1],
            summary=row[2],
            source_from_seq=row[3],
            created_at=row[4],
            threshold_tokens=row[5],
        )

    def close(self) -> None:
        self._conn.close()


def serialize_messages(messages: list[dict]) -> str:
    """旧 messages → 文本（role: content 逐行）。"""
    return "\n".join(
        f"{m.get('role', '')}: {m.get('content') or ''}" for m in messages
    )


def summarize_messages(summarize: Callable[[str], str], messages: list[dict]) -> str:
    """把旧 messages 序列化为文本，经注入的 summarize(prompt_text) 取得摘要。

    summarize 由 loop 用 provider 实现（离线测试注入 Fake）。返回摘要文本。
    """
    prompt = (
        _SUMMARY_PROMPT
        + "\n\n[待压缩的对话历史]\n"
        + serialize_messages(messages)
    )
    return summarize(prompt)
