"""Telegram 出站工具（E6，语义等价重建）。

语义来源：常规设计 infra/channels/telegram_utils.py 的 _split_text /
_utf16_cut / _TELEGRAM_MSG_LIMIT=4096 与 TelegramOutboundLimiter（限速
重试语义）。纯文本发送——MarkdownV2/HTML 渲染与 fallback 显式不移植。
注意：本文件按 UTF-16 码元切分（Telegram 上限口径），与 E5 的 UTF-8
字节切片（agent/dispatch/slicing.py）是两套并存语义，互不复用。
"""
from __future__ import annotations

# Telegram 单条消息上限（UTF-16 码元口径）
TELEGRAM_MSG_LIMIT = 4096


def utf16_len(text: str) -> int:
    """UTF-16 码元长度：BMP 内字符计 1，增补平面（emoji 等）计 2。"""
    return len(text.encode("utf-16-le")) // 2


def _utf16_cut(text: str, max_utf16: int) -> int:
    """返回 text 前 max_utf16 个 UTF-16 码元对应的 Python str 切点。

    逐码点累计：增补平面字符整体占 2 码元，天然不会劈开代理对。
    """
    utf16_count = 0
    for i, ch in enumerate(text):
        utf16_count += 2 if ord(ch) > 0xFFFF else 1
        if utf16_count > max_utf16:
            return i
    return len(text)


def split_text(text: str, limit: int = TELEGRAM_MSG_LIMIT) -> list[str]:
    """按行切分文本，每段不超过 limit 个 UTF-16 码元。

    - 按行优先（换行归属前段），整行放得下就不拆行；
    - 单行超限时在 UTF-16 边界截断（不劈代理对）；
    - 截断点为 0 且无未落盘缓冲时抛 ValueError（单字符超限 fail-loud）；
    - limit<=0 抛 ValueError；空文本返回 []；
    - 保序且 ''.join(结果) == text。
    """
    if limit <= 0:
        raise ValueError("文本分段上限必须大于 0")
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in text.splitlines(keepends=True):
        while line:
            remaining = limit - current_len
            line_len = utf16_len(line)
            if line_len <= remaining:
                current.append(line)
                current_len += line_len
                break
            cut = _utf16_cut(line, remaining)
            if cut == 0:
                if current:
                    chunks.append("".join(current))
                    current, current_len = [], 0
                    continue
                raise ValueError("单个字符超过文本分段上限")
            current.append(line[:cut])
            chunks.append("".join(current))
            current, current_len = [], 0
            line = line[cut:]
    if current:
        chunks.append("".join(current))
    return chunks
