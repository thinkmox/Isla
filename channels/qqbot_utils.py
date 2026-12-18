"""QQBot 出站纯文本工具（night30-markdown-plain → night32-md-formatter）。

night32 起排版内核迁驻 channels/qq_text_format.py（qqbot 与 qq 两渠
道共享同一结构化纯文本排版器），本模块降为薄壳 re-export——import
面零破坏（channels.qqbot 与既有测试的 import 路径不变）。语义与升
级细节见 qq_text_format 模块声明。
"""
from __future__ import annotations

from channels.qq_text_format import (
    markdown_to_plain,
    safe_stream_prefix,
    sanitize_qq_markdown,
)

__all__ = ["markdown_to_plain", "safe_stream_prefix", "sanitize_qq_markdown"]
