"""Telegram 出站工具（E6，语义等价重建）。

语义来源：常规设计 infra/channels/telegram_utils.py 的 _split_text /
_utf16_cut / _TELEGRAM_MSG_LIMIT=4096 与 TelegramOutboundLimiter（限速
重试语义）。纯文本发送——MarkdownV2/HTML 渲染与 fallback 显式不移植。
注意：本文件按 UTF-16 码元切分（Telegram 上限口径），与 E5 的 UTF-8
字节切片（agent/dispatch/slicing.py）是两套并存语义，互不复用。
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from channels.telegram_api import RetryAfter

# Telegram 单条消息上限（UTF-16 码元口径）
TELEGRAM_MSG_LIMIT = 4096

# live-edit 节流常量（opt9-tg-live-edit；原 _LIVE_EDIT_MIN_INTERVAL_S 语义）
LIVE_EDIT_MIN_INTERVAL_S = 1.0
LIVE_EDIT_MIN_DELTA_CHARS = 24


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


def markdown_to_html(text: str) -> str:
    """受控 Markdown → HTML 转换（opt9-tg-markdown；不引
    telegramify_markdown，自写受限子集）。

    先整体 HTML 转义（& < > "），再受控还原：``` 围栏代码块 →
    <pre>…</pre>（块内容不再二次处理）、行内 `code` → <code>…</code>、
    **粗体** → <b>…</b>。无法配对一律保持转义原样（宁可无格式不可错
    格式）；空串返回空串。
    """
    if not text:
        return ""
    escaped = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
    parts = escaped.split("```")
    if len(parts) % 2 == 0:
        # 围栏不配对：整体保持转义原样
        return escaped
    out: list[str] = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            out.append(_inline_code_and_bold(part))
        else:
            out.append(f"<pre>{part}</pre>")
    return "".join(out)


def _inline_code_and_bold(segment: str) -> str:
    """行内 `code` 与 **粗体** 的受控还原（输入须已 HTML 转义）。"""
    parts = segment.split("`")
    if len(parts) % 2 == 0:
        return segment  # 行内码不配对：本段保持转义原样
    out: list[str] = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            out.append(_bold(part))
        else:
            out.append(f"<code>{part}</code>")
    return "".join(out)


def _bold(segment: str) -> str:
    parts = segment.split("**")
    if len(parts) % 2 == 0:
        return segment  # 粗体不配对：本段保持转义原样
    return "".join(
        part if i % 2 == 0 else f"<b>{part}</b>"
        for i, part in enumerate(parts)
    )


class TelegramLiveEditor:
    """live-edit 缓冲节流器（原 TelegramLiveEditQueue 精神的 Isla 简化）。

    feed(delta) 累积缓冲；距上次编辑间隔 >= min_interval_s 且新增
    >= min_delta_chars 时返回当前缓冲全文（调用方据此 edit），否则
    None。final_text() 返回缓冲全文。clock 可注入单调时钟（缺省
    asyncio.get_running_loop().time），供离线测试快进。
    """

    def __init__(
        self,
        min_interval_s: float = LIVE_EDIT_MIN_INTERVAL_S,
        min_delta_chars: int = LIVE_EDIT_MIN_DELTA_CHARS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._min_interval_s = min_interval_s
        self._min_delta_chars = min_delta_chars
        self._clock = clock
        self._buffer: list[str] = []
        self._edited_len = 0        # 上次编辑已呈现的缓冲长度
        self._last_edit_at: float | None = None  # None=尚未编辑（首个窗口）

    def _now(self) -> float:
        if self._clock is not None:
            return self._clock()
        return asyncio.get_running_loop().time()

    def feed(self, delta: str) -> str | None:
        """累积一个分片；到节流窗口时返回缓冲全文，否则 None。"""
        self._buffer.append(delta)
        now = self._now()
        if self._last_edit_at is None:
            # 占位消息刚发出：首个窗口内不编辑
            self._last_edit_at = now
            return None
        if (
            now - self._last_edit_at >= self._min_interval_s
            and len("".join(self._buffer)) - self._edited_len >= self._min_delta_chars
        ):
            self._last_edit_at = now
            self._edited_len = len("".join(self._buffer))
            return "".join(self._buffer)
        return None

    def final_text(self) -> str:
        return "".join(self._buffer)


class TelegramRateLimiter:
    """出站限速器（常规设计 TelegramOutboundLimiter 的 send 路径简化）。

    per-chat 发送间隔 + 全局间隔 + RetryAfter 退避重试；edit/typing
    间隔不移植——Isla 无 live-edit。clock 可注入单调时钟（缺省
    asyncio.get_running_loop().time），供离线测试断言等待计算逻辑。
    """

    def __init__(
        self,
        send_interval_s: float = 2.0,
        global_interval_s: float = 0.25,
        retry_padding_s: float = 1.0,
        max_attempts: int = 5,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._send_interval_s = send_interval_s
        self._global_interval_s = global_interval_s
        self._retry_padding_s = retry_padding_s
        self._max_attempts = max_attempts
        self._clock = clock
        self._chat_locks: dict[Any, asyncio.Lock] = {}
        self._last_chat_at: dict[Any, float] = {}
        self._last_global_at: float | None = None

    def _now(self) -> float:
        if self._clock is not None:
            return self._clock()
        return asyncio.get_running_loop().time()

    async def _wait_for_slot(self, chat_id) -> None:
        """等到该 chat 距上次成功发送 >= send_interval_s 且全局距上次
        成功发送 >= global_interval_s（算出剩余一次 sleep，不忙等）。"""
        now = self._now()
        waits = []
        last_chat = self._last_chat_at.get(chat_id)
        if last_chat is not None:
            waits.append(last_chat + self._send_interval_s - now)
        if self._last_global_at is not None:
            waits.append(self._last_global_at + self._global_interval_s - now)
        wait_s = max(waits) if waits else 0.0
        if wait_s > 0:
            await asyncio.sleep(wait_s)

    async def run(self, chat_id, action: Callable[[], Awaitable[Any]]) -> Any:
        """执行 action：per-chat 串行；RetryAfter 退避重试，最多
        max_attempts 次执行，耗尽重抛最后一次异常；成功记录时间戳。"""
        lock = self._chat_locks.get(chat_id)
        if lock is None:
            lock = asyncio.Lock()
            self._chat_locks[chat_id] = lock
        async with lock:
            last_err: Exception | None = None
            for attempt in range(1, self._max_attempts + 1):
                await self._wait_for_slot(chat_id)
                try:
                    result = await action()
                except RetryAfter as e:
                    last_err = e
                    if attempt >= self._max_attempts:
                        break
                    await asyncio.sleep(float(e.retry_after) + self._retry_padding_s)
                    continue
                now = self._now()
                self._last_chat_at[chat_id] = now
                self._last_global_at = now
                return result
            if last_err is not None:
                raise last_err
            raise RuntimeError("限速动作未执行")
