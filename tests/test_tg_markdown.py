"""opt9-tg-markdown：Telegram HTML 渲染 + 解析失败回退纯文本。

转换表单测 + fake api 渠道用例（markdown=True 发送带 parse_mode 且
TelegramApiError 时恰好一次纯文本重试；markdown=False 零回归）。
全部离线。
"""
from __future__ import annotations

import asyncio

from agent.loop import AgentLoop
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus
from channels.telegram import TelegramChannel
from channels.telegram_api import TelegramApiError
from channels.telegram_utils import TelegramRateLimiter, markdown_to_html
from types import SimpleNamespace


# ── 转换表 ────────────────────────────────────────────────────────

def test_empty_string_returns_empty():
    assert markdown_to_html("") == ""


def test_plain_text_unchanged():
    assert markdown_to_html("普通文本") == "普通文本"


def test_html_escaped():
    assert markdown_to_html("<b>&</b> \"q\"") == (
        "&lt;b&gt;&amp;&lt;/b&gt; &quot;q&quot;"
    )


def test_bold_converted():
    assert markdown_to_html("**粗体**") == "<b>粗体</b>"
    assert markdown_to_html("a **b** c **d** e") == (
        "a <b>b</b> c <b>d</b> e"
    )


def test_inline_code_converted():
    assert markdown_to_html("`x = 1`") == "<code>x = 1</code>"


def test_fenced_block_converted_content_not_reprocessed():
    src = "```\n<b>&</b> **x**\n```"
    assert markdown_to_html(src) == "<pre>\n&lt;b&gt;&amp;&lt;/b&gt; **x**\n</pre>"


def test_unpaired_markers_kept_escaped():
    assert markdown_to_html("**粗体") == "**粗体"
    assert markdown_to_html("`code") == "`code"
    assert markdown_to_html("```\n未闭合") == "```\n未闭合"


def test_code_content_shields_bold():
    """行内码内的 ** 不参与粗体配对。"""
    assert markdown_to_html("`**`") == "<code>**</code>"


# ── 渠道集成 ──────────────────────────────────────────────────────

class FakeApi:
    """记录 send_message 实参；可注入『带 parse_mode 的首次发送 400』。
    attempts 记录全部尝试（含失败），sent 只记成功。"""

    def __init__(self, fail_parse_once: bool = False) -> None:
        self.attempts: list[tuple] = []  # (chat_id, text, parse_mode)
        self.sent: list[tuple] = []      # 成功的 (chat_id, text, parse_mode)
        self.fail_parse_once = fail_parse_once
        self.failed = False

    async def get_updates(self, offset=0, timeout=50):
        await asyncio.sleep(0)
        return []

    async def send_message(self, chat_id, text, parse_mode=None):
        self.attempts.append((str(chat_id), text, parse_mode))
        if self.fail_parse_once and parse_mode == "HTML" and not self.failed:
            self.failed = True
            raise TelegramApiError(error_code=400,
                                   description="can't parse entities")
        self.sent.append((str(chat_id), text, parse_mode))
        return {"message_id": 1}


class FakeProvider:
    def __init__(self, reply: str) -> None:
        self.reply = reply

    async def chat(self, *, messages, tools, model, max_tokens, system):
        return SimpleNamespace(tool_calls=None, content=self.reply)


def _update(text, chat_id=777):
    return {
        "update_id": 1,
        "message": {
            "message_id": 1,
            "from": {"id": chat_id, "username": "Owner"},
            "chat": {"id": chat_id, "type": "private"},
            "text": text,
        },
    }


def _run_turn(reply, api, markdown):
    async def flow():
        bus = MessageBus()
        channel = TelegramChannel(bus=bus, api=api, send_interval_s=0.001,
                                  markdown=markdown)
        channel._limiter = TelegramRateLimiter(
            send_interval_s=0.001, global_interval_s=0.0,
        )
        agent_loop = AgentLoop(bus=bus, provider=FakeProvider(reply),
                               tools=ToolRegistry())
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
        ]
        await channel.handle_update(_update("讲讲 x"))
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(flow())


def test_markdown_true_sends_html_with_parse_mode():
    api = FakeApi()
    _run_turn("看 **加粗** 与 `code`", api, markdown=True)
    # 单段：HTML 渲染 + parse_mode=HTML
    assert api.sent == [("777", "看 <b>加粗</b> 与 <code>code</code>", "HTML")]


def test_markdown_parse_error_falls_back_to_plain_once():
    """解析失败：恰好一次纯文本重试（内容为原文同段）。"""
    api = FakeApi(fail_parse_once=True)
    _run_turn("看 **加粗**", api, markdown=True)
    # 尝试序列：HTML 渲染 400 → 纯文本成功（恰好一次回退）
    assert api.attempts == [
        ("777", "看 <b>加粗</b>", "HTML"),
        ("777", "看 **加粗**", None),
    ]
    assert api.sent == [("777", "看 **加粗**", None)]


def test_markdown_false_zero_regression():
    """markdown=False：无 parse_mode、文本原样（现状回归）。"""
    api = FakeApi()
    _run_turn("看 **加粗**", api, markdown=False)
    assert api.sent == [("777", "看 **加粗**", None)]
