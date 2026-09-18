"""opt9-tg-live-edit：telegram 边生成边编辑（占位+节流编辑+final 替换）。

全部离线：fake api（记录 send/edit 调用）+ FakeStreamingProvider +
真 bus + 真 TelegramChannel，_poll_once 单步驱动，不发真实请求。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agent.loop import AgentLoop
from agent.tools.registry import ToolRegistry
from bus.queue import MessageBus
from channels.telegram import TelegramChannel
from channels.telegram_api import TelegramApiError
from channels.telegram_utils import (
    LIVE_EDIT_MIN_DELTA_CHARS,
    LIVE_EDIT_MIN_INTERVAL_S,
    TelegramLiveEditor,
    TelegramRateLimiter,
)


class FakeApi:
    """记录 send_message / edit_message_text 调用；get_updates 脚本化。"""

    def __init__(self, script=None, edit_error: bool = False) -> None:
        self.script = list(script or [])
        self.sent: list[tuple] = []        # (chat_id, text)
        self.edits: list[tuple] = []       # (chat_id, message_id, text)
        self.edit_error = edit_error

    async def get_updates(self, offset: int = 0, timeout: int = 50) -> list[dict]:
        await asyncio.sleep(0)
        if not self.script:
            return []
        return self.script.pop(0)

    async def send_message(self, chat_id, text: str, parse_mode=None) -> dict:
        self.sent.append((str(chat_id), text))
        return {"message_id": 100 + len(self.sent)}

    async def edit_message_text(self, chat_id, message_id, text: str,
                                parse_mode=None) -> dict:
        if self.edit_error:
            raise TelegramApiError(error_code=400, description="can't parse")
        self.edits.append((str(chat_id), message_id, text))
        return {"message_id": message_id, "text": text}


class FakeStreamingProvider:
    """流式 provider：逐块回调 on_delta 后返回全文。"""

    streams_deltas = True

    def __init__(self, chunks) -> None:
        self.chunks = list(chunks)

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   on_delta=None):
        for chunk in self.chunks:
            if on_delta is not None:
                await on_delta(chunk)
        return SimpleNamespace(tool_calls=None, content="".join(self.chunks))


class FakePlainProvider:
    async def chat(self, *, messages, tools, model, max_tokens, system):
        return SimpleNamespace(tool_calls=None, content="普通回复")


def _private_update(update_id, text, user_id=777, chat_id=777):
    return {
        "update_id": update_id,
        "message": {
            "message_id": update_id,
            "from": {"id": user_id, "username": "Owner"},
            "chat": {"id": chat_id, "type": "private"},
            "text": text,
        },
    }


def _run_turn(provider, api, live_edit, updates):
    async def flow():
        bus = MessageBus()
        channel = TelegramChannel(
            bus=bus, api=api, send_interval_s=0.001, live_edit=live_edit,
        )
        # 全局间隔置 0：默认 0.25s 会拖慢离线测试（语义不受影响）
        channel._limiter = TelegramRateLimiter(
            send_interval_s=0.001, global_interval_s=0.0,
        )
        agent_loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        api.script = [updates]
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
            asyncio.create_task(bus.dispatch_deltas()),
        ]
        await channel._poll_once()
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        return channel

    return asyncio.run(flow())


# ── TelegramLiveEditor 单元（clock 注入快进）──────────────────────

def test_editor_throttle_window_and_min_delta_chars():
    t = {"v": 100.0}
    ed = TelegramLiveEditor(
        min_interval_s=LIVE_EDIT_MIN_INTERVAL_S,
        min_delta_chars=LIVE_EDIT_MIN_DELTA_CHARS,
        clock=lambda: t["v"],
    )
    # 首片：占位刚发出，首个窗口不编辑
    assert ed.feed("x" * 5) is None
    # 间隔不足（0.5s < 1.0s）：不编辑
    t["v"] += 0.5
    assert ed.feed("y" * 5) is None
    # 间隔已足（1.1s）但未编辑缓冲 15 < 24：不编辑
    t["v"] += 0.6
    assert ed.feed("z" * 5) is None
    # 间隔足且新增 29 ≥ 24：返回缓冲全文
    t["v"] += 1.0
    text = "x" * 5 + "y" * 5 + "z" * 5 + "w" * 14
    assert ed.feed("w" * 14) == text
    # 编辑后计数重置：新增不足不再返回
    assert ed.feed("v") is None
    assert ed.final_text() == text + "v"


def test_editor_final_text_returns_full_buffer():
    ed = TelegramLiveEditor(clock=lambda: 0.0)
    ed.feed("你好")
    ed.feed("世界")
    assert ed.final_text() == "你好世界"


# ── 渠道集成 ──────────────────────────────────────────────────────

def test_live_edit_false_zero_regression_no_edits():
    """live_edit=False：零回归（无 edit 调用、普通分段发送）。"""
    api = FakeApi()
    _run_turn(FakeStreamingProvider(["你", "好"]), api, live_edit=False,
              updates=[_private_update(1, "在吗")])
    assert api.edits == []
    assert api.sent == [("777", "你好")]


def test_live_edit_placeholder_then_final_full_text():
    """live_edit=True：首 delta 占位、窗口内不重复编辑、final 编辑为
    全文逐字符。"""
    chunks = ["第一段。", "第二段。", "第三段。"]
    reply = "".join(chunks)
    api = FakeApi()
    _run_turn(FakeStreamingProvider(chunks), api, live_edit=True,
              updates=[_private_update(1, "讲个故事")])

    # 占位消息已发
    assert api.sent == [("777", "…")]
    # 窗口未过：无中间编辑；final 编辑全文
    assert len(api.edits) == 1
    chat_id, message_id, text = api.edits[0]
    assert chat_id == "777"
    assert message_id == 101  # 占位消息的 message_id
    assert text == reply  # 逐字符


def test_live_edit_overlong_final_falls_back_to_segments():
    """final 超 TELEGRAM_MSG_LIMIT：edit 不适用，回退分段发送。"""
    reply = "长" * 5000  # utf16_len=5000 > 4096
    api = FakeApi()
    _run_turn(FakeStreamingProvider([reply[:2500], reply[2500:]]), api,
              live_edit=True, updates=[_private_update(1, "写长文")])
    # 无终帧编辑；占位 + 分段发送
    assert api.edits == []
    assert api.sent[0] == ("777", "…")
    body = "".join(t for _, t in api.sent[1:])
    assert body == reply  # 分段拼接逐字符还原


def test_live_edit_final_edit_failure_falls_back_to_send():
    """终帧编辑失败：恰好回退普通发送一次（全文经分段发出）。"""
    reply = "短回复"
    api = FakeApi(edit_error=True)
    _run_turn(FakeStreamingProvider([reply]), api, live_edit=True,
              updates=[_private_update(1, "在吗")])
    assert api.sent[0] == ("777", "…")
    body = "".join(t for _, t in api.sent[1:])
    assert body == reply


def test_live_edit_placeholder_failure_falls_back():
    """占位消息失败：本轮 live 熔断，终帧走普通发送路径。"""
    reply = "占位失败回复"

    class BoomPlaceApi(FakeApi):
        async def send_message(self, chat_id, text: str, parse_mode=None) -> dict:
            if text == "…":
                raise TelegramApiError(error_code=400, description="no")
            return await super().send_message(chat_id, text)

    api = BoomPlaceApi()
    _run_turn(FakeStreamingProvider([reply]), api, live_edit=True,
              updates=[_private_update(1, "在吗")])
    assert api.edits == []
    # 占位失败后本轮回退：普通发送全文
    assert api.sent == [("777", reply)]


def test_non_streaming_provider_with_live_edit_no_crash():
    """非流式 provider + live_edit=True：无 delta 帧，普通路径零回归。"""
    api = FakeApi()
    _run_turn(FakePlainProvider(), api, live_edit=True,
              updates=[_private_update(1, "在吗")])
    assert api.edits == []
    assert api.sent == [("777", "普通回复")]
