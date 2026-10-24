"""opt9-qqbot-preview：qqbot stream_messages 逐帧预览 + 撤回。

FakeApi（扩记 stream/delete 调用）+ FakeStreamingProvider + 真 bus +
真 QQBotChannel，handle_dispatch 单步驱动，全离线。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent.loop import AgentLoop
from agent.outbound import OutboundMessage
from agent.tools.registry import ToolRegistry
from bus.queue import MessageBus
from channels import qqbot as qqbot_module
from channels.qqbot import QQBotChannel
from channels.qqbot_api import QQBotApiError


class FakeApi:
    """C2C 发送/输入中/stream/delete 调用记录；可注入失败。"""

    def __init__(self) -> None:
        self.sent: list[dict] = []       # 普通 c2c 发送
        self.notifies: list[tuple] = []
        self.streams: list[dict] = []    # stream_messages 调用实参
        self.deletes: list[tuple] = []
        self.fail_stream_times = 0       # 前 N 次 stream 调用抛 500
        self.fail_final_only = False     # 仅 is_final=True 时抛 400
        self.fail_final_times = 0        # 前 N 次 is_final=True 调用抛 500
        self.fail_delete = False         # delete_message 抛 400

    async def send_c2c_message(self, openid, content, msg_seq, msg_id=None):
        self.sent.append({"openid": openid, "content": content,
                          "msg_seq": msg_seq, "msg_id": msg_id})
        return {"id": "M"}

    async def send_input_notify(self, openid, msg_id, msg_seq):
        self.notifies.append((openid, msg_id, msg_seq))
        return {}

    async def send_stream_message(self, openid, content, msg_seq, msg_id,
                                  index, is_final, stream_msg_id=None):
        self.streams.append({
            "openid": openid, "content": content, "msg_seq": msg_seq,
            "msg_id": msg_id, "index": index, "is_final": is_final,
            "stream_msg_id": stream_msg_id,
        })
        if self.fail_stream_times > 0:
            self.fail_stream_times -= 1
            raise QQBotApiError(status_code=500, description="server busy")
        if self.fail_final_only and is_final:
            raise QQBotApiError(status_code=400, description="bad request")
        if self.fail_final_times > 0 and is_final:
            self.fail_final_times -= 1
            raise QQBotApiError(status_code=500, description="transient")
        return {"id": f"S{len(self.streams)}"}

    async def delete_message(self, openid, message_id):
        self.deletes.append((openid, message_id))
        if self.fail_delete:
            raise QQBotApiError(status_code=400, description="bad request")
        return {}


class FakeStreamingProvider:
    """流式 provider：逐块回调 on_delta，稍候片刻让 delta 泵跟上，
    返回全文（不在流式块内的 sleep 不触网）。"""

    streams_deltas = True

    def __init__(self, chunks) -> None:
        self.chunks = list(chunks)

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   on_delta=None):
        for chunk in self.chunks:
            if on_delta is not None:
                await on_delta(chunk)
        await asyncio.sleep(0.05)  # 让 delta 泵排空（离线）
        return SimpleNamespace(tool_calls=None, content="".join(self.chunks))


class FakePlainProvider:
    async def chat(self, *, messages, tools, model, max_tokens, system):
        return SimpleNamespace(tool_calls=None, content="普通回复")


def _c2c_data(openid="OPENID1", content="你好", msg_id="MSG1") -> dict:
    return {"id": msg_id, "author": {"user_openid": openid}, "content": content}


def _run_turn(provider, api, stream_preview, content="写一段长文",
              msg_id="MSG1", shrink_interval=False):
    """跑一轮：handle_dispatch 单步驱动 + 三后台泵，返回 channel。"""

    async def flow():
        bus = MessageBus()
        channel = QQBotChannel(bus=bus, api=api, stream_preview=stream_preview)
        agent_loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
            asyncio.create_task(bus.dispatch_deltas()),
        ]
        if shrink_interval:  # 快进节流窗口（离线等价 1.5s 快进）
            monkey_old = qqbot_module._LIVE_STREAM_MIN_INTERVAL_S
            qqbot_module._LIVE_STREAM_MIN_INTERVAL_S = 0.0
        try:
            await channel.handle_dispatch(
                "C2C_MESSAGE_CREATE", _c2c_data(content=content, msg_id=msg_id),
            )
        finally:
            if shrink_interval:
                qqbot_module._LIVE_STREAM_MIN_INTERVAL_S = monkey_old
            agent_loop.stop()
            bus.stop()
            await asyncio.gather(*tasks, return_exceptions=True)
        return channel

    return asyncio.run(flow())


# ── 正常时序 ──────────────────────────────────────────────────────

def test_preview_normal_sequence_terminal_full_text():
    """首帧（≥120 字符）→ 终帧 is_final 全文；stream_msg_id 串接、
    index 递增、终帧全文==回复逐字符。"""
    chunks = ["A" * 130, "B" * 10, "C" * 5]
    reply = "".join(chunks)
    api = FakeApi()
    _run_turn(FakeStreamingProvider(chunks), api, stream_preview=True)

    assert len(api.streams) == 2
    first, final = api.streams
    # 首帧：input_state=1（is_final=False）、index=0、无 stream_msg_id
    assert first["is_final"] is False and first["index"] == 0
    assert first["content"] == "A" * 130
    assert first["stream_msg_id"] is None
    assert first["msg_id"] == "MSG1"
    # 终帧：input_state=10、全文逐字符、串接 stream_msg_id、index=1
    assert final["is_final"] is True and final["index"] == 1
    assert final["content"] == reply  # 逐字符
    assert final["stream_msg_id"] == "S1"
    # 无普通发送
    assert api.sent == []


def test_preview_requires_passive_msg_id_fallback_plain():
    """无 msg_id（非被动窗口）：放弃 preview 本轮禁用，回退整条发送。"""
    reply = "Z" * 130
    api = FakeApi()
    _run_turn(FakeStreamingProvider([reply]), api, stream_preview=True,
              msg_id="")
    assert api.streams == []
    assert len(api.sent) == 1
    assert api.sent[0]["content"] == reply


# ── 熔断与回退 ────────────────────────────────────────────────────

def test_preview_three_failures_circuit_break(monkeypatch):
    """连续 3 次可重试失败：熔断禁用，终帧回退普通发送。"""
    monkeypatch.setattr(qqbot_module, "_LIVE_STREAM_MIN_INTERVAL_S", 0.0)
    chunks = ["A" * 130, "B" * 130, "C" * 130]
    reply = "".join(chunks)
    api = FakeApi()
    api.fail_stream_times = 3
    _run_turn(FakeStreamingProvider(chunks), api, stream_preview=True,
              shrink_interval=True)
    # 3 次 stream 调用全部失败 → disabled；终帧走普通发送
    assert len(api.streams) == 3
    assert len(api.sent) == 1
    assert api.sent[0]["content"] == reply


def test_preview_non_retryable_failure_disables_immediately(monkeypatch):
    """不可重试（4xx）失败：立即熔断回退普通发送。"""
    monkeypatch.setattr(qqbot_module, "_LIVE_STREAM_MIN_INTERVAL_S", 0.0)
    chunks = ["A" * 130, "B" * 130]
    reply = "".join(chunks)
    api = FakeApi()
    api.fail_stream_times = 1
    # 把可重试失败改为不可重试：直接注入 400
    original = api.send_stream_message

    async def bad_stream(*args, **kwargs):
        api.streams.append({"openid": args[0] if args else kwargs.get("openid"),
                            "failed": True})
        raise QQBotApiError(status_code=400, description="bad")

    async def stream(*args, **kwargs):
        if api.fail_stream_times > 0:
            api.fail_stream_times -= 1
            return await bad_stream(*args, **kwargs)
        return await original(*args, **kwargs)

    api.send_stream_message = stream
    _run_turn(FakeStreamingProvider(chunks), api, stream_preview=True,
              shrink_interval=True)
    assert len(api.streams) == 1  # 首帧失败即禁用
    assert len(api.sent) == 1
    assert api.sent[0]["content"] == reply


def test_preview_final_failure_deletes_preview_and_falls_back():
    """终帧两连败（首发+重试）：撤回已发预览（delete）+ 回退普通发送。"""
    chunks = ["A" * 130, "B" * 5]
    reply = "".join(chunks)
    api = FakeApi()
    api.fail_final_only = True
    _run_turn(FakeStreamingProvider(chunks), api, stream_preview=True)
    # 首帧成功、终帧失败+重试失败 → 撤回 S1 + 普通发送全文
    assert len(api.streams) == 3
    assert api.streams[0]["is_final"] is False
    assert api.streams[1]["is_final"] is True   # 终帧首发失败
    assert api.streams[2]["is_final"] is True   # 终帧重试仍失败
    assert api.deletes == [("OPENID1", "S1")]
    assert len(api.sent) == 1
    assert api.sent[0]["content"] == reply


# ── night35-stream-final-race：index 竞态与终帧重试 ──────────────

class SlowPreviewApi(FakeApi):
    """非 final 帧人为延迟，复现在途预览帧与终帧的并发窗口。"""

    def __init__(self, delay: float = 0.2) -> None:
        super().__init__()
        self.delay = delay

    async def send_stream_message(self, openid, content, msg_seq, msg_id,
                                  index, is_final, stream_msg_id=None):
        if not is_final:
            await asyncio.sleep(self.delay)
        return await super().send_stream_message(
            openid, content, msg_seq, msg_id, index, is_final,
            stream_msg_id=stream_msg_id,
        )


def _delta(text: str):
    return SimpleNamespace(channel="qqbot", kind="content", text=text)


def test_final_frame_waits_for_inflight_preview_index_monotonic():
    """回归（night35）：在途预览帧未返回时终帧不得并发取同一 index。

    2026-10-24 实测：预览帧 POST 真机 RTT 2-3s 在途，生成结束终帧并发
    发出——同 index → 404「请求参数index需要递增」→ 回退普通发送（用户
    看到半截预览卡住+第二条完整消息）。帧级互斥后终帧等待在途帧：
    index 严格递增、零回退、零撤回。"""

    async def flow():
        api = SlowPreviewApi()
        bus = MessageBus()
        channel = QQBotChannel(bus=bus, api=api, stream_preview=True)
        channel._reply_chat_id = "c2c:U1"
        channel._last_c2c_msg_id["U1"] = "MSG1"
        full = "A" * 130 + "B" * 10
        t1 = asyncio.create_task(channel._on_delta(_delta("A" * 130)))
        await asyncio.sleep(0.05)  # 预览帧进入在途 POST
        t2 = asyncio.create_task(channel._send_now(OutboundMessage(
            channel="qqbot", text=full)))
        await asyncio.gather(t1, t2)
        return api

    api = asyncio.run(flow())
    assert len(api.streams) == 2
    preview, final = api.streams
    assert preview["is_final"] is False and preview["index"] == 0
    assert final["is_final"] is True and final["index"] == 1
    assert final["stream_msg_id"] == "S1"
    assert api.sent == [] and api.deletes == []  # 未回退未撤回


def test_final_failure_retry_once_succeeds_in_place(monkeypatch):
    """终帧首发失败（瞬态 500）重试一次成功：同一条流式消息原位收尾
    ——无撤回、无第二条完整消息；重试复用未推进的 index。"""
    monkeypatch.setattr(qqbot_module, "_FINAL_RETRY_BACKOFF_S", 0.0)
    chunks = ["A" * 130, "B" * 5]
    reply = "".join(chunks)
    api = FakeApi()
    api.fail_final_times = 1
    _run_turn(FakeStreamingProvider(chunks), api, stream_preview=True)
    assert len(api.streams) == 3
    first, failed, retry = api.streams
    assert failed["is_final"] is True and failed["index"] == 1
    assert retry["is_final"] is True and retry["index"] == 1  # 未推进复用
    assert retry["content"] == reply
    assert retry["stream_msg_id"] == "S1"
    assert api.deletes == [] and api.sent == []


def test_delete_failure_still_falls_back_to_plain():
    """撤回失败（平台拒绝未终帧流式消息实测 400）：告警不阻塞，完整
    消息照常送达。"""
    chunks = ["A" * 130, "B" * 5]
    reply = "".join(chunks)
    api = FakeApi()
    api.fail_final_only = True
    api.fail_delete = True
    _run_turn(FakeStreamingProvider(chunks), api, stream_preview=True)
    assert api.deletes == [("OPENID1", "S1")]  # 撤回尝试了但失败
    assert len(api.sent) == 1
    assert api.sent[0]["content"] == reply


def test_disabled_midturn_with_sent_preview_revokes_before_plain(monkeypatch):
    """预览中途熔断（已发出过帧）：终帧路径跳过但撤回半截预览后再
    普通发送（旧行为直接放弃预览不撤回，半截气泡残留）。"""
    monkeypatch.setattr(qqbot_module, "_LIVE_STREAM_MIN_INTERVAL_S", 0.0)
    chunks = ["A" * 130, "B" * 130, "C" * 130]
    reply = "".join(chunks)
    api = FakeApi()
    original = api.send_stream_message

    async def stream(*args, **kwargs):
        # 仅让第二次预览帧失败（400 不可重试 → 立即熔断）：
        # 首帧放行（成功建立 stream_msg_id=S1），后续预览帧全拒
        is_final = args[5] if len(args) > 5 else kwargs.get("is_final")
        if not is_final and len(api.streams) >= 1:
            raise QQBotApiError(status_code=400, description="bad")
        return await original(*args, **kwargs)

    api.send_stream_message = stream
    _run_turn(FakeStreamingProvider(chunks), api, stream_preview=True,
              shrink_interval=True)
    # 帧一成功（S1）、帧二 400 熔断（失败帧不记录，streams==1）
    # → 终帧跳过、撤回 S1 + 普通发送
    assert len(api.streams) == 1
    assert api.deletes == [("OPENID1", "S1")]
    assert len(api.sent) == 1
    assert api.sent[0]["content"] == reply


# ── 出站纯文本（night30-markdown-plain）──────────────────────────

def test_preview_frames_markdown_converted(monkeypatch):
    """preview 逐帧与终帧都发转换后的纯文本（replace 全文替换逐帧
    自愈）；普通回退路径同。"""
    monkeypatch.setattr(qqbot_module, "_LIVE_STREAM_MIN_INTERVAL_S", 0.0)
    chunks = ["**A**" * 40, "**B**" * 40]
    api = FakeApi()
    _run_turn(FakeStreamingProvider(chunks), api, stream_preview=True,
              shrink_interval=True)
    assert len(api.streams) >= 2
    assert api.streams[0]["content"] == "A" * 40       # 首帧已转换
    assert api.streams[-1]["is_final"] is True
    assert api.streams[-1]["content"] == "A" * 40 + "B" * 40  # 终帧全文


# ── 零回归 ────────────────────────────────────────────────────────

def test_stream_preview_false_zero_regression():
    """stream_preview=False：无 stream/delete 调用，整条发送照旧。"""
    chunks = ["A" * 130, "B" * 5]
    reply = "".join(chunks)
    api = FakeApi()
    _run_turn(FakeStreamingProvider(chunks), api, stream_preview=False)
    assert api.streams == [] and api.deletes == []
    assert len(api.sent) == 1
    assert api.sent[0]["content"] == reply


def test_non_streaming_provider_with_preview_no_stream_calls():
    """非流式 provider + preview=True：无 delta → 无 stream 调用。"""
    api = FakeApi()
    _run_turn(FakePlainProvider(), api, stream_preview=True,
              content="普通问题")
    assert api.streams == []
    assert len(api.sent) == 1
    assert api.sent[0]["content"] == "普通回复"
