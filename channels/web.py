"""Web Chat 渠道（E4 自建薄壳，E5 升级分片渲染）。

本机单用户、无鉴权：WebSocket 直连 turn 输出（不经 MessageBus，见
NOTES/web-assumptions.md）。帧协议部分为纯 stdlib 实现，语义遵循
E1 出站接口预埋——适配器只消费结构化 OutboundMessage，不读裸字符串。

E5：sharded=True 时单轮回复改走分片链路（先经 ChannelDispatcher 落账，
再合成有界 delta + 空 final 帧，决策 0019）；inbox=None 或开关关闭时
退回 E4 直连单帧，行为零回归。
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from agent.dispatch.dispatcher import ChannelDispatcher
from agent.dispatch.events import RECEIPT_SUCCESS
from agent.dispatch.slicing import DELTA_BYTES, plan_delivery
from agent.outbound import OutboundMessage
from bus.events import InboundMessage

CHANNEL = "web"
CHAT_ID = "default"  # 本机单用户

_HISTORY_LIMIT = 100  # 连接建立时的历史回放条数


def _index_html() -> str | None:
    """读单页 UI（static/index.html）；文件缺失返回 None（回退健康响应）。"""
    path = Path(__file__).resolve().parent.parent / "static" / "index.html"
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


# ── WS 事件帧协议 ─────────────────────────────────────────────────

def to_frame(msg: OutboundMessage, frame_type: str = "chat") -> dict:
    """OutboundMessage → 六字段事件帧（字段全保真，seq 为 None 保留 null）。"""
    return {
        "type": frame_type,
        "channel": msg.channel,
        "role": msg.role,
        "text": msg.text,
        "seq": msg.seq,
        "delivery_status": msg.delivery_status,
    }


def to_history_frame(msg: OutboundMessage) -> dict:
    """历史回放帧：即 to_frame(msg, 'history')。"""
    return to_frame(msg, "history")


def parse_inbound(raw: str) -> InboundMessage:
    """入站帧解析 → InboundMessage。

    接受 JSON 对象 {'text': …}（多余键忽略；text 非 str 抛 ValueError），
    或裸文本（JSON 解析失败、或解析结果非 dict 时按裸文本处理）。
    文本 strip 后为空抛 ValueError。
    """
    text = raw
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        data = None
    if isinstance(data, dict):
        if not isinstance(data.get("text"), str):
            raise ValueError("入站帧的 text 必须是字符串")
        text = data["text"]
    if not text.strip():
        raise ValueError("入站文本为空")
    return InboundMessage(
        channel=CHANNEL,
        sender="user",
        chat_id=CHAT_ID,
        content=text,
    )


# ── FastAPI 薄壳 ──────────────────────────────────────────────────

async def _deliver_sharded(ws: "WebSocket", dispatcher: ChannelDispatcher,
                           reply: OutboundMessage, delta_bytes: int) -> None:
    """E5 分片链路：dispatch 落账（提交先于通知）→ 有界 delta + 空 final。

    Isla 的 provider 流式输出尚未接入 delta 通道，走决策 0019 第 2 条
    『无流式增量先合成有界 delta 再发空正文 final』分支。
    dispatch 返回非 success 回执时抛错，由 ws 收发循环的既有异常路径
    转成与 E4 同构的 error 帧（连接不断）。
    """
    delivery_id = f"{CHANNEL}:{reply.seq}"

    async def send_sharded(channel: str, text: str) -> None:
        deltas, _final = plan_delivery(delivery_id, "", text, budget=delta_bytes)
        for d in deltas:
            await ws.send_text(json.dumps({
                "type": "delta",
                "channel": CHANNEL,
                "delivery_id": delivery_id,
                "ordinal": d.ordinal,
                "text": d.text,
            }, ensure_ascii=False))
        await ws.send_text(json.dumps({
            "type": "final",
            "channel": CHANNEL,
            "delivery_id": delivery_id,
            "seq": reply.seq,
            "status": "delivered",
            "text": "",
        }, ensure_ascii=False))

    receipt = await dispatcher.dispatch(CHANNEL, delivery_id, reply.text, send_sharded)
    if receipt.status != RECEIPT_SUCCESS:
        raise RuntimeError(f"投递失败: {receipt.detail}")


def create_app(loop, inbox=None, sharded=False, delta_bytes=DELTA_BYTES) -> FastAPI:
    """薄壳：WS 直连 AgentLoop 的 turn 输出（不经 MessageBus）。

    既有 create_app(loop) 位置调用完全兼容。sharded=True 且 inbox 注入时
    单轮回复走分片链路（delta/final 帧）；inbox=None 或 sharded=False
    （默认）时与 E4 完全一致（单帧 chat）。

    连接建立先做历史回放（最近 100 条 user/assistant 事件，seq 升序），
    随后收发循环：一帧入站对应一轮出站；单轮异常发 error 帧（与 chat 帧
    同构），连接不断。
    """
    dispatcher = ChannelDispatcher(inbox) if sharded and inbox is not None else None
    app = FastAPI(title="Isla Web Chat")

    @app.get("/")
    async def index():
        html = _index_html()
        if html is None:
            return {"status": "ok"}
        return HTMLResponse(html)

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        # 历史回放：只取 user/assistant 事件，按 seq 升序
        if loop.session_store is not None:
            events = loop.session_store.load_history(CHANNEL, limit=_HISTORY_LIMIT)
            for event in events:
                if event.role in ("user", "assistant"):
                    await ws.send_text(
                        json.dumps(to_history_frame(event), ensure_ascii=False))
        while True:
            try:
                raw = await ws.receive_text()
            except WebSocketDisconnect:
                return
            try:
                msg = parse_inbound(raw)
                reply = await loop.handle_message(msg)
                if dispatcher is not None:
                    await _deliver_sharded(ws, dispatcher, reply, delta_bytes)
                else:
                    await ws.send_text(
                        json.dumps(to_frame(reply, "chat"), ensure_ascii=False))
            except Exception as e:  # 单轮异常不崩连接：与 chat 帧同构的 error 帧
                error = OutboundMessage(
                    channel=CHANNEL, role="system", text=f"出错：{e}",
                    seq=None, delivery_status="error",
                )
                await ws.send_text(
                    json.dumps(to_frame(error, "error"), ensure_ascii=False))

    return app
