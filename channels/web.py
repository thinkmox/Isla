"""Web Chat 渠道（E4 自建薄壳）。

本机单用户、无鉴权：WebSocket 直连 turn 输出（不经 MessageBus，见
NOTES/web-assumptions.md）。本模块的帧协议部分为纯 stdlib 实现，
语义遵循 E1 出站接口预埋——适配器只消费结构化 OutboundMessage，
不读裸字符串。
"""
from __future__ import annotations

import json

from bus.events import InboundMessage
from agent.outbound import OutboundMessage

CHANNEL = "web"
CHAT_ID = "default"  # 本机单用户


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
