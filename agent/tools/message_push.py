"""PushTool：主动推送（opt9-push-tool）。

模型可经 function calling 把一条消息推向指定渠道的指定会话
（chat_id 路由）。默认不开（config.enable_push_tool=False，防模型滥发，
目标合法性靠渠道 allow_from 与显式开启）。语义来源：常规设计工作副本
agent/tools/message_push.py + infra/channels/qqbot_channel.py
send_proactive（proactive 定时/来源子系统不在本轮）。
"""
from __future__ import annotations

from typing import Any

from agent.outbound import OutboundMessage
from agent.tools.base import Tool

# 允许推送的渠道（与五渠道中的 IM 桥对应；web/cli 为本机直连不经 bus）
ALLOWED_PUSH_CHANNELS = ("telegram", "qq", "qqbot")


class PushTool(Tool):
    """向指定渠道/会话推送一条消息（经 bus 出站，由渠道 chat_id 路由）。"""

    name = "push_message"
    description = (
        "向指定 IM 渠道的指定会话主动推送一条文本消息。"
        "channel 为目标渠道（telegram/qq/qqbot），chat_id 为目标会话："
        "telegram 纯数字私聊 id 或 'tggroup:{群id}'；qq 纯数字 QQ 号或 "
        "'gqq:{群id}'；qqbot 为 c2c:{openid} 或裸 openid。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "channel": {
                "type": "string",
                "enum": list(ALLOWED_PUSH_CHANNELS),
                "description": "目标渠道：telegram | qq | qqbot",
            },
            "chat_id": {
                "type": "string",
                "description": "目标会话 ID（渠道各自的 chat_id 约定）",
            },
            "text": {
                "type": "string",
                "description": "要推送的文本内容",
            },
        },
        "required": ["channel", "chat_id", "text"],
    }

    def __init__(self, bus) -> None:
        self._bus = bus

    async def execute(self, **kwargs: Any) -> str:
        channel = str(kwargs.get("channel") or "").strip()
        chat_id = str(kwargs.get("chat_id") or "").strip()
        text = str(kwargs.get("text") or "")
        if channel not in ALLOWED_PUSH_CHANNELS:
            return (
                f"错误：channel 必须是 {'/'.join(ALLOWED_PUSH_CHANNELS)} 之一，"
                f"收到 {channel!r}，未推送"
            )
        if not chat_id:
            return "错误：chat_id 不能为空，未推送"
        if not text.strip():
            return "错误：text 不能为空，未推送"
        await self._bus.publish_outbound(OutboundMessage(
            channel=channel, role="assistant", text=text, chat_id=chat_id,
        ))
        return f"已发送：消息已推送至 {channel}:{chat_id}"
