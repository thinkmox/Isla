from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class InboundMessage:
    """从 channel 传入的消息"""
    channel: str        # 来源渠道（如 "cli"、"slack"）
    sender: str         # 发送者标识
    chat_id: str        # 会话 ID（用于路由回复）
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    media: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def session_key(self) -> str:
        """唯一会话标识，用于维护对话历史"""
        return f"{self.channel}:{self.chat_id}"


@dataclass
class OutboundMessage:
    """agent 发出的消息"""
    channel: str        # 目标渠道
    chat_id: str        # 目标会话 ID
    content: str
    reply_to: str | None = None
    media: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DeltaMessage:
    """流式正文分片（opt9-bus-delta）。turn 边界由渠道既有一问一答
    串行语义隐含，权威终态仍是 agent.outbound.OutboundMessage。"""
    channel: str
    text: str
    # 分片种类（night15-cot）：content=正文（默认，零回归）；
    # thinking=思考分片（show_thinking 开态才产生，渠道可据此跳过）
    kind: str = "content"
