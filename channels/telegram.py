"""Telegram 渠道（E6，语义等价重建）。

语义来源：常规设计 infra/channels/telegram_channel.py 的 _is_allowed
白名单、轮询循环与网络错误退避容错（PTB network_retry_loop 语义）、
CLI 式 bus 收发。群组过滤/媒体附件/live-edit 流式编辑/命令注册/
多 chat 并发会话不移植（见 NOTES/telegram-assumptions.md）。
"""
from __future__ import annotations

import asyncio
import logging

from bus.events import InboundMessage
from bus.queue import MessageBus
from channels.telegram_api import RetryAfter, TelegramApiError
from channels.telegram_utils import TelegramRateLimiter, split_text

logger = logging.getLogger(__name__)

CHANNEL = "telegram"


class TelegramChannel:
    """入站 getUpdates 轮询 + 出站 sendMessage（一问一答串行）。"""

    def __init__(
        self,
        bus: MessageBus,
        api,
        allow_from: list[str] | None = None,
        send_interval_s: float = 2.0,
        poll_backoff_s: float = 3.0,
        poll_timeout_s: int = 0,
    ) -> None:
        self.bus = bus
        self.api = api
        self._allow_from = set(allow_from) if allow_from else set()
        self._poll_backoff_s = poll_backoff_s
        self._poll_timeout_s = poll_timeout_s  # >0 = 长轮询（挂住等消息）
        bus.subscribe_outbound(CHANNEL, self._on_response)
        self._offset = 0
        self._reply_chat_id: str | None = None
        self._response_ready = asyncio.Event()
        self._limiter = TelegramRateLimiter(send_interval_s=send_interval_s)

    def is_allowed(self, user: dict) -> bool:
        """原 _is_allowed 语义：空白名单放行所有；user.id 命中或
        username 大小写不敏感命中。"""
        if not self._allow_from:
            return True
        if str(user.get("id")) in self._allow_from:
            return True
        username = user.get("username")
        return bool(username) and username.lower() in {
            u.lower() for u in self._allow_from
        }

    async def handle_update(self, update: dict) -> bool:
        """处理一条 update：仅私聊文本且白名单放行时投递 bus 并等待
        回复发送完成（一问一答串行，参照 CLI 渠道）。"""
        message = update.get("message")
        if not message:
            logger.info(
                "[telegram] 忽略 update（无 message 字段）：keys=%s",
                sorted(update.keys()),
            )
            return False
        chat = message.get("chat") or {}
        text = message.get("text")
        if chat.get("type") != "private" or not isinstance(text, str) or not text:
            logger.info(
                "[telegram] 忽略 update：chat.type=%s text=%s message_keys=%s",
                chat.get("type"),
                "无" if not isinstance(text, str) else f"<{len(text)}字>",
                sorted(message.keys()),
            )
            return False
        user = message.get("from") or {}
        if not self.is_allowed(user):
            logger.warning(
                "[telegram] 拒绝未授权用户  id=%s  username=@%s",
                user.get("id"), user.get("username"),
            )
            return False

        self._reply_chat_id = str(chat["id"])
        self._response_ready.clear()
        logger.info(
            "[telegram] 收到私聊消息  id=%s  username=@%s  chat=%s",
            user.get("id"), user.get("username"), chat["id"],
        )
        await self.bus.publish_inbound(InboundMessage(
            channel=CHANNEL,
            sender=str(user.get("id")),
            chat_id=str(chat["id"]),
            content=text,
        ))
        # 回复发送完成后才处理下一条 update
        await self._response_ready.wait()
        return True

    async def _on_response(self, msg) -> None:
        """只消费结构化 OutboundMessage：切分逐段限速发送。"""
        try:
            if getattr(msg, "channel", None) != CHANNEL:
                return
            if self._reply_chat_id is not None:
                chat_id = self._reply_chat_id
                for segment in split_text(msg.text):
                    await self._limiter.run(
                        chat_id,
                        lambda s=segment: self.api.send_message(chat_id, s),
                    )
        finally:
            self._response_ready.set()

    async def _poll_once(self, timeout: int = 0) -> int:
        """拉一批 updates 逐个处理；offset 确认语义：只推进不回退。"""
        updates = await self.api.get_updates(offset=self._offset, timeout=timeout)
        for update in updates:
            await self.handle_update(update)
        if updates:
            self._offset = max(
                self._offset, max(int(u["update_id"]) for u in updates) + 1,
            )
            logger.info(
                "[telegram] 本批处理 %d 条 updates，offset 推进到 %d",
                len(updates), self._offset,
            )
        return len(updates)

    async def run_polling(self) -> None:
        """轮询主循环：网络类异常退避后继续（不退出，409 Conflict 同样
        只告警）；CancelledError 直接上抛。"""
        import httpx  # 分支内 import：网络层异常归入退避容错，不让轮询任务崩掉

        while True:
            try:
                await self._poll_once(timeout=self._poll_timeout_s)
            except (TelegramApiError, RetryAfter, OSError, ConnectionError,
                    httpx.HTTPError) as e:
                logger.warning(
                    "[telegram] 轮询异常，%.1fs 后重试: %s", self._poll_backoff_s, e,
                )
                await asyncio.sleep(self._poll_backoff_s)
