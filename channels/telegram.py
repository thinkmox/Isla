"""Telegram 渠道（E6，语义等价重建）。

语义来源：常规设计 infra/channels/telegram_channel.py 的 _is_allowed
白名单、轮询循环与网络错误退避容错（PTB network_retry_loop 语义）、
CLI 式 bus 收发。群组过滤/媒体附件/live-edit 流式编辑/命令注册/
多 chat 并发会话不移植（见 NOTES/telegram-assumptions.md）。
"""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

from agent.dispatch.dispatcher import ChannelDispatcher
from agent.dispatch.events import RECEIPT_SUCCESS
from agent.outbound import SCHEDULER_DIGEST
from bus.events import InboundMessage
from bus.queue import MessageBus
from channels.telegram_api import RetryAfter, TelegramApiError
from channels.telegram_utils import (
    TELEGRAM_MSG_LIMIT,
    TelegramLiveEditor,
    TelegramRateLimiter,
    markdown_to_html,
    split_text,
    utf16_len,
)

logger = logging.getLogger(__name__)

CHANNEL = "telegram"

_LIVE_PLACEHOLDER = "…"  # live-edit 占位消息文本


class TelegramChannel:
    """入站 getUpdates 轮询 + 出站 sendMessage（一问一答串行）。

    opt9-tg-live-edit：live_edit=True 时订阅 bus delta 通道——首个分片
    发占位消息，后续节流编辑，final 编辑为全文（超上限/失败回退既有
    分段发送）。串行语义不变：delta 编辑发生在等待 _response_ready
    期间。
    """

    def __init__(
        self,
        bus: MessageBus,
        api,
        allow_from: list[str] | None = None,
        send_interval_s: float = 2.0,
        poll_backoff_s: float = 3.0,
        poll_timeout_s: int = 0,
        live_edit: bool = False,
        interrupt=None,
        markdown: bool = False,
        allow_groups: list[str] | None = None,
        bot_username: str = "",
        inbox=None,
        offset_path: str = "data/telegram-offset",
    ) -> None:
        self.bus = bus
        self.api = api
        self._allow_from = set(allow_from) if allow_from else set()
        # night10 安全轮（sec10-allowlist-warning）：空白名单=放行所有
        # （语义照常规设计不变），但必须有启动时的显眼可见性
        if not self._allow_from:
            logger.warning(
                "[telegram] telegram_allow_from 为空：当前放行所有用户——"
                "公开 bot 必须配置白名单（见 NOTES/telegram-assumptions.md 第 7 条）",
            )
        self._poll_backoff_s = poll_backoff_s
        self._poll_timeout_s = poll_timeout_s  # >0 = 长轮询（挂住等消息）
        self._interrupt = interrupt  # InterruptController | None（opt9-stop）
        self._markdown = markdown  # HTML 渲染开关（opt9-tg-markdown）
        # 群聊（opt9-tg-groups）：群白名单 + @botusername 判定用
        self._allow_groups = {str(g) for g in allow_groups} if allow_groups else set()
        self._bot_username = bot_username.strip() if bot_username else ""
        # durable 出站账本（opt9-im-delivery）：None = 现状直发零回归
        self._inbox = inbox
        self._dispatcher = ChannelDispatcher(inbox) if inbox is not None else None
        self._live_enabled = live_edit
        self._live_active = False
        self._live_suppressed = False  # 本轮 live 已熔断（失败后不再重建）
        self._live_editor: TelegramLiveEditor | None = None
        self._live_chat_id: str | None = None
        self._live_message_id = None
        self._live_lock = asyncio.Lock()  # 中间编辑与终帧编辑串行
        bus.subscribe_outbound(CHANNEL, self._on_response)
        if live_edit:
            bus.subscribe_delta(CHANNEL, self._on_delta)
        # offset 持久化（night10 安全轮 sec10-tg-offset-persist）：文件
        # 存在且可解析为非负 int 则恢复（解析失败静默从 0），否则 0——
        # 重启不重复拉取/处理近期消息
        self._offset_path = offset_path
        self._offset = self._load_offset()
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
        if not isinstance(text, str) or not text:
            logger.info(
                "[telegram] 忽略 update：text=%s message_keys=%s",
                "无" if not isinstance(text, str) else f"<{len(text)}字>",
                sorted(message.keys()),
            )
            return False
        if chat.get("type") in ("group", "supergroup"):
            return await self._handle_group(message, chat, text)
        if chat.get("type") != "private":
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

        # /stop：不投递 inbound、不置 response_ready——请求中断并沿本
        # 渠道直接发回执；interrupt 为 None 时按普通消息处理（现状回归）
        if text.strip() == "/stop" and self._interrupt is not None:
            result = self._interrupt.request(f"{CHANNEL}:{chat['id']}")
            chat_id = str(chat["id"])
            await self._limiter.run(
                chat_id, lambda: self.api.send_message(chat_id, result),
            )
            return False

        self._reply_chat_id = str(chat["id"])
        self._response_ready.clear()
        self._live_suppressed = False  # 新一轮：live-edit 可重新建立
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

    @staticmethod
    def _api_chat_id(chat_id: str) -> str:
        """出站 API 目标：剥 tggroup: 前缀（私聊纯数字原样）。"""
        if chat_id.startswith("tggroup:"):
            return chat_id[len("tggroup:"):]
        return chat_id

    async def _handle_group(self, message: dict, chat: dict, text: str) -> bool:
        """群聊分支（opt9-tg-groups）：群白名单 + 用户白名单 +
        @botusername 三关全过才处理；会话按群共享（tggroup:{chat.id}，
        同 E7 gqq: 语义）。任一条件不满足忽略 False。"""
        group_id = str(chat.get("id"))
        if not self._allow_groups or group_id not in self._allow_groups:
            logger.info("[telegram] 忽略群消息（群未在白名单）  group=%s", group_id)
            return False
        user = message.get("from") or {}
        if not self.is_allowed(user):
            logger.warning(
                "[telegram] 拒绝群内未授权用户  group=%s  id=%s",
                group_id, user.get("id"),
            )
            return False
        if not self._bot_username:
            logger.info("[telegram] 未配置 telegram_bot_username，忽略群消息")
            return False
        at_prefix = f"@{self._bot_username}"
        if not text.startswith(at_prefix):
            logger.info("[telegram] 忽略群消息（未 @bot）  group=%s", group_id)
            return False
        content = text[len(at_prefix):].strip()
        if not content:
            logger.info("[telegram] 忽略群消息（@ 后正文为空）  group=%s", group_id)
            return False
        self._reply_chat_id = f"tggroup:{group_id}"
        self._response_ready.clear()
        self._live_suppressed = False
        logger.info(
            "[telegram] 收到群聊消息  group=%s  id=%s", group_id, user.get("id"),
        )
        await self.bus.publish_inbound(InboundMessage(
            channel=CHANNEL,
            sender=str(user.get("id")),
            chat_id=f"tggroup:{group_id}",
            content=content,
        ))
        await self._response_ready.wait()
        return True

    # ── live-edit（opt9-tg-live-edit）──────────────────────────────

    def _live_disable(self) -> None:
        """禁用本轮 live（回退普通路径），下一轮 update 重置后可重建。"""
        self._live_active = False
        self._live_suppressed = True

    async def _on_delta(self, delta) -> None:
        """bus delta 订阅回调：首片发占位消息，后续节流编辑。"""
        if not self._live_enabled or getattr(delta, "channel", None) != CHANNEL:
            return
        if self._live_suppressed:
            return
        # 终帧已发送（本轮结束）：迟到的 delta 直接忽略，不再发占位
        if self._response_ready.is_set():
            return
        if not self._live_active:
            if self._reply_chat_id is None:
                return
            try:
                _target = self._api_chat_id(self._reply_chat_id)
                sent = await self._limiter.run(
                    self._reply_chat_id,
                    lambda: self.api.send_message(_target,
                                                  _LIVE_PLACEHOLDER),
                )
                self._live_chat_id = self._reply_chat_id
                self._live_message_id = sent.get("message_id")
                self._live_editor = TelegramLiveEditor()
                self._live_editor.feed(delta.text)  # 首片入缓冲（首窗口不编辑）
                self._live_active = True
            except Exception as e:
                logger.warning(
                    "[telegram] live-edit 占位消息失败（本轮回退普通发送）: %s", e,
                )
                self._live_disable()
            return
        text = self._live_editor.feed(delta.text)
        if text is None or self._live_message_id is None:
            return
        async with self._live_lock:
            if not self._live_active:  # 终帧编辑已先行：丢弃迟到的中间编辑
                return
            try:
                _target = self._api_chat_id(self._live_chat_id)
                await self._limiter.run(
                    self._live_chat_id,
                    lambda: self.api.edit_message_text(
                        _target, self._live_message_id, text,
                    ),
                )
            except Exception as e:
                logger.warning(
                    "[telegram] live-edit 编辑失败（本轮回退普通发送）: %s", e,
                )
                self._live_disable()

    async def _send_segments(self, text: str, parse_mode: str | None = None,
                             target: str | None = None) -> None:
        """既有出站路径：切分逐段限速发送；markdown=True 时每段走
        HTML 渲染 + 解析失败纯文本回退（opt9-tg-markdown）。出站目标
        按 tggroup: 前缀路由（opt9-tg-groups）；target 显式指定时直发
        （replay 续投用）。"""
        chat_id = target or self._reply_chat_id
        target = self._api_chat_id(chat_id)
        for segment in split_text(text):
            if parse_mode is None:
                await self._limiter.run(
                    chat_id,
                    lambda s=segment: self.api.send_message(target, s),
                )
                continue
            content = markdown_to_html(segment)
            try:
                await self._limiter.run(
                    chat_id,
                    lambda s=content: self.api.send_message(
                        target, s, parse_mode=parse_mode,
                    ),
                )
            except RetryAfter:
                raise  # 限流已由 limiter 重试耗尽：走既有异常路径
            except TelegramApiError:
                # 解析失败：同内容纯文本重发一次（照原 fallback）；
                # 再失败自然上抛走既有异常路径
                await self._limiter.run(
                    chat_id,
                    lambda s=segment: self.api.send_message(target, s),
                )

    async def _finish_live(self, text: str) -> None:
        """live 活跃时的终帧：编辑占位消息为全文；超上限或失败回退
        既有分段发送。"""
        async with self._live_lock:
            chat_id = self._live_chat_id
            message_id = self._live_message_id
            editor_text = (
                self._live_editor.final_text() if self._live_editor else ""
            )
            self._live_disable()
            if chat_id is None or message_id is None or not editor_text:
                await self._send_segments(text)
                return
            if utf16_len(text) > TELEGRAM_MSG_LIMIT:
                # edit 不适用超长文本：清理 live 状态走既有分段发送
                await self._send_segments(text)
                return
            try:
                content = markdown_to_html(text) if self._markdown else text
                parse_mode = "HTML" if self._markdown else None
                _target = self._api_chat_id(chat_id)
                await self._limiter.run(
                    chat_id,
                    lambda: self.api.edit_message_text(
                        _target, message_id, content, parse_mode=parse_mode,
                    ),
                )
            except Exception as e:
                logger.warning(
                    "[telegram] live-edit 终帧编辑失败（回退普通发送）: %s", e,
                )
                await self._send_segments(text, parse_mode="HTML" if self._markdown else None)

    def _valid_push_target(self, chat_id: str) -> bool:
        """chat_id 路由目标校验（opt9-push-tool）：纯数字私聊或
        tggroup: 前缀群聊。"""
        return chat_id.startswith("tggroup:") or chat_id.isdigit()

    async def _send_media(self, target: str, media) -> None:
        """出站图片（night25-meme-channels）：media 只随 final 投递路径
        （本方法仅 _on_response 调用，delta 分片不涉及）。逐张先图后文
        ——文件缺失或发送失败（含 429 重试耗尽）降级纯文本不炸渠道
        （warning 留痕）；media 不入 durable 账本（replay 只续投文本，
        如实声明）。限流退避同 send_message 走 _limiter。"""
        for image_path in media or []:
            if not Path(image_path).exists():
                logger.warning(
                    "[telegram] 出站图片缺失，跳过（纯文本降级）: %s",
                    image_path,
                )
                continue
            try:
                _api_target = self._api_chat_id(target)
                await self._limiter.run(
                    target,
                    lambda p=image_path: self.api.send_photo(_api_target, p),
                )
                logger.info("[telegram] 出站图片已发送: %s", image_path)
            except Exception as e:
                logger.warning(
                    "[telegram] 出站图片发送失败（纯文本降级）: %s", e,
                )

    async def _on_response(self, msg) -> bool | None:
        """只消费结构化 OutboundMessage：切分逐段限速发送；msg.chat_id
        显式指定时以它为目标覆盖串行 _reply_chat_id（非法格式丢弃）；
        delivery 开启时先落账再发送（delivered 重复幂等跳过），send 失败
        账本 failed 并照旧上抛保持 finally 事件语义。"""
        try:
            if getattr(msg, "channel", None) != CHANNEL:
                return
            pushed = getattr(msg, "chat_id", None) is not None
            if pushed:
                if not self._valid_push_target(msg.chat_id):
                    logger.warning(
                        "[telegram] 丢弃出站推送（非法 chat_id=%r）", msg.chat_id,
                    )
                    return False
                target = msg.chat_id
            else:
                target = self._reply_chat_id
                if target is None:
                    return False
            # night25-meme-channels：media 只随 final 投递（先图后文），
            # 失败/缺失降级纯文本；live-edit 终帧路径不掺图片（图先发）
            media = getattr(msg, "media", None) or []
            if media:
                await self._send_media(target, media)
            parse_mode = "HTML" if self._markdown else None
            # 简报重试从未读信箱重新生成，渠道重放无法确认原批次。
            source_kind = (getattr(msg, "metadata", None) or {}).get("source_kind")
            if (self._dispatcher is not None and msg.seq is not None
                    and source_kind != SCHEDULER_DIGEST):
                delivery_id = f"telegram|{target}|{msg.seq}"

                async def send(_ch, text):
                    if self._live_active and not pushed:
                        await self._finish_live(text)
                    else:
                        await self._send_segments(
                            text, parse_mode=parse_mode, target=target,
                        )

                receipt = await self._dispatcher.dispatch(
                    CHANNEL, delivery_id, msg.text, send,
                )
                if receipt.status != RECEIPT_SUCCESS:
                    raise RuntimeError(f"投递失败: {receipt.detail}")
                return
            if self._live_active and not pushed:
                await self._finish_live(msg.text)
            else:
                await self._send_segments(
                    msg.text, parse_mode=parse_mode, target=target,
                )
        finally:
            self._response_ready.set()

    async def replay_pending(self) -> int:
        """重启续投（opt9-im-delivery）：failed→pending 后逐条重投；
        send 闭包按 delivery_id rsplit('|', 2) 解出目标 chat 直发，绕开
        串行 _reply_chat_id 状态。inbox 未装配返回 0。"""
        if self._inbox is None or self._dispatcher is None:
            return 0
        requeued = self._inbox.requeue_failed(CHANNEL)
        if requeued:
            logger.info("[telegram] 重投 %d 条 failed 记录", requeued)
        rows = self._inbox.load_pending(CHANNEL)
        targets = [row["delivery_id"].rsplit("|", 2)[1] for row in rows]

        async def send(_ch, text):
            target = targets.pop(0)
            await self._send_segments(
                text, parse_mode="HTML" if self._markdown else None,
                target=target,
            )

        receipts = await self._dispatcher.replay(CHANNEL, send)
        delivered = sum(1 for r in receipts if r.status == RECEIPT_SUCCESS)
        if delivered:
            logger.info("[telegram] 重启续投完成: %d 条", delivered)
        # 过期 delivered 账本行顺手清理（night11 r11-data-retention）：
        # 失败仅 debug，不影响续投主流程
        try:
            pruned = self._inbox.prune_delivered()
            if pruned:
                logger.info("[telegram] 清理 %d 条过期 delivered 记录", pruned)
        except Exception as e:
            logger.debug("[telegram] delivered 清理失败（忽略）: %s", e)
        return delivered

    def _load_offset(self) -> int:
        """从 offset_path 恢复 offset：非负 int 原样；文件缺失/解析失败/
        负数一律静默从 0（轮询主流程优先，不因持久化问题启动失败）。"""
        try:
            with open(self._offset_path, encoding="utf-8") as f:
                value = int(f.read().strip())
        except (OSError, ValueError):
            return 0
        return value if value >= 0 else 0

    def _persist_offset(self) -> None:
        """offset 原子落盘（tmp + os.replace）；失败只 debug 不抛错
        （sec10-tg-offset-persist：持久化是增强，轮询主流程优先）。"""
        try:
            path = Path(self._offset_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(str(self._offset), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as e:
            logger.debug("[telegram] offset 落盘失败（忽略）: %s", e)

    async def _poll_once(self, timeout: int = 0) -> int:
        """拉一批 updates 逐个处理；offset 确认语义：只推进不回退。"""
        updates = await self.api.get_updates(offset=self._offset, timeout=timeout)
        for update in updates:
            await self.handle_update(update)
        if updates:
            self._offset = max(
                self._offset, max(int(u["update_id"]) for u in updates) + 1,
            )
            self._persist_offset()
            logger.info(
                "[telegram] 本批处理 %d 条 updates，offset 推进到 %d",
                len(updates), self._offset,
            )
        return len(updates)

    async def run_polling(self) -> None:
        """轮询主循环：网络类异常退避后继续（不退出，409 Conflict 同样
        只告警）；CancelledError 直接上抛。启动前先做一次重启续投。"""
        import httpx  # 分支内 import：网络层异常归入退避容错，不让轮询任务崩掉

        await self.replay_pending()
        while True:
            try:
                await self._poll_once(timeout=self._poll_timeout_s)
            except (TelegramApiError, RetryAfter, OSError, ConnectionError,
                    httpx.HTTPError) as e:
                logger.warning(
                    "[telegram] 轮询异常，%.1fs 后重试: %s", self._poll_backoff_s, e,
                )
                await asyncio.sleep(self._poll_backoff_s)
