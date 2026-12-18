"""官方 QQBot 渠道（E8，语义等价重建）。

语义来源：infra/channels/qqbot_channel.py 的
_gateway_loop/_run_gateway/_heartbeat/_handle_dispatch/_handle_c2c/
_on_response。Isla 精简为 gateway 长连接 + C2C 私聊收发 + CLI/E6/E7 式
bus 一问一答。直播流式预览（stream_messages 逐帧刷新+撤回，依赖常规设计
StreamDeltaReady 事件流）、/stop 中断、群聊事件处理（原版同——仅启用
私聊）、主动推送不移植（见 NOTES/qqbot-assumptions.md）。

连接循环：网络类异常退避后重连不退出（重连即重走 get_gateway，天然
处理 op7/断线/网关过期）；except 块内不做第二次连接（承接 E7 真实链路
教训：重连失败要防护）；CancelledError 直接上抛不吞。
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from agent.dispatch.dispatcher import ChannelDispatcher
from agent.dispatch.events import RECEIPT_SUCCESS
from agent.outbound import OutboundMessage, SCHEDULER_DIGEST
from bus.events import InboundMessage
from bus.queue import MessageBus
from channels.qqbot_api import QQBotApi, QQBotApiError
from channels.qqbot_utils import (
    markdown_to_plain,
    safe_stream_prefix,
    sanitize_qq_markdown,
)

logger = logging.getLogger(__name__)

CHANNEL = "qqbot"
INTENTS = 1 << 25  # 官方 GROUP_AND_C2C_EVENT

# stream preview 节流/熔断常量（照原 _LiveStreamState 体系）
_LIVE_STREAM_MIN_CHARS = 120
_LIVE_STREAM_MIN_INTERVAL_S = 1.5
_LIVE_MAX_FAILURES = 3
# 终帧失败重试退避（night35-stream-final-race）：index 竞态已由帧级互
# 斥消除，重试只兜残余瞬态（5xx/token 抖动）；终帧成功=同一条流式消
# 息原位收尾，避免「半截预览卡住+第二条完整消息」
_FINAL_RETRY_BACKOFF_S = 1.0

Connect = Callable[[str], Awaitable[Any]]  # async (url) -> ws


@dataclass
class _LiveStreamState:
    """单轮 stream preview 状态（原 _LiveStreamState 的 Isla 简化）。"""

    openid: str
    msg_id: str
    msg_seq: int
    stream_msg_id: str = ""
    index: int = 0
    completed: bool = False
    buffer: str = ""
    last_len: int = 0
    next_at: float = 0.0
    failures: int = 0
    disabled: bool = False
    # 已成功下发给 QQ 的最近一帧正文：用于本地校验 QQ 流式只追加前缀契约
    # （40111001），避免跨工具轮次或 Markdown 闭合改写已发前缀时触发 400
    last_sent_text: str = ""
    # night35-stream-final-race：帧级互斥——官方 index 需严格递增，在途
    # 帧 POST（真机 RTT 2-3s）返回前 state.index 未推进，此时终帧/下一
    # 帧并发取同一 index → 404「请求参数index需要递增」→ 回退普通发送
    #（用户看到半截预览卡住+第二条完整消息）。帧级锁后 index 单线程推进
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class QQBotChannel:
    """gateway 长连接 + C2C 收发（一问一答串行，整条发送不切分）。

    opt9-qqbot-preview：stream_preview=True 时订阅 bus delta 通道——
    buffer 累积、节流（1.5s/120 字符）逐帧 stream_messages 预览，失败
    ≥3 次熔断回退普通发送；终帧经 is_final=True 全文替换；无 msg_id
    （非被动窗口）放弃 preview 本轮禁用。
    """

    def __init__(
        self,
        bus: MessageBus,
        api: QQBotApi,
        allow_from: list | None = None,
        reconnect_backoff_s: float = 5.0,
        connect: Connect | None = None,
        stream_preview: bool = False,
        interrupt=None,
        inbox=None,
        plain_text: bool = True,
    ) -> None:
        self.bus = bus
        self.api = api
        self._allow_from = {str(u) for u in allow_from} if allow_from else set()
        # night10 安全轮（sec10-allowlist-warning）：空白名单=放行所有
        # （语义照常规设计不变），但必须有启动时的显眼可见性
        if not self._allow_from:
            logger.warning(
                "[qqbot] qqbot_allow_from 为空：当前放行所有用户——"
                "公开 bot 必须配置白名单（见 NOTES/qqbot-assumptions.md 第 6 条）",
            )
        self._reconnect_backoff_s = reconnect_backoff_s
        self._connect = connect
        self._stream_preview = stream_preview
        # 出站纯文本（night30-markdown-plain）：默认开——LLM 回复的
        # Markdown 在官方真机渲染不稳（** 原样漏出），发送前受控转纯
        # 文本；关 = markdown 原文直发（E8 旧行为）
        self._plain_text = plain_text
        self._interrupt = interrupt  # InterruptController | None（opt9-stop）
        # durable 出站账本（opt9-im-delivery）：None = 现状直发零回归
        self._inbox = inbox
        self._dispatcher = ChannelDispatcher(inbox) if inbox is not None else None
        self._live: _LiveStreamState | None = None
        bus.subscribe_outbound(CHANNEL, self._on_response)
        if stream_preview:
            bus.subscribe_delta(CHANNEL, self._on_delta)
        self._reply_chat_id: str | None = None
        self._response_ready = asyncio.Event()
        self._last_c2c_msg_id: dict[str, str] = {}
        self._msg_seq = 0
        self._last_seq: int | None = None   # 最新事件 s 序号（心跳携带）
        # night31-gateway-resume：READY 下发的会话 id——resume 续传唯一
        # 依据；op9 清空回退全新 IDENTIFY（宁可多一次全新连接不丢会话）
        self._session_id: str | None = None
        self._heartbeat_task: asyncio.Task | None = None

    # ── 序号与白名单 ──────────────────────────────────────────────

    def _next_msg_seq(self) -> int:
        """msg_seq 单调计数器（偏离原版 int(time.time()*1000)%65536）。"""
        self._msg_seq += 1
        return self._msg_seq

    def is_allowed(self, user_openid) -> bool:
        """空白名单放行所有；str 精确命中（user_openid 为开放平台按
        应用维度派发的标识，公开 bot 必须配置 allow_from）。"""
        if not self._allow_from:
            return True
        return str(user_openid) in self._allow_from

    # ── 入站事件 ──────────────────────────────────────────────────

    async def handle_dispatch(self, event_type: str, data: dict) -> bool:
        """op0 事件分流：C2C 私聊处理并等回复；其余（含 GROUP_*）忽略。"""
        if event_type == "C2C_MESSAGE_CREATE":
            return await self._handle_c2c(data)
        logger.debug("[qqbot] 忽略事件 event=%s", event_type)
        return False

    async def _handle_c2c(self, data: dict) -> bool:
        author = data.get("author")
        if not isinstance(author, dict):
            author = {}
        user_openid = str(data.get("user_openid") or author.get("user_openid") or "")
        if not user_openid:
            return False
        if not self.is_allowed(user_openid):
            logger.warning("[qqbot] 拒绝未授权私聊用户  user_openid=%s", user_openid)
            return False
        content = str(data.get("content") or "").strip()
        command = content
        # 附件入站（night15-vision-qqbot）：解析 image/* 附件 URL 收集进
        # media（下载在组消息层做，渠道不自己下）；防御式——缺失/坏元素
        # 逐条忽略，绝不影响文本消息路径。纯图消息（正文空白 + 有图）
        # 不再按空文本丢弃，正文置「[图片]」。
        media = self._collect_image_attachments(data)
        if not content and media:
            content = "[图片]"
        quote, quoted_media, reference = self._collect_reference(data)
        if quote:
            content = f"{quote}\n\n{content}".rstrip()
        media = list(dict.fromkeys(media + quoted_media))
        if not content:
            logger.info("[qqbot] 忽略私聊消息（空文本）  user_openid=%s", user_openid)
            return False
        message_id = str(data.get("id") or "")
        # /stop：不投递 inbound、不置 response_ready——请求中断并沿本
        # 渠道直接发回执；interrupt 为 None 时按普通消息处理（现状回归）
        if command == "/stop" and self._interrupt is not None:
            result = self._interrupt.request(f"{CHANNEL}:{user_openid}")
            await self.api.send_c2c_message(
                user_openid, result, self._next_msg_seq(), msg_id=message_id or None,
            )
            return False
        if message_id:
            # 记录 msg_id 供被动回复（官方平台要求带最近收到的消息 id）
            self._last_c2c_msg_id[user_openid] = message_id
            try:
                await self.api.send_input_notify(
                    user_openid, message_id, self._next_msg_seq(),
                )
            except Exception as e:
                logger.debug("[qqbot] 发送输入中提示失败: %s", e)
        self._reply_chat_id = f"c2c:{user_openid}"
        self._response_ready.clear()
        self._live = None  # 新一轮：preview 状态重置
        logger.info(
            "[qqbot] 收到私聊消息  user_openid=%s  msg_id=%s",
            user_openid, message_id,
        )
        await self.bus.publish_inbound(InboundMessage(
            channel=CHANNEL, sender=user_openid,
            chat_id=f"c2c:{user_openid}", content=content, media=media,
            metadata={"qqbot_reference": reference} if reference else {},
        ))
        # 回复发送完成后才处理下一条事件（一问一答串行，照 E6/E7）
        await self._response_ready.wait()
        return True

    @staticmethod
    def _collect_reference(data: dict) -> tuple[str, list[str], dict]:
        """Read embedded quote elements; never treat a reference index as text.

        Bound recursive payloads and label quoted text separately from the user's
        current message. Some gateway events supply only an index, without a body.
        """
        scene = data.get("message_scene")
        ext = scene.get("ext") if isinstance(scene, dict) else None
        reference: dict = {}
        if isinstance(ext, list):
            for entry in ext:
                if isinstance(entry, str) and entry.startswith("ref_msg_idx="):
                    reference["ref_msg_idx"] = entry.split("=", 1)[1]
        old_reference = data.get("message_reference")
        if isinstance(old_reference, dict) and old_reference.get("message_id"):
            reference["message_id"] = str(old_reference["message_id"])
        blocks: list[str] = []
        media: list[str] = []
        remaining = 32

        def visit(elements, depth=0, in_quote=False):
            nonlocal remaining
            if not isinstance(elements, list) or depth >= 4:
                return
            for element in elements:
                if remaining <= 0:
                    return
                remaining -= 1
                if not isinstance(element, dict):
                    continue
                quoted = in_quote or str(element.get("message_type")) == "103"
                if quoted:
                    reference["present"] = True
                    text = element.get("content")
                    text = text.strip()[:8000] if isinstance(text, str) else ""
                    images = QQBotChannel._collect_image_attachments(element)
                    media.extend(images)
                    author = element.get("author")
                    name = author.get("username") if isinstance(author, dict) else None
                    if text or images:
                        label = f"引用消息（{str(name)[:100]}）" if name else "引用消息"
                        body = text or "[图片]"
                        blocks.append(f"[{label}]\n" + "\n".join(
                            f"> {line}" for line in body.splitlines()))
                visit(element.get("msg_elements"), depth + 1, quoted)

        visit(data.get("msg_elements"))
        if str(data.get("message_type")) == "103":
            reference["present"] = True
        if reference and not blocks:
            blocks.append("[引用消息：平台未提供被引用的原文]")
        return "\n\n".join(blocks), media, reference

    @staticmethod
    def _collect_image_attachments(data: dict) -> list[str]:
        """解析 data["attachments"]：元素为 dict 且 content_type 以
        image/ 开头且 url 非空的收集进 media URL 列表；其余（缺失/
        非 dict/字段缺失/URL 空）逐条忽略。任何异常只记 debug，不影
        响文本消息路径。"""
        attachments = data.get("attachments")
        if not isinstance(attachments, list):
            return []
        urls: list[str] = []
        for item in attachments:
            try:
                if not isinstance(item, dict):
                    continue
                content_type = str(item.get("content_type") or "")
                url = str(item.get("url") or "").strip()
                if content_type.startswith("image/") and url:
                    urls.append(url)
            except Exception as e:
                logger.debug("[qqbot] 忽略异常附件元素: %s", e)
        return urls

    # ── 出站回复 ──────────────────────────────────────────────────

    # ── stream preview（opt9-qqbot-preview）───────────────────────

    def _live_retryable(self, e: Exception) -> bool:
        """QQBotApiError：5xx/429 视为可重试；其余（4xx 等）不可重试。"""
        if isinstance(e, QQBotApiError):
            return e.status_code is None or e.status_code >= 500 or e.status_code == 429
        return True

    async def _send_live_frame(self, state: _LiveStreamState, text: str,
                               is_final: bool) -> bool:
        """发送一帧 stream_messages；失败计数熔断（≥3 或不可重试即
        disabled），成功则串接 stream_msg_id 并推进 index。

        msg_seq 每帧递增（2026-09-21 修 40054005 消息被去重）：官方
        去重键为 msg_id+msg_seq 组合，长回合整流复用同一 seq 时终帧
        会被判重；官方口径"每次请求使用不同的 msgseq 值"，流式串接
        由 stream_msg_id 承担、msg_seq 只做去重。

        night35-stream-final-race：全程持有帧级锁——在途帧返回前其余
        帧（含终帧）阻塞等待，index 严格递增不并发；锁内推进 index。"""
        msg_seq = self._next_msg_seq()
        async with state.lock:
            if state.last_sent_text and not text.startswith(state.last_sent_text):
                if is_final:
                    state.disabled = True
                    logger.warning(
                        "[qqbot] stream preview 终帧前缀与已下发预览不一致，跳过 40111001 直接回退普通发送",
                    )
                else:
                    logger.debug("[qqbot] stream preview 中间帧前缀变化，跳过本帧以保只追加契约")
                return False
            try:
                result = await self.api.send_stream_message(
                    state.openid, text, msg_seq, state.msg_id,
                    state.index, is_final, stream_msg_id=state.stream_msg_id or None,
                )
            except Exception as e:
                state.failures += 1
                if not self._live_retryable(e) or state.failures >= _LIVE_MAX_FAILURES:
                    state.disabled = True
                    logger.warning(
                        "[qqbot] stream preview 失败（failures=%d，本轮回退普通发送）: %s",
                        state.failures, e,
                    )
                else:
                    logger.debug("[qqbot] stream preview 帧失败（可重试）: %s", e)
                return False
            new_id = str(result.get("id") or "")
            if new_id:
                state.stream_msg_id = new_id
            state.last_sent_text = text
            state.index += 1
            return True

    async def _on_delta(self, delta) -> None:
        """bus delta 订阅回调：累积 buffer，节流后发 preview 帧。

        thinking 帧跳过（night15-cot）：QQ 流式消息为只追加协议（官方
        错误码 40007「已下发内容前缀不可修改」），思考片段与前缀切换
        不可共存于单条流式消息（2026-09-21 实测 40113003）——思考展示
        走 web（kind=thinking 帧），QQ 正式消息只含干净正文。
        """
        if getattr(delta, "channel", None) != CHANNEL:
            return
        kind = getattr(delta, "kind", "content")
        if kind == "thinking":
            return
        if kind == "reset":
            state = self._live
            if state is not None and not state.completed:
                if state.stream_msg_id:
                    # 已有预览帧落到 QQ，无法重置前缀，禁用后续预览避免 40111001
                    state.disabled = True
                else:
                    state.buffer = ""
                    state.last_len = 0
            return
        if not self._stream_preview or self._response_ready.is_set():
            return  # 回合外的迟到 delta 忽略
        state = self._live
        if state is not None and (state.completed or state.disabled):
            return
        if state is None:
            if self._reply_chat_id is None or not self._reply_chat_id.startswith("c2c:"):
                return
            openid = self._reply_chat_id[len("c2c:"):]
            msg_id = self._last_c2c_msg_id.get(openid)
            if not msg_id:
                # 无被动 msg_id（非被动窗口）：放弃 preview，本轮禁用
                logger.warning(
                    "[qqbot] 无被动 msg_id，本轮放弃 stream preview（回退普通发送）",
                )
                self._live = _LiveStreamState(
                    openid=openid, msg_id="", msg_seq=self._next_msg_seq(),
                    disabled=True,
                )
                return
            state = _LiveStreamState(
                openid=openid, msg_id=msg_id, msg_seq=self._next_msg_seq(),
            )
            self._live = state
        state.buffer += delta.text
        now = asyncio.get_running_loop().time()
        if (
            now < state.next_at
            or len(state.buffer) - state.last_len < _LIVE_STREAM_MIN_CHARS
        ):
            return
        safe_raw = safe_stream_prefix(state.buffer, plain_text=self._plain_text)
        preview_text = self._out_text(safe_raw).rstrip() if safe_raw else ""
        if not preview_text or preview_text == state.last_sent_text:
            return
        state.next_at = now + _LIVE_STREAM_MIN_INTERVAL_S
        state.last_len = len(state.buffer)
        # 仅冲刷前缀稳定段（扣留未闭合行内/块级 Markdown 与 <meme: 尾标），
        # 保证后续帧与终帧严格满足 QQ 40111001 只追加前缀契约
        await self._send_live_frame(state, preview_text, is_final=False)

    def _out_text(self, text: str) -> str:
        """出站文本规整：plain_text 开时受控 Markdown → 结构化纯文本；
        关时走轻量 QQ Markdown 清洗（保留原生 MD，仅修真机渲染坑）。"""
        if not self._plain_text:
            return sanitize_qq_markdown(text)
        return markdown_to_plain(text)

    async def _send_media(self, msg: OutboundMessage,
                          target: str | None = None) -> None:
        """出站附加图片发送（表情包等）：纯出站不入会话库、严格 fail-open 不影响已发正文。"""
        media_items = list(getattr(msg, "media", None) or ())
        if not media_items:
            return
        openid = target or getattr(msg, "chat_id", None) or self._reply_chat_id or ""
        if openid.startswith("c2c:"):
            openid = openid[len("c2c:"):]
        if not openid:
            return
        upload_fn = getattr(self.api, "upload_c2c_image", None)
        send_media_fn = getattr(self.api, "send_c2c_media", None)
        if upload_fn is None or send_media_fn is None:
            return
        from pathlib import Path

        msg_id = self._last_c2c_msg_id.get(openid)
        for item in media_items:
            try:
                path = Path(str(item))
                if not path.is_file():
                    logger.warning("[qqbot] 跳过不存在的出站图片: %s", item)
                    continue
                file_info = await upload_fn(openid, path.read_bytes())
                await send_media_fn(
                    openid, file_info, self._next_msg_seq(), msg_id=msg_id,
                )
            except Exception as e:
                logger.warning("[qqbot] 出站图片发送失败（不影响正文）%s: %s", item, e)

    async def _send_plain(self, msg: OutboundMessage,
                          target: str | None = None) -> None:
        """既有出站路径：剥 c2c: 前缀整条发送（不切分）；target 显式
        指定时直发（replay 续投用，绕开 _reply_chat_id）。"""
        target = target or self._reply_chat_id or ""
        if target.startswith("c2c:"):
            target = target[len("c2c:"):]
        if msg.text or not getattr(msg, "media", None):
            await self.api.send_c2c_message(
                target, self._out_text(msg.text), self._next_msg_seq(),
                msg_id=self._last_c2c_msg_id.get(target),
            )
        await self._send_media(msg, target=target)

    async def _send_now(self, msg: OutboundMessage) -> None:
        """既有发送逻辑：preview 活跃时发终帧；终帧失败短退避重试一次
        （night35-stream-final-race）；重试仍失败或预览已中途熔断时撤回
        半截预览（尽力而为）后回退普通发送一次。"""
        state = self._live
        if self._stream_preview and state is not None and not state.completed:
            state.completed = True
            if not state.disabled:
                text = self._out_text(msg.text)
                if (
                    state.last_sent_text
                    and not text.startswith(state.last_sent_text)
                    and text.lstrip().startswith(state.last_sent_text)
                ):
                    text = text.lstrip()
                prefix_ok = (not state.last_sent_text) or text.startswith(state.last_sent_text)
                if prefix_ok:
                    if await self._send_live_frame(state, text, is_final=True):
                        await self._send_media(msg, target=state.openid)
                        return
                    # 终帧失败重试一次：index 竞态已由帧级互斥消除，重试兜
                    # 残余瞬态——成功则同一条流式消息原位收尾，不产生第二条
                    # 完整消息；首次失败未推进 index，重试同值合法
                    await asyncio.sleep(_FINAL_RETRY_BACKOFF_S)
                    if await self._send_live_frame(state, text, is_final=True):
                        await self._send_media(msg, target=state.openid)
                        return
                else:
                    state.disabled = True
                    logger.warning(
                        "[qqbot] stream preview 终帧前缀与已下发预览不一致，跳过 40111001 直接回退普通发送",
                    )
            # 走不到终帧（重试仍失败，或预览中途已熔断）：撤回已发的半
            # 截预览（尽力而为）再普通发送。撤回可能被平台拒绝——未终
            # 帧的流式消息实测 400——失败仅告警不阻塞回退，完整消息必须
            # 送达
            if state.stream_msg_id:
                try:
                    await self.api.delete_message(
                        state.openid, state.stream_msg_id,
                    )
                except Exception as e:
                    logger.warning(
                        "[qqbot] 预览撤回失败（半截预览残留，随后普通发送完整消息）: %s", e,
                    )
        await self._send_plain(msg)

    def _valid_push_target(self, chat_id: str) -> bool:
        """chat_id 路由目标校验（opt9-push-tool）：剥 c2c: 前缀后非空
        （无前缀视为裸 openid）。"""
        stripped = chat_id[len("c2c:"):] if chat_id.startswith("c2c:") else chat_id
        return bool(stripped.strip())

    def _proactive_delivery_id(self, target: str) -> str:
        """proactive 直投账本行 id（night14 wake14-ledger）：
        `qqbot|{chat_id}|p{unix秒}`——p 前缀与被动 seq 行区分；同秒
        冲突加 .n 序号后缀保证 id 全新（账本 delivered 去重会抑制同
        id 重发，直投每条都是新消息，不得复用旧 id）。"""

        base = f"qqbot|{target}|p{int(time.time())}"
        candidate = base
        n = 0
        while self._inbox.get(candidate) is not None:
            n += 1
            candidate = f"{base}.{n}"
        return candidate

    async def _on_response(self, msg: OutboundMessage) -> bool | None:
        """只消费本渠道出站：delivery 开启时先落账再发送（delivered 重复
        幂等跳过）；msg.chat_id 显式指定时以它为目标覆盖串行
        _reply_chat_id（非法格式丢弃，推送不走 preview）；preview/普通
        语义经 _send_now 原样；finally 恒置事件——出站失败不卡渠道。
        night14 wake14-ledger：chat_id 定向且无 seq（scheduler instant/
        Alert 副通道/wake 直投）也入账本——delivery_id 用 p 前缀约定
        （replay_pending 的 rsplit 解析天然兼容）；带 seq 的被动/soft
        回复路径账本行为零变化。"""

        try:
            if getattr(msg, "channel", None) != CHANNEL:
                return
            pushed = getattr(msg, "chat_id", None) is not None
            if pushed:
                if not self._valid_push_target(msg.chat_id):
                    logger.warning(
                        "[qqbot] 丢弃出站推送（非法 chat_id=%r）", msg.chat_id,
                    )
                    return False
                target = msg.chat_id
            else:
                target = self._reply_chat_id
                if target is None:
                    return False
            if pushed and (msg.metadata or {}).get("source_kind") == SCHEDULER_DIGEST:
                # 失败时由信箱保留原条目，后续简报重新读取。旧渠道账本的
                # 重放不携带简报结算回执，故这类消息直接确认本次发送。
                await self._send_plain(msg, target=target)
                return
            if self._dispatcher is not None and (msg.seq is not None
                                                 or pushed):
                delivery_id = (f"qqbot|{target}|{msg.seq}"
                               if msg.seq is not None
                               else self._proactive_delivery_id(target))

                async def send(_ch, text):
                    if pushed:
                        await self._send_plain(msg, target=target)
                    else:
                        await self._send_now(msg)

                receipt = await self._dispatcher.dispatch(
                    CHANNEL, delivery_id, msg.text, send,
                )
                if receipt.status != RECEIPT_SUCCESS:
                    raise RuntimeError(f"投递失败: {receipt.detail}")
                return
            if pushed:
                await self._send_plain(msg, target=target)
            else:
                await self._send_now(msg)
        finally:
            self._response_ready.set()

    async def replay_pending(self) -> int:
        """重启续投（opt9-im-delivery）：failed→pending 后逐条重投；
        send 闭包按 delivery_id rsplit('|', 2) 解出目标 openid 直发
        （chat 段含 c2c: 前缀冒号无妨）。inbox 未装配返回 0。"""
        if self._inbox is None or self._dispatcher is None:
            return 0
        requeued = self._inbox.requeue_failed(CHANNEL)
        if requeued:
            logger.info("[qqbot] 重投 %d 条 failed 记录", requeued)
        rows = self._inbox.load_pending(CHANNEL)
        targets = [row["delivery_id"].rsplit("|", 2)[1] for row in rows]

        async def send(_ch, text):
            target = targets.pop(0)
            if target.startswith("c2c:"):
                target = target[len("c2c:"):]
            await self.api.send_c2c_message(
                target, self._out_text(text), self._next_msg_seq(),
                msg_id=self._last_c2c_msg_id.get(target),
            )

        receipts = await self._dispatcher.replay(CHANNEL, send)
        delivered = sum(1 for r in receipts if r.status == RECEIPT_SUCCESS)
        if delivered:
            logger.info("[qqbot] 重启续投完成: %d 条", delivered)
        # 过期 delivered 账本行顺手清理（night11 r11-data-retention）：
        # 失败仅 debug，不影响续投主流程
        try:
            pruned = self._inbox.prune_delivered()
            if pruned:
                logger.info("[qqbot] 清理 %d 条过期 delivered 记录", pruned)
        except Exception as e:
            logger.debug("[qqbot] delivered 清理失败（忽略）: %s", e)
        return delivered

    # ── gateway 帧处理 ────────────────────────────────────────────

    async def _handle_frame(self, payload: dict, ws, token: str) -> None:
        """单帧分发：s 序号更新 / op10 IDENTIFY+心跳（有会话则 op6
        RESUME 续传，night31）/ op0 事件（READY 记会话、RESUMED 留痕）/ 
        op7 重连 / op9 会话失效回退。"""
        if isinstance(payload.get("s"), int):
            self._last_seq = payload["s"]
        op = payload.get("op")
        d = payload.get("d")
        if not isinstance(d, dict):
            d = {}
        if op == 10:
            if self._session_id:
                # night31 RESUME 续传：断线窗口未消费事件由平台按 seq
                # 重推（失败语义=外层重试仍带 session；服务端判失效自
                # 会下发 op9）
                await ws.send(json.dumps({
                    "op": 6,
                    "d": {"token": f"QQBot {token}",
                          "session_id": self._session_id,
                          "seq": int(self._last_seq or 0)},
                }))
            else:
                await ws.send(json.dumps({
                    "op": 2,
                    "d": {"token": f"QQBot {token}", "intents": INTENTS, "shard": [0, 1]},
                }))
            self._heartbeat_task = asyncio.create_task(
                self._heartbeat(ws, int(d["heartbeat_interval"])),
            )
        elif op == 0:
            t = str(payload.get("t"))
            if t == "READY":
                # 会话凭据：resume 唯一依据（不进 dispatch，消除无关 debug 噪声）
                self._session_id = str(d.get("session_id") or "") or None
            elif t == "RESUMED":
                logger.info("[qqbot] 网关会话已恢复(resume 成功)")
            else:
                await self.handle_dispatch(t, d)
        elif op == 7:
            raise ConnectionError("服务器要求重连")
        elif op == 9:
            # Invalid Session：服务端判会话失效——清会话回退全新识别，
            # 外层 net_errors 接住重连后下一轮 op10 走 IDENTIFY（回退即
            # 现状；op9 每次清会话=自愈有界，不可能连续 resume 失败循环）
            self._session_id = None
            raise ConnectionError("op9 会话失效,回退全新识别")

    async def _heartbeat(self, ws, heartbeat_ms: int) -> None:
        """op1 心跳：按间隔发送，d 携带最新 s 序号（_handle_frame 更新）。"""
        while True:
            await asyncio.sleep(max(1, heartbeat_ms / 1000))
            await ws.send(json.dumps({"op": 1, "d": self._last_seq}))

    # ── 连接循环 ──────────────────────────────────────────────────

    async def _run_gateway(self, url: str, token: str) -> None:
        """单次连接：recv 循环喂 _handle_frame；退出时停心跳、关连接。"""
        if self._connect is None:
            import websockets  # 分支内 import：非网络路径不加载

            ws = await websockets.connect(url)
        else:
            ws = await self._connect(url)
        self._heartbeat_task = None
        try:
            while True:
                raw = await ws.recv()
                payload = json.loads(raw)
                await self._handle_frame(payload, ws, token)
        finally:
            task, self._heartbeat_task = self._heartbeat_task, None
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    pass
            try:
                await ws.close()
            except Exception:
                pass

    # 网络类异常（重连容错覆盖范围）：TimeoutError 在 Python 3.9 不是
    # OSError 子类，须单列；websockets 握手/关闭异常均为 WebSocketException
    _NET_ERRORS: tuple = (
        OSError, ConnectionError, TimeoutError, asyncio.TimeoutError,
        QQBotApiError,
    )

    async def run(self) -> None:
        """外层连接循环：网络类异常退避后重连继续（不退出）；重连即重走
        get_gateway（token 与网关地址都刷新，天然处理 op7/断线/网关过期）。
        CancelledError 直接上抛不吞。启动前先做一次重启续投。"""
        import httpx  # 分支内 import：非网络路径不加载（同 websockets 惯例）
        import websockets.exceptions  # 分支内 import：网络层异常归入重连容错

        await self.replay_pending()
        # night31-net-tolerance 止血：httpx.HTTPError 覆盖 ConnectError/
        # ConnectTimeout/ReadTimeout/RemoteProtocolError 全家（httpcore
        # 异常经 httpx map_exceptions 必包装为 httpx 异常，不单列）——
        # 生产 journal 7 天 2 次 get_access_token 的 ConnectTimeout 逃逸
        # _NET_ERRORS 穿透 run() 顶层进程死（httpx 异常挂 Exception 不挂
        # OSError）。语义零变化：warning + 退避重连。
        net_errors = self._NET_ERRORS + (
            websockets.exceptions.WebSocketException,
            httpx.HTTPError,
        )
        while True:
            try:
                token = await self.api.get_access_token()
                url = await self.api.get_gateway()
                await self._run_gateway(url, token)
            except asyncio.CancelledError:
                raise
            except net_errors as e:
                logger.warning(
                    "[qqbot] gateway 连接断开，%.1fs 后重连: %s",
                    self._reconnect_backoff_s, e,
                )
                await asyncio.sleep(self._reconnect_backoff_s)
