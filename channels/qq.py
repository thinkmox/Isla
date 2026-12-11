"""QQ 渠道（E7，语义等价重建）。

语义来源：常规设计 infra/channels/qq_channel.py 的 _is_allowed 白名单、
私聊与群聊入站、chat_id 约定（私聊=user_id，群聊=gqq:{group_id} 且
会话按群共享）、send 私群路由 + CLI 式 bus 收发；群过滤经
qq_utils.group_should_process。/stop 中断、图片下载进附件、trace 合并
转发过程记录、user_map 索引、v3 ingress 运行时不移植（见
NOTES/qq-assumptions.md）。
"""
from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from agent.dispatch.dispatcher import ChannelDispatcher
from agent.dispatch.events import RECEIPT_SUCCESS
from agent.outbound import SCHEDULER_DIGEST
from bus.events import InboundMessage
from bus.queue import MessageBus
from channels.qq_api import OneBotApiError
from channels.qq_text_format import markdown_to_plain
from channels.qq_utils import (
    extract_image_urls,
    extract_text,
    group_chat_id,
    group_should_process,
    parse_group_chat_id,
    parse_groups,
)

logger = logging.getLogger(__name__)

CHANNEL = "qq"

_EVENT_POLL_S = 1.0  # 内层循环取事件超时：顺带探测连接存活（重连步用）


def _cq_image_suffix(media) -> str:
    """出站图片 CQ 码（night25-meme-channels，OneBot v11/NapCat 语义）：
    每个 media 路径尾接 `[CQ:image,file=file://{绝对路径}]`。NapCat 同
    机或共享卷可达为部署面前提（不可达属部署面，见 NOTES/
    qq-assumptions.md）。账本/切片不感知 media——后缀只在 send 闭包
    （final 投递路径）拼接，账本存原文。"""
    return "".join(
        f"[CQ:image,file=file://{path}]" for path in (media or [])
    )


class QQChannel:
    """入站事件处理 + 出站按 gqq: 前缀路由（一问一答串行，整条发送）。"""

    def __init__(
        self,
        bus: MessageBus,
        client,
        bot_uin,
        allow_from: list | None = None,
        groups: list[dict] | None = None,
        reconnect_backoff_s: float = 3.0,
        interrupt=None,
        images: bool = False,
        attachments_dir: str = "data/attachments",
        inbox=None,
        plain_text: bool = True,
    ) -> None:
        self.bus = bus
        self.client = client
        self.bot_uin = str(bot_uin)
        self._allow_from = {str(u) for u in allow_from} if allow_from else set()
        # night10 安全轮（sec10-allowlist-warning）：空白名单=放行所有
        # （语义照常规设计不变），但必须有启动时的显眼可见性
        if not self._allow_from:
            logger.warning(
                "[qq] qq_allow_from 为空：当前放行所有用户——"
                "公开 bot 必须配置白名单（见 NOTES/qq-assumptions.md 第 9 条）",
            )
        self._groups = parse_groups(groups)
        self._reconnect_backoff_s = reconnect_backoff_s
        self._interrupt = interrupt  # InterruptController | None（opt9-stop）
        self._images = images  # 入站图片下载存档（opt9-qq-images）
        self._attachments_dir = attachments_dir
        # durable 出站账本（opt9-im-delivery）：None = 现状直发零回归
        self._inbox = inbox
        # 出站结构化纯文本排版（night32-md-formatter）：默认开——
        # OneBot 文本消息不渲染 md，与 qqbot 渠道共享同一排版器
        # （channels/qq_text_format）；关 = 原文直发（旧行为）
        self._plain_text = plain_text
        self._dispatcher = ChannelDispatcher(inbox) if inbox is not None else None
        bus.subscribe_outbound(CHANNEL, self._on_response)
        self._reply_chat_id: str | None = None
        self._response_ready = asyncio.Event()

    def is_allowed(self, user_id) -> bool:
        """原 _is_allowed 语义：空白名单放行所有；str(user_id) 精确命中。"""
        if not self._allow_from:
            return True
        return str(user_id) in self._allow_from

    async def handle_event(self, event: dict) -> bool:
        """处理一条 OneBot 事件：仅私聊/群聊文本且过滤放行时投递 bus 并
        等待回复发送完成（一问一答串行，参照 E6 Telegram 渠道）。"""
        if event.get("post_type") != "message":
            return False
        message_type = event.get("message_type")
        if message_type == "private":
            return await self._handle_private(event)
        if message_type == "group":
            return await self._handle_group(event)
        return False

    # 入站图片扩展名白名单（照原 _extract_cq_images 下载语义的猜扩展名）
    _ALLOWED_EXTS = (".jpeg", ".jpg", ".png", ".gif", ".webp", ".bmp")

    @staticmethod
    def _guess_ext(url: str) -> str:
        """从 URL 猜扩展名（白名单外落 .bin）。"""
        name = url.split("?", 1)[0].rsplit("/", 1)[-1].lower()
        for ext in QQChannel._ALLOWED_EXTS:
            if name.endswith(ext):
                return ext
        return ".bin"

    async def _download(self, url: str, chat_id: str, seq: int) -> str | None:
        """下载单张图片进附件目录，返回落盘路径；失败仅 debug 不阻塞
        文本路径（opt9-qq-images）。httpx 分支内 import。"""
        try:
            import httpx

            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(
                    url,
                    headers={"User-Agent": "Mozilla/5.0 (Isla image fetcher)"},
                )
                resp.raise_for_status()
                data = resp.content
        except Exception as e:
            logger.debug("[qq] 图片下载失败（忽略）: %s", e)
            return None
        ext = self._guess_ext(url)
        path = Path(self._attachments_dir) / chat_id / (
            f"{int(time.time())}-{seq}{ext}"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return str(path)

    async def _fetch_images(self, raw_message: str, chat_id: str) -> str:
        """images 开启时下载 CQ 图片码并生成正文注记；无图/全失败返回
        空串（纯文本路径原样）。"""
        if not self._images:
            return ""
        urls = extract_image_urls(raw_message)
        if not urls:
            return ""
        paths: list[str] = []
        for i, url in enumerate(urls):
            saved = await self._download(url, chat_id, i)
            if saved is not None:
                paths.append(saved)
        if not paths:
            return ""
        note = ", ".join(paths)
        return f"\n（附带图片 {len(paths)} 张：{note}）"

    async def _handle_private(self, event: dict) -> bool:
        user_id = str(event.get("user_id"))
        if not self.is_allowed(user_id):
            logger.warning("[qq] 拒绝未授权用户  user_id=%s", user_id)
            return False
        raw = event.get("raw_message") or ""
        text = extract_text(raw)
        if not text:
            logger.info("[qq] 忽略私聊消息（纯文本为空）  user_id=%s", user_id)
            return False
        text += await self._fetch_images(raw, user_id)
        # /stop：不投递 inbound、不置 response_ready——请求中断并沿本
        # 渠道直接发回执；interrupt 为 None 时按普通消息处理（现状回归）
        if text.strip() == "/stop" and self._interrupt is not None:
            result = self._interrupt.request(f"{CHANNEL}:{user_id}")
            await self.client.send_private_msg(
                user_id=int(user_id), message=result,
            )
            return False
        self._reply_chat_id = user_id
        self._response_ready.clear()
        logger.info("[qq] 收到私聊消息  user_id=%s", user_id)
        await self.bus.publish_inbound(InboundMessage(
            channel=CHANNEL, sender=user_id, chat_id=user_id, content=text,
        ))
        # 回复发送完成后才处理下一条事件
        await self._response_ready.wait()
        return True

    async def _handle_group(self, event: dict) -> bool:
        group_id = str(event.get("group_id"))
        cfg = self._groups.get(group_id)
        if cfg is None:
            logger.info("[qq] 忽略未配置群  group_id=%s", group_id)
            return False
        user_id = str(event.get("user_id"))
        raw_message = event.get("raw_message") or ""
        if not group_should_process(cfg, user_id, raw_message, self.bot_uin):
            return False
        text = extract_text(raw_message)
        if not text:
            logger.info(
                "[qq] 忽略群聊消息（纯文本为空）  group_id=%s  user_id=%s",
                group_id, user_id,
            )
            return False
        # chat_id = gqq:{group_id}，会话按群共享
        chat_id = group_chat_id(group_id)
        text += await self._fetch_images(raw_message, chat_id)
        self._reply_chat_id = chat_id
        self._response_ready.clear()
        logger.info(
            "[qq] 收到群聊消息  group_id=%s  user_id=%s", group_id, user_id,
        )
        await self.bus.publish_inbound(InboundMessage(
            channel=CHANNEL, sender=user_id, chat_id=chat_id, content=text,
        ))
        await self._response_ready.wait()
        return True

    async def _send_to(self, chat_id: str, text: str) -> None:
        """按 chat_id 路由发送：gqq: 前缀群发，否则私聊（整条不切分）。
        replay 续投复用（显式目标，绕开 _reply_chat_id 串行状态）。"""
        group_id = parse_group_chat_id(chat_id)
        if group_id is not None:
            await self.client.send_group_msg(
                group_id=int(group_id), message=text,
            )
        else:
            await self.client.send_private_msg(
                user_id=int(chat_id), message=text,
            )

    def _valid_push_target(self, chat_id: str) -> bool:
        """chat_id 路由目标校验（opt9-push-tool）：纯数字私聊或
        gqq: 前缀群聊。"""
        return chat_id.startswith("gqq:") or chat_id.isdigit()

    async def _on_response(self, msg) -> bool | None:
        """只消费本渠道出站：按 gqq: 前缀路由到 send_group_msg /
        send_private_msg；整条发送不切分（QQ 无硬性文本长度上限，常规设计
        同此）；msg.chat_id 显式指定时以它为目标覆盖串行 _reply_chat_id
        （非法格式丢弃）；delivery 开启时先落账再发送（delivered 重复幂等
        跳过）；finally 恒置事件——出站失败不卡渠道。"""
        try:
            if getattr(msg, "channel", None) != CHANNEL:
                return
            if getattr(msg, "chat_id", None) is not None:
                if not self._valid_push_target(msg.chat_id):
                    logger.warning(
                        "[qq] 丢弃出站推送（非法 chat_id=%r）", msg.chat_id,
                    )
                    return False
                target = msg.chat_id
            else:
                target = self._reply_chat_id
                if target is None:
                    return False
            # night25-meme-channels：CQ 码在 send 闭包（final 投递路径）
            # 尾接——账本/切片不感知 media。night32-md-formatter：出站
            # 文本在 dispatch/直发前整段排版（排版后文本进账本——replay
            # 续投原样不再转，排版器对纯文本幂等；切片因此只见已排版
            # 文本，跨片结构不被切碎）
            media_suffix = _cq_image_suffix(getattr(msg, "media", None))
            out_text = self._out_text(msg.text)
            # 简报重试从未读信箱重新生成，渠道重放无法确认原批次。
            source_kind = (getattr(msg, "metadata", None) or {}).get("source_kind")
            if (self._dispatcher is not None and msg.seq is not None
                    and source_kind != SCHEDULER_DIGEST):
                delivery_id = f"qq|{target}|{msg.seq}"

                async def send(_ch, text):
                    await self._send_to(target, text + media_suffix)

                receipt = await self._dispatcher.dispatch(
                    CHANNEL, delivery_id, out_text, send,
                )
                if receipt.status != RECEIPT_SUCCESS:
                    raise RuntimeError(f"投递失败: {receipt.detail}")
                return
            await self._send_to(target, out_text + media_suffix)
        finally:
            self._response_ready.set()

    def _out_text(self, text: str) -> str:
        """出站文本排版（night32-md-formatter）：plain_text 开时受控
        Markdown → 结构化纯文本；关 = 原样直发（旧行为）。"""
        if not self._plain_text:
            return text
        return markdown_to_plain(text)

    async def replay_pending(self) -> int:
        """重启续投（opt9-im-delivery）：failed→pending 后逐条重投；
        send 闭包按 delivery_id rsplit('|', 2) 解出目标 chat 直发（chat
        段含冒号无妨）。inbox 未装配返回 0。"""
        if self._inbox is None or self._dispatcher is None:
            return 0
        requeued = self._inbox.requeue_failed(CHANNEL)
        if requeued:
            logger.info("[qq] 重投 %d 条 failed 记录", requeued)
        rows = self._inbox.load_pending(CHANNEL)
        targets = [row["delivery_id"].rsplit("|", 2)[1] for row in rows]

        async def send(_ch, text):
            target = targets.pop(0)
            await self._send_to(target, text)

        receipts = await self._dispatcher.replay(CHANNEL, send)
        delivered = sum(1 for r in receipts if r.status == RECEIPT_SUCCESS)
        if delivered:
            logger.info("[qq] 重启续投完成: %d 条", delivered)
        # 过期 delivered 账本行顺手清理（night11 r11-data-retention）：
        # 失败仅 debug，不影响续投主流程
        try:
            pruned = self._inbox.prune_delivered()
            if pruned:
                logger.info("[qq] 清理 %d 条过期 delivered 记录", pruned)
        except Exception as e:
            logger.debug("[qq] delivered 清理失败（忽略）: %s", e)
        return delivered

    async def recv_once(self, timeout: float = 0) -> int:
        """单步驱动：取一条事件处理，事件则返回 1、超时返回 0（供测试）。"""
        event = await self.client.next_event(timeout=timeout)
        if event is None:
            return 0
        await self.handle_event(event)
        return 1

    # 网络类异常（重连容错覆盖范围）：TimeoutError 在 Python 3.9 不是
    # OSError 子类，须单列；websockets 握手/关闭异常均为 WebSocketException
    _NET_ERRORS: tuple = (
        OSError, ConnectionError, TimeoutError, asyncio.TimeoutError,
        OneBotApiError,
    )

    async def run(self) -> None:
        """外层连接循环：网络类异常退避后重连继续（不退出）；
        CancelledError 直接上抛不吞，退出前关停客户端连接。启动前先做
        一次重启续投。"""
        import websockets.exceptions  # 分支内 import：网络层异常归入重连容错

        await self.replay_pending()
        net_errors = self._NET_ERRORS + (websockets.exceptions.WebSocketException,)
        try:
            while True:
                try:
                    await self.client.connect()
                    await self._run_connected()
                except asyncio.CancelledError:
                    raise
                except net_errors as e:
                    logger.warning(
                        "[qq] 连接断开，%.1fs 后重连: %s",
                        self._reconnect_backoff_s, e,
                    )
                    await asyncio.sleep(self._reconnect_backoff_s)
                    try:
                        await self.client.reconnect()
                    except asyncio.CancelledError:
                        raise
                    except net_errors as e2:
                        # 重连本身失败（如 NapCat 未就绪）：不退出，
                        # 下一轮 connect() 失败后按退避节奏再试
                        logger.warning("[qq] 重连尝试失败: %s", e2)
        finally:
            await self.client.close()

    async def _run_connected(self) -> None:
        """连接正常期间的内层循环（供重连步复用/测试）。"""
        while True:
            event = await self.client.next_event(timeout=_EVENT_POLL_S)
            if event is not None:
                await self.handle_event(event)
            elif not self.client.connected:
                raise ConnectionError("OneBot 连接已断开")
