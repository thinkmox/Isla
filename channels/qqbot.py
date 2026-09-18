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
from typing import Any, Awaitable, Callable

from agent.outbound import OutboundMessage
from bus.events import InboundMessage
from bus.queue import MessageBus
from channels.qqbot_api import QQBotApi, QQBotApiError

logger = logging.getLogger(__name__)

CHANNEL = "qqbot"
INTENTS = 1 << 25  # 官方 GROUP_AND_C2C_EVENT

Connect = Callable[[str], Awaitable[Any]]  # async (url) -> ws


class QQBotChannel:
    """gateway 长连接 + C2C 收发（一问一答串行，整条发送不切分）。"""

    def __init__(
        self,
        bus: MessageBus,
        api: QQBotApi,
        allow_from: list | None = None,
        reconnect_backoff_s: float = 5.0,
        connect: Connect | None = None,
    ) -> None:
        self.bus = bus
        self.api = api
        self._allow_from = {str(u) for u in allow_from} if allow_from else set()
        self._reconnect_backoff_s = reconnect_backoff_s
        self._connect = connect
        bus.subscribe_outbound(CHANNEL, self._on_response)
        self._reply_chat_id: str | None = None
        self._response_ready = asyncio.Event()
        self._last_c2c_msg_id: dict[str, str] = {}
        self._msg_seq = 0
        self._last_seq: int | None = None   # 最新事件 s 序号（心跳携带）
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
        if not content:
            logger.info("[qqbot] 忽略私聊消息（空文本）  user_openid=%s", user_openid)
            return False
        message_id = str(data.get("id") or "")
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
        logger.info(
            "[qqbot] 收到私聊消息  user_openid=%s  msg_id=%s",
            user_openid, message_id,
        )
        await self.bus.publish_inbound(InboundMessage(
            channel=CHANNEL, sender=user_openid,
            chat_id=f"c2c:{user_openid}", content=content,
        ))
        # 回复发送完成后才处理下一条事件（一问一答串行，照 E6/E7）
        await self._response_ready.wait()
        return True

    # ── 出站回复 ──────────────────────────────────────────────────

    async def _on_response(self, msg: OutboundMessage) -> None:
        """只消费本渠道出站：剥 c2c: 前缀取 openid，整条发送不切分；
        msg_id 在场即被动回复；finally 恒置事件——出站失败不卡渠道。"""
        try:
            if getattr(msg, "channel", None) != CHANNEL:
                return
            if self._reply_chat_id is None:
                return
            target = self._reply_chat_id
            if target.startswith("c2c:"):
                target = target[len("c2c:"):]
            await self.api.send_c2c_message(
                target, msg.text, self._next_msg_seq(),
                msg_id=self._last_c2c_msg_id.get(target),
            )
        finally:
            self._response_ready.set()

    # ── gateway 帧处理 ────────────────────────────────────────────

    async def _handle_frame(self, payload: dict, ws, token: str) -> None:
        """单帧分发：s 序号更新 / op10 IDENTIFY+心跳 / op0 事件 / op7 重连。"""
        if isinstance(payload.get("s"), int):
            self._last_seq = payload["s"]
        op = payload.get("op")
        d = payload.get("d")
        if not isinstance(d, dict):
            d = {}
        if op == 10:
            await ws.send(json.dumps({
                "op": 2,
                "d": {"token": f"QQBot {token}", "intents": INTENTS, "shard": [0, 1]},
            }))
            self._heartbeat_task = asyncio.create_task(
                self._heartbeat(ws, int(d["heartbeat_interval"])),
            )
        elif op == 0:
            await self.handle_dispatch(str(payload.get("t")), d)
        elif op == 7:
            raise ConnectionError("服务器要求重连")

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
        CancelledError 直接上抛不吞。"""
        import websockets.exceptions  # 分支内 import：网络层异常归入重连容错

        net_errors = self._NET_ERRORS + (websockets.exceptions.WebSocketException,)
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
