"""OneBot v11 薄客户端（E7，语义等价重建）。

语义来源：常规设计 infra/channels/qq_channel.py 经 NcatBot SDK 访问
NapCat 的 OneBot v11 正向 WebSocket 交互语义（action + echo 关联、
status/retcode 包络、事件帧分流）。Isla 不引入 ncatbot，用已有
websockets 库（uvicorn[standard] 自带）直连正向 WS；connect 可注入，
离线测试一律注入 FakeConnection，不发真实 WS 连接、不绑真实端口。

单连接双工分发（本夜最易错点）：后台 receive task 在 connect() 内
启动——含非空 echo 的帧唤醒等待中的 call，post_type=message 事件帧
入事件队列，其余帧（meta_event 等）忽略。
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable, Awaitable
from urllib.parse import urlencode

logger = logging.getLogger(__name__)

Connect = Callable[[str], Awaitable[Any]]  # async (url) -> connection

_CALL_TIMEOUT_S = 30.0  # call 等响应帧的上限，超时抛 TimeoutError


class OneBotApiError(Exception):
    """OneBot action 响应 status!='ok' 或 retcode!=0 时抛出。"""

    def __init__(self, retcode: int | None = None, description: str = "") -> None:
        self.retcode = retcode
        self.description = description
        super().__init__(
            f"OneBot API 错误 retcode={retcode} description={description}"
        )


class OneBotClient:
    """OneBot v11 正向 WS 客户端：echo 关联的请求-响应 + 事件队列。"""

    def __init__(
        self,
        url: str,
        access_token: str = "",
        connect: Connect | None = None,
    ) -> None:
        if access_token:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}{urlencode({'access_token': access_token})}"
        self.url = url
        self._connect = connect
        self._conn: Any = None
        self._recv_task: asyncio.Task | None = None
        self._dead = False  # receive 循环已终止（连接断开）
        self._echo = 0
        self._pending: dict[Any, asyncio.Future] = {}
        self._events: asyncio.Queue = asyncio.Queue()

    # ── 连接生命周期 ──────────────────────────────────────────────

    async def connect(self) -> None:
        """幂等建立连接并启动后台 receive task（重复调用为 no-op）。"""
        if self._conn is not None:
            return
        if self._connect is None:
            import websockets  # 分支内 import：非网络路径不加载

            self._conn = await websockets.connect(
                self.url, open_timeout=10, max_size=None,
            )
        else:
            self._conn = await self._connect(self.url)
        self._dead = False
        self._recv_task = asyncio.create_task(self._receive_loop())

    @property
    def connected(self) -> bool:
        """连接是否存活（receive 循环已终止即视为断开）。"""
        return self._conn is not None and not self._dead

    async def close(self) -> None:
        """停 receive task、关连接；异常吞掉，二次 close 安全。"""
        task, self._recv_task = self._recv_task, None
        conn, self._conn = self._conn, None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        if conn is not None:
            try:
                await conn.close()
            except Exception:
                pass

    async def reconnect(self) -> None:
        """断线重连：关旧连接（异常吞掉）后重走 connect（幂等复用）。

        echo 计数不重置、事件队列保留——断线期间未处理事件不丢。
        """
        await self.close()
        await self.connect()

    # ── 双工分发 ──────────────────────────────────────────────────

    async def _receive_loop(self) -> None:
        conn = self._conn
        try:
            while True:
                frame = json.loads(await conn.recv())
                if not isinstance(frame, dict):
                    continue
                self._route(frame)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning("[qq] OneBot 接收循环结束: %s", e)
        finally:
            self._dead = True
            # 连接已终结：挂起的 call 立即失败，不等 30s 超时
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(ConnectionError("OneBot 连接已关闭"))
            self._pending.clear()

    def _route(self, frame: dict) -> None:
        echo = frame.get("echo")
        if echo is not None and echo != "":
            fut = self._pending.pop(echo, None)
            if fut is not None and not fut.done():
                fut.set_result(frame)
            return
        if frame.get("post_type") == "message":
            self._events.put_nowait(frame)
        # 其他帧（meta_event 等）忽略

    # ── action 调用 ───────────────────────────────────────────────

    async def call(self, action: str, **params: Any) -> Any:
        """发 action 帧（echo 自增不重复），等对应响应帧。

        status=='ok' 且 retcode==0 返回 data；否则抛
        OneBotApiError(retcode, str(status))；连接层异常原样上抛。
        """
        if self._conn is None:
            raise ConnectionError("OneBotClient 未连接（先 await connect()）")
        self._echo += 1
        echo = self._echo
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[echo] = fut
        await self._conn.send(
            json.dumps({"action": action, "params": params, "echo": echo})
        )
        try:
            frame = await asyncio.wait_for(fut, timeout=_CALL_TIMEOUT_S)
        except asyncio.TimeoutError:
            self._pending.pop(echo, None)
            raise TimeoutError(f"OneBot action 超时（{_CALL_TIMEOUT_S:.0f}s）: {action}")
        status = frame.get("status")
        retcode = frame.get("retcode")
        if status == "ok" and retcode == 0:
            return frame.get("data")
        raise OneBotApiError(retcode=retcode, description=str(status))

    async def next_event(self, timeout: float | None = None) -> dict | None:
        """取一条 message 事件；timeout 到期返回 None（None = 一直等）。"""
        try:
            return await asyncio.wait_for(self._events.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

    # ── 便捷方法 ──────────────────────────────────────────────────

    async def get_login_info(self) -> Any:
        """登录号信息（data 含 user_id/nickname）。"""
        return await self.call("get_login_info")

    async def send_private_msg(self, user_id, message: str) -> Any:
        return await self.call("send_private_msg", user_id=user_id, message=message)

    async def send_group_msg(self, group_id, message: str) -> Any:
        return await self.call("send_group_msg", group_id=group_id, message=message)
