"""e7-qq-reconnect：断线重连退避容错离线测试。

FakeClient 可编程——事件序列脚本化（脚本里的 Exception 在 next_event
抛出，ConnectionClosed 模拟 WS 断线）+ connect/reconnect/close 计数；
run() 以后台 task 驱动（backoff=0.01），以 CancelledError 收尾。
ensure_event_loop 垫片，不连真实 WS。
"""
from __future__ import annotations

import asyncio
import json
import logging

from agent.outbound import OutboundMessage
from bus.queue import MessageBus
from channels.qq import CHANNEL, QQChannel
from channels.qq_api import OneBotClient
from test_qq_api import FakeConnection
from websockets.exceptions import ConnectionClosed


class FakeClient:
    """可编程：事件序列（Exception = 断线）+ 连接/重连/关闭计数。"""

    def __init__(self, script=None) -> None:
        self.script = list(script or [])
        self.connected = False
        self.connect_calls = 0
        self.reconnect_calls = 0
        self.close_calls = 0
        self.private_sent: list[tuple] = []

    async def connect(self) -> None:
        if self.connected:
            return  # 幂等：已连接（与真实 connect() 语义一致）
        self.connect_calls += 1
        self.connected = True

    async def reconnect(self) -> None:
        self.reconnect_calls += 1
        await self.close()
        await self.connect()

    async def close(self) -> None:
        self.close_calls += 1
        self.connected = False

    async def next_event(self, timeout=None):
        await asyncio.sleep(0)  # 让出控制权，模拟真实网络 await
        if not self.connected:
            raise ConnectionError("连接已断开")
        if not self.script:
            await asyncio.sleep(0.01)  # 挂起等待（模拟真实 recv 阻塞）
            return None
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def send_private_msg(self, user_id, message):
        self.private_sent.append((user_id, message))


def _private_event(raw: str) -> dict:
    return {"post_type": "message", "message_type": "private",
            "user_id": 42, "raw_message": raw}


async def _responder(channel: QQChannel, bus: MessageBus, replies: list):
    """监视 inbound 队列逐条回复，经 _on_response 解锁渠道（等价
    dispatch_outbound 路径）。"""
    while True:
        if bus.inbound_size:
            msg = await bus.consume_inbound()
            replies.append(msg.content)
            await channel._on_response(OutboundMessage(
                channel=CHANNEL, text=f"回复：{msg.content}",
            ))
        await asyncio.sleep(0.01)


# ── 场景：两次断线不退出，第三次连接恢复处理 ─────────────────────

def test_run_survives_two_disconnects_and_recovers(caplog):
    async def flow():
        bus = MessageBus()
        client = FakeClient(script=[
            ConnectionClosed(None, None), _private_event("第一次"),
            ConnectionClosed(None, None), _private_event("第二次"),
        ])
        channel = QQChannel(bus=bus, client=client, bot_uin="10000",
                            reconnect_backoff_s=0.01)
        replies: list[str] = []
        run_task = asyncio.create_task(channel.run())
        responder = asyncio.create_task(_responder(channel, bus, replies))
        for _ in range(500):
            if len(client.private_sent) >= 2:
                break
            await asyncio.sleep(0.02)
        run_task.cancel()
        cancelled = False
        try:
            await run_task
        except asyncio.CancelledError:
            cancelled = True
        responder.cancel()
        await asyncio.gather(responder, return_exceptions=True)
        return client, replies, cancelled

    with caplog.at_level(logging.WARNING, logger="channels.qq"):
        client, replies, cancelled = asyncio.run(flow())

    assert cancelled is True                      # CancelledError 上抛
    assert client.reconnect_calls == 2            # 两次断线各重连一次
    assert client.connect_calls == 3              # 三个连接（重连后 connect 幂等复用）
    assert client.close_calls >= 1                # 退出前 close 被调用
    assert replies == ["第一次", "第二次"]          # 恢复后消息照常处理
    assert [m for _, m in client.private_sent] == ["回复：第一次", "回复：第二次"]
    warnings = [r for r in caplog.records if "连接断开" in r.getMessage()]
    assert len(warnings) == 2                     # 每次断线都有 warning


# ── OneBotClient.reconnect：echo 不重置、事件队列保留、旧连接关闭 ──

_PENDING_EVENT = {"post_type": "message", "raw_message": "待处理"}


def test_reconnect_preserves_echo_counter_and_event_queue():
    async def flow():
        conns = [FakeConnection(), FakeConnection()]
        made: list[FakeConnection] = []

        async def multi_connect(url: str) -> FakeConnection:
            conn = conns[len(made)]
            made.append(conn)
            return conn

        client = OneBotClient("ws://x", connect=multi_connect)
        await client.connect()
        t = asyncio.create_task(client.call("get_login_info"))
        for _ in range(20):
            if made[0].sent:
                break
            await asyncio.sleep(0.01)
        made[0].push({"status": "ok", "retcode": 0, "data": {}, "echo": 1})
        await asyncio.wait_for(t, timeout=1)

        # 断线前事件队列留一条未处理事件
        client._events.put_nowait(_PENDING_EVENT)

        await client.reconnect()

        # 新连接上的 call：echo 延续自增（== 2，不重置）
        t2 = asyncio.create_task(client.call("get_login_info"))
        for _ in range(20):
            if len(made) >= 2 and made[1].sent:
                break
            await asyncio.sleep(0.01)
        made[1].push({"status": "ok", "retcode": 0, "data": {}, "echo": 2})
        await asyncio.wait_for(t2, timeout=1)

        event = await client.next_event(timeout=0.05)
        return json.loads(made[1].sent[0])["echo"], event, made[0].closed

    sent_echo, event, old_closed = asyncio.run(flow())
    assert sent_echo == 2                    # echo 计数不重置
    assert event == _PENDING_EVENT           # 断线前未处理事件不丢
    assert old_closed is True                # 旧连接已关闭


# ── 回归（真实链路发现）：reconnect() 抛错不退出 run() ───────────

def test_run_survives_reconnect_failure(caplog):
    """真实链路回归：重连本身失败（如 NapCat 未就绪）时 run() 不退出，
    下轮 connect 恢复后继续处理。原实现 reconnect() 在 except 块内
    调用，其异常会逃逸杀死进程。"""

    class FlakyReconnectClient(FakeClient):
        """前两次 reconnect() 抛 ConnectionError（模拟对端未就绪）。"""

        def __init__(self, script) -> None:
            super().__init__(script)
            self.reconnect_failures = 2

        async def reconnect(self) -> None:
            self.reconnect_calls += 1
            await self.close()
            await self.connect()
            if self.reconnect_failures > 0:
                self.reconnect_failures -= 1
                raise ConnectionError("对端未就绪")

    async def flow():
        bus = MessageBus()
        client = FlakyReconnectClient(script=[
            ConnectionClosed(None, None),   # 断线 1 → 重连失败 1 次
            ConnectionClosed(None, None),   # 断线 2 → 重连失败 2 次
            _private_event("恢复后"),
        ])
        channel = QQChannel(bus=bus, client=client, bot_uin="10000",
                            reconnect_backoff_s=0.01)
        replies: list[str] = []
        run_task = asyncio.create_task(channel.run())
        responder = asyncio.create_task(_responder(channel, bus, replies))
        for _ in range(500):
            if len(client.private_sent) >= 1:
                break
            await asyncio.sleep(0.02)
        run_task.cancel()
        cancelled = False
        try:
            await run_task
        except asyncio.CancelledError:
            cancelled = True
        responder.cancel()
        await asyncio.gather(responder, return_exceptions=True)
        return client, replies, cancelled

    with caplog.at_level(logging.WARNING, logger="channels.qq"):
        client, replies, cancelled = asyncio.run(flow())

    assert cancelled is True                       # 进程未被重连失败杀死
    assert client.reconnect_calls == 2             # 两次断线各重连一次（失败也被接住）
    assert replies == ["恢复后"]                    # 恢复后照常处理
    assert [m for _, m in client.private_sent] == ["回复：恢复后"]
    assert sum(1 for r in caplog.records if "重连尝试失败" in r.getMessage()) == 2
