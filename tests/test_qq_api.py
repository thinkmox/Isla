"""e7-qq-api：OneBot v11 薄客户端离线测试。

FakeConnection 脚本化 recv 帧序列（耗尽后挂起等待，不抛
StopIteration）+ 记录 send；不发真实 WS 连接、不绑真实端口。
"""
from __future__ import annotations

import asyncio
import json

from channels.qq_api import OneBotApiError, OneBotClient


class FakeConnection:
    """脚本化帧序列 + push 追加 + send 记录；耗尽后挂起等待。"""

    def __init__(self, frames=None) -> None:
        self.frames = list(frames or [])
        self.sent: list[str] = []
        self.closed = False
        self.url: str | None = None

    def push(self, frame: dict) -> None:
        self.frames.append(frame)

    async def send(self, payload: str) -> None:
        await asyncio.sleep(0)  # 让出控制权，模拟真实网络 await
        self.sent.append(payload)

    async def recv(self):
        while True:
            if self.frames:
                item = self.frames.pop(0)
                if isinstance(item, Exception):
                    raise item
                # 真实 WS recv 返回 str：dict 帧此处序列化
                return item if isinstance(item, str) else json.dumps(item)
            await asyncio.sleep(0.01)  # 挂起等待新帧

    async def close(self) -> None:
        self.closed = True


def fake_connect(conn: FakeConnection):
    """返回记录 url 的注入 connect。"""

    async def _connect(url: str) -> FakeConnection:
        conn.url = url
        return conn

    return _connect


async def _pump(n: int = 5) -> None:
    """让 receive task 消费若干轮帧。"""
    for _ in range(n):
        await asyncio.sleep(0.01)


def _ok(data, echo) -> dict:
    return {"status": "ok", "retcode": 0, "data": data, "echo": echo}


# ── echo 关联（并发两个 call 各自拿到对应 data） ─────────────────

def test_echo_routes_concurrent_calls_to_matching_data():
    async def flow():
        conn = FakeConnection()
        client = OneBotClient("ws://127.0.0.1:3001", connect=fake_connect(conn))
        await client.connect()
        t1 = asyncio.create_task(client.call("get_login_info"))
        t2 = asyncio.create_task(client.call("send_private_msg", user_id=42, message="hi"))
        await _pump(2)  # 让两个 call 都发出请求帧
        conn.push(_ok({"user_id": 10000, "nickname": "bot"}, echo=1))
        conn.push(_ok({"message_id": 7}, echo=2))
        r1, r2 = await asyncio.gather(t1, t2)
        await client.close()
        return conn, r1, r2

    conn, r1, r2 = asyncio.run(flow())
    # 请求帧结构 + echo 自增不重复
    assert [json.loads(s) for s in conn.sent] == [
        {"action": "get_login_info", "params": {}, "echo": 1},
        {"action": "send_private_msg", "params": {"user_id": 42, "message": "hi"}, "echo": 2},
    ]
    # 响应乱序到达也按 echo 关联
    assert r1 == {"user_id": 10000, "nickname": "bot"}
    assert r2 == {"message_id": 7}


# ── 事件帧入队 + next_event 有序；meta 帧忽略 ────────────────────

def test_event_frames_queued_in_order_and_meta_ignored():
    event1 = {"post_type": "message", "message_type": "private", "user_id": 1,
              "raw_message": "第一条"}
    meta = {"post_type": "meta_event", "meta_event_type": "heartbeat", "time": 1}
    event2 = {"post_type": "message", "message_type": "group", "group_id": 9,
              "user_id": 2, "raw_message": "第二条"}

    async def flow():
        conn = FakeConnection(frames=[event1, meta, event2])
        client = OneBotClient("ws://x", connect=fake_connect(conn))
        await client.connect()
        await _pump()  # receive task 消费全部预置帧
        got = [await client.next_event(timeout=1) for _ in range(2)]
        drained = await client.next_event(timeout=0.05)  # meta 未入队 → 队列空
        await client.close()
        return got, drained

    got, drained = asyncio.run(flow())
    assert got == [event1, event2]
    assert drained is None


def test_response_frame_never_leaks_into_event_queue():
    async def flow():
        conn = FakeConnection(frames=[_ok({"x": 1}, echo=9)])  # 无 pending 的响应帧
        client = OneBotClient("ws://x", connect=fake_connect(conn))
        await client.connect()
        await _pump()
        drained = await client.next_event(timeout=0.05)
        await client.close()
        return drained

    assert asyncio.run(flow()) is None


# ── ok 包络解包 data / failed 抛 OneBotApiError ──────────────────

def test_ok_envelope_unwraps_data():
    async def flow():
        conn = FakeConnection()
        client = OneBotClient("ws://x", connect=fake_connect(conn))
        await client.connect()
        t = asyncio.create_task(client.get_login_info())
        await _pump(2)
        conn.push(_ok({"user_id": 10000, "nickname": "veda"}, echo=1))
        data = await t
        await client.close()
        return data

    assert asyncio.run(flow()) == {"user_id": 10000, "nickname": "veda"}


def test_failed_response_raises_api_error_with_retcode():
    async def flow():
        conn = FakeConnection()
        client = OneBotClient("ws://x", connect=fake_connect(conn))
        await client.connect()
        t = asyncio.create_task(client.send_group_msg(group_id=9, message="m"))
        await _pump(2)
        conn.push({"status": "failed", "retcode": 1200, "echo": 1})
        try:
            await t
        except OneBotApiError as e:
            err = e
        await client.close()
        return err

    err = asyncio.run(flow())
    assert err.retcode == 1200
    assert "failed" in err.description


# ── access_token 拼 url（有无既有 query 两种） ───────────────────

def test_access_token_appended_without_existing_query():
    client = OneBotClient("ws://127.0.0.1:3001", access_token="tok123")
    assert client.url == "ws://127.0.0.1:3001?access_token=tok123"


def test_access_token_appended_with_existing_query():
    client = OneBotClient("ws://127.0.0.1:3001/?a=1", access_token="tok123")
    assert client.url == "ws://127.0.0.1:3001/?a=1&access_token=tok123"


def test_no_token_leaves_url_untouched():
    assert OneBotClient("ws://x?y=2").url == "ws://x?y=2"


# ── connect 幂等 / close 清理且二次 close 安全 ───────────────────

def test_connect_is_idempotent():
    async def flow():
        calls = {"n": 0}

        async def counting_connect(url):
            calls["n"] += 1
            return FakeConnection()

        client = OneBotClient("ws://x", connect=counting_connect)
        await client.connect()
        await client.connect()
        await client.connect()
        await client.close()
        return calls["n"]

    assert asyncio.run(flow()) == 1


def test_close_cleans_up_and_second_close_is_safe():
    async def flow():
        conn = FakeConnection()
        client = OneBotClient("ws://x", connect=fake_connect(conn))
        await client.connect()
        task = client._recv_task
        await client.close()
        first_task_state = task.done()
        await client.close()  # 二次 close 不抛错
        return conn.closed, first_task_state, client._recv_task, client._conn

    conn_closed, task_done, recv_task, inner_conn = asyncio.run(flow())
    assert conn_closed is True
    assert task_done is True
    assert recv_task is None
    assert inner_conn is None


def test_pending_call_fails_fast_when_connection_dies():
    async def flow():
        conn = FakeConnection()
        client = OneBotClient("ws://x", connect=fake_connect(conn))
        await client.connect()
        t = asyncio.create_task(client.call("get_login_info"))
        await _pump(2)               # future 已注册，receive 循环挂起等待
        conn.push(ConnectionError("boom"))  # 连接层异常（recv 抛出）
        try:
            await t
        except ConnectionError:
            err = "connection"
        except Exception as e:
            err = type(e).__name__
        await client.close()
        return err

    # 连接层异常原样上抛（不是 30s 超时也不是 OneBotApiError）
    assert asyncio.run(flow()) == "connection"


# ── 便捷方法参数透传 ─────────────────────────────────────────────

def test_convenience_methods_send_expected_actions():
    async def flow():
        conn = FakeConnection()
        client = OneBotClient("ws://x", connect=fake_connect(conn))
        await client.connect()
        t1 = asyncio.create_task(client.send_private_msg(user_id="42", message="私聊"))
        t2 = asyncio.create_task(client.send_group_msg(group_id="9", message="群聊"))
        await _pump(2)
        conn.push(_ok({}, echo=1))
        conn.push(_ok({}, echo=2))
        await asyncio.gather(t1, t2)
        await client.close()
        return [json.loads(s) for s in conn.sent]

    sent = asyncio.run(flow())
    assert sent[0] == {"action": "send_private_msg",
                       "params": {"user_id": "42", "message": "私聊"}, "echo": 1}
    assert sent[1] == {"action": "send_group_msg",
                       "params": {"group_id": "9", "message": "群聊"}, "echo": 2}
