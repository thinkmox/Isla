"""opt9-web-delta：web 真 delta 渲染（delta 帧直推 + final 落账）。

TestClient ws + Fake 流式/非流式 provider，全离线不起端口。
sharded 合成切片手法沿用 tests/test_web_shards.py。
"""
from __future__ import annotations

import sqlite3
from types import SimpleNamespace

from fastapi.testclient import TestClient

from agent.dispatch.inbox import STATUS_DELIVERED, DeliveryInbox
from agent.loop import AgentLoop
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from bus.queue import MessageBus
from channels.web import create_app


class FakeStreamingProvider:
    """流式 provider：逐块回调 on_delta 后返回全文。"""

    streams_deltas = True

    def __init__(self, chunks=None):
        self.chunks = chunks if chunks is not None else ["你", "好", "呀"]

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   on_delta=None):
        for chunk in self.chunks:
            if on_delta is not None:
                await on_delta(chunk)
        return SimpleNamespace(
            tool_calls=None, content=f"回复：{messages[-1]['content']}",
        )


class FakePlainProvider:
    """既有非流式 FakeProvider 同款（签名里没有 on_delta）。"""

    async def chat(self, *, messages, tools, model, max_tokens, system):
        return SimpleNamespace(
            tool_calls=None, content=f"回复：{messages[-1]['content']}",
        )


def _build(tmp_path, provider, sharded=False, stream_deltas=True):
    store = SessionStore(tmp_path / "isla.db")
    # TestClient 的 portal 线程与建库线程不同：测试侧放宽 sqlite 线程检查
    store._conn.close()
    store._conn = sqlite3.connect(str(store.db_path), check_same_thread=False)
    inbox = None
    if sharded:
        inbox = DeliveryInbox(tmp_path / "inbox.db")
        inbox._conn.close()
        inbox._conn = sqlite3.connect(str(inbox.db_path), check_same_thread=False)
    agent_loop = AgentLoop(
        bus=MessageBus(), provider=provider,
        tools=ToolRegistry(), session_store=store,
    )
    app = create_app(agent_loop, inbox=inbox, sharded=sharded,
                     delta_bytes=8, stream_deltas=stream_deltas)
    return store, inbox, app


def test_streaming_sends_live_deltas_then_chat(tmp_path):
    """非 sharded + 流式：先收若干 live delta 帧再收 chat 帧，分片拼接
    == 回复全文逐字符。"""
    _store, _inbox, app = _build(tmp_path, FakeStreamingProvider(["我", "在", "呢"]))
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text("在吗")
        deltas = []
        while True:
            frame = ws.receive_json()
            if frame["type"] == "delta":
                deltas.append(frame)
            else:
                break
        chat = frame

    assert [d["delivery_id"] for d in deltas] == ["live"] * 3
    assert [d["ordinal"] for d in deltas] == [0, 1, 2]
    assert [d["text"] for d in deltas] == ["我", "在", "呢"]
    # chat 帧全文与分片拼接逐字符一致
    assert chat["type"] == "chat"
    assert chat["text"] == "回复：在吗"
    assert "".join(d["text"] for d in deltas) != chat["text"]  # 分片是生成增量
    assert "".join(d["text"] for d in deltas) == "我在呢"


def test_non_streaming_has_no_delta_frames(tmp_path):
    """非流式 provider：无任何 delta 帧（E4 行为逐字节回归）。"""
    _store, _inbox, app = _build(tmp_path, FakePlainProvider())
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text("你好")
        frame = ws.receive_json()
    assert frame["type"] == "chat"
    assert frame["text"] == "回复：你好"
    assert frame["role"] == "assistant"
    assert frame["seq"] == 2
    assert frame["delivery_status"] == "delivered"


def test_sharded_streaming_live_delta_then_final_only(tmp_path):
    """sharded + 流式：无合成 delta（delivery_id 非 live），只有 live
    delta + final；落账存在。"""
    store, inbox, app = _build(
        tmp_path, FakeStreamingProvider(["甲", "乙", "丙"]), sharded=True)
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text("第一轮")
        frames = []
        while True:
            frame = ws.receive_json()
            frames.append(frame)
            if frame["type"] == "final":
                break
    deltas = [f for f in frames if f["type"] == "delta"]
    final = frames[-1]

    # live delta 帧 + 唯一 final（无合成切片帧）
    assert [d["delivery_id"] for d in deltas] == ["live", "live", "live"]
    assert [d["ordinal"] for d in deltas] == [0, 1, 2]
    assert "".join(d["text"] for d in deltas) == "甲乙丙"
    assert final["delivery_id"] == f"web:{final['seq']}"
    assert final["text"] == ""
    assert final["status"] == "delivered"
    # 落账照旧：assistant 事件 + inbox 恰一行 delivered
    stored = [e for e in store.load_history("web") if e.role == "assistant"]
    assert stored and stored[-1].seq == final["seq"]
    assert inbox.count() == 1
    row = inbox.get(f"web:{final['seq']}")
    assert row is not None and row["status"] == STATUS_DELIVERED


def test_sharded_non_streaming_synthetic_delta_unchanged(tmp_path):
    """sharded + 非流式：合成 delta 路径原样（E5 行为回归）。"""
    _store, inbox, app = _build(tmp_path, FakePlainProvider(), sharded=True)
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text("长回复" * 10)
        deltas, final = [], None
        while True:
            frame = ws.receive_json()
            if frame["type"] == "final":
                final = frame
                break
            deltas.append(frame)
    assert len(deltas) >= 2  # 8 字节预算下必然切多片
    assert [d["delivery_id"] for d in deltas] == [f"web:{final['seq']}"] * len(deltas)
    assert [d["ordinal"] for d in deltas] == list(range(len(deltas)))
    joined = b"".join(d["text"].encode("utf-8") for d in deltas)
    assert joined == ("回复：" + "长回复" * 10).encode("utf-8")
    assert inbox.count() == 1


def test_stream_deltas_false_disables_live_frames(tmp_path):
    """stream_deltas=False：流式 provider 也不产生 live delta（开关回退）。"""
    _store, _inbox, app = _build(tmp_path, FakeStreamingProvider(),
                                 stream_deltas=False)
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text("你好")
        frame = ws.receive_json()
    assert frame["type"] == "chat"
    assert frame["text"] == "回复：你好"
