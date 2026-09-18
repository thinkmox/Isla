"""e5-web-shards：web 渠道分片渲染离线测试。

TestClient + FakeProvider + tmp SessionStore + tmp DeliveryInbox，
全离线不起端口。sharded=False（默认）路径与 E4 完全一致。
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


class FakeProvider:
    """固定回复；fail=True 时抛异常（测 error 帧路径）。"""

    def __init__(self) -> None:
        self.fail = False

    async def chat(self, *, messages, tools, model, max_tokens, system):
        if self.fail:
            raise RuntimeError("provider 炸了")
        return SimpleNamespace(
            tool_calls=None, content=f"回复：{messages[-1]['content']}",
        )


def _build(tmp_path, sharded=False, delta_bytes=4096):
    store = SessionStore(tmp_path / "isla.db")
    # TestClient 的 portal 线程与建库线程不同：测试侧放宽 sqlite 线程检查
    store._conn.close()
    store._conn = sqlite3.connect(str(store.db_path), check_same_thread=False)
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    inbox._conn.close()
    inbox._conn = sqlite3.connect(str(inbox.db_path), check_same_thread=False)
    loop = AgentLoop(
        bus=MessageBus(), provider=FakeProvider(),
        tools=ToolRegistry(), session_store=store,
    )
    app = create_app(loop, inbox=inbox, sharded=sharded, delta_bytes=delta_bytes)
    return loop, store, inbox, app


def _read_until_final(ws) -> tuple[list[dict], dict]:
    deltas: list[dict] = []
    while True:
        frame = ws.receive_json()
        if frame["type"] == "final":
            return deltas, frame
        assert frame["type"] == "delta"
        deltas.append(frame)


def test_sharded_turn_deltas_plus_final(tmp_path):
    loop, store, inbox, app = _build(tmp_path, sharded=True, delta_bytes=8)
    body = "0123456789" * 9 + "你好🦊"  # 回复远超 8 字节预算且含多字节收尾
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text(body)
        deltas, final = _read_until_final(ws)

    assert len(deltas) >= 2
    # ordinal 连续编号，按 ordinal 拼接（encode 后）== 回复全文
    assert [d["ordinal"] for d in deltas] == list(range(len(deltas)))
    joined = b"".join(
        d["text"].encode("utf-8") for d in sorted(deltas, key=lambda x: x["ordinal"])
    )
    assert joined == f"回复：{body}".encode("utf-8")

    # final 空正文，seq 与落库 assistant 事件一致
    stored = [e for e in store.load_history("web") if e.role == "assistant"]
    assert stored and stored[-1].seq == final["seq"]
    assert final["text"] == ""
    assert final["delivery_id"] == f"web:{final['seq']}"
    assert final["channel"] == "web"
    assert final["status"] == "delivered"

    # inbox 恰一行 delivered
    assert inbox.count() == 1
    row = inbox.get(f"web:{final['seq']}")
    assert row is not None
    assert row["status"] == STATUS_DELIVERED
    assert row["text"] == f"回复：{body}"


def test_new_connection_receives_history_not_delta_replay(tmp_path):
    loop, _store, _inbox, app = _build(tmp_path, sharded=True, delta_bytes=8)
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text("第一轮")
        _deltas, final = _read_until_final(ws)
        assert final["seq"] == 2

    # 新连接：只收 history 帧（2 条），不重播 delta
    with client.websocket_connect("/ws") as ws2:
        h1 = ws2.receive_json()
        h2 = ws2.receive_json()
        assert h1["type"] == "history" and h1["seq"] == 1 and h1["role"] == "user"
        assert h2["type"] == "history" and h2["seq"] == 2
        assert h2["role"] == "assistant"
        # history 之后紧接新一轮的 delta 输出，而非旧 delta 重播
        ws2.send_text("第二轮")
        deltas, final2 = _read_until_final(ws2)
        assert deltas[0]["delivery_id"] == "web:4"
        assert final2["seq"] == 4


def test_sharded_false_matches_e4_single_chat(tmp_path):
    loop, store, inbox, app = _build(tmp_path, sharded=False)
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text("你好")
        frame = ws.receive_json()
        assert frame["type"] == "chat"
        assert frame["text"] == "回复：你好"
        assert frame["role"] == "assistant"
        assert frame["channel"] == "web"
        assert frame["seq"] == 2
        assert frame["delivery_status"] == "delivered"
    # 直连路径不写账本
    assert inbox.count() == 0


def test_sharded_true_inbox_none_falls_back_single_chat(tmp_path):
    store = SessionStore(tmp_path / "isla.db")
    store._conn.close()
    store._conn = sqlite3.connect(str(store.db_path), check_same_thread=False)
    loop = AgentLoop(
        bus=MessageBus(), provider=FakeProvider(),
        tools=ToolRegistry(), session_store=store,
    )
    client = TestClient(create_app(loop, inbox=None, sharded=True))
    with client.websocket_connect("/ws") as ws:
        ws.send_text("你好")
        frame = ws.receive_json()
        assert frame["type"] == "chat"  # 退回 E4 直连单帧
        assert frame["text"] == "回复：你好"


def test_provider_error_still_error_frame_and_connection_usable(tmp_path):
    loop, _store, inbox, app = _build(tmp_path, sharded=True, delta_bytes=8)
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        loop.provider.fail = True
        ws.send_text("会炸的一轮")
        error = ws.receive_json()
        assert error["type"] == "error"
        assert error["delivery_status"] == "error"
        assert error["seq"] is None
        assert "provider 炸了" in error["text"]
        assert inbox.count() == 0  # 失败轮次未落账（回复未产生）

        # 连接继续可用：恢复后正常走分片链路
        # （失败轮次仅 user 事件落库 seq=1；成功轮 user=seq2、assistant=seq3）
        loop.provider.fail = False
        ws.send_text("恢复后的一轮")
        deltas, final = _read_until_final(ws)
        assert deltas and final["seq"] == 3
        assert inbox.get("web:3")["status"] == STATUS_DELIVERED


def test_get_root_page_has_delta_final_markers_no_external(tmp_path):
    _loop, _store, _inbox, app = _build(tmp_path, sharded=True)
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    # delta/final 处理标记
    assert "'delta'" in resp.text
    assert "'final'" in resp.text
    # 无任何外链（单文件内联、零外链契约不变）
    assert "http://" not in resp.text
    assert "https://" not in resp.text
    assert "<script src=" not in resp.text
    assert "<link" not in resp.text
