"""e4-web-app：FastAPI 薄壳离线测试。

全部经 fastapi.testclient.TestClient，不起端口。离线装配：
FakeProvider + tmp SessionStore + AgentLoop（不用真实 LLMProvider，
规避 AsyncOpenAI 跨事件循环问题）。
"""
from __future__ import annotations

import sqlite3
from types import SimpleNamespace

from fastapi.testclient import TestClient

from agent.loop import AgentLoop
from agent.outbound import OutboundMessage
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


def _build(tmp_path):
    store = SessionStore(tmp_path / "isla.db")
    # TestClient 的 portal 线程与建库线程不同：测试侧放宽 sqlite 线程检查
    # （uvicorn 生产路径同线程，无需改 session_store）
    store._conn.close()
    store._conn = sqlite3.connect(str(store.db_path), check_same_thread=False)
    loop = AgentLoop(
        bus=MessageBus(),
        provider=FakeProvider(),
        tools=ToolRegistry(),
        session_store=store,
    )
    return loop, store


def _seed(store: SessionStore, text: str, role: str) -> None:
    store.append_event(OutboundMessage(
        channel="web", role=role, text=text,
        delivery_status="delivered",
    ))


def test_get_root_smoke(tmp_path):
    # e4-web-static 起 GET / 托管单页 UI（原 JSON 健康响应仅作缺文件回退，
    # 详见 tests/test_web_static.py）；此处只做 HTTP 200 冒烟。
    loop, _store = _build(tmp_path)
    client = TestClient(create_app(loop))
    resp = client.get("/")
    assert resp.status_code == 200


def test_history_replay_then_single_turn(tmp_path):
    loop, store = _build(tmp_path)
    _seed(store, "旧问题", "user")
    _seed(store, "旧回复", "assistant")

    client = TestClient(create_app(loop))
    with client.websocket_connect("/ws") as ws:
        h1 = ws.receive_json()
        h2 = ws.receive_json()
        assert h1["type"] == "history" and h1["seq"] == 1
        assert h1["role"] == "user" and h1["text"] == "旧问题"
        assert h2["type"] == "history" and h2["seq"] == 2
        assert h2["role"] == "assistant" and h2["text"] == "旧回复"

        ws.send_text("新问题")
        reply = ws.receive_json()
        assert reply["type"] == "chat"
        assert reply["text"] == "回复：新问题"
        assert reply["role"] == "assistant"
        assert reply["channel"] == "web"
        assert reply["delivery_status"] == "delivered"
        assert reply["seq"] == 4  # user 事件 seq=3，assistant 回复 seq=4


def test_two_consecutive_turns(tmp_path):
    loop, store = _build(tmp_path)
    client = TestClient(create_app(loop))
    with client.websocket_connect("/ws") as ws:
        ws.send_text("第一轮")
        first = ws.receive_json()
        assert first["type"] == "chat" and first["seq"] == 2
        assert first["text"] == "回复：第一轮"

        ws.send_text("第二轮")
        second = ws.receive_json()
        assert second["type"] == "chat" and second["seq"] == 4
        assert second["text"] == "回复：第二轮"


def test_error_frame_then_connection_usable(tmp_path):
    loop, _store = _build(tmp_path)
    provider = loop.provider
    client = TestClient(create_app(loop))
    with client.websocket_connect("/ws") as ws:
        provider.fail = True
        ws.send_text("会炸的一轮")
        error = ws.receive_json()
        assert error["type"] == "error"
        assert error["delivery_status"] == "error"
        assert error["seq"] is None
        assert "provider 炸了" in error["text"]

        # 连接继续可用：恢复后正常出 chat 帧
        provider.fail = False
        ws.send_text("恢复后的一轮")
        reply = ws.receive_json()
        assert reply["type"] == "chat"
        assert reply["text"] == "回复：恢复后的一轮"
