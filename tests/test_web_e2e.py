"""e4-web-e2e：Web 渠道端到端验收（PLAN.md E4『浏览器对话，人格与记忆与 CLI 一致』）。

全链路离线：FakeProvider/FakeEmbedder + veda/long_term_memory/memory/behavior
组装块 + tmp SessionStore + tmp 记忆库（测速手法同 tests/test_long_e2e.py：
MemoryConfig 收敛参数调快 + tmp 库 PRAGMA 关 fsync）。AgentLoop + create_app，
全部经 TestClient 不起真实端口。
"""
from __future__ import annotations

import asyncio
import sqlite3
from types import SimpleNamespace

from fastapi.testclient import TestClient

from agent.loop import AgentLoop
from agent.memory.engine import MemoryEngine
from agent.memory.model import MemoryConfig
from agent.memory.store import MemoryStore
from agent.prompting import (
    PromptAssembler,
    PromptBlock,
    behavior_rules_block,
    long_term_memory_block,
    memory_block,
    session_context_block,
)
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus
from channels.web import create_app

KEY1 = "量子玫瑰"
KEY2 = "星空灯塔"


class KeywordEmbedder:
    """关键词 → 单位基向量；KEY1/KEY2/其他 各自正交（手法同 test_memory_e2e）。"""

    DIM = 4

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        def one(t: str) -> tuple[float, ...]:
            if KEY1 in t:
                return (1.0, 0.0, 0.0, 0.0)
            if KEY2 in t:
                return (0.0, 1.0, 0.0, 0.0)
            return (0.0, 0.0, 1.0, 0.0)

        return [one(t) for t in texts]


class FakeProvider:
    """记录每次 system prompt，返回固定回复。"""

    def __init__(self) -> None:
        self.systems: list[str] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.systems.append(system or "")
        return SimpleNamespace(tool_calls=None, content="好的。")


def _build(tmp_path, db_name: str = "isla.db"):
    """与 main.build_agent 同构的离线装配（tmp 全注入）。

    TestClient 的 portal 线程与测试主线程都要碰 sqlite 连接（WS 轮在
    portal 线程、CLI 轮在主线程），两个库的连接都放宽线程检查；
    访问严格串行，无并发竞争。
    """
    session_store = SessionStore(tmp_path / db_name)
    session_store._conn.close()
    session_store._conn = sqlite3.connect(
        str(tmp_path / db_name), check_same_thread=False)

    memory_path = tmp_path / f"{db_name}.memory"
    memory_store = MemoryStore(memory_path)
    memory_store._conn.close()
    memory_conn = sqlite3.connect(str(memory_path), check_same_thread=False)
    # 离线 e2e 测速手法（同 test_long_e2e）：tmp 库关 fsync/回滚日志
    memory_conn.execute("PRAGMA synchronous=OFF")
    memory_conn.execute("PRAGMA journal_mode=MEMORY")
    memory_store._conn = memory_conn

    memory = MemoryEngine(
        memory_store, KeywordEmbedder(),
        MemoryConfig(restart=0.99, tolerance=1e-4),
    )
    prompts = PromptAssembler()
    prompts.add(PromptBlock("veda", 10, lambda ctx: "你是守塔人 Isla。"))
    prompts.add(long_term_memory_block())
    prompts.add(memory_block())
    prompts.add(behavior_rules_block("简短回应，不编造。", 100))
    prompts.add(session_context_block())

    provider = FakeProvider()
    loop = AgentLoop(
        bus=MessageBus(),
        provider=provider,
        tools=ToolRegistry(),
        model="fake-model",
        prompts=prompts,
        session_store=session_store,
        memory=memory,
    )
    return loop, provider, session_store


def _cli_msg(text: str) -> InboundMessage:
    return InboundMessage(
        channel="cli", sender="user", chat_id="default", content=text,
    )


def _strip_session_context(system: str) -> str:
    """剔除 session_context 渠道行所在段（'会话上下文：' 开头的段）。"""
    return "\n\n".join(
        seg for seg in system.split("\n\n")
        if not seg.startswith("会话上下文：")
    )


def test_web_and_cli_share_persona(tmp_path):
    """(a) 人格一致：同装配下 web 轮与 cli 轮的 system 剔除渠道段后逐段一致。"""
    loop_web, provider_web, _store_web = _build(tmp_path, "web.db")
    loop_cli, provider_cli, _store_cli = _build(tmp_path, "cli.db")

    client = TestClient(create_app(loop_web))
    with client.websocket_connect("/ws") as ws:
        ws.send_text("第一轮 web 问好")
        assert ws.receive_json()["type"] == "chat"
    web_system = provider_web.systems[-1]

    asyncio.run(loop_cli.handle_message(_cli_msg("第一轮 cli 问好")))
    cli_system = provider_cli.systems[-1]

    assert _strip_session_context(web_system) == _strip_session_context(cli_system)
    assert "你是守塔人 Isla。" in web_system
    # 渠道行确实存在且各不相同（证明剔除的是 session_context 段）
    assert "- 渠道：web" in web_system
    assert "- 渠道：cli" in cli_system


def test_memory_consistent_both_directions(tmp_path):
    """(b) 记忆一致：web 轮埋的关键词在 cli 轮召回，反向亦然。"""
    loop, provider, _store = _build(tmp_path)
    client = TestClient(create_app(loop))

    # web 轮埋 KEY1
    with client.websocket_connect("/ws") as ws:
        ws.send_text(f"{KEY1}是我在乎的东西")
        assert ws.receive_json()["type"] == "chat"

    # cli 轮：memory_block 命中 KEY1
    asyncio.run(loop.handle_message(_cli_msg(f"想起{KEY1}了吗")))
    assert f"{KEY1}是我在乎的东西" in provider.systems[-1]

    # 反向：cli 轮埋 KEY2，web 轮召回（重连先收 2 条 history 帧再收 chat）
    asyncio.run(loop.handle_message(_cli_msg(f"把{KEY2}也记下来")))
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "history"
        assert ws.receive_json()["type"] == "history"
        ws.send_text("聊点别的")
        assert ws.receive_json()["type"] == "chat"
    assert f"{KEY2}也记下来" in provider.systems[-1]


def test_event_stream_seq_matches_store(tmp_path):
    """(c) 事件流渲染：chat 帧 seq 与落库 seq 一致；history 帧升序且与库内一致。"""
    loop, _provider, store = _build(tmp_path)
    client = TestClient(create_app(loop))

    with client.websocket_connect("/ws") as ws:
        ws.send_text(f"{KEY1}先记一轮")
        chat = ws.receive_json()

    events = store.load_history("web")
    assert [e.role for e in events] == ["user", "assistant"]
    assert chat["seq"] == events[-1].seq
    assert chat["seq"] == events[0].seq + 1
    assert chat["text"] == events[-1].text

    # history 回放：seq 升序、内容与库内事件逐条一致
    with client.websocket_connect("/ws") as ws:
        h1 = ws.receive_json()
        h2 = ws.receive_json()
    assert [h1["seq"], h2["seq"]] == [e.seq for e in events]
    assert [h1["text"], h2["text"]] == [e.text for e in events]
    assert all(f["type"] == "history" for f in (h1, h2))


def test_restart_recovery(tmp_path):
    """(d) 重启恢复：同 db 新建 AgentLoop + create_app，history 含旧消息且能续聊。"""
    db_name = "restart.db"
    loop1, provider1, _s1 = _build(tmp_path, db_name)
    client1 = TestClient(create_app(loop1))
    with client1.websocket_connect("/ws") as ws:
        ws.send_text(f"重启前的{KEY1}")
        assert ws.receive_json()["type"] == "chat"

    # 模拟重启：同 db 全新装配
    loop2, provider2, _s2 = _build(tmp_path, db_name)
    client2 = TestClient(create_app(loop2))
    with client2.websocket_connect("/ws") as ws:
        h1 = ws.receive_json()
        h2 = ws.receive_json()
        assert h1["type"] == "history" and f"重启前的{KEY1}" in h1["text"]
        assert h2["type"] == "history"

        # 继续对话正常
        ws.send_text("重启后的第一句话")
        reply = ws.receive_json()
        assert reply["type"] == "chat"
        assert reply["text"] == "好的。"
        assert reply["seq"] == h2["seq"] + 2  # user 事件 + assistant 回复
