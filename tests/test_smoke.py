"""冒烟测试：全部不调用真实 API。"""
import main
from agent.outbound import OutboundMessage
from agent.session_store import SessionStore


def test_import_main():
    """import main 不报错，装配入口存在。"""
    assert callable(main.build_agent)
    assert callable(main.run_once)
    assert callable(main.parse_args)


def test_outbound_session_store_roundtrip(tmp_path):
    """OutboundMessage 经 session_store 写入读出 roundtrip。"""
    store = SessionStore(tmp_path / "smoke.db")

    user = store.append_event(OutboundMessage(channel="cli", role="user", text="你好"))
    assistant = store.append_event(OutboundMessage(
        channel="cli", role="assistant", text="你好呀", delivery_status="delivered",
    ))

    # seq 由存储层分配，渠道内单调递增；未显式指定时 delivery_status 保持模型默认
    assert user.seq == 1 and user.delivery_status == "pending"
    assert assistant.seq == 2 and assistant.delivery_status == "delivered"

    history = store.load_history("cli")
    assert [(e.role, e.text, e.seq) for e in history] == [
        ("user", "你好", 1),
        ("assistant", "你好呀", 2),
    ]
    assert store.next_seq("cli") == 3
    assert store.load_history("web") == []


def test_restart_restores_history(tmp_path):
    """重启（新 store 实例）后事件仍在，可恢复会话。"""
    db = tmp_path / "restart.db"
    SessionStore(db).append_event(
        OutboundMessage(channel="cli", role="user", text="记住了吗")
    )

    reopened = SessionStore(db)
    assert [e.text for e in reopened.load_history("cli")] == ["记住了吗"]


def test_parse_once_args():
    """--once 参数解析。"""
    ns = main.parse_args(["--once", "你好"])
    assert ns.once == "你好" and ns.config == "config.json"

    ns2 = main.parse_args([])
    assert ns2.once is None and ns2.config == "config.json"

    ns3 = main.parse_args(["my.json"])
    assert ns3.once is None and ns3.config == "my.json"


def test_memory_recall_failure_does_not_kill_turn():
    """记忆召回抛错（如 embedding 服务不可用）只降级，不拖垮对话回合。"""
    import asyncio
    from types import SimpleNamespace

    from agent.loop import AgentLoop
    from agent.tools.registry import ToolRegistry
    from bus.events import InboundMessage
    from bus.queue import MessageBus

    class FakeProvider:
        async def chat(self, *, messages, tools, model, max_tokens, system):
            return SimpleNamespace(tool_calls=None, content="还好")

    class BoomMemory:
        def recall(self, text):
            raise RuntimeError("embedding 服务挂了")

    async def flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=FakeProvider(), tools=ToolRegistry(),
                         memory=BoomMemory())
        reply = await loop.handle_message(InboundMessage(
            channel="cli", sender="user", chat_id="default", content="还好吗",
        ))
        return reply.text

    assert asyncio.run(flow()) == "还好"
