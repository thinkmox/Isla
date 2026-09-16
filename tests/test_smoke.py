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
