"""night25-commands：/undo /status /chatid 命令面 + 会话末轮回滚。

常规设计 plugin_undo（_normalize_command/_find_last_passive_turn 语义）、
setup_helper（/chatid）、status_commands（运行态汇总 fail-open）的
toy 切片。全部离线：FakeProvider 记录请求 + tmp SessionStore。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agent.commands import (
    UNDO_EMPTY,
    chatid_reply,
    match_command,
    normalize_command,
    status_reply,
    undo_checkpoint_rejected,
    undo_ok_text,
)
from agent.compaction import CompactionCheckpoint, CompactionManager, CompactionStore
from agent.config import Config
from agent.loop import AgentLoop
from agent.outbound import OutboundMessage
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus


class FakeProvider:
    """记录每次收到的 messages，返回固定回复。"""

    def __init__(self, reply: str = "好的。") -> None:
        self.reply = reply
        self.received: list[list[dict]] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.received.append([dict(m) for m in messages])
        return SimpleNamespace(tool_calls=None, content=self.reply)


def _build_loop(provider, session_store=None, compaction=None,
                commands_enabled: bool = True) -> AgentLoop:
    return AgentLoop(
        bus=MessageBus(),
        provider=provider,
        tools=ToolRegistry(),
        model="fake-model",
        session_store=session_store,
        compaction=compaction,
        commands_enabled=commands_enabled,
    )


def _msg(content: str, channel: str = "cli", chat_id: str = "default",
         **meta) -> InboundMessage:
    return InboundMessage(channel=channel, sender="user", chat_id=chat_id,
                          content=content, metadata=meta or None)


def _turn(loop: AgentLoop, content: str, **kw) -> OutboundMessage:
    return asyncio.run(loop.handle_message(_msg(content, **kw)))


# ── 命令识别正反例 ───────────────────────────────────────────────

def test_match_commands():
    assert match_command("/undo") == "/undo"
    assert match_command("/status") == "/status"
    assert match_command("/chatid") == "/chatid"


def test_match_case_insensitive_and_at_suffix():
    assert match_command("/UNDO") == "/undo"
    assert match_command("/Status@my_bot") == "/status"
    assert match_command("  /chatid  extra") == "/chatid"  # 首词命中


def test_non_commands_pass_through():
    assert match_command("hello") is None
    assert match_command("") is None
    assert match_command("/undomania") is None   # 非精确首词
    assert match_command("/stop") is None        # 既有 /stop 面不受影响
    assert match_command("@undo") is None


def test_normalize_command_matches_original():
    # 原版 _normalize_command 语义逐字：strip/首词/小写/@剥离
    assert normalize_command("  /UNDO@Bot rest") == "/undo"
    assert normalize_command("") == ""
    assert normalize_command("hi there") == "hi"


# ── SessionStore.delete_last_turn 删除语义 ──────────────────────

def _store_with_turns(tmp_path, turns: int = 2) -> SessionStore:
    store = SessionStore(tmp_path / "isla.db")
    for i in range(turns):
        store.append_event(OutboundMessage(channel="cli", role="user",
                                           text=f"u{i + 1}"))
        store.append_event(OutboundMessage(channel="cli", role="assistant",
                                           text=f"a{i + 1}"))
    return store


def test_delete_last_turn_returns_seq_pair(tmp_path):
    store = _store_with_turns(tmp_path)
    assert store.delete_last_turn("cli") == (3, 4)
    remaining = [f"{e.role}:{e.text}" for e in store.load_history("cli")]
    assert remaining == ["user:u1", "assistant:a1"]
    store.close()


def test_delete_last_turn_empty_history(tmp_path):
    store = SessionStore(tmp_path / "isla.db")
    assert store.delete_last_turn("cli") is None
    store.close()


def test_delete_last_turn_no_user_pair(tmp_path):
    store = SessionStore(tmp_path / "isla.db")
    store.append_event(OutboundMessage(channel="cli", role="assistant",
                                       text="a1"))
    assert store.delete_last_turn("cli") is None  # 无 user 配对
    store.append_event(OutboundMessage(channel="cli", role="user", text="u1"))
    assert store.delete_last_turn("cli") is None  # 末尾不是 assistant
    store.append_event(OutboundMessage(channel="cli", role="assistant",
                                       text="a2"))
    assert store.delete_last_turn("cli") == (2, 3)  # 最近 user 配对
    remaining = [f"{e.role}:{e.text}" for e in store.load_history("cli")]
    assert remaining == ["assistant:a1"]
    store.close()


def test_delete_last_turn_trailing_user_is_none(tmp_path):
    store = SessionStore(tmp_path / "isla.db")
    store.append_event(OutboundMessage(channel="cli", role="user", text="u1"))
    store.append_event(OutboundMessage(channel="cli", role="assistant", text="a1"))
    store.append_event(OutboundMessage(channel="cli", role="user", text="u2"))
    assert store.delete_last_turn("cli") is None  # 末尾不是 assistant
    store.close()


# ── /undo 全链（loop 拦截） ──────────────────────────────────────

def test_undo_deletes_turn_and_stops_replay(tmp_path):
    provider = FakeProvider()
    store = SessionStore(tmp_path / "isla.db")
    loop = _build_loop(provider, session_store=store)

    _turn(loop, "第一轮")
    receipt = _turn(loop, "/undo")
    out = _turn(loop, "后续消息")

    # 回执文本：如实声明记忆未回滚
    assert "已撤销上一轮对话" in receipt.text
    assert "记忆未回滚" in receipt.text
    # 回执以 assistant 事件落库（渠道回放一致）；之后是"后续消息"
    # 回合自己的 user+assistant 两条
    events = store.load_history("cli")
    assert [e.text for e in events] == [receipt.text, "后续消息", out.text]
    assert events[0].role == "assistant"
    # 后续消息不重放被删轮：provider 收到的 history 无第一轮
    last_request = provider.received[-1]
    contents = [str(m.get("content")) for m in last_request]
    assert "第一轮" not in contents
    assert "好的。" not in contents  # 被删的 assistant 回复也不重放
    assert "后续消息" in contents
    store.close()


def test_undo_empty_history(tmp_path):
    store = SessionStore(tmp_path / "isla.db")
    loop = _build_loop(FakeProvider(), session_store=store)
    out = _turn(loop, "/undo")
    assert out.text == UNDO_EMPTY
    store.close()


def test_undo_rejected_when_checkpoint_crosses(tmp_path):
    provider = FakeProvider()
    store = SessionStore(tmp_path / "isla.db")
    compaction = CompactionManager(CompactionStore(tmp_path / "c.db"))
    loop = _build_loop(provider, session_store=store, compaction=compaction)
    _turn(loop, "第一轮")            # user seq=1, assistant seq=2
    compaction.store.save(CompactionCheckpoint(
        channel="cli", summary="摘要", source_from_seq=2,
        session_key="cli:default"))
    out = _turn(loop, "/undo")
    assert "无法撤销" in out.text
    assert "seq≤2" in out.text
    # 被删轮目标事件仍在（拒绝路径零删除；第三条为拒绝回执本身）
    events = store.load_history("cli")
    assert [e.text for e in events[:2]] == ["第一轮", "好的。"]
    store.close()


def test_undo_allowed_when_checkpoint_below_last_turn(tmp_path):
    store = SessionStore(tmp_path / "isla.db")
    compaction = CompactionManager(CompactionStore(tmp_path / "c.db"))
    loop = _build_loop(FakeProvider(), session_store=store,
                       compaction=compaction)
    _turn(loop, "第一轮")
    _turn(loop, "第二轮")
    # checkpoint 只覆盖第一轮（source_from_seq=2 < 末轮 user seq=3）
    compaction.store.save(CompactionCheckpoint(
        channel="cli", summary="摘要", source_from_seq=2,
        session_key="cli:default"))
    out = _turn(loop, "/undo")
    assert "已撤销" in out.text
    texts = [e.text for e in store.load_history("cli")]
    assert "第二轮" not in texts
    assert "第一轮" in texts
    store.close()


def test_undo_without_session_store():
    loop = _build_loop(FakeProvider(), session_store=None)
    out = _turn(loop, "/undo")
    assert "撤销失败" in out.text


def test_command_message_not_logged_and_no_provider_call(tmp_path):
    provider = FakeProvider()
    store = SessionStore(tmp_path / "isla.db")
    loop = _build_loop(provider, session_store=store)
    before = len(provider.received)
    out = _turn(loop, "/chatid")
    assert len(provider.received) == before      # 不触发 provider
    events = store.load_history("cli")
    assert [e.role for e in events] == ["assistant"]  # 命令不落库，回执落库
    store.close()


# ── /status /chatid 输出形状 ─────────────────────────────────────

def test_status_reply_shape_and_fail_open(tmp_path, monkeypatch):
    import sys
    monkeypatch.chdir(tmp_path)  # 无 VERSION 文件 → 版本 n/a
    (tmp_path / "VERSION").write_text("abc123 2026-09-25T00:00:00Z\n",
                                      encoding="utf-8")
    loop = _build_loop(FakeProvider())
    out = _turn(loop, "/status")
    # 有 VERSION 时读出版本
    assert "abc123" in out.text
    assert "模型：fake-model" in out.text
    # 命令拦截先于会话跟踪 → /status 自身不建会话（计 0）
    assert "跟踪会话数：0" in out.text
    # 无 scheduler/wake 插件 → 相关源 fail-open n/a，绝不抛
    assert "调度任务（启用）：n/a" in out.text
    assert "信箱未读：n/a" in out.text
    assert "wake 候选池：n/a" in out.text
    assert "运行时长：" in out.text


def test_status_reply_missing_version_is_na(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    loop = _build_loop(FakeProvider())
    text = status_reply(loop)
    assert "版本：n/a" in text


def test_chatid_reply_shape():
    text = chatid_reply("qqbot", "c2c:ABC")
    assert "qqbot:c2c:ABC" in text
    assert "schedule_targets" in text


def test_chatid_through_loop(tmp_path):
    store = SessionStore(tmp_path / "isla.db")
    loop = _build_loop(FakeProvider(), session_store=store)
    out = _turn(loop, "/chatid", channel="qqbot", chat_id="c2c:XYZ")
    assert "qqbot:c2c:XYZ" in out.text
    store.close()


def test_chatid_missing_chat_id_placeholder(tmp_path):
    loop = _build_loop(FakeProvider())
    out = _turn(loop, "/chatid", chat_id="")
    assert "（未知）" in out.text


# ── commands_enabled 关态零变化 ──────────────────────────────────

def test_commands_disabled_zero_change(tmp_path):
    provider = FakeProvider()
    store = SessionStore(tmp_path / "isla.db")
    loop = _build_loop(provider, session_store=store, commands_enabled=False)
    out = _turn(loop, "/undo")
    # 关态：命令原样走普通回合（provider 收到、user 事件落库）
    assert out.text == "好的。"
    contents = [str(m.get("content")) for m in provider.received[-1]]
    assert "/undo" in contents
    roles = [e.role for e in store.load_history("cli")]
    assert roles == ["user", "assistant"]
    store.close()


# ── config 一键 ──────────────────────────────────────────────────

def test_config_commands_enabled_default_and_load(tmp_path):
    assert Config("qwen", "m", "k", "").commands_enabled is True
    config_path = tmp_path / "config.json"
    config_path.write_text(
        '{"provider":"qwen","model":"m","api_key":"k","commands_enabled":false}',
        encoding="utf-8")
    assert Config.load(config_path).commands_enabled is False


def test_config_validation_commands_enabled(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        '{"provider":"qwen","model":"m","api_key":"k","commands_enabled":"yes"}',
        encoding="utf-8")
    import pytest
    with pytest.raises(ValueError) as exc:
        Config.load(config_path)
    assert "config.commands_enabled" in str(exc.value)


def test_config_example_json_commands_enabled():
    import json
    with open("config.example.json", encoding="utf-8") as f:
        data = json.load(f)
    assert data["commands_enabled"] is True
