"""e3-compaction-loop 离线测试：压缩触发 + checkpoint 恢复。

FakeProvider 记录每次收到的 messages；全部工件 tmp 注入，
不写仓库 data/ 与 memory/ 目录。

水位算术（估算规则见 test_compaction_core）：
- 用户消息 "标记" + "星"*200 = 204 CJK → 203 + role(user)=1 → 204 token
- 助手回复 "好的。" = 3 CJK + role(assistant 9 字符)=3 → 6 token
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from conftest import ensure_event_loop

from agent.compaction import CompactionConfig, CompactionManager, CompactionStore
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


def _config(context: int, keep: int) -> CompactionConfig:
    return CompactionConfig(
        context_window_tokens=context, keep_recent_tokens=keep,
    )


def _build_loop(provider, compaction=None, session_store=None) -> AgentLoop:
    return AgentLoop(
        bus=MessageBus(),
        provider=provider,
        tools=ToolRegistry(),
        model="fake-model",
        max_iterations=2,
        session_store=session_store,
        compaction=compaction,
    )


def _user_text(marker: str) -> str:
    return marker + "星" * 200


async def _turn(loop: AgentLoop, text: str) -> None:
    await loop.handle_message(InboundMessage(
        channel="cli", sender="user", chat_id="default", content=text,
    ))


def _contents(messages: list[dict]) -> list[str]:
    return [m.get("content") or "" for m in messages]


class TestLoadHistorySinceSeq:
    def test_since_seq_filters_and_none_unchanged(self, tmp_path):
        store = SessionStore(tmp_path / "isla.db")
        for text in ("一", "二", "三"):
            store.append_event(OutboundMessage(channel="cli", role="user", text=text))

        assert [m.seq for m in store.load_history("cli", since_seq=None)] == [1, 2, 3]
        assert [m.seq for m in store.load_history("cli", since_seq=0)] == [1, 2, 3]
        assert [m.seq for m in store.load_history("cli", since_seq=2)] == [3]
        assert store.load_history("cli", since_seq=3) == []
        store.close()


class TestCompactionTrigger:
    def test_trigger_and_provider_sees_summary_prefix(self, tmp_path):
        # 水位 = 0.74 × 550 = 407；第二轮历史 414 ≥ 407 触发
        provider = FakeProvider()
        store = CompactionStore(tmp_path / "compaction.db")
        session = SessionStore(tmp_path / "isla.db")
        loop = _build_loop(
            provider,
            compaction=CompactionManager(store, _config(550, 200)),
            session_store=session,
        )

        asyncio.run(_turn(loop, _user_text("第一轮独特：")))
        # 第一轮未过水位：历史仅 1 条，无 checkpoint
        assert len(provider.received[-1]) == 1
        assert store.latest("cli") is None

        asyncio.run(_turn(loop, _user_text("第二轮独特：")))
        # 第二轮越过水位：provider 收到压缩后受控历史，首条为 [对话摘要] 前置消息
        conversation = provider.received[-1]
        assert len(conversation) == 2
        assert conversation[0]["content"].startswith("[对话摘要]\n")
        assert "第二轮独特：" in conversation[1]["content"]
        # 摘要请求也走了 provider（固定四节标题纪律）
        summary_request = provider.received[-2]
        assert len(summary_request) == 1
        assert "## 用户画像" in summary_request[0]["content"]
        assert "## 待办与未决" in summary_request[0]["content"]

        checkpoint = store.latest("cli")
        assert checkpoint is not None
        assert checkpoint.generation == 1
        assert checkpoint.summary == "好的。"
        # 被摘要部分 = 第一轮 user(seq1) + assistant(seq2) → 上界 seq=2
        assert checkpoint.source_from_seq == 2
        assert checkpoint.threshold_tokens == 407
        session.close()
        store.close()

    def test_keep_tail_within_budget(self, tmp_path):
        """尾部按 keep_recent_tokens 预算保留完整消息，而非机械条数。"""
        provider = FakeProvider()
        store = CompactionStore(tmp_path / "compaction.db")
        loop = _build_loop(
            provider,
            compaction=CompactionManager(store, _config(1000, 300)),
            session_store=SessionStore(tmp_path / "isla.db"),
        )

        for marker in ("第一轮：", "第二轮：", "第三轮：", "第四轮："):
            asyncio.run(_turn(loop, _user_text(marker)))

        # 第四轮历史 834 ≥ 740 触发：尾部保留 u3/a3/u4（414 ≥ 300），只摘要前两轮
        conversation = provider.received[-1]
        contents = _contents(conversation)
        assert contents[0].startswith("[对话摘要]")
        assert "第三轮：" in contents[1] and "第四轮：" in contents[-1]
        checkpoint = store.latest("cli")
        assert checkpoint is not None and checkpoint.source_from_seq == 4
        store.close()


class TestRestartRestore:
    def test_restore_summary_and_skip_summarized_events(self, tmp_path):
        provider1 = FakeProvider()
        store_path = tmp_path / "compaction.db"
        session_path = tmp_path / "isla.db"
        loop1 = _build_loop(
            provider1,
            compaction=CompactionManager(CompactionStore(store_path), _config(1000, 300)),
            session_store=SessionStore(session_path),
        )
        for marker in ("第一轮独特：", "第二轮独特：", "第三轮独特：", "第四轮独特："):
            asyncio.run(_turn(loop1, _user_text(marker)))
        # 第四轮触发过压缩，checkpoint 已落盘
        checkpoint1 = CompactionStore(store_path).latest("cli")
        assert checkpoint1 is not None and checkpoint1.generation == 1

        # 模拟重启：同库全新装配（asyncio.run 结束会置空当前 loop，
        # 构造 MessageBus 前先补垫片，见 tests/conftest.py）
        ensure_event_loop()
        provider2 = FakeProvider()
        compaction2 = CompactionManager(CompactionStore(store_path), _config(1000, 300))
        loop2 = _build_loop(provider2, compaction=compaction2,
                            session_store=SessionStore(session_path))
        asyncio.run(_turn(loop2, _user_text("重启后第五轮：")))

        # 恢复轮未越水位：provider 收到的即恢复后的完整历史
        conversation = provider2.received[-1]
        contents = _contents(conversation)
        assert contents[0].startswith("[对话摘要]\n")
        assert "好的。" in contents[0]            # 摘要来自 checkpoint
        assert not any("第一轮独特：" in c for c in contents)  # 已被摘要覆盖
        assert not any("第二轮独特：" in c for c in contents)  # 同上
        assert any("第三轮独特：" in c for c in contents)      # 尾部事件按 seq 恢复
        assert any("第四轮独特：" in c for c in contents)
        assert any("重启后第五轮：" in c for c in contents)
        # 本轮未再触发压缩：仍只有 generation 1
        assert compaction2.store.latest("cli").generation == 1
        # 摘要前置消息不落事件存储
        stored_texts = [
            e.text for e in SessionStore(session_path).load_history("cli", limit=100)
        ]
        assert not any("[对话摘要]" in text for text in stored_texts)


class TestRepeatedTriggers:
    def test_multiple_compactions_no_crash(self, tmp_path):
        provider = FakeProvider()
        store = CompactionStore(tmp_path / "compaction.db")
        loop = _build_loop(
            provider,
            compaction=CompactionManager(store, _config(600, 200)),
            session_store=SessionStore(tmp_path / "isla.db"),
        )

        for index in range(8):
            asyncio.run(_turn(loop, _user_text(f"第{index}轮：")))
            conversation = provider.received[-1]
            # 首次压缩发生后，历史首条始终是摘要前置消息
            if store.latest("cli") is not None:
                assert conversation[0]["content"].startswith("[对话摘要]")

        assert store.latest("cli").generation >= 2
        store.close()


class TestCompactionDisabled:
    def test_compaction_none_unchanged(self, tmp_path):
        provider = FakeProvider()
        store = CompactionStore(tmp_path / "compaction.db")
        session = SessionStore(tmp_path / "isla.db")
        loop = _build_loop(provider, compaction=None, session_store=session)

        asyncio.run(_turn(loop, _user_text("甲")))
        asyncio.run(_turn(loop, _user_text("乙")))

        # 行为与现状一致：完整历史逐轮累积，无 checkpoint
        assert len(provider.received[-1]) == 3
        assert store.latest("cli") is None
        session.close()
        store.close()
