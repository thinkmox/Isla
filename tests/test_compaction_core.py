"""e3-compaction-core 离线测试：水位估算 / should_compact 边界 /
CompactionStore 落盘语义 / summarize_messages（全部 tmp 注入，无网络）。"""
from __future__ import annotations

from agent.compaction import (
    SUMMARY_HEADINGS,
    CompactionConfig,
    CompactionManager,
    CompactionStore,
    CompactionCheckpoint,
    estimate_messages_tokens,
    estimate_tokens,
    should_compact,
    summarize_messages,
)


def _msg(role: str, content: str) -> dict:
    return {"role": role, "content": content}


class TestEstimateTokens:
    def test_cjk_one_token_per_char(self):
        assert estimate_tokens("") == 0
        assert estimate_tokens("你") == 1
        assert estimate_tokens("你好") == 2
        assert estimate_tokens("你好世界") == 4

    def test_other_one_token_per_4_chars(self):
        assert estimate_tokens("abc") == 1          # 3 字符 → ceil(3/4)=1
        assert estimate_tokens("hello world!") == 3  # 12 字符 → 3
        assert estimate_tokens("hello") == 2         # 5 字符 → 2

    def test_mixed_cjk_and_ascii(self):
        # 2 个 CJK（各 1 token）+ 5 个其他字符（ceil(5/4)=2）= 4
        assert estimate_tokens("你好world") == 4

    def test_messages_sum_role_and_content(self):
        messages = [_msg("user", "你好"), _msg("assistant", "hello!")]
        # user(4字符)=1 + 你好=2 + assistant(9字符)=3 + hello!(6字符)=2
        assert estimate_messages_tokens(messages) == 8


class TestShouldCompact:
    def test_boundary_around_threshold(self):
        config = CompactionConfig(context_window_tokens=100, soft_limit_ratio=0.74)
        # 每条 {"role":"user","content":"x"}：role 4 字符=1 + content 1 字符=1 → 2 token
        # 阈值 = 0.74 × 100 = 74
        below = [_msg("user", "x") for _ in range(36)]  # 72 < 74
        at = [_msg("user", "x") for _ in range(37)]     # 74 >= 74
        assert should_compact(below, config) is False
        assert should_compact(at, config) is True

    def test_default_config_values_copied_from_origin(self):
        config = CompactionConfig()
        assert config.context_window_tokens == 32768
        assert config.soft_limit_ratio == 0.74
        assert config.keep_recent_tokens == 20000
        assert config.summary_max_tokens == 8192


class TestCompactionStore:
    def test_roundtrip_and_generation_autoincrement(self, tmp_path):
        store = CompactionStore(tmp_path / "compaction.db")
        first = store.save(CompactionCheckpoint(
            channel="cli", summary="摘要一", source_from_seq=6, threshold_tokens=24226,
        ))
        assert first.generation == 1
        assert first.created_at  # 落盘时补齐时间戳

        second = store.save(CompactionCheckpoint(
            channel="cli", summary="摘要二", source_from_seq=20, threshold_tokens=24226,
        ))
        assert second.generation == 2

        latest = store.latest("cli")
        assert latest is not None
        assert latest.generation == 2
        assert latest.summary == "摘要二"
        assert latest.source_from_seq == 20
        assert latest.threshold_tokens == 24226
        assert latest.created_at == second.created_at
        store.close()

    def test_latest_empty_channel_returns_none(self, tmp_path):
        store = CompactionStore(tmp_path / "compaction.db")
        assert store.latest("nobody") is None
        store.close()

    def test_multi_channel_isolation(self, tmp_path):
        store = CompactionStore(tmp_path / "compaction.db")
        store.save(CompactionCheckpoint(channel="cli", summary="cli-1"))
        store.save(CompactionCheckpoint(channel="web", summary="web-1"))
        store.save(CompactionCheckpoint(channel="web", summary="web-2"))

        cli_latest = store.latest("cli")
        web_latest = store.latest("web")
        assert cli_latest is not None and cli_latest.generation == 1
        assert cli_latest.summary == "cli-1"
        assert web_latest is not None and web_latest.generation == 2
        assert web_latest.summary == "web-2"
        store.close()


class _FakeSummarize:
    """记录收到的 prompt 并返回固定摘要的 Fake 可调对象。"""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def __call__(self, prompt_text: str) -> str:
        self.prompts.append(prompt_text)
        return self.reply


class TestSummarizeMessages:
    def test_history_passed_to_summarize_and_reply_returned(self):
        fake = _FakeSummarize(
            "## 用户画像\n- 用户喜欢天文\n\n## 关键事实\n- 在看星空灯塔\n"
            "\n## 进行中的话题\n- 观星计划\n\n## 待办与未决\n- 无"
        )
        history = [
            _msg("user", "你好，我想聊聊星空灯塔"),
            _msg("assistant", "好啊，星空灯塔在南方天空。"),
            _msg("user", "记一下我的名字叫小岛"),
        ]
        summary = summarize_messages(fake, history)

        assert summary == fake.reply
        assert len(fake.prompts) == 1
        prompt = fake.prompts[0]
        # 固定四节标题纪律进入 prompt，且不得增删
        for heading in SUMMARY_HEADINGS:
            assert heading in prompt
        # 旧对话以 role: content 形式进入 prompt
        assert "user: 你好，我想聊聊星空灯塔" in prompt
        assert "assistant: 好啊，星空灯塔在南方天空。" in prompt
        assert "user: 记一下我的名字叫小岛" in prompt


# ── tool 配对保护（2026-09-29 400 热修）：切点不得落在 tool 上 ────

class TestKeepCountToolPairing:
    def _manager(self) -> CompactionManager:
        return CompactionManager(CompactionStore(":memory:"), CompactionConfig(
            context_window_tokens=1000, soft_limit_ratio=0.5,
            keep_recent_tokens=30,
        ))

    def test_cut_landing_on_tool_pulls_back_to_owner_assistant(self):
        manager = self._manager()
        history = [
            {"role": "user", "content": "旧" * 500},       # ~500 tokens
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "web_fetch",
                                          "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1",
             "content": "网页内容" * 50},                   # ~202 tokens
            {"role": "user", "content": "新问题"},
            {"role": "assistant", "content": "new reply"},  # 尾部小消息
        ]
        keep_count = manager._keep_count(history)
        first_kept = len(history) - keep_count
        # 预算切点落在 tool 消息上时，回退到所属 assistant(tool_calls)
        assert history[first_kept]["role"] == "assistant"
        assert history[first_kept].get("tool_calls")

    def test_compacted_tail_never_starts_with_orphan_tool(self):
        import asyncio

        class _Fake:
            async def __call__(self, prompt_text: str) -> str:
                return "## 用户画像\n- 摘要"

        manager = self._manager()
        history = [
            {"role": "user", "content": "旧" * 500},
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "web_fetch",
                                          "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1",
             "content": "网页内容" * 50},
            {"role": "user", "content": "新问题"},
            {"role": "assistant", "content": "new reply"},
        ]
        result = asyncio.run(manager.compact_if_needed(
            "cli:c", history, _Fake()))
        # 保留尾部（摘要前置消息之后的第一条）绝不是孤儿 tool
        assert result[0]["role"] == "user"  # 摘要前置
        tail = result[1:]
        assert tail[0]["role"] == "assistant" and tail[0].get("tool_calls")
        assert tail[1]["role"] == "tool"
