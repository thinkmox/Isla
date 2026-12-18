"""e3-consolidation-core 离线测试：校验矩阵 / preserved-bullets /
ProfileStore roundtrip + 备份 / FakeProvider 整理全流程（tmp 注入）。"""
from __future__ import annotations

import asyncio
import re
from types import SimpleNamespace

import pytest

from agent.consolidation import (
    MEMORY_HEADINGS,
    SELF_HEADINGS,
    ProfileStore,
    build_consolidation_prompt,
    parse_consolidation_draft,
    validate_memory,
    validate_preserved_bullets,
    validate_self,
)

VALID_MEMORY = "\n".join([
    "# 用户长期记忆",
    "## 用户事实",
    "- 用户叫小岛",
    "## 用户偏好",
    "- 用户喜欢天文",
    "## 用户明确要求长期记住的关键内容",
    "- 记住星空灯塔的约定",
])
VALID_MEMORY_OPTIONAL = VALID_MEMORY + "\n## 助手操作上下文\n- 已配置观星提醒"
VALID_SELF = "\n".join([
    "# Isla 的自我认知",
    "## 人格与形象",
    "- 沉稳好奇的观星者",
    "## 我对当前用户的理解",
    "- 用户喜欢深夜聊天",
    "## 我们关系的定义",
    "- 一起看星星的伙伴",
])


def _memory_without_heading(heading: str) -> str:
    return "\n".join(line for line in VALID_MEMORY.splitlines() if line != heading)


class TestValidateMemory:
    def test_valid_and_empty(self):
        validate_memory("")                       # 空内容放行
        validate_memory(VALID_MEMORY)
        validate_memory(VALID_MEMORY_OPTIONAL)    # 四节 + 可选节

    def test_added_heading_rejected(self):
        draft = VALID_MEMORY + "\n## 多出来的标题\n- 某条目"
        with pytest.raises(ValueError, match="MEMORY"):
            validate_memory(draft)

    def test_removed_heading_rejected(self):
        draft = _memory_without_heading("## 用户偏好")
        with pytest.raises(ValueError, match="MEMORY"):
            validate_memory(draft)

    def test_code_fence_rejected(self):
        draft = VALID_MEMORY + "\n```\nx\n```"
        with pytest.raises(ValueError, match="MEMORY"):
            validate_memory(draft)

    def test_no_bullets_rejected(self):
        draft = "\n".join(
            line for line in VALID_MEMORY.splitlines() if not line.startswith("- ")
        )
        with pytest.raises(ValueError, match="条目"):
            validate_memory(draft)


class TestValidateSelf:
    def test_valid(self):
        validate_self(VALID_SELF)

    def test_empty_section_rejected(self):
        draft = "\n".join(
            line for line in VALID_SELF.splitlines()
            if line != "- 用户喜欢深夜聊天"
        )
        with pytest.raises(ValueError, match="我对当前用户的理解"):
            validate_self(draft)

    def test_heading_changed_rejected(self):
        draft = VALID_SELF.replace("# Isla 的自我认知", "# Other 的自我认知")
        with pytest.raises(ValueError, match="SELF"):
            validate_self(draft)

    def test_code_fence_rejected(self):
        draft = VALID_SELF + "\n```"
        with pytest.raises(ValueError, match="SELF"):
            validate_self(draft)


class TestPreservedBullets:
    def test_keeping_all_and_adding_ok(self):
        draft = VALID_MEMORY.replace(
            "- 用户叫小岛", "- 用户叫小岛\n- 用户的望远镜是天文级",
        )
        validate_preserved_bullets(VALID_MEMORY, draft, document="MEMORY.md")

    def test_deleting_any_old_bullet_rejected(self):
        for bullet in ("- 用户叫小岛", "- 用户喜欢天文", "- 记住星空灯塔的约定"):
            draft = "\n".join(
                line for line in VALID_MEMORY.splitlines() if line != bullet
            )
            with pytest.raises(ValueError, match="不得隐式删除"):
                validate_preserved_bullets(VALID_MEMORY, draft, document="MEMORY.md")

    def test_self_direction_checked_too(self):
        draft = VALID_SELF.replace("- 沉稳好奇的观星者", "- 热情的观星者")
        with pytest.raises(ValueError, match="SELF.md"):
            validate_preserved_bullets(VALID_SELF, draft, document="SELF.md")


class TestProfileStore:
    def test_read_missing_returns_empty(self, tmp_path):
        store = ProfileStore(
            tmp_path / "MEMORY.md", tmp_path / "SELF.md", tmp_path / "backups",
        )
        assert store.read_memory() == ""
        assert store.read_self() == ""

    def test_apply_roundtrip_and_backup(self, tmp_path):
        store = ProfileStore(
            tmp_path / "MEMORY.md", tmp_path / "SELF.md", tmp_path / "backups",
        )
        store.apply_draft(VALID_MEMORY, VALID_SELF)
        assert store.read_memory() == VALID_MEMORY + "\n"
        assert store.read_self() == VALID_SELF + "\n"

        # 首次 apply 无旧内容可备份
        assert list((tmp_path / "backups").glob("**/*")) == []

        # 第二次 apply：新增条目并保留既有条目 → 时间戳备份生成且内容为旧稿
        updated = VALID_MEMORY.replace(
            "- 用户喜欢天文", "- 用户喜欢天文\n- 用户养了一只猫",
        )
        store.apply_draft(updated, VALID_SELF)
        backups = sorted((tmp_path / "backups").glob("*/MEMORY.md"))
        assert len(backups) == 1
        assert backups[0].read_text(encoding="utf-8") == VALID_MEMORY + "\n"
        self_backups = list((tmp_path / "backups").glob("*/SELF.md"))
        assert len(self_backups) == 1

    def test_apply_rejects_bullet_deletion_and_disk_unchanged(self, tmp_path):
        store = ProfileStore(
            tmp_path / "MEMORY.md", tmp_path / "SELF.md", tmp_path / "backups",
        )
        store.apply_draft(VALID_MEMORY, VALID_SELF)
        before = (store.read_memory(), store.read_self())

        bad_memory = VALID_MEMORY.replace("- 用户喜欢天文\n", "")
        with pytest.raises(ValueError, match="不得隐式删除"):
            store.apply_draft(bad_memory, VALID_SELF)
        assert (store.read_memory(), store.read_self()) == before

    def test_apply_rejects_invalid_self_and_disk_unchanged(self, tmp_path):
        store = ProfileStore(
            tmp_path / "MEMORY.md", tmp_path / "SELF.md", tmp_path / "backups",
        )
        store.apply_draft(VALID_MEMORY, VALID_SELF)
        before = (store.read_memory(), store.read_self())

        bad_self = VALID_SELF.replace("- 用户喜欢深夜聊天\n", "")
        with pytest.raises(ValueError, match="section 为空"):
            store.apply_draft(VALID_MEMORY, bad_self)
        assert (store.read_memory(), store.read_self()) == before


class _FakeConsolidationProvider:
    """返回预置整理稿的 FakeProvider（记录收到的 prompt）。"""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.prompts.append(messages[0]["content"])
        return SimpleNamespace(tool_calls=None, content=self.reply)


def _consolidate(provider, store: ProfileStore, recent_turns: str) -> None:
    """与 loop 侧等价的最小整理流程：prompt → provider → 解析 → apply。"""
    prompt = build_consolidation_prompt(store.read_memory(), store.read_self(), recent_turns)
    reply = asyncio.run(provider.chat(
        messages=[{"role": "user", "content": prompt}],
        tools=[], model="fake", max_tokens=4096, system="整理提示",
    ))
    memory, self_profile = parse_consolidation_draft(reply.content)
    store.apply_draft(memory, self_profile)


def _draft(memory: str, self_profile: str) -> str:
    return f"<MEMORY>\n{memory}\n</MEMORY>\n<SELF>\n{self_profile}\n</SELF>"


class TestFakeProviderFullFlow:
    def test_valid_draft_applied(self, tmp_path):
        store = ProfileStore(
            tmp_path / "MEMORY.md", tmp_path / "SELF.md", tmp_path / "backups",
        )
        reply = _draft(
            VALID_MEMORY.replace(
                "- 用户叫小岛", "- 用户叫小岛\n- 用户的望远镜是天文级",
            ),
            VALID_SELF,
        )
        provider = _FakeConsolidationProvider(reply)
        _consolidate(provider, store, recent_turns="user: 我叫小岛\nassistant: 记住了")

        # prompt 携带既有档案与最近轮次
        prompt = provider.prompts[0]
        assert "<MEMORY>" in prompt and "最近对话轮次" in prompt
        assert "user: 我叫小岛" in prompt

        # 全流程通过：新稿落盘且含轮次独特关键词
        assert "望远镜是天文级" in store.read_memory()
        assert "用户叫小岛" in store.read_memory()
        assert "一起看星星的伙伴" in store.read_self()

    def test_bullet_deleting_draft_raises_and_disk_unchanged(self, tmp_path):
        store = ProfileStore(
            tmp_path / "MEMORY.md", tmp_path / "SELF.md", tmp_path / "backups",
        )
        store.apply_draft(VALID_MEMORY, VALID_SELF)
        before = (store.read_memory(), store.read_self())

        provider = _FakeConsolidationProvider(_draft(
            VALID_MEMORY.replace("- 用户喜欢天文\n", ""), VALID_SELF,
        ))
        with pytest.raises(ValueError, match="不得隐式删除"):
            _consolidate(provider, store, recent_turns="user: 无关内容")
        assert (store.read_memory(), store.read_self()) == before


class TestParseConsolidationDraft:
    def test_missing_tag_rejected(self):
        with pytest.raises(ValueError, match="缺少"):
            parse_consolidation_draft("<MEMORY>\n仅此一段\n</MEMORY>")

    def test_both_segments_parsed(self):
        memory, self_profile = parse_consolidation_draft(_draft("甲", "乙"))
        assert memory == "甲" and self_profile == "乙"
