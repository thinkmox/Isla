"""night26-evolution-governance 离线测试：增幅护栏 validate_growth /
逐节 diff_summary / persona-log.jsonl 变更日志 / 关态零变化。

护栏只管增（删减面仍归 preserved-bullets，职责不重叠）；日志只在
evolved 开态且 apply 成功后追加，写失败不影响回合；关态无护栏调用
无日志文件。
"""
from __future__ import annotations

import asyncio
import json
from collections import deque
from types import SimpleNamespace

import pytest

from agent.consolidation import (
    bullet_count,
    diff_summary,
    short_sha256,
    validate_growth,
    validate_preserved_bullets,
    ProfileStore,
)
from agent.plugins.builtin.consolidation_plugin import ConsolidationPlugin

VALID_MEMORY = "\n".join([
    "# 用户长期记忆",
    "## 用户事实",
    "- 用户叫小岛",
    "## 用户偏好",
    "- 用户喜欢天文",
    "## 用户明确要求长期记住的关键内容",
    "- 记住星空灯塔的约定",
])
SELF_HEAD = "\n".join([
    "# Isla 的自我认知",
    "## 人格与形象",
    "- 沉稳好奇的观星者",
    "## 我对当前用户的理解",
    "- 用户喜欢深夜聊天",
    "## 我们关系的定义",
    "- 一起看星星的伙伴",
])
INTEREST_HEADING = "## 我的兴趣与关注"
VALID_SELF_EVOLVED = (SELF_HEAD + "\n" + INTEREST_HEADING + "\n"
                      + "- 观星：深夜追踪流星雨与月相")


def _self_with_items(*items: str) -> str:
    return SELF_HEAD + "\n" + INTEREST_HEADING + "\n" + "\n".join(items)


def _bullets(*texts: str) -> str:
    return "\n".join(texts)


def _draft(memory: str, self_profile: str) -> str:
    return f"<MEMORY>\n{memory}\n</MEMORY>\n<SELF>\n{self_profile}\n</SELF>"


class _FakeConsolidationProvider:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.prompts.append(messages[0]["content"])
        return SimpleNamespace(tool_calls=None, content=self.reply)


def _plugin(store: ProfileStore, evolved: bool) -> ConsolidationPlugin:
    plugin = ConsolidationPlugin(store, every_turns=2,
                                 persona_evolution_enabled=evolved)
    return plugin


def _run(plugin: ConsolidationPlugin, provider) -> None:
    plugin.initialize(SimpleNamespace(provider=provider, model="fake", max_tokens=8192))
    plugin._recent_turns.setdefault("s", deque(maxlen=2)).append(
        ("user 文本", "assistant 文本"))
    asyncio.run(plugin._run_consolidation("s"))


class TestValidateGrowth:
    def test_first_consolidation_within_initial_max(self):
        before = ""
        after = _bullets(*[f"- 条目{i}：描述" for i in range(12)])
        validate_growth(before, after)  # 12 ≤ initial_max=12 放行

    def test_first_consolidation_over_initial_max_rejected(self):
        after = _bullets(*[f"- 条目{i}：描述" for i in range(13)])
        with pytest.raises(ValueError, match="增幅越界"):
            validate_growth("", after)

    def test_normal_growth_within_max_new_allowed(self):
        before = _bullets(*[f"- 旧{i}：描述" for i in range(10)])
        after = _bullets(*[f"- 旧{i}：描述" for i in range(10)],
                         *[f"- 新{i}：描述" for i in range(8)])
        validate_growth(before, after)  # 10+8=18 恰达上限放行（与兴趣节 ≤8 对齐）

    def test_over_max_new_rejected(self):
        before = _bullets(*[f"- 旧{i}：描述" for i in range(10)])
        after = _bullets(*[f"- 旧{i}：描述" for i in range(10)],
                         *[f"- 新{i}：描述" for i in range(9)])
        with pytest.raises(ValueError, match="SELF.md 整理稿增幅越界"):
            validate_growth(before, after)

    def test_deletion_not_blocked_by_guard(self):
        """护栏只管增：删减不被护栏拦（拦删是 preserved-bullets 职责）。"""
        before = _bullets(*[f"- 旧{i}：描述" for i in range(10)])
        after = "- 只剩一条：描述"
        validate_growth(before, after)  # 护栏放行删减

    def test_deletion_still_rejected_by_preserved(self):
        before = _bullets(*[f"- 旧{i}：描述" for i in range(10)])
        after = "- 只剩一条：描述"
        with pytest.raises(ValueError, match="不得隐式删除"):
            validate_preserved_bullets(before, after, document="SELF.md")


class TestDiffSummary:
    def test_changed_sections_located(self):
        before = _self_with_items("- 观星：旧描述")
        after = SELF_HEAD.replace(
            "- 沉稳好奇的观星者", "- 沉稳好奇的观星者（改）"
        ) + "\n" + INTEREST_HEADING + "\n- 观星：新描述"
        diff = diff_summary(before, after)
        assert set(diff["changed"]) == {"## 人格与形象", INTEREST_HEADING}
        # 未动节不在变更列表
        assert "## 我们关系的定义" not in diff["changed"]
        # 逐节条目计数
        interest = diff["sections"][INTEREST_HEADING]
        assert interest["before_bullets"] == 1
        assert interest["after_bullets"] == 1

    def test_added_section_listed_as_changed(self):
        diff = diff_summary(SELF_HEAD, VALID_SELF_EVOLVED)
        assert diff["changed"] == [INTEREST_HEADING]
        assert diff["sections"][INTEREST_HEADING]["before_sha256"] is None
        assert diff["sections"][INTEREST_HEADING]["after_bullets"] == 1

    def test_sha_stable_for_same_content(self):
        a, b = SELF_HEAD, VALID_SELF_EVOLVED
        assert diff_summary(a, b) == diff_summary(a, b)

    def test_identical_content_no_change(self):
        diff = diff_summary(VALID_SELF_EVOLVED, VALID_SELF_EVOLVED)
        assert diff["changed"] == []

    def test_removed_section_listed(self):
        diff = diff_summary(VALID_SELF_EVOLVED, SELF_HEAD)
        assert diff["changed"] == [INTEREST_HEADING]
        assert diff["sections"][INTEREST_HEADING]["after_sha256"] is None


class TestApplyDraftGrowthWiring:
    def _store(self, tmp_path, seeded=True):
        store = ProfileStore(
            tmp_path / "MEMORY.md", tmp_path / "SELF.md", tmp_path / "backups",
        )
        if seeded:
            store.apply_draft(VALID_MEMORY, SELF_HEAD)
        return store

    def test_over_growth_rejected_disk_unchanged(self, tmp_path):
        store = self._store(tmp_path)
        before = (store.read_memory(), store.read_self())
        # 越界稿须先过 validate_self（兴趣节 ≤8）：8 条兴趣恰在节上限
        # 内 + 既有节夸 1 条 → 总增 +9 > +8，由护栏拦截
        grown = (SELF_HEAD.replace("- 沉稳好奇的观星者",
                                   "- 沉稳好奇的观星者\n- 温和但有点较真")
                 + "\n" + INTEREST_HEADING + "\n"
                 + "\n".join(f"- 话题{i}：第{i}个兴趣" for i in range(8)))
        with pytest.raises(ValueError, match="增幅越界"):
            store.apply_draft(VALID_MEMORY, grown, evolved=True)
        assert (store.read_memory(), store.read_self()) == before

    def test_within_growth_applied(self, tmp_path):
        store = self._store(tmp_path)
        items = [f"- 话题{i}：第{i}个兴趣" for i in range(8)]  # 恰 +8（兴趣节上限）
        store.apply_draft(VALID_MEMORY, _self_with_items(*items), evolved=True)
        assert "话题7" in store.read_self()

    def test_memory_side_never_limited_even_evolved(self, tmp_path):
        store = self._store(tmp_path)
        big_memory = VALID_MEMORY.replace(
            "- 用户叫小岛",
            "- 用户叫小岛\n" + "\n".join(
                f"- 大量新增{i}：描述" for i in range(20)),
        )
        # MEMORY 侧大幅增条不设限（护栏只对 SELF）；SELF 稿五节合规
        store.apply_draft(
            big_memory, _self_with_items("- 观星：深夜流星雨"), evolved=True)
        assert "大量新增19" in store.read_memory()

    def test_closed_state_no_guard_call(self, tmp_path):
        """关态（默认参）：SELF 大幅增条不受护栏限制。"""
        store = self._store(tmp_path)
        grown = SELF_HEAD + "\n" + "\n".join(
            f"- 关态大量新增{i}：描述" for i in range(30))
        store.apply_draft(VALID_MEMORY, grown)  # 默认参不接护栏
        assert "关态大量新增29" in store.read_self()


class TestPersonaLog:
    def _seeded_store(self, tmp_path):
        store = ProfileStore(
            tmp_path / "MEMORY.md", tmp_path / "SELF.md", tmp_path / "backups",
        )
        store.apply_draft(VALID_MEMORY, SELF_HEAD)
        return store

    def test_log_row_written_on_evolved_apply(self, tmp_path):
        store = self._seeded_store(tmp_path)
        plugin = _plugin(store, evolved=True)
        provider = _FakeConsolidationProvider(_draft(
            VALID_MEMORY, _self_with_items("- 观星：深夜追踪流星雨"),
        ))
        _run(plugin, provider)

        log_path = tmp_path / "persona-log.jsonl"
        assert log_path.exists()
        lines = log_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        row = json.loads(lines[0])
        assert set(row) == {
            "timestamp", "trigger_session", "memory_bullets",
            "self_bullets", "self_sections_changed", "self_sha256",
            "backup_dir",
        }
        assert row["trigger_session"] == "s"
        assert row["memory_bullets"] == {"before": 3, "after": 3}
        assert row["self_bullets"] == {"before": 3, "after": 4}
        assert row["self_sections_changed"] == [INTEREST_HEADING]
        assert row["self_sha256"]["before"] == short_sha256(SELF_HEAD + "\n")
        assert row["self_sha256"]["after"] == short_sha256(
            _self_with_items("- 观星：深夜追踪流星雨") + "\n")
        assert row["backup_dir"] is not None  # 首次覆盖式 apply 产生备份
        assert "T" in row["timestamp"]  # UTC ISO

    def test_apply_failure_no_log_written(self, tmp_path):
        store = self._seeded_store(tmp_path)
        plugin = _plugin(store, evolved=True)
        # 四节稿在 evolved 下被拒 → apply 失败 → 不写日志
        provider = _FakeConsolidationProvider(_draft(VALID_MEMORY, SELF_HEAD))
        _run(plugin, provider)
        assert not (tmp_path / "persona-log.jsonl").exists()

    def test_log_appends_not_overwrites(self, tmp_path):
        store = self._seeded_store(tmp_path)
        plugin = _plugin(store, evolved=True)
        first = _self_with_items("- 观星：深夜追踪流星雨")
        _run(plugin, _FakeConsolidationProvider(_draft(VALID_MEMORY, first)))
        second = first + "\n- 咖啡：手冲爱好者"
        _run(plugin, _FakeConsolidationProvider(_draft(VALID_MEMORY, second)))

        lines = (tmp_path / "persona-log.jsonl").read_text(
            encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        rows = [json.loads(line) for line in lines]
        assert rows[1]["self_bullets"] == {"before": 4, "after": 5}

    def test_closed_state_no_log_file(self, tmp_path):
        """关态：apply 成功也不产生 persona-log.jsonl。"""
        store = self._seeded_store(tmp_path)
        plugin = _plugin(store, evolved=False)
        provider = _FakeConsolidationProvider(_draft(
            VALID_MEMORY,
            SELF_HEAD.replace("- 用户喜欢深夜聊天",
                              "- 用户喜欢深夜聊天\n- 用户养了一只猫"),
        ))
        _run(plugin, provider)
        assert not (tmp_path / "persona-log.jsonl").exists()
        assert "用户养了一只猫" in store.read_self()  # 整理本身成功

    def test_bullet_count_helper_consistent(self):
        text = SELF_HEAD + "\n" + INTEREST_HEADING + "\n- 观星：x"
        assert bullet_count(text) == 4
