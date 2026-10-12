"""night32-ledger：长期档案销账纪律 + 机械清洗 + 可选节缺席合法性。

长期档案不承载待办/待整改/等确认类欠账条目：consolidation prompt 双
纪律（绝对日期 + 账本），_strip_ledger_lines 确定性兜底（apply_draft
链清洗在 validate_memory 之前、盘上基线同投影），behavior_rules 默认
文本增「不反复重提」行。全部离线（tmp 注入 ProfileStore）。
"""
from __future__ import annotations

import pytest

from agent.consolidation import (
    MEMORY_HEADINGS,
    MEMORY_OPTIONAL_HEADING,
    ProfileStore,
    _strip_ledger_lines,
    build_consolidation_prompt,
    validate_memory,
)
from agent.prompting import behavior_rules_block


VALID_MEMORY = "\n".join([
    "# 用户长期记忆",
    "## 用户事实",
    "- 用户叫小岛",
    "## 用户偏好",
    "- 用户喜欢天文",
    "## 用户明确要求长期记住的关键内容",
    "- 记住星空灯塔的约定",
])
VALID_SELF = "\n".join([
    "# Isla 的自我认知",
    "## 人格与形象",
    "- 沉稳好奇的观星者",
    "## 我对当前用户的理解",
    "- 用户喜欢深夜聊天",
    "## 我们关系的定义",
    "- 一起看星星的伙伴",
])


def _store(tmp_path, memory_text: str = "") -> ProfileStore:
    store = ProfileStore(
        tmp_path / "MEMORY.md", tmp_path / "SELF.md",
        tmp_path / "backups")
    if memory_text:
        store.memory_path.write_text(memory_text, encoding="utf-8")
    store.self_path.write_text(VALID_SELF, encoding="utf-8")
    return store


# ── _strip_ledger_lines 纯函数 ─────────────────────────────────────


def test_ledger_bullet_lines_removed():
    text = "\n".join([
        "# 用户长期记忆",
        "## 用户事实",
        "- 用户在广州",
        "- qqbot_allow_from 为空尚未整改",
        "## 助手操作上下文",
        "- 待整改项（尚未执行）：清掉测试台",
        "- 尚未落地的口头约定：明天聊 AI 绘画",
        "- 服务器巡检已完成",
    ])
    out = _strip_ledger_lines(text)
    assert "尚未整改" not in out
    assert "尚未执行" not in out
    assert "尚未落地" not in out
    assert "- 用户在广州" in out
    assert "- 服务器巡检已完成" in out
    assert "## 助手操作上下文" in out  # 标题不删（清洗只删列表行）


def test_ledger_marker_word_variants():
    for marker in ("待办", "等你点头", "等你确认", "等老板确认",
                   "待整改", "尚未整改", "尚未执行", "尚未落地"):
        line = f"- 这件事{marker}了"
        assert line not in _strip_ledger_lines(f"## 用户事实\n{line}")


def test_non_bullet_and_plain_fact_lines_untouched():
    """确定性优先：含标记词的列表行一律删（含「待办清单」这类事实性
    提及）；无标记事实行与非列表行保留。"""
    text = "\n".join([
        "# 用户长期记忆",
        "## 用户事实",
        "- 用户提过一次清单应用的想法（无标记事实行，保留）",
        "待整改这个词出现在普通段落里（非列表行，保留）",
    ])
    out = _strip_ledger_lines(text)
    assert out == text
    # 含「待办」字样的列表行按设计删除
    marked = "## 用户事实\n- 用户提过一次待办清单应用的想法"
    assert "待办清单" not in _strip_ledger_lines(marked)


def test_empty_and_none_safe():
    assert _strip_ledger_lines("") == ""
    assert _strip_ledger_lines("## 用户事实") == "## 用户事实"


# ── apply_draft 调用链 ─────────────────────────────────────────────


def test_apply_draft_strips_ledger_from_draft(tmp_path):
    """整理稿仍带欠账行：清洗在 validate_memory 之前，落盘无欠账。"""
    store = _store(tmp_path)
    draft = VALID_MEMORY + "\n## 助手操作上下文\n- 已完成巡检（2026-09-19）\n- 待整改项：清理白名单"
    store.apply_draft(draft, VALID_SELF)
    written = store.memory_path.read_text(encoding="utf-8")
    assert "待整改项" not in written
    assert "- 已完成巡检（2026-09-19）" in written


def test_apply_draft_baseline_ledger_line_can_be_deleted(tmp_path):
    """盘上基线含欠账行、整理稿删除它：不触发 preserved-bullets 误拒。"""
    baseline = VALID_MEMORY + (
        "\n## 助手操作上下文\n"
        "- qqbot_allow_from 为空尚未整改\n"
        "- 已完成入侵自检报告\n"
    )
    store = _store(tmp_path, baseline)
    # 整理稿 = 基线去掉欠账行（用户事实/偏好/关键内容事实全保留）
    draft = "\n".join(
        line for line in baseline.splitlines()
        if "尚未整改" not in line)
    store.apply_draft(draft, VALID_SELF)
    written = store.memory_path.read_text(encoding="utf-8")
    assert "尚未整改" not in written
    assert "- 已完成入侵自检报告" in written  # 非欠账事实行仍受保护


def test_apply_draft_real_fact_deletion_still_rejected(tmp_path):
    """范围克制：无标记事实行的删除仍被 preserved-bullets 拒绝。"""
    store = _store(tmp_path, VALID_MEMORY)
    draft = VALID_MEMORY.replace("- 用户叫小岛\n", "")
    with pytest.raises(ValueError, match="不得隐式删除既有事实"):
        store.apply_draft(draft, VALID_SELF)


def test_apply_draft_self_section_not_stripped(tmp_path):
    """SELF 段零触碰：含欠账样式词的 SELF 行照常落盘。"""
    store = _store(tmp_path)
    self_draft = VALID_SELF.replace(
        "- 沉稳好奇的观星者",
        "- 沉稳好奇的观星者\n- 想给用户排 AI 绘画流程的待办念头")
    store.apply_draft(VALID_MEMORY, self_draft)
    written = store.self_path.read_text(encoding="utf-8")
    assert "待办念头" in written


# ── 可选节缺席合法 + 销账后结构 ────────────────────────────────────


def test_optional_section_absence_is_valid():
    validate_memory(VALID_MEMORY)  # 四节（无可选节）合法
    validate_memory(VALID_MEMORY + f"\n{MEMORY_OPTIONAL_HEADING}\n- x")  # 带可选节也合法


def test_production_wiped_memory_structure_passes_validation():
    """生产销账后的结构（四节、无欠账、无 allow_from 过期条目）过校验。"""
    wiped = "\n".join([
        "# 用户长期记忆",
        "",
        "## 用户事实",
        "- 用户在**广州大学城**（广州番禺一带）。",
        "- 用户是 **TheShy 的粉丝**。",
        "- 用户自称是 Isla 的\"**主人**\"，并称 Isla 是\"**僵尸**\"。",
        "- 用户运维一台腾讯云轻量服务器，具有 root 权限。",
        "- `PermitRootLogin yes`、`PasswordAuthentication no`（2026-09-19 实测）。",
        "",
        "## 用户偏好",
        "- 喜欢英雄联盟电竞，关注 TheShy / iG。",
        "",
        "## 用户明确要求长期记住的关键内容",
        "- 用户主动交底式的自我说明：审美底色来自十来年动漫。",
    ])
    validate_memory(wiped)
    assert "尚未整改" not in _strip_ledger_lines(wiped)


# ── prompt 纪律与默认规范文本 ──────────────────────────────────────


def test_consolidation_prompt_ledger_and_date_discipline():
    prompt = build_consolidation_prompt("旧MEMORY", "旧SELF", "最近轮次")
    assert "所有涉时间条目必须写绝对日期（YYYY-MM-DD）" in prompt
    assert "禁止今天/昨天/最近等相对词" in prompt
    assert "长期档案不承载待办/待整改/未确认/等确认类欠账条目" in prompt
    assert "欠账不是用户长期记忆" in prompt
    assert "只记已完成事实（带日期）" in prompt
    assert "原档案中的欠账类条目一律删除，不新增" in prompt
    # 「保留原有全部条目」收紧为「事实类条目」
    assert "保留原有全部事实类条目" in prompt
    assert "保留原有全部条目" not in prompt


def test_behavior_rules_default_no_repeat_poking():
    text = behavior_rules_block("").render({})
    assert "用户未答复的提议与确认请求不反复主动重提" in text
    assert "仅当用户问起或相关状态变化时才再提" in text
