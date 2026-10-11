"""自然表达器套件（PLAN-subjectivity-state 阶段 3；全离线纯函数）。

覆盖：prompt 组装（状态材料/立场/未决问题/事实至多两条/动机与关系
纪律/记忆钩子仅真实 recall 且无 recall 给硬纪律）、文本清洗（围栏与
引号包裹）、发送前机械质量检查六类违规逐类命中+合法稿放行（必须覆
盖①无记忆关联可正常生成消息④independent 不改写共同经历——无 ID 提
「我们之前提到」被拒）、结果组装契约五字段、表达留痕 fail-open、
SUMMARY_STYLE_PATTERNS 权威表与 wake re-export 同源。
"""
from __future__ import annotations

import pytest

from agent.self_expression import (
    MAX_EXPRESSION_CHARS,
    NATURAL_EXPRESSION_SYSTEM,
    SUMMARY_STYLE_PATTERNS,
    build_expression_prompt,
    check_expression,
    compose_expression,
    log_expression,
    parse_expression_text,
)

CLEAN = "刚看到一个说法，跟我想的不太一样，先记着。"


# ── prompt 组装 ──────────────────────────────────────────────────

class TestPrompt:
    def test_full_material(self):
        prompt = build_expression_prompt(
            content="时长权重可能被低估", stance="我倾向时长更重要",
            unresolved_question="但还没有数据支撑",
            facts=["事实一", "事实二", "事实三"],
            motivation="curiosity", relation_strength="none",
            recall="那段算法焦虑的聊天", user_context="用户最近在写论文")
        for fragment in ("时长权重可能被低估", "我倾向时长更重要",
                         "但还没有数据支撑", "事实一", "算法焦虑",
                         "用户最近在写论文", "curiosity", "none"):
            assert fragment in prompt
        assert "事实三" not in prompt  # 事实至多两条

    def test_no_recall_hard_discipline(self):
        prompt = build_expression_prompt(content="念头", motivation="none",
                                         relation_strength="none")
        assert "绝不提过去的事" in prompt
        assert "我们之前" in prompt  # 显式禁共同经历话术

    def test_with_recall_optional_mention(self):
        prompt = build_expression_prompt(
            content="念头", recall="真实回忆片段",
            relation_strength="weak")
        assert "真实回忆片段" in prompt
        assert "不自然就不提" in prompt

    def test_system_prompt_discipline(self):
        assert "一个角度" in NATURAL_EXPRESSION_SYSTEM
        assert "不要列表" in NATURAL_EXPRESSION_SYSTEM


# ── 文本清洗 ─────────────────────────────────────────────────────

class TestParseText:
    def test_plain_passthrough(self):
        assert parse_expression_text("  " + CLEAN + "\n") == CLEAN

    def test_code_fence_stripped(self):
        assert parse_expression_text("```\n" + CLEAN + "\n```") == CLEAN

    def test_inline_trailing_fence_stripped(self):
        assert parse_expression_text("```\n" + CLEAN + " ```") == CLEAN

    def test_quoted_wrapped_stripped(self):
        assert parse_expression_text("「" + CLEAN + "」") == CLEAN

    def test_empty_safe(self):
        assert parse_expression_text("") == ""
        assert parse_expression_text(None) == ""


# ── 机械质量检查（六类违规） ─────────────────────────────────────

class TestCheckExpression:
    def test_clean_message_passes_without_memory(self):
        """必须覆盖①：无记忆关联时可以正常生成消息（relation=none 且
        零 ID 完全合法）。"""
        verdict = check_expression(CLEAN, used_memory_ids=[],
                                   relation_strength="none")
        assert verdict == {"ok": True, "violations": []}

    def test_independent_voice_not_rewritten(self):
        """必须覆盖④：independent 腔调（无共同经历话术）原样放行。"""
        verdict = check_expression(
            "我觉得这个判断还下得太早，先放着看看。", used_memory_ids=[],
            relation_strength="none")
        assert verdict["ok"] is True

    def test_fixed_share_title_rejected(self):
        verdict = check_expression("【主动分享任务】最近攒到一条",
                                   used_memory_ids=[])
        assert "固定主动分享标题" in verdict["violations"]

    def test_table_and_long_numbered_rejected(self):
        table = "对比：\n|---|---|\n|a|b|"
        assert "表格或长编号摘要" in check_expression(
            table, used_memory_ids=[])["violations"]
        numbered = "1. 甲\n2. 乙\n3. 丙\n4. 丁"
        assert "表格或长编号摘要" in check_expression(
            numbered, used_memory_ids=[])["violations"]
        # 三行以内不算长编号
        assert check_expression("1. 甲\n2. 乙\n3. 丙",
                                used_memory_ids=[])["ok"] is True

    def test_summary_style_rejected(self):
        assert "总结腔" in check_expression(
            "这篇文章介绍了推荐算法的新进展", used_memory_ids=[])[
            "violations"]
        assert "总结腔" in check_expression(
            "推荐算法的新进展成了焦点", used_memory_ids=[],
            title="推荐算法的新进展")["violations"]

    def test_co_experience_without_ids_rejected(self):
        """必须覆盖④补强：无记忆 ID 却提「我们之前提到」→ 拒绝。"""
        verdict = check_expression("我们之前提到的算法又出事了",
                                   used_memory_ids=[],
                                   relation_strength="none")
        assert "无记忆ID提共同经历" in verdict["violations"]
        # 同话术带真实 ID → 放行
        verdict2 = check_expression("我们之前提到的算法又出事了",
                                    used_memory_ids=["mem_1"],
                                    relation_strength="weak")
        assert verdict2["ok"] is True

    def test_memory_field_contradiction_rejected(self):
        """携带记忆 ID 却声明 relation=none → 记忆字段矛盾。"""
        verdict = check_expression("想起一段相关的经历",
                                   used_memory_ids=["mem_1"],
                                   relation_strength="none")
        assert "记忆字段矛盾" in verdict["violations"]

    def test_multi_topic_rejected(self):
        verdict = check_expression(
            "第一件事说完了。另外，还有一件事。顺便说一下第三件。",
            used_memory_ids=[])
        assert "多主题" in verdict["violations"]

    def test_overlong_rejected(self):
        verdict = check_expression("很" * (MAX_EXPRESSION_CHARS + 1),
                                   used_memory_ids=[])
        assert "超长" in verdict["violations"]

    def test_empty_rejected(self):
        assert check_expression("", used_memory_ids=[]) == {
            "ok": False, "violations": ["空稿"]}

    def test_violations_aggregate(self):
        verdict = check_expression("【主动分享任务】这篇文章介绍了x。" + "很" * 400,
                                   used_memory_ids=[])
        assert set(verdict["violations"]) >= {"固定主动分享标题", "总结腔",
                                              "超长"}


# ── 结果组装与留痕 ───────────────────────────────────────────────

class TestComposeAndLog:
    def test_compose_contract_shape(self):
        result = compose_expression(content=CLEAN, state_id="state_x",
                                    motivation="curiosity",
                                    relation_strength="none",
                                    used_memory_ids=[])
        assert result == {"content": CLEAN, "state_id": "state_x",
                          "motivation": "curiosity",
                          "relation_strength": "none",
                          "used_memory_ids": []}

    def test_log_expression_fail_open(self, tmp_path):
        assert log_expression(tmp_path / "log.jsonl",
                              {"content": CLEAN, "ok": True}) is True
        # 目录不存在也能建
        assert log_expression(tmp_path / "deep" / "log.jsonl",
                              {"content": CLEAN}) is True
        # 不可写路径 fail-open 返回 False 不炸
        assert log_expression("", {"content": CLEAN}) is False

    def test_patterns_table_shared_with_wake(self):
        from agent.plugins.builtin.wake_plugin import (
            SUMMARY_STYLE_PATTERNS as WAKE_PATTERNS,
        )
        assert WAKE_PATTERNS is SUMMARY_STYLE_PATTERNS  # 单一来源
        assert "这篇文章" in SUMMARY_STYLE_PATTERNS
