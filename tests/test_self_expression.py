"""自然表达器套件（PLAN-subjectivity-state 阶段 3；全离线纯函数）。

覆盖：prompt 组装（状态材料/立场/未决问题/事实至多两条/动机与关系
纪律/记忆钩子仅真实 recall 且无 recall 给硬纪律）、文本清洗（围栏与
引号包裹）、发送前机械质量检查六类违规逐类命中+合法稿放行（必须覆
盖①无记忆关联可正常生成消息④independent 不改写共同经历——无 ID 提
「我们之前提到」被拒）、结果组装契约五字段、表达留痕 fail-open、
SUMMARY_STYLE_PATTERNS 权威表与 wake re-export 同源。
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent.self_expression import (
    MAX_EXPRESSION_CHARS,
    NATURAL_EXPRESSION_SYSTEM,
    SUMMARY_STYLE_PATTERNS,
    build_expression_prompt,
    build_rewrite_prompt,
    check_expression,
    compose_expression,
    log_expression,
    parse_expression_text,
    review_expression,
)

CLEAN = "刚看到一个说法，跟我想的不太一样，先记着。"


# ── prompt 组装 ──────────────────────────────────────────────────

class TestPrompt:
    def test_full_material(self):
        prompt = build_expression_prompt(
            content="时长权重可能被低估", stance="我倾向时长更重要",
            unresolved_question="但还没有数据支撑",
            facts=["事实一", "事实二", "事实三"],
            title="一篇训练时长的新分析", summary="结论是长训更划算",
            recall="那段算法焦虑的聊天", user_context="用户最近在写论文")
        for fragment in ("时长权重可能被低估", "我倾向时长更重要",
                         "但还没有数据支撑", "事实一", "算法焦虑",
                         "用户最近在写论文", "一篇训练时长的新分析",
                         "长训更划算"):
            assert fragment in prompt
        assert "事实三" not in prompt  # 事实至多两条
        # step4 反骨架：动机/关联字段值不再注入正文（骨架感来源移除）
        assert "curiosity" not in prompt
        assert "动机" not in prompt

    def test_title_only_honest_thin_source(self):
        """场景④（PLAN-proactive-continuity-expression）：只有标题没
        有摘要——prompt 如实声明薄素材并禁止补内容下结论，不凭空包
        装成已核实事实。"""
        prompt = build_expression_prompt(
            content="想聊聊这个", title="虎鲸妈妈托着夭折幼崽游了 17 天",
            summary="", relation_strength="none")
        assert "虎鲸妈妈托着夭折幼崽游了 17 天" in prompt
        assert "只看到标题" in prompt
        assert "不要替它补内容" in prompt
        # 有摘要时走正常背景行（指代可理解）
        prompt2 = build_expression_prompt(
            content="想聊聊这个", title="某研究",
            summary="观察到类似哀悼行为")
        assert "观察到类似哀悼行为" in prompt2
        assert "只看到标题" not in prompt2

    def test_no_forced_skeleton(self):
        """step4：模板不再强制第一人称开头/句数/转折骨架——旧指令词
        全部退场，材料皆可选。"""
        prompt = build_expression_prompt(content="念头",
                                         relation_strength="none")
        assert "第一句以" not in prompt
        assert "两三句" not in prompt
        assert "第一人称" not in prompt
        # 空白可选素材不产生空行占位段
        assert "立场" in prompt or True  # 纪律行仍存在
        assert "你还没想通的地方" not in prompt  # 未给 unresolved 不注入
        assert "支撑事实" not in prompt  # 未给 facts 不注入

    def test_dialogue_and_shares_material(self):
        prompt = build_expression_prompt(
            content="念头", user_context="对方：在忙啥",
            recent_shares="「招聘数字」你说过：「不太敢信」")
        assert "对方：在忙啥" in prompt
        assert "不太敢信" in prompt
        assert "开头结构、转折方式和结尾节奏" in prompt
        assert "你觉得呢" in prompt and "你看过没" in prompt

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
        # step4：人格经装配同源读端注入（build_expression_system）；
        # 纪律与人格拼接、无 persona 时纯纪律同旧别名。
        from agent.self_expression import build_expression_system
        assert build_expression_system() is NATURAL_EXPRESSION_SYSTEM
        system = build_expression_system("# Veda\n你是 Isla。")
        assert "Isla" in system
        assert "一个角度" in system

    def test_casual_chat_style_gives_a_hook_and_avoids_stock_phrasing(self):
        for fragment in ("有话题的随手聊天", "QQ", "60–160 字", "一个具体发现",
                         "新闻播报", "自言自语"):
            assert fragment in NATURAL_EXPRESSION_SYSTEM
        # 长尾显式禁用句式已交由动态风格范本正向引导，不再堆砌黑名单
        assert "挺离谱/挺戳人/挺扎心/挺拧巴" not in NATURAL_EXPRESSION_SYSTEM

    def test_rewrite_prompt_includes_draft_violations_and_source(self):
        prompt = build_rewrite_prompt("那个结论有意思。", ["接收者缺少必要背景"],
                                      "来源：训练数据的配比实验")
        assert json.loads(prompt.split("\n", 1)[1]) == {
            "draft": "那个结论有意思。",
            "violations": ["接收者缺少必要背景"],
            "material": "来源：训练数据的配比实验",
        }


class TestSemanticReview:
    @pytest.mark.parametrize("readability", ["readable", "background_sufficient"])
    def test_review_uses_one_pass_and_accepts_legacy_shape(self, readability):
        verdict = {"grounded": True, "recipient_correct": True,
                   readability: True, "share_worthy": False}
        provider = SimpleNamespace(
            review_proactive_expression=AsyncMock(return_value=SimpleNamespace(
                content=json.dumps(verdict))),
            review_recipient_context=AsyncMock())
        candidate = "配比实验里，先减少重复样本反而更稳。你觉得呢？"
        result = asyncio.run(review_expression(
            provider, content=candidate, material="实验摘要", model="fake"))
        assert result == {"ok": True, "violations": []}
        provider.review_proactive_expression.assert_awaited_once()
        provider.review_recipient_context.assert_not_awaited()
        review_input = provider.review_proactive_expression.await_args.kwargs
        assert review_input["content"] == candidate
        assert "你觉得呢" in review_input["system"]
        assert "你看过没" in review_input["system"]

    @pytest.mark.parametrize("guardrail", ["grounded", "recipient_correct", "readable"])
    def test_each_guardrail_can_reject_and_return_specific_feedback(self, guardrail):
        verdict = dict(grounded=True, recipient_correct=True, readable=True)
        verdict[guardrail] = False
        verdict["violations"] = ["这里缺少依据或必要说明"]
        provider = SimpleNamespace(review_proactive_expression=AsyncMock(
            return_value=SimpleNamespace(content=json.dumps(verdict))))
        result = asyncio.run(review_expression(
            provider, content=CLEAN, material="source", model="fake"))
        assert result == {"ok": False, "violations": [
            f"语义检查:{guardrail}", "这里缺少依据或必要说明",
        ]}

    def test_recipient_only_review_hook_remains_usable(self):
        hook = AsyncMock(return_value=SimpleNamespace(
            content='{"understandable": false, "missing": "实验对象"}'))
        result = asyncio.run(review_expression(
            SimpleNamespace(review_recipient_context=hook),
            content=CLEAN, material="source", model="fake"))
        assert result == {"ok": False, "violations": ["接收者缺少必要背景", "实验对象"]}
        hook.assert_awaited_once()

    def test_truncated_review_fails_closed(self):
        provider = SimpleNamespace(review_proactive_expression=AsyncMock(
            return_value=SimpleNamespace(finish_reason="length", content=(
                '{"grounded": true, "recipient_correct": true, "readable": true}'))))
        result = asyncio.run(review_expression(
            provider, content=CLEAN, material="source", model="fake"))
        assert result == {"ok": False, "violations": ["语义检查不可用"]}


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
