"""night28-reflection：证据复盘套件（FakeProvider 全离线）。

覆盖：六问复盘 prompt（问题/初始判断/证据行/最低门槛/语义红线齐）；
结构化解析正常块/块缺失/字段缺失/枚举外拒绝/全角冒号宽容；语义闸
四层——min_evidence 门槛（证据不足不产出候选结论+next_action 收敛
到观察/放弃）、世界知识外部来源标注必带（链接证据行）、用户理解只
认用户本人对话明确表达（外部文章不得推断用户偏好）、自我认识四条
件全满足才产出；插件 review_cycle 全链（复盘落库+状态迁移/解析失
败留 reviewing 下轮再试绝不静默采信/v1 用户理解与自我认识候选默
认丢弃=长期观察后才影响人格的第一版落地）。
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.exploration import (
    ExplorationStore,
    build_reflection_prompt,
    finalize_reflection,
    parse_reflection,
    persona_candidate_conditions_met,
)
from agent.plugins.builtin.exploration_plugin import (
    CYCLE_NO_REVIEW,
    CYCLE_QUIET,
    CYCLE_REFLECTED,
    CYCLE_REFLECTION_UNAVAILABLE,
    ExplorationPlugin,
)
from agent.proactive_governance import ProactiveGovernance
from tests.test_night28_exploration_plugin import (
    FakeProvider,
    FakeService,
    _ctx,
)
from feeds.queries import QueryHistory

BASE = time.mktime(time.strptime("2026-09-29 12:00:00", "%Y-%m-%d %H:%M:%S"))


# ── 复盘 prompt ──────────────────────────────────────────────────

class TestReflectionPrompt:
    def _intent(self):
        return {"intent_id": "intent_x", "question": "推荐算法的时长权重",
                "proposal": {"initial_belief": "只看互动量",
                             "stop_condition": "两篇技术文佐证"}}

    def test_six_questions_and_evidence_lines(self):
        evidence = [
            {"evidence_id": 1, "title": "文章A", "url": "https://a",
             "excerpt": "说时长权重高", "source_kind": "external"},
            {"evidence_id": 2, "title": "文章B", "url": "",
             "excerpt": "说互动仍重要", "source_kind": "external"},
        ]
        prompt = build_reflection_prompt(self._intent(), evidence, 2)
        assert "推荐算法的时长权重" in prompt
        assert "只看互动量" in prompt  # 初始判断入 prompt
        assert "两篇技术文佐证" in prompt
        assert "共 2 条" in prompt
        assert "1. 文章A（source_kind=external，url=https://a）" in prompt
        for field in ("initial_belief", "observed", "trust_assessment",
                      "belief_change", "remaining_uncertainty",
                      "next_action", "result_kind", "memory_candidate",
                      "persona_candidate", "share_suggestion"):
            assert field in prompt
        # 语义红线入 prompt
        assert "外部文章不得推断用户偏好" in prompt
        assert "只记录不晋升" in prompt

    def test_empty_evidence_mentions_gate(self):
        prompt = build_reflection_prompt(self._intent(), [], 2)
        assert "共 0 条" in prompt
        assert "最低需要 2 条" in prompt


# ── 结构化解析 ───────────────────────────────────────────────────

_GOOD = (
    "<exploration_reflection>\n"
    "initial_belief: 我原来以为推荐只看互动量\n"
    "observed: 两篇文章都说时长权重更高\n"
    "trust_assessment: 技术博客较可信\n"
    "belief_change: 判断改变：时长权重可能更高\n"
    "remaining_uncertainty: 具体权重未知\n"
    "next_action: remember_fact\n"
    "result_kind: world_knowledge\n"
    "memory_candidate: 推荐算法重视观看时长\n"
    "persona_candidate: \n"
    "share_suggestion: background\n"
    "</exploration_reflection>")


class TestParseReflection:
    def test_normal_parses(self):
        parsed = parse_reflection(_GOOD)
        assert parsed["initial_belief"] == "我原来以为推荐只看互动量"
        assert parsed["next_action"] == "remember_fact"
        assert parsed["result_kind"] == "world_knowledge"
        assert parsed["memory_candidate"] == "推荐算法重视观看时长"
        assert parsed["persona_candidate"] is None
        assert parsed["share_suggestion"] == "background"

    def test_missing_block_rejected(self):
        assert parse_reflection("模型入戏说了一堆") is None
        assert parse_reflection("") is None

    @pytest.mark.parametrize("mutation", [
        lambda t: t.replace("initial_belief: 我原来以为推荐只看互动量\n",
                            ""),
        lambda t: t.replace("observed: 两篇文章都说时长权重更高\n", ""),
        lambda t: t.replace("next_action: remember_fact",
                            "next_action: scroll_forever"),
        lambda t: t.replace("result_kind: world_knowledge",
                            "result_kind: vibes"),
    ])
    def test_invalid_blocks_rejected(self, mutation):
        assert parse_reflection(mutation(_GOOD)) is None

    def test_full_width_colon_tolerated(self):
        assert parse_reflection(
            _GOOD.replace("initial_belief: ", "initial_belief：")
            ) is not None

    def test_noise_around_block_tolerated(self):
        assert parse_reflection(f"好的。\n{_GOOD}\n以上。") is not None


# ── 语义闸（finalize_reflection） ────────────────────────────────

def _evidence(n=2, external=True):
    rows = []
    for i in range(n):
        rows.append({"evidence_id": i + 1,
                     "title": f"文章{i}",
                     "url": f"https://e/{i}" if external else "",
                     "excerpt": "摘录",
                     "source_kind": "external" if external
                     else "conversation"})
    return rows


class TestMinEvidenceGate:
    def test_insufficient_evidence_blocks_conclusions(self):
        parsed = parse_reflection(_GOOD)  # remember_fact + 候选
        result = finalize_reflection(parsed, evidence=_evidence(1),
                                     min_evidence=2)
        assert result["memory_candidate"] is None
        assert result["persona_candidate"] is None
        assert result["result_kind"] == "none"
        assert result["next_action"] == "continue_or_observe"  # 收敛
        assert "min_evidence" in result["gates"]

    def test_insufficient_evidence_allows_observe_and_abandon(self):
        parsed = dict(parse_reflection(_GOOD),
                      next_action="continue_or_observe")
        result = finalize_reflection(parsed, evidence=[], min_evidence=2)
        assert result["next_action"] == "continue_or_observe"
        parsed_abandon = dict(parse_reflection(_GOOD),
                              next_action="abandon")
        result = finalize_reflection(parsed_abandon, evidence=[],
                                     min_evidence=2)
        assert result["next_action"] == "abandon"

    def test_sufficient_evidence_allows_remember_fact(self):
        parsed = parse_reflection(_GOOD)
        result = finalize_reflection(parsed, evidence=_evidence(2),
                                     min_evidence=2)
        assert result["next_action"] == "remember_fact"


class TestWorldKnowledge:
    def test_memory_candidate_carries_external_annotation(self):
        parsed = parse_reflection(_GOOD)
        result = finalize_reflection(parsed, evidence=_evidence(2),
                                     min_evidence=2)
        candidate = result["memory_candidate"]
        assert candidate["fact"] == "推荐算法重视观看时长"
        assert candidate["source_kind"] == "external"  # 来源标注必带
        assert candidate["evidence_id"] == 1  # 链接证据行
        assert candidate["url"] == "https://e/0"

    def test_no_external_evidence_candidate_dropped(self):
        parsed = parse_reflection(_GOOD)
        result = finalize_reflection(parsed, evidence=_evidence(2,
                                                               external=False),
                                     min_evidence=2)
        assert result["memory_candidate"] is None
        assert "world_knowledge" in result["gates"]


class TestUserUnderstanding:
    _USER_BLOCK = _GOOD.replace("result_kind: world_knowledge",
                                "result_kind: user_understanding")

    def test_user_statement_present_keeps_candidate(self):
        parsed = parse_reflection(self._USER_BLOCK)
        result = finalize_reflection(parsed, evidence=_evidence(2),
                                     min_evidence=2,
                                     user_statement_present=True)
        assert result["memory_candidate"]["source_kind"] == "conversation"

    def test_no_user_statement_dropped(self):
        # 外部文章不得推断用户偏好：无用户明确表达 → 候选丢弃
        parsed = parse_reflection(self._USER_BLOCK)
        result = finalize_reflection(parsed, evidence=_evidence(2),
                                     min_evidence=2,
                                     user_statement_present=False)
        assert result["memory_candidate"] is None
        assert result["result_kind"] == "none"
        assert "user_understanding" in result["gates"]


class TestSelfInsightConditions:
    def test_conditions_table(self):
        base = {"same_focus_explorations": 2, "selected_actively": True,
                "reappeared_after": True, "no_user_negative": True}
        verdict = persona_candidate_conditions_met(**base)
        assert verdict["met"] is True
        for missing in ({"same_focus_explorations": 1},
                        {"selected_actively": False},
                        {"reappeared_after": False},
                        {"no_user_negative": False}):
            kwargs = dict(base)
            kwargs.update(missing)
            assert persona_candidate_conditions_met(**kwargs)["met"] \
                is False, missing

    _SELF_BLOCK = _GOOD.replace(
        "result_kind: world_knowledge",
        "result_kind: self_insight").replace(
        "persona_candidate: ",
        "persona_candidate: 我对推荐机制有持续的好奇").replace(
        "memory_candidate: 推荐算法重视观看时长", "memory_candidate: ")

    def test_conditions_met_produces_candidate_with_audit(self):
        parsed = parse_reflection(self._SELF_BLOCK)
        result = finalize_reflection(
            parsed, evidence=_evidence(2), min_evidence=2,
            same_focus_explorations=2, selected_actively=True,
            reappeared_after=True, no_user_negative=True)
        candidate = result["persona_candidate"]
        assert candidate["content"].startswith("我对推荐机制")
        assert candidate["conditions"]["same_focus_explorations_ge_2"] \
            is True
        assert candidate["conditions"]["reappeared_after"] is True

    def test_conditions_unmet_dropped(self):
        parsed = parse_reflection(self._SELF_BLOCK)
        result = finalize_reflection(
            parsed, evidence=_evidence(2), min_evidence=2,
            same_focus_explorations=1,  # 只一次独立探索
            selected_actively=True, reappeared_after=True,
            no_user_negative=True)
        assert result["persona_candidate"] is None
        assert "self_insight" in result["gates"]


# ── 插件 review_cycle 全链 ───────────────────────────────────────

def _reviewing_intent(store, *, n_evidence=2, question="推荐算法的时长权重",
                      same_question_count=1):
    created = store.create_intent(
        track="independent", origin="self_reflection", question=question,
        why_now="反复好奇", now=BASE)
    intent_id = created["intent_id"]
    store.set_intent_status(intent_id, "approved", now=BASE)
    store.claim_next_intent(now=BASE)
    for i in range(n_evidence):
        store.record_evidence(intent_id, source_id="feeds:zhihu_search",
                              title=f"文章{i}", url=f"https://e/{i}",
                              excerpt="摘录", source_kind="external",
                              now=BASE)
    store.set_intent_status(intent_id, "reviewing", now=BASE)
    for extra in range(same_question_count - 1):
        # 同问题独立探索（四条件①计数用；origin 不同→幂等键不撞）
        dup = store.create_intent(
            track="independent", origin="conversation",
            question=question,
            why_now="再次好奇", now=BASE + extra)
        store.set_intent_status(dup["intent_id"], "abandoned", now=BASE)
    return intent_id


def _plugin(tmp_path, provider, *, min_evidence=2):
    store = ExplorationStore(tmp_path / "exploration.db")
    plugin = ExplorationPlugin(
        store=store, service=FakeService(),
        governance=ProactiveGovernance(targets=["qqbot:c2c:o"],
                                       clock=lambda: BASE),
        clock=lambda: BASE, loop_interval_s=60,
        query_history=QueryHistory(tmp_path / "h.json"),
        min_evidence=min_evidence)
    plugin.initialize(_ctx(provider))
    return plugin, store


class TestReviewCycle:
    def test_world_knowledge_reflection_completes(self, tmp_path):
        provider = FakeProvider([_GOOD])
        plugin, store = _plugin(tmp_path, provider)
        intent_id = _reviewing_intent(store)
        result = asyncio.run(plugin.review_cycle(BASE))
        assert result == CYCLE_REFLECTED
        assert store.get_intent(intent_id)["status"] == "completed"
        reflection = store.get_reflection(intent_id)
        assert reflection["initial_belief"] == \
            "我原来以为推荐只看互动量"
        assert reflection["belief_change"].startswith("判断改变")
        candidate = reflection["memory_candidate"]
        assert candidate["source_kind"] == "external"
        assert candidate["evidence_id"] is not None
        assert reflection["share_suggestion"] == {"share": False}

    def test_parse_failure_stays_reviewing(self, tmp_path):
        provider = FakeProvider(["模型入戏说了一堆"])
        plugin, store = _plugin(tmp_path, provider)
        intent_id = _reviewing_intent(store)
        result = asyncio.run(plugin.review_cycle(BASE))
        assert result == CYCLE_REFLECTION_UNAVAILABLE
        # 绝不静默采信：留 reviewing 下轮再试，零复盘落库
        assert store.get_intent(intent_id)["status"] == "reviewing"
        assert store.latest_reflection() is None

    def test_min_evidence_gate_coerces_action(self, tmp_path):
        provider = FakeProvider([_GOOD])  # remember_fact + 候选
        plugin, store = _plugin(tmp_path, provider, min_evidence=2)
        intent_id = _reviewing_intent(store, n_evidence=1)  # 证据不足
        asyncio.run(plugin.review_cycle(BASE))
        assert store.get_intent(intent_id)["status"] == "deferred"  # 收敛
        reflection = store.get_reflection(intent_id)
        assert reflection["next_action"] == "continue_or_observe"
        assert reflection["memory_candidate"] is None

    def test_user_understanding_dropped_in_v1(self, tmp_path):
        block = _GOOD.replace("result_kind: world_knowledge",
                              "result_kind: user_understanding")
        provider = FakeProvider([block])
        plugin, store = _plugin(tmp_path, provider)
        intent_id = _reviewing_intent(store)
        asyncio.run(plugin.review_cycle(BASE))
        reflection = store.get_reflection(intent_id)
        assert reflection["memory_candidate"] is None  # 无用户表达即丢

    def test_self_insight_needs_same_focus_and_reappear(self, tmp_path):
        block = _GOOD.replace(
            "result_kind: world_knowledge",
            "result_kind: self_insight").replace(
            "persona_candidate: ",
            "persona_candidate: 我对推荐机制有持续的好奇").replace(
            "memory_candidate: 推荐算法重视观看时长",
            "memory_candidate: ")
        # v1 默认（一次探索+无再现观察）→ 候选丢弃
        provider = FakeProvider([block])
        plugin, store = _plugin(tmp_path, provider)
        intent_id = _reviewing_intent(store)
        asyncio.run(plugin.review_cycle(BASE))
        assert store.get_reflection(intent_id)["persona_candidate"] \
            is None
        # 同问题两次独立探索 + 观察信号满足 → 机制可产出（直调验证）
        provider2 = FakeProvider([block])
        plugin2, store2 = _plugin(tmp_path / "b", provider2)
        intent_id2 = _reviewing_intent(store2, same_question_count=2)
        finalized = finalize_reflection(
            parse_reflection(block),
            evidence=store2.list_evidence(intent_id2), min_evidence=2,
            same_focus_explorations=plugin2._same_focus_count(
                store2.get_intent(intent_id2)),
            reappeared_after=True)
        assert finalized["persona_candidate"] is not None
        assert finalized["persona_candidate"]["conditions"][
            "same_focus_explorations_ge_2"] is True

    def test_abandon_next_action_migrates(self, tmp_path):
        block = _GOOD.replace("next_action: remember_fact",
                              "next_action: abandon").replace(
            "memory_candidate: 推荐算法重视观看时长",
            "memory_candidate: ")
        provider = FakeProvider([block])
        plugin, store = _plugin(tmp_path, provider)
        intent_id = _reviewing_intent(store)
        asyncio.run(plugin.review_cycle(BASE))
        assert store.get_intent(intent_id)["status"] == "abandoned"

    def test_no_reviewing_intent(self, tmp_path):
        plugin, _store = _plugin(tmp_path, FakeProvider([]))
        assert asyncio.run(plugin.review_cycle(BASE)) == CYCLE_NO_REVIEW

    def test_quiet_window_skips(self, tmp_path):
        store = ExplorationStore(tmp_path / "exploration.db")
        plugin = ExplorationPlugin(
            store=store, service=FakeService(),
            governance=ProactiveGovernance(targets=["qqbot:c2c:o"],
                                           clock=lambda: BASE),
            clock=lambda: BASE, quiet_hours="23:00-08:00",
            query_history=QueryHistory(tmp_path / "h.json"))
        plugin.initialize(_ctx(FakeProvider([])))
        _reviewing_intent(store)
        assert asyncio.run(plugin.review_cycle(
            time.mktime(time.strptime("2026-09-30 02:00:00",
                                      "%Y-%m-%d %H:%M:%S")))) == \
            CYCLE_QUIET
