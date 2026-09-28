"""night28-intent-proposal：意图提案 LLM 面套件（FakeProvider 全离线）。

覆盖：提案 prompt 五输入段齐全、独立 system 提示词接线；结构化解析
正常提案/无意图标记不创建/字段缺失拒绝/track 非法拒绝/全角冒号容
错/块缺失 fail-closed；五档优先级排序与每轮单批准；四行动决策状态
迁移；提案产物（initial_belief/stop_condition/worth_telling/priority）
随 create_intent 溯源落库 roundtrip。LLM 面只测结构化解析与校验，
不测服从率（离线纪律）。
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from agent.exploration import (
    ACTION_TO_STATUS,
    INTENT_ACTIONS,
    INTENT_PROPOSAL_SYSTEM,
    PRIORITY_TIERS,
    ExplorationStore,
    apply_intent_action,
    build_intent_proposal_prompt,
    parse_intent_proposal,
    select_proposal,
)

BASE = time.mktime(time.strptime("2026-09-29 12:00:00", "%Y-%m-%d %H:%M:%S"))
HOUR = 3600.0


class FakeProvider:
    """记录调用并按序返回预置回复（结构化块）。"""

    def __init__(self, replies) -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []

    async def chat(self, *, messages, tools, model, max_tokens,
                   system=None):
        self.calls.append({
            "messages": [dict(m) for m in messages], "tools": tools,
            "model": model, "max_tokens": max_tokens, "system": system,
        })
        content = self.replies.pop(0) if self.replies else ""
        return SimpleNamespace(tool_calls=None, content=content)


_GOOD_BLOCK = (
    "<exploration_proposal>\n"
    "has_intent: yes\n"
    "question: 用户的毕业论文进度卡在哪里\n"
    "why_now: 用户今天第二次提到实验数据对不上\n"
    "track: relationship\n"
    "initial_belief: 可能是数据预处理脚本的问题\n"
    "stop_condition: 找到至少两处能解释卡点的证据或用户自己解决\n"
    "worth_telling: yes\n"
    "</exploration_proposal>"
)


def _prompt(**overrides) -> str:
    kwargs = {"conversation_summary": "用户提到论文实验数据对不上"}
    kwargs.update(overrides)
    return build_intent_proposal_prompt(**kwargs)


# ── 提案 prompt ──────────────────────────────────────────────────

class TestProposalPrompt:
    def test_all_five_sections_present(self):
        prompt = _prompt(
            related_memory="用户在读研究生，方向是推荐系统",
            unfinished_explorations="intent_x：小红书推荐算法（deferred）",
            self_interests="## 我的兴趣与关注\n- 推荐系统：一直好奇",
            last_reflection="上次判断：证据不足，继续观察",
        )
        for section in ("当前对话摘要", "相关长期记忆", "未完成的探索",
                        "SELF 中的长期关注", "上一次探索的反思"):
            assert section in prompt
        for field in ("has_intent", "question", "why_now", "track",
                      "initial_belief", "stop_condition", "worth_telling"):
            assert field in prompt
        assert "has_intent: no" in prompt  # 显式无意图标记契约

    def test_empty_sections_fallback(self):
        prompt = _prompt()
        assert prompt.count("（无）") == 4  # 除对话摘要外四段缺省占位


# ── 结构化解析（fail-closed） ────────────────────────────────────

class TestParseIntentProposal:
    def test_normal_proposal_parses(self):
        proposal = parse_intent_proposal(_GOOD_BLOCK)
        assert proposal == {
            "question": "用户的毕业论文进度卡在哪里",
            "why_now": "用户今天第二次提到实验数据对不上",
            "track": "relationship",
            "initial_belief": "可能是数据预处理脚本的问题",
            "stop_condition": "找到至少两处能解释卡点的证据或用户自己解决",
            "worth_telling": "yes",
        }

    def test_no_intent_marker_returns_none(self):
        block = (
            "<exploration_proposal>\n"
            "has_intent: no\n"
            "question: \nwhy_now: \ntrack: \ninitial_belief: \n"
            "stop_condition: \nworth_telling: \n"
            "</exploration_proposal>")
        assert parse_intent_proposal(block) is None

    def test_missing_block_returns_none(self):
        assert parse_intent_proposal("模型入戏说了一堆别的东西") is None
        assert parse_intent_proposal("") is None
        assert parse_intent_proposal(None) is None

    @pytest.mark.parametrize("missing_field", [
        "question", "why_now", "stop_condition",
    ])
    def test_missing_required_field_rejected(self, missing_field):
        block = _GOOD_BLOCK.replace(
            next(line + "\n" for line in _GOOD_BLOCK.splitlines()
                 if line.startswith(missing_field + ":")), "")
        assert parse_intent_proposal(block) is None

    def test_empty_required_field_rejected(self):
        block = _GOOD_BLOCK.replace(
            "stop_condition: 找到至少两处能解释卡点的证据或用户自己解决",
            "stop_condition: ")
        assert parse_intent_proposal(block) is None

    def test_invalid_track_rejected(self):
        block = _GOOD_BLOCK.replace("track: relationship", "track: random")
        assert parse_intent_proposal(block) is None

    def test_full_width_colon_tolerated(self):
        # 真实模型混用全角冒号（night26 canary 宽容兜底先例）
        block = _GOOD_BLOCK.replace("question: ", "question：").replace(
            "track: relationship", "track：relationship")
        proposal = parse_intent_proposal(block)
        assert proposal is not None
        assert proposal["question"] == "用户的毕业论文进度卡在哪里"
        assert proposal["track"] == "relationship"

    def test_noise_around_block_tolerated(self):
        text = f"好的，我来判断。\n\n{_GOOD_BLOCK}\n\n以上。"
        assert parse_intent_proposal(text) is not None

    def test_lenient_optional_fields_default(self):
        block = _GOOD_BLOCK.replace(
            "initial_belief: 可能是数据预处理脚本的问题\n", "").replace(
            "worth_telling: yes\n", "")
        proposal = parse_intent_proposal(block)
        assert proposal is not None
        assert proposal["initial_belief"] == ""
        assert proposal["worth_telling"] == "no"


# ── FakeProvider 接线（结构化任务走独立 system 提示词） ──────────

class TestProviderWiring:
    def test_proposal_roundtrip_via_fake_provider(self, tmp_path):
        import asyncio
        provider = FakeProvider([_GOOD_BLOCK])
        prompt = _prompt()
        response = asyncio.run(provider.chat(messages=[{
            "role": "user", "content": prompt}], tools=[],
            model="fake-model", max_tokens=512,
            system=INTENT_PROPOSAL_SYSTEM))
        call = provider.calls[0]
        assert call["system"] == INTENT_PROPOSAL_SYSTEM  # 独立提示词
        assert call["tools"] == []
        proposal = parse_intent_proposal(response.content)
        assert proposal is not None
        # 解析产物创建意图并溯源落库
        store = ExplorationStore(tmp_path / "exploration.db")
        result = store.create_intent(
            track=proposal["track"], origin="conversation",
            question=proposal["question"], why_now=proposal["why_now"],
            proposal=proposal, now=BASE)
        intent = store.get_intent(result["intent_id"])
        assert intent["proposal"] == proposal
        assert intent["proposal"]["initial_belief"] == \
            "可能是数据预处理脚本的问题"

    def test_no_intent_creates_nothing(self, tmp_path):
        import asyncio
        provider = FakeProvider([
            "<exploration_proposal>\nhas_intent: no\n"
            "</exploration_proposal>"])
        response = asyncio.run(provider.chat(messages=[{
            "role": "user", "content": _prompt()}], tools=[],
            model="m", max_tokens=512, system=INTENT_PROPOSAL_SYSTEM))
        proposal = parse_intent_proposal(response.content)
        assert proposal is None  # 无意图 → 不创建（宁缺毋滥）
        store = ExplorationStore(tmp_path / "exploration.db")
        assert store.list_intents() == []


# ── 五档优先级排序 ───────────────────────────────────────────────

class TestSelectionPriority:
    def _cand(self, tier, question):
        return {"proposal": {"question": question}, "priority": tier}

    def test_tier_ordering(self):
        ranked = select_proposal([
            self._cand("low_interest_random", "随机一条"),
            self._cand("isla_long_term_interest", "自有兴趣"),
            self._cand("past_contradiction_recurring", "反复主题"),
            self._cand("user_project_unresolved", "项目未解决"),
            self._cand("user_current_concern", "当前关切"),
        ])
        assert ranked["proposal"]["question"] == "当前关切"

    def test_single_approval_even_with_many_candidates(self):
        candidates = [
            self._cand("user_current_concern", "甲"),
            self._cand("user_current_concern", "乙"),
        ]
        ranked = select_proposal(candidates)
        assert ranked["proposal"]["question"] == "甲"  # 同档取先到者

    def test_empty_candidates_returns_none(self):
        assert select_proposal([]) is None
        assert select_proposal(None) is None

    def test_invalid_tier_fails_loud(self):
        with pytest.raises(ValueError, match="探索优先级非法"):
            select_proposal([self._cand("super_urgent", "x")])

    def test_five_tiers_declared(self):
        assert PRIORITY_TIERS == (
            "user_current_concern", "user_project_unresolved",
            "past_contradiction_recurring", "isla_long_term_interest",
            "low_interest_random")


# ── 四行动决策 ───────────────────────────────────────────────────

class TestIntentActions:
    def _store_with_proposed(self, tmp_path):
        store = ExplorationStore(tmp_path / "exploration.db")
        result = store.create_intent(
            track="independent", origin="self_reflection",
            question="推荐算法的时长权重", why_now="反复出现的好奇",
            now=BASE)
        return store, result["intent_id"]

    def test_search_action_approves(self, tmp_path):
        store, intent_id = self._store_with_proposed(tmp_path)
        intent = apply_intent_action(store, intent_id, "search", now=BASE)
        assert intent["status"] == "approved"

    def test_defer_action(self, tmp_path):
        store, intent_id = self._store_with_proposed(tmp_path)
        intent = apply_intent_action(store, intent_id, "defer", now=BASE)
        assert intent["status"] == "deferred"

    def test_observe_action_keeps_proposed(self, tmp_path):
        store, intent_id = self._store_with_proposed(tmp_path)
        intent = apply_intent_action(store, intent_id, "observe", now=BASE)
        assert intent["status"] == "proposed"

    def test_abandon_action(self, tmp_path):
        store, intent_id = self._store_with_proposed(tmp_path)
        intent = apply_intent_action(store, intent_id, "abandon", now=BASE)
        assert intent["status"] == "abandoned"

    def test_invalid_action_fails_loud(self, tmp_path):
        store, intent_id = self._store_with_proposed(tmp_path)
        with pytest.raises(ValueError, match="探索行动非法"):
            apply_intent_action(store, intent_id, "scroll_forever",
                                now=BASE)

    def test_action_mapping_contract(self):
        assert ACTION_TO_STATUS == {
            "search": "approved", "defer": "deferred",
            "observe": None, "abandon": "abandoned"}
        assert set(ACTION_TO_STATUS) == set(INTENT_ACTIONS)

    def test_illegal_transition_still_fails_loud(self, tmp_path):
        # 四行动决策不绕过状态机：终态意图再决策照样拒绝
        store, intent_id = self._store_with_proposed(tmp_path)
        apply_intent_action(store, intent_id, "abandon", now=BASE)
        with pytest.raises(ValueError, match="非法状态迁移"):
            apply_intent_action(store, intent_id, "search", now=BASE)
