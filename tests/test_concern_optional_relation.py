"""候选注意源可选关联套件（PLAN-subjectivity-state ConcernStack 改造
；全离线时钟注入）。

覆盖：self_state_readend 供源（active/simmering 两档 kind/优先级/
时间锚/读端 fail-open）、六层优先级排序（active > simmering > 探索
意图 > 用户近期话题 > 稳定兴趣关键词——随机内容不在栈）、screen
返回 score+source_ref 且只产候选不产表达、同念头多状态栈去重、
BASE_PRIORITY 契约、wake 心事闸命中后反应面允许 relation=none（撞上
候选注意源不强制牵连用户——关联性语义上移到反应阶段）。
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import pytest

from agent.config import Config
from agent.concern import (
    BASE_PRIORITY,
    KINDS,
    ConcernStack,
)
from agent.self_state import SelfStateStore

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE = time.mktime(time.strptime("2026-10-11 12:00:00",
                                 "%Y-%m-%d %H:%M:%S"))
HOUR = 3600.0


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).isoformat(timespec="seconds")


def _stack(**overrides) -> ConcernStack:
    kwargs = dict(
        self_state_readend=lambda: [],
        exploration_readend=lambda: [],
        interests_readend=lambda: [],
        recents_readend=lambda: [],
        half_life_hours=72.0,
    )
    kwargs.update(overrides)
    return ConcernStack(**kwargs)


# ── self_state 供源 ──────────────────────────────────────────────

class TestSelfStateSource:
    def test_states_become_typed_candidates(self, tmp_path):
        store = SelfStateStore(tmp_path / "exploration.db")
        act = store.create_state(content="论文实验对不上理论预期",
                                 origin="reflection", now=BASE)
        store.update_state(act["state_id"], status="simmering", now=BASE)
        store.update_state(act["state_id"], status="active", now=BASE)
        stack = _stack(self_state_readend=lambda: store.list_active())
        concerns = stack.refresh(now=BASE)
        assert [c["kind"] for c in concerns] == ["self_state_active"]
        assert concerns[0]["concern_id"] == f"self_state:{act['state_id']}"
        assert concerns[0]["source_ref"] == act["state_id"]
        assert concerns[0]["base_priority"] == 1.4
        assert concerns[0]["updated_at"] == BASE

    def test_readend_exception_fail_open(self):
        def _boom():
            raise RuntimeError("store closed")
        stack = _stack(self_state_readend=_boom,
                       interests_readend=lambda: ["兴趣"])
        concerns = stack.refresh(now=BASE)
        assert [c["kind"] for c in concerns] == ["interest_keyword"]

    def test_empty_content_state_skipped(self):
        stack = _stack(self_state_readend=lambda: [
            {"state_id": "s1", "content": "  ", "status": "active",
             "last_updated_at": _iso(BASE)}])
        assert stack.refresh(now=BASE) == []


# ── 六层优先级（PLAN 顺序） ──────────────────────────────────────

class TestPriorityOrdering:
    def test_full_stack_priority_order(self, tmp_path):
        store = SelfStateStore(tmp_path / "exploration.db")
        sim = store.create_state(content="simmering 中的念头甲",
                                 origin="feed", now=BASE)
        store.update_state(sim["state_id"], status="simmering", now=BASE)
        act = store.create_state(content="活跃中的念头乙不同内容",
                                 origin="feed", now=BASE)
        store.update_state(act["state_id"], status="simmering", now=BASE)
        store.update_state(act["state_id"], status="active", now=BASE)
        stack = _stack(
            self_state_readend=lambda: store.list_active(),
            exploration_readend=lambda: [
                {"intent_id": "i1", "question": "探索意图的问题完全不同",
                 "created_at": _iso(BASE)}],
            interests_readend=lambda: ["稳定兴趣"],
            recents_readend=lambda: ["用户明确近期话题"],
        )
        concerns = stack.refresh(now=BASE)
        assert [c["kind"] for c in concerns] == [
            "self_state_active",        # 1. active self-state
            "self_state_simmering",     # 2. simmering self-state
            "exploration_intent",       # 3. 未完成探索意图
            "recent_topic",             # 4. 用户明确近期话题
            "interest_keyword",         # 5. 稳定兴趣关键词
        ]
        assert [c["base_priority"] for c in concerns] == [
            1.4, 1.2, 1.0, 0.8, 0.6]

    def test_base_priority_contract(self):
        assert BASE_PRIORITY == {
            "self_state_active": 1.4,
            "self_state_simmering": 1.2,
            "exploration_intent": 1.0,
            "recent_topic": 0.8,
            "interest_keyword": 0.6,
        }
        assert KINDS == tuple(BASE_PRIORITY)

    def test_decayed_active_still_leads_fresh_intent(self, tmp_path):
        """active 念头半衰 72h：24h 后 1.4→约 1.11 仍高于新意图 1.0
        （「正在想的事」比「待探索的问题」更靠前）。"""
        store = SelfStateStore(tmp_path / "exploration.db")
        act = store.create_state(content="正在想的一件事内容独特",
                                 origin="feed", now=BASE)
        store.update_state(act["state_id"], status="simmering", now=BASE)
        store.update_state(act["state_id"], status="active", now=BASE)
        stack = _stack(
            self_state_readend=lambda: store.list_active(),
            exploration_readend=lambda: [
                {"intent_id": "i1", "question": "全新探索意图内容",
                 "created_at": _iso(BASE + 24 * HOUR)}],
        )
        concerns = stack.refresh(now=BASE + 24 * HOUR)
        assert concerns[0]["kind"] == "self_state_active"

    def test_duplicate_text_dedup_across_states(self):
        """同文本多状态（同 kind）栈去重保先者。"""
        stack = _stack(self_state_readend=lambda: [
            {"state_id": "s1", "content": "同一个念头", "status": "active",
             "last_updated_at": _iso(BASE)},
            {"state_id": "s2", "content": "同一个念头", "status": "active",
             "last_updated_at": _iso(BASE)},
        ])
        concerns = stack.refresh(now=BASE)
        assert len(concerns) == 1


# ── screen：只产候选（score+source_ref），不产表达 ────────────────

class TestScreenCandidatesOnly:
    def test_screen_returns_score_and_source_ref(self, tmp_path):
        store = SelfStateStore(tmp_path / "exploration.db")
        act = store.create_state(content="论文实验对不上理论预期",
                                 origin="reflection", now=BASE)
        store.update_state(act["state_id"], status="simmering", now=BASE)
        store.update_state(act["state_id"], status="active", now=BASE)
        stack = _stack(self_state_readend=lambda: store.list_active())
        matches = stack.screen("用户的论文实验结果对不上理论预期", 0.2)
        assert matches
        hit = matches[0]
        assert hit["source_ref"] == act["state_id"]
        assert 0.2 <= hit["score"] <= 1.0  # Jaccard 匹配分
        # 候选语义：命中项只带筛选信息，绝不带表达指令
        assert "expression" not in hit
        assert "share" not in hit
        assert "motive" not in hit

    def test_keyword_hit_score_is_one(self):
        stack = _stack(interests_readend=lambda: ["推荐算法"])
        matches = stack.screen("聊到推荐算法了", 0.2)
        assert matches[0]["score"] == 1.0

    def test_threshold_out_of_domain_fail_loud(self):
        with pytest.raises(ValueError, match="threshold"):
            _stack().screen("x", 0.0)


# ── wake 心事闸：命中候选不强制关联用户 ──────────────────────────

class TestOptionalRelationAtGate:
    def test_concern_hit_allows_none_relation_reaction(self, tmp_path):
        """撞上候选注意源 ≠ 牵连用户：反应面 memory_link=none 时表达
        照常生成（关联性判断上移到反应阶段——闸只筛候选）。"""
        from agent.affect import (
            AffectStore,
            build_reaction_prompt,
            parse_entry_reaction,
        )
        # 反应块 none 关联 + motive 非空：表达允许推进
        block = ("<entry_reaction>\n"
                 "noticed: yes\n"
                 "noticed_why: 内容撞上了我在想的事\n"
                 "stance: 我有不同看法\n"
                 "doubt: \n"
                 "memory_link: none\n"
                 "related_memory_ids: \n"
                 "continue_thinking: yes\n"
                 "expression_motive: self_reaction\n"
                 "</entry_reaction>")
        parsed = parse_entry_reaction(block)
        assert parsed["memory_link"] == "none"
        assert parsed["share_worthy"] is True  # 与用户无关也可分享
        # prompt 侧：concern 是候选不是强制关联要求
        prompt = build_reaction_prompt(title="t", summary="s",
                                       concern="心事X", recall="")
        assert "仅候选" in prompt
        assert "完全可以与它无关" in prompt

    def test_self_state_drives_attention_without_user_topic(
            self, tmp_path):
        """active 自我状态独立构成注意源（无任何用户话题时也可命中
        ——主体性：Isla 自己的念头驱动注意）。"""
        store = SelfStateStore(tmp_path / "exploration.db")
        act = store.create_state(content="量子纠错的表面码研究进展",
                                 origin="reflection", now=BASE)
        store.update_state(act["state_id"], status="simmering", now=BASE)
        store.update_state(act["state_id"], status="active", now=BASE)
        stack = _stack(self_state_readend=lambda: store.list_active())
        matches = stack.screen("刚看到一篇表面码纠错的新论文", 0.2)
        assert matches
        assert matches[0]["kind"] == "self_state_active"


# ── config 契约（两新键默认关=零回归） ───────────────────────────

class TestConfigKeys:
    def test_defaults_false(self):
        fields = Config.__dataclass_fields__
        assert fields["self_state_enabled"].default is False
        assert fields["natural_expression_enabled"].default is False

    def test_example_synced(self):
        example = json.loads(
            (REPO_ROOT / "config.example.json").read_text(encoding="utf-8"))
        assert example["self_state_enabled"] is False
        assert example["natural_expression_enabled"] is False
