"""night29-concern-kernel：心事栈读模型套件（全离线，时钟注入）。

覆盖：供源三读端装配（kind/基准优先级/source_ref/时间锚）与读端
fail-open、衰减数学（半衰期精确值：72h 恰好减半）、栈截断与去重、
筛选两算法（keyword casefold 子串 / 字符二元组 Jaccard）、阈值边界
（恰等于 threshold 命中）、空栈空文本沉默、堆叠优先级排序（衰减后
换位）、config 2 键（默认值/类型与域 fail-loud/example 同步）。
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import pytest

from agent.config import Config, _validate
from agent.concern import (
    BASE_PRIORITY,
    RECENT_TOPIC_MAX_CHARS,
    STACK_LIMIT,
    ConcernStack,
    decay_priority,
    screen,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

BASE = time.mktime(time.strptime("2026-09-29 12:00:00", "%Y-%m-%d %H:%M:%S"))
HOUR = 3600.0


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).isoformat(timespec="seconds")


def _stack(**overrides) -> ConcernStack:
    kwargs = dict(
        exploration_readend=lambda: [],
        interests_readend=lambda: [],
        recents_readend=lambda: [],
        half_life_hours=72.0,
    )
    kwargs.update(overrides)
    return ConcernStack(**kwargs)


def _concern(kind="interest_keyword", text="推荐算法",
             source_ref="self:interests", base=None, updated_at=None):
    return {
        "concern_id": f"{kind}:{source_ref or text}",
        "kind": kind,
        "text": text,
        "source_ref": source_ref,
        "base_priority": (BASE_PRIORITY[kind] if base is None else base),
        "updated_at": updated_at,
    }


# ── 供源装配 ─────────────────────────────────────────────────────

class TestSources:
    def test_three_readends_build_typed_concerns(self):
        stack = _stack(
            exploration_readend=lambda: [
                {"intent_id": "i1", "question": "推荐算法如何塑造审美",
                 "created_at": _iso(BASE)},
            ],
            interests_readend=lambda: ["机器学习", ""],
            recents_readend=lambda: ["用户说他最近在写论文"],
        )
        concerns = stack.refresh(now=BASE)
        # 新优先级契约（PLAN）：intent(1.0) > recent(0.8) > interest(0.6)
        assert [c["kind"] for c in concerns] == [
            "exploration_intent", "recent_topic", "interest_keyword"]
        intent = concerns[0]
        assert intent["concern_id"] == "exploration_intent:i1"
        assert intent["text"] == "推荐算法如何塑造审美"
        assert intent["source_ref"] == "i1"
        assert intent["base_priority"] == 1.0
        assert intent["updated_at"] == BASE
        assert concerns[1]["base_priority"] == 0.8  # 用户明确近期话题
        assert concerns[1]["source_ref"] == "session:recent"
        assert concerns[1]["updated_at"] is None  # 话题无锚不衰减
        assert concerns[2]["base_priority"] == 0.6  # 稳定兴趣关键词
        assert concerns[2]["source_ref"] == "self:interests"
        assert concerns[2]["text"] == "机器学习"

    def test_readend_exception_fail_open_skips_source(self):
        def _boom():
            raise RuntimeError("store closed")
        stack = _stack(
            exploration_readend=_boom,
            interests_readend=_boom,
            recents_readend=lambda: ["还在的消息"],
        )
        concerns = stack.refresh(now=BASE)
        assert [c["kind"] for c in concerns] == ["recent_topic"]

    def test_all_readends_broken_silent(self):
        def _boom():
            raise RuntimeError("x")
        stack = _stack(exploration_readend=_boom,
                       interests_readend=_boom, recents_readend=_boom)
        assert stack.refresh(now=BASE) == []

    def test_no_readends_empty_stack(self):
        assert ConcernStack().refresh(now=BASE) == []

    def test_recent_topic_mechanically_truncated(self):
        long_text = "很" * (RECENT_TOPIC_MAX_CHARS + 20)
        stack = _stack(recents_readend=lambda: [long_text])
        concerns = stack.refresh(now=BASE)
        assert len(concerns[0]["text"]) == RECENT_TOPIC_MAX_CHARS

    def test_duplicate_concern_dedup_keeps_first(self):
        stack = _stack(
            interests_readend=lambda: ["推荐算法", "推荐算法"],
        )
        concerns = stack.refresh(now=BASE)
        assert len(concerns) == 1


# ── 衰减数学（半衰期精确值） ──────────────────────────────────────

class TestDecay:
    def test_half_life_exact_halving(self):
        c = _concern(base=1.0, updated_at=BASE)
        assert decay_priority(c, now=BASE, half_life_hours=72) == 1.0
        assert decay_priority(c, now=BASE + 72 * HOUR,
                              half_life_hours=72) == pytest.approx(0.5)
        assert decay_priority(c, now=BASE + 144 * HOUR,
                              half_life_hours=72) == pytest.approx(0.25)

    def test_intermediate_age_exponential(self):
        c = _concern(base=0.8, updated_at=BASE)
        assert decay_priority(c, now=BASE + 36 * HOUR,
                              half_life_hours=72) == pytest.approx(
            0.8 * 2 ** (-0.5))

    def test_no_anchor_no_decay(self):
        c = _concern(updated_at=None)
        assert decay_priority(c, now=BASE + 1000 * HOUR,
                              half_life_hours=72) == 0.6

    def test_refresh_applies_decay_from_created_at(self):
        stack = _stack(
            exploration_readend=lambda: [
                {"intent_id": "i1", "question": "一个旧心事",
                 "created_at": _iso(BASE)},
            ],
        )
        concerns = stack.refresh(now=BASE + 72 * HOUR)
        assert concerns[0]["priority"] == pytest.approx(0.5)

    def test_refresh_keyword_never_decays(self):
        stack = _stack(interests_readend=lambda: ["常青兴趣"])
        fresh = stack.refresh(now=BASE)[0]
        later = stack.refresh(now=BASE + 1000 * HOUR)[0]
        assert fresh["priority"] == later["priority"] == 0.6

    def test_nonpositive_half_life_rejected(self):
        with pytest.raises(ValueError, match="half_life_hours"):
            ConcernStack(half_life_hours=0)
        with pytest.raises(ValueError, match="half_life_hours"):
            ConcernStack(half_life_hours=-1)


# ── 栈排序与截断 ─────────────────────────────────────────────────

class TestStackOrder:
    def test_priority_desc_order(self):
        stack = _stack(
            recents_readend=lambda: ["话题"],
            interests_readend=lambda: ["兴趣"],
            exploration_readend=lambda: [
                {"intent_id": "i1", "question": "意图问题",
                 "created_at": _iso(BASE)},
            ],
        )
        assert [c["base_priority"] for c in stack.refresh(now=BASE)] == [
            1.0, 0.8, 0.6]

    def test_decayed_intent_falls_below_fresh_keyword(self):
        stack = _stack(
            exploration_readend=lambda: [
                {"intent_id": "i1", "question": "旧心事",
                 "created_at": _iso(BASE - 72 * HOUR)},
            ],
            interests_readend=lambda: ["新兴趣"],
        )
        concerns = stack.refresh(now=BASE)  # 意图恰好衰减一半 → 0.5 < 0.8
        assert [c["kind"] for c in concerns] == [
            "interest_keyword", "exploration_intent"]

    def test_stack_truncated_to_limit(self):
        stack = _stack(recents_readend=lambda: [
            f"第{i}个话题" for i in range(STACK_LIMIT + 5)])
        concerns = stack.refresh(now=BASE)
        assert len(concerns) == STACK_LIMIT

    def test_truncation_keeps_highest_priority(self):
        stack = _stack(
            exploration_readend=lambda: [
                {"intent_id": "i1", "question": "高优心事",
                 "created_at": _iso(BASE)},
            ],
            recents_readend=lambda: [
                f"第{i}个话题" for i in range(STACK_LIMIT + 5)],
        )
        concerns = stack.refresh(now=BASE)
        assert len(concerns) == STACK_LIMIT
        assert concerns[0]["kind"] == "exploration_intent"


# ── 筛选（两算法） ───────────────────────────────────────────────

class TestScreen:
    def test_keyword_substring_hit(self):
        stack = [_concern(text="推荐算法")]
        hit = screen("刚刷到一篇讲推荐算法的文章", stack, 0.2)
        assert [c["text"] for c in hit] == ["推荐算法"]

    def test_keyword_casefold_hit(self):
        stack = [_concern(text="LLM Agents")]
        assert screen("一篇讲 llm agents 的文章", stack, 0.2)

    def test_keyword_miss_when_absent(self):
        stack = [_concern(text="推荐算法")]
        assert screen("一篇讲量子计算的文章", stack, 0.2) == []

    def test_intent_bigram_jaccard_hit(self):
        # 「小红书推荐算法」vs「小红书的推荐算法」：J = 5/8 = 0.625
        stack = [_concern(kind="exploration_intent", text="小红书推荐算法",
                          source_ref="i1")]
        assert screen("小红书的推荐算法真的公平吗", stack, 0.2)

    def test_intent_bigram_jaccard_miss(self):
        stack = [_concern(kind="recent_topic", text="量子计算的纠错码研究",
                          source_ref="t1")]
        assert screen("今天天气很好我去公园散步了", stack, 0.2) == []

    def test_threshold_boundary_exact_hit(self):
        # "abc"→{ab,bc} vs "abx"→{ab,bx}：J = 1/3，恰等于阈值命中
        stack = [_concern(kind="recent_topic", text="abc", source_ref="t")]
        content = "abx"
        assert screen(content, stack, 1 / 3)
        assert screen(content, stack, 0.34) == []

    def test_threshold_one_requires_identify(self):
        stack = [_concern(kind="recent_topic", text="一模一样", source_ref="t")]
        assert screen("一模一样", stack, 1.0)
        assert screen("一模一样呀", stack, 1.0) == []

    def test_empty_text_silent(self):
        stack = [_concern()]
        assert screen("", stack, 0.2) == []
        assert screen("   ", stack, 0.2) == []

    def test_empty_stack_silent(self):
        assert screen("任何内容", [], 0.2) == []

    def test_screen_returns_stack_order(self):
        stack = [
            _concern(kind="exploration_intent", text="小红书推荐算法",
                     source_ref="i1"),
            _concern(text="推荐算法"),
        ]
        hit = screen("小红书的推荐算法讨论", stack, 0.2)
        assert [c["kind"] for c in hit] == [
            "exploration_intent", "interest_keyword"]

    def test_threshold_out_of_domain_fail_loud(self):
        with pytest.raises(ValueError, match="threshold"):
            screen("x", [_concern()], 0.0)
        with pytest.raises(ValueError, match="threshold"):
            screen("x", [_concern()], 1.5)

    def test_stack_screen_method_uses_fresh_refresh(self):
        stack = _stack(interests_readend=lambda: ["推荐算法"])
        assert stack.screen("聊到推荐算法了", 0.2)
        assert stack.screen("无关内容", 0.2) == []


# ── config 2 键 ──────────────────────────────────────────────────

class TestConfigKeys:
    def test_defaults(self):
        fields = Config.__dataclass_fields__
        assert fields["concern_half_life_hours"].default == 72
        assert fields["concern_match_threshold"].default == 0.2

    def test_load_maps_keys(self, tmp_path):
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({
            "provider": "qwen", "model": "m",
            "concern_half_life_hours": 48,
            "concern_match_threshold": 0.5,
        }), encoding="utf-8")
        config = Config.load(cfg)
        assert config.concern_half_life_hours == 48
        assert config.concern_match_threshold == 0.5

    def test_validation_fail_loud(self):
        for bad in (0, -1, "72", True, 72.5):
            with pytest.raises(ValueError) as ei:
                _validate({"concern_half_life_hours": bad})
            assert "config.concern_half_life_hours" in str(ei.value)

    def test_threshold_domain_fail_loud(self):
        for bad in (0, -0.2, 1.5, "0.2", True):
            with pytest.raises(ValueError) as ei:
                _validate({"concern_match_threshold": bad})
            assert "config.concern_match_threshold" in str(ei.value)

    def test_threshold_domain_boundary_one_ok(self):
        _validate({"concern_match_threshold": 1})
        _validate({"concern_match_threshold": 0.2})

    def test_example_synced_with_defaults(self):
        example = json.loads(
            (REPO_ROOT / "config.example.json").read_text(encoding="utf-8"))
        assert example["concern_half_life_hours"] == 72
        assert example["concern_match_threshold"] == 0.2
