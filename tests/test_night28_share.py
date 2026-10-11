"""night28-share：分享决策与治理接线套件（FakeProvider+FakeBus 全离线）。

覆盖：分享决策解析（六字段/枚举校验/块缺失=不分享绝不静默采信）；
推送全链（探索主体性三句式模板/断言不含「主动分享任务」/metadata
五键/wake 同款 programmatic 注入）；治理接线——共账本（mark_pushed
推进全局冷却与全局日上限，被拒推送零推进）/探索独立日上限（第 N+1
次拒）/全局冷却闸/低置信度强制后台/纯随机兴趣强制后台/未完成探索
强制后台/passive 模式全部后台记录/静音窗；解析失败=不分享照记。
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.exploration import (
    ExplorationStore,
    build_share_prompt,
    parse_share_decision,
)
from agent.plugins.builtin.exploration_plugin import (
    CYCLE_REFLECTED,
    CYCLE_QUIET,
    CYCLE_SHARED,
    SHARE_SOURCE_KIND,
    SHARE_TEMPLATE,
    ExplorationPlugin,
)
from agent.proactive_governance import ProactiveGovernance
from bus.events import InboundMessage
from feeds.queries import QueryHistory

BASE = time.mktime(time.strptime("2026-09-29 12:00:00", "%Y-%m-%d %H:%M:%S"))
NIGHT = time.mktime(time.strptime("2026-09-30 02:00:00", "%Y-%m-%d %H:%M:%S"))
TARGET = "qqbot:c2c:owner"


class FakeProvider:
    def __init__(self, replies) -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []

    async def chat(self, *, messages, tools, model, max_tokens,
                   system=None):
        self.calls.append({
            "messages": [dict(m) for m in messages], "system": system,
        })
        content = self.replies.pop(0) if self.replies else ""
        return SimpleNamespace(tool_calls=None, content=content)


class FakeBus:
    def __init__(self) -> None:
        self.published: list[InboundMessage] = []

    async def publish_inbound(self, msg) -> None:
        self.published.append(msg)


_REFLECTION = (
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
    "share_suggestion: share\n"
    "</exploration_reflection>")

_SHARE_YES = (
    "<exploration_share>\n"
    "share: yes\n"
    "audience: user\n"
    "timeliness: now\n"
    "motivation: practical_relevance\n"
    "relation_strength: weak\n"
    "opening_angle: 从之前聊到的算法话题说起\n"
    "confidence: high\n"
    "</exploration_share>")

_SHARE_LOW = _SHARE_YES.replace("confidence: high", "confidence: low")
_SHARE_NO = _SHARE_YES.replace("share: yes", "share: no")


# ── 解析 ─────────────────────────────────────────────────────────

class TestParseShareDecision:
    def test_normal_parses(self):
        decision = parse_share_decision(_SHARE_YES)
        assert decision["share"] is True
        assert decision["audience"] == "user"
        assert decision["timeliness"] == "now"
        assert decision["motivation"] == "practical_relevance"
        assert decision["relation_strength"] == "weak"
        assert decision["opening_angle"] == "从之前聊到的算法话题说起"
        assert decision["confidence"] == "high"

    def test_relation_none_is_legal(self):
        """relation_strength=none 是合法决策（PLAN：没有关联就如实
        填 none，绝不为了分享而寻找或编造用户记忆）。"""
        decision = parse_share_decision(
            _SHARE_YES.replace("relation_strength: weak",
                               "relation_strength: none"))
        assert decision["relation_strength"] == "none"

    def test_missing_block_is_none(self):
        assert parse_share_decision("模型入戏说了一堆") is None

    @pytest.mark.parametrize("mutation", [
        lambda t: t.replace("share: yes", "share: maybe"),
        lambda t: t.replace("audience: user", "audience: world"),
        lambda t: t.replace("timeliness: now", "timeliness: someday"),
        lambda t: t.replace("confidence: high", "confidence: certain"),
        lambda t: t.replace("motivation: practical_relevance",
                            "motivation: 突然想"),
        lambda t: t.replace("relation_strength: weak",
                            "relation_strength: 算有吧"),
        lambda t: t.replace("motivation: practical_relevance\n", ""),
    ])
    def test_invalid_fields_rejected(self, mutation):
        assert parse_share_decision(mutation(_SHARE_YES)) is None

    def test_full_width_colon_tolerated(self):
        assert parse_share_decision(
            _SHARE_YES.replace("share: yes", "share：yes")) is not None

    def test_prompt_carries_exploration_record(self):
        intent = {"question": "推荐算法的时长权重", "track": "relationship",
                  "related_memory_ids": ["mem_1"]}
        finalized = {"initial_belief": "只看互动量",
                     "observed": "时长权重更高",
                     "belief_change": "判断改变",
                     "remaining_uncertainty": "权重未知",
                     "share_suggestion": "share"}
        prompt = build_share_prompt(intent, finalized)
        for fragment in ("推荐算法的时长权重", "只看互动量", "时长权重更高",
                         "判断改变", "权重未知", "复盘建议", "mem_1"):
            assert fragment in prompt
        assert "不得打扰" in prompt or "不应打扰" in prompt
        # 允许 none 的纪律行（不再强制说明用户关系）
        assert "none" in prompt


# ── memory_callback 校验（PLAN：只有 memory_callback 才要求真实 ID） ──

class TestValidateShareDecision:
    def test_memory_callback_without_ids_rejected(self):
        from agent.exploration import validate_share_decision
        decision = {"motivation": "memory_callback"}
        verdict = validate_share_decision(decision, has_memory_ids=False)
        assert verdict["ok"] is False
        assert "memory_callback" in verdict["reject_reason"]

    def test_memory_callback_with_ids_ok(self):
        from agent.exploration import validate_share_decision
        verdict = validate_share_decision({"motivation": "memory_callback"},
                                          has_memory_ids=True)
        assert verdict["ok"] is True

    def test_other_motives_allow_none_relation(self):
        from agent.exploration import validate_share_decision
        for motive in ("self_reaction", "curiosity", "discovery",
                       "unfinished_thought"):
            verdict = validate_share_decision({"motivation": motive},
                                              has_memory_ids=False)
            assert verdict["ok"] is True


# ── 插件分享全链 ─────────────────────────────────────────────────

class FakeService:
    def execute_intent_search(self, query, limit=5):
        return {"ok": False, "entries": [], "errors": []}


def _plugin(tmp_path, provider, *, daily_cap=2, share_mode="active",
            governance=None):
    store = ExplorationStore(tmp_path / "exploration.db")
    gov = governance or ProactiveGovernance(
        targets=[TARGET], cooldown_seconds=3600, clock=lambda: BASE)
    plugin = ExplorationPlugin(
        store=store, service=FakeService(), governance=gov,
        clock=lambda: BASE, loop_interval_s=60,
        query_history=QueryHistory(tmp_path / "h.json"),
        daily_cap=daily_cap, quiet_hours="", share_mode=share_mode,
        min_evidence=2)
    plugin.initialize(SimpleNamespace(bus=FakeBus(), provider=provider,
                                      model="fake-model", max_tokens=512))
    return plugin, store, gov


def _reviewing_intent(store, *, track="relationship",
                      worth_telling="yes"):
    created = store.create_intent(
        track=track, origin="conversation",
        question="用户的论文实验为什么对不上", why_now="用户连续提到",
        proposal={"question": "用户的论文实验为什么对不上",
                  "track": track, "worth_telling": worth_telling,
                  "initial_belief": "预处理问题",
                  "stop_condition": "两处证据"},
        now=BASE)
    intent_id = created["intent_id"]
    store.set_intent_status(intent_id, "approved", now=BASE)
    store.claim_next_intent(now=BASE)
    for i in range(2):
        store.record_evidence(intent_id, source_id="feeds:zhihu_search",
                              title=f"文章{i}", url=f"https://e/{i}",
                              excerpt="摘录", source_kind="external",
                              now=BASE)
    store.set_intent_status(intent_id, "reviewing", now=BASE)
    return intent_id


class TestSharePushPath:
    def test_full_share_pushes_with_template_and_metadata(self, tmp_path):
        provider = FakeProvider([_REFLECTION, _SHARE_YES])
        plugin, store, gov = _plugin(tmp_path, provider)
        intent_id = _reviewing_intent(store)
        result = asyncio.run(plugin.review_cycle(BASE))
        assert result == CYCLE_SHARED
        bus = plugin._ctx.bus
        assert len(bus.published) == 1
        msg = bus.published[0]
        # 探索主体性三句式模板；不含任务化措辞
        assert "我刚才在继续想" in msg.content
        assert "我原本以为" in msg.content
        assert "值得告诉你" in msg.content
        assert "主动分享任务" not in msg.content
        # metadata 五键
        assert msg.metadata["programmatic"] is True
        assert msg.metadata["source_kind"] == SHARE_SOURCE_KIND
        assert msg.metadata["intent_id"] == intent_id
        assert msg.metadata["exploration_track"] == "relationship"
        assert msg.metadata["share_reason"]
        # 决策照记 + 独立日计数 + 共账本推进
        decisions = store.list_share_decisions(intent_id)
        assert decisions[0]["share"] == 1
        assert decisions[0]["audience"] == "user"
        assert gov.pushes_today(BASE) == 1  # 全局账本推进
        assert gov.cooldown_active(BASE) is True  # 冷却已记账
        today = time.strftime("%Y-%m-%d", time.localtime(BASE))
        assert plugin._share_counts[today] == 1  # 独立日计数

    def test_share_template_constant_contract(self):
        assert "主动分享任务" not in SHARE_TEMPLATE
        assert "{topic}" in SHARE_TEMPLATE
        assert "{initial_belief}" in SHARE_TEMPLATE
        assert "{observed}" in SHARE_TEMPLATE


class TestForcedBackground:
    def test_low_confidence_forced_background(self, tmp_path):
        provider = FakeProvider([_REFLECTION, _SHARE_LOW])
        plugin, store, gov = _plugin(tmp_path, provider)
        intent_id = _reviewing_intent(store)
        result = asyncio.run(plugin.review_cycle(BASE))
        assert result == CYCLE_REFLECTED
        assert plugin._ctx.bus.published == []  # 零推送
        decision = store.list_share_decisions(intent_id)[0]
        assert decision["share"] == 0  # 强制后台照记
        assert "低置信度" in decision["reason"]
        assert decision["timeliness"] == "later"
        assert gov.pushes_today(BASE) == 0  # 共账本零推进

    def test_random_interest_tier_forced_background(self, tmp_path):
        # independent + worth_telling=no → low_interest_random 档
        provider = FakeProvider([_REFLECTION, _SHARE_YES])
        plugin, store, _gov = _plugin(tmp_path, provider)
        intent_id = _reviewing_intent(store, track="independent",
                                      worth_telling="no")
        result = asyncio.run(plugin.review_cycle(BASE))
        assert result == CYCLE_REFLECTED
        assert plugin._ctx.bus.published == []
        decision = store.list_share_decisions(intent_id)[0]
        assert decision["share"] == 0
        assert "纯随机兴趣" in decision["reason"]

    def test_relationship_low_worth_is_not_random_tier(self, tmp_path):
        # relationship + worth_telling=no → 过往主题档（非纯随机），
        # 高置信分享允许推送
        provider = FakeProvider([_REFLECTION, _SHARE_YES])
        plugin, store, _gov = _plugin(tmp_path, provider)
        _reviewing_intent(store, track="relationship",
                          worth_telling="no")
        result = asyncio.run(plugin.review_cycle(BASE))
        assert result == CYCLE_SHARED

    def test_unfinished_exploration_background(self, tmp_path):
        block = _REFLECTION.replace("next_action: remember_fact",
                                    "next_action: continue_or_observe")
        provider = FakeProvider([block, _SHARE_YES])
        plugin, store, _gov = _plugin(tmp_path, provider)
        intent_id = _reviewing_intent(store)
        result = asyncio.run(plugin.review_cycle(BASE))
        assert result == CYCLE_REFLECTED
        assert plugin._ctx.bus.published == []
        decision = store.list_share_decisions(intent_id)[0]
        assert decision["share"] == 0
        assert "未完成探索" in decision["reason"]

    def test_parse_failure_records_background(self, tmp_path):
        provider = FakeProvider([_REFLECTION, "模型入戏说了一堆"])
        plugin, store, gov = _plugin(tmp_path, provider)
        intent_id = _reviewing_intent(store)
        result = asyncio.run(plugin.review_cycle(BASE))
        assert result == CYCLE_REFLECTED
        assert plugin._ctx.bus.published == []
        decision = store.list_share_decisions(intent_id)[0]
        assert decision["share"] == 0
        assert "解析失败" in decision["reason"]
        assert gov.pushes_today(BASE) == 0


class TestGovernanceWiring:
    def test_exploration_daily_cap_independent(self, tmp_path):
        # daily_cap=1：第 1 次推送成功，第 2 个完成意图被独立上限拒
        # （全局账本只推进成功推送的那 1 次）
        provider = FakeProvider([
            _REFLECTION, _SHARE_YES,          # 意图一：推送
            _REFLECTION, _SHARE_YES])         # 意图二：独立日上限拒
        plugin, store, gov = _plugin(tmp_path, provider, daily_cap=1)
        first = _reviewing_intent(store, track="relationship",
                                  worth_telling="yes")
        assert asyncio.run(plugin.review_cycle(BASE)) == CYCLE_SHARED
        # 第二个意图：不同问题（避免幂等）、同样 completed 资格
        second = store.create_intent(
            track="relationship", origin="conversation",
            question="用户的实验环境配置问题", why_now="用户提到换机器",
            proposal={"track": "relationship", "worth_telling": "yes"},
            now=BASE)
        store.set_intent_status(second["intent_id"], "approved", now=BASE)
        store.claim_next_intent(now=BASE)
        for i in range(2):
            store.record_evidence(second["intent_id"],
                                  source_id="feeds:zhihu_search",
                                  title=f"配置文{i}",
                                  url=f"https://c/{i}", excerpt="摘录",
                                  source_kind="external", now=BASE)
        store.set_intent_status(second["intent_id"], "reviewing", now=BASE)
        result = asyncio.run(plugin.review_cycle(BASE))
        assert result == CYCLE_REFLECTED  # 第二次不开口
        bus = plugin._ctx.bus
        assert len(bus.published) == 1  # 只推送了第一次
        assert bus.published[0].metadata["intent_id"] == first
        decision = store.list_share_decisions(second["intent_id"])[0]
        assert decision["share"] == 1  # 决策为分享
        assert decision["timeliness"] == "later"  # 被闸改 later
        assert "探索日上限" in decision["reason"]
        assert gov.pushes_today(BASE) == 1  # 共账本只推进成功推送
        assert store.get_intent(first)["status"] == "completed"

    def test_global_cooldown_gate(self, tmp_path):
        provider = FakeProvider([_REFLECTION, _SHARE_YES])
        gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                                  clock=lambda: BASE)
        gov.mark_pushed(BASE - 60)  # 一分钟前刚有主动推送（冷却中）
        plugin, store, _gov = _plugin(tmp_path, provider, governance=gov)
        intent_id = _reviewing_intent(store)
        result = asyncio.run(plugin.review_cycle(BASE))
        assert result == CYCLE_REFLECTED
        assert plugin._ctx.bus.published == []
        decision = store.list_share_decisions(intent_id)[0]
        assert decision["share"] == 1
        assert "全局冷却" in decision["reason"]

    def test_passive_mode_all_background(self, tmp_path):
        provider = FakeProvider([_REFLECTION, _SHARE_YES])
        plugin, store, _gov = _plugin(tmp_path, provider,
                                      share_mode="passive")
        intent_id = _reviewing_intent(store)
        result = asyncio.run(plugin.review_cycle(BASE))
        assert result == CYCLE_REFLECTED
        assert plugin._ctx.bus.published == []  # 全部后台记录
        decision = store.list_share_decisions(intent_id)[0]
        assert decision["share"] == 1  # 决策如实照记
        assert "passive" in decision["reason"]

    def test_quiet_window_gates_whole_cycle(self, tmp_path):
        store = ExplorationStore(tmp_path / "exploration.db")
        plugin = ExplorationPlugin(
            store=store, service=FakeService(),
            governance=ProactiveGovernance(targets=[TARGET],
                                           clock=lambda: BASE),
            clock=lambda: BASE, quiet_hours="23:00-08:00",
            query_history=QueryHistory(tmp_path / "h.json"))
        plugin.initialize(SimpleNamespace(bus=FakeBus(),
                                          provider=FakeProvider([]),
                                          model="m", max_tokens=512))
        _reviewing_intent(store)
        assert asyncio.run(plugin.review_cycle(NIGHT)) == CYCLE_QUIET
        assert plugin._ctx.bus.published == []

    def test_priority_tier_derivation(self, tmp_path):
        plugin, _store, _gov = _plugin(tmp_path, FakeProvider([]))
        tier = plugin._priority_tier
        assert tier({"track": "relationship",
                     "worth_telling": "yes"}) == "user_current_concern"
        assert tier({"track": "relationship",
                     "worth_telling": "no"}) == \
            "past_contradiction_recurring"
        assert tier({"track": "independent",
                     "worth_telling": "yes"}) == "isla_long_term_interest"
        assert tier({"track": "independent",
                     "worth_telling": "no"}) == "low_interest_random"
        assert tier({}) == "low_interest_random"  # 缺省保守归随机档


class TestAssemblyModeWiring:
    def _build(self, tmp_path, monkeypatch, extra=None):
        from conftest import ensure_event_loop
        ensure_event_loop()
        cfg = tmp_path / "config.json"
        data = {"provider": "qwen", "model": "qwen-max", "api_key": "k",
                "db_path": str(tmp_path / "isla.db"),
                "schedule_targets": [TARGET],
                "schedule_db_path": str(tmp_path / "schedules.db"),
                "exploration_enabled": True}
        data.update(extra or {})
        cfg.write_text(json.dumps(data, ensure_ascii=False),
                       encoding="utf-8")
        import main as main_module
        monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
        loop, bus = main_module.build_agent(str(cfg))
        return loop, bus

    def test_share_mode_wired_to_plugin(self, tmp_path, monkeypatch):
        loop, bus = self._build(tmp_path, monkeypatch,
                                {"exploration_share_mode": "passive"})
        plugin = next(p for p in loop._plugins.plugins
                      if p.name == "exploration")
        assert plugin._share_mode == "passive"
        loop.stop()
        bus.stop()

    def test_share_mode_default_active(self, tmp_path, monkeypatch):
        loop, bus = self._build(tmp_path, monkeypatch)
        plugin = next(p for p in loop._plugins.plugins
                      if p.name == "exploration")
        assert plugin._share_mode == "active"
        loop.stop()
        bus.stop()
