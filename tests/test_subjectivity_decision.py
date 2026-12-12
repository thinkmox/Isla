"""主体性决策链集成套件（PLAN-subjectivity-state 反应→admission→表
达决策→表达→回应；FakeProvider/FakeBus 全离线）。

必须覆盖场景落位：
- ①无记忆关联正常生成消息（memory_link=none 自然表达照发）；
- ②有候选记忆但选择 none 时不注入记忆（recall 在场但 reaction 选
  none → 表达 prompt 无记忆、used_memory_ids 空）；
- ③memory_callback 无真实 ID 被拒绝（探索分享强制后台）；
- ④independent 探索不改写共同经历（自然表达无「我们之前提到」，
  旧模板仅回退）；
- ⑤noticed=no 不创建状态；
- ⑨发送失败（质量拒绝/生成异常）不标记已表达。
另覆盖：wake/exploration 双侧状态 admission 与 mark_expressed、复盘
同一念头去重更新、人格候选沉淀与升级四条件、回应记录接线。

链路语义说明：night28 契约=只有 completed 意图有积极分享资格，
deferred 一律后台——故分享路径用 remember_fact（completed）复盘；
admission 路径用 continue_or_observe（deferred）复盘。两条面各自纯
测，互不耦合。
"""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from agent.affect import AffectStore
from agent.exploration import (
    REFLECTION_SYSTEM,
    SHARE_DECISION_SYSTEM,
    ExplorationStore,
    persona_upgrade_verdict,
)
from agent.plugins.base import PluginContext
from agent.plugins.builtin.exploration_plugin import (
    CYCLE_REFLECTED,
    CYCLE_SHARED,
    ExplorationPlugin,
)
from agent.plugins.builtin.wake_plugin import WakePlugin
from agent.proactive_governance import ProactiveGovernance
from agent.self_expression import NATURAL_EXPRESSION_SYSTEM
from agent.self_state import SelfStateStore
from agent.concern import ConcernStack
from agent.eventmail import EventMailStore
from agent.wake import WakeState

TARGET = "qqbot:c2c:owner"
BASE = time.mktime(time.strptime("2026-10-11 12:00:00",
                                 "%Y-%m-%d %H:%M:%S"))
OLD = BASE - 25 * 3600
HOUR = 3600.0

REACTION_NONE_LINK = ("<entry_reaction>\n"
                      "noticed: yes\n"
                      "noticed_why: 看到个说法想了一下\n"
                      "stance: 我觉得这个结论下早了\n"
                      "doubt: 样本量不明\n"
                      "memory_link: none\n"
                      "related_memory_ids: \n"
                      "continue_thinking: yes\n"
                      "expression_motive: self_reaction\n"
                      "</entry_reaction>")
REACTION_NOT_NOTICED = ("<entry_reaction>\n"
                        "noticed: no\n"
                        "noticed_why: 没有特别原因\n"
                        "stance: \n"
                        "doubt: \n"
                        "memory_link: none\n"
                        "related_memory_ids: \n"
                        "continue_thinking: no\n"
                        "expression_motive: none\n"
                        "</entry_reaction>")
REACTION_WEAK_LINK = ("<entry_reaction>\n"
                      "noticed: yes\n"
                      "noticed_why: 想起之前聊过的算法焦虑\n"
                      "stance: 这说法和当时的感受对得上\n"
                      "doubt: \n"
                      "memory_link: weak\n"
                      "related_memory_ids: mem_real_1\n"
                      "continue_thinking: yes\n"
                      "expression_motive: memory_callback\n"
                      "</entry_reaction>")
NATURAL_CLEAN = "刚看到一个结论下得太急了，样本都不给，先观望。"
NATURAL_DIRTY = "我们之前提到的那个算法又出事了，你说是不是。"


class FakeProvider:
    """按 system 分流：反应块 / 复盘 / 分享决策 / 自然表达稿。"""
    streams_deltas = False

    def __init__(self, reaction_blocks=(), reflections=(), shares=(),
                 drafts=()) -> None:
        self.reaction_blocks = list(reaction_blocks)
        self.reflections = list(reflections)
        self.shares = list(shares)
        self.drafts = list(drafts)
        self.calls = []

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   **kwargs):
        prompt = messages[-1]["content"]
        self.calls.append({"prompt": prompt, "system": system})
        if system == NATURAL_EXPRESSION_SYSTEM:
            content = self.drafts.pop(0) if self.drafts else NATURAL_CLEAN
        elif system and "复盘器" in str(system):
            content = (self.reflections.pop(0) if self.reflections else "")
        elif system and "分享决策器" in str(system):
            content = self.shares.pop(0) if self.shares else ""
        else:
            content = (self.reaction_blocks.pop(0) if self.reaction_blocks
                       else REACTION_NONE_LINK)
        return SimpleNamespace(tool_calls=None, content=content)


class FakeBus:
    def __init__(self) -> None:
        self.inbound: list = []

    async def publish_inbound(self, msg) -> None:
        self.inbound.append(msg)

    def stop(self) -> None:
        pass


def _item(title, summary="摘要"):
    return {"title": title, "url": f"https://example.com/{title}",
            "summary": summary}


def _wake(tmp_path, *, provider=None, recall_readend=None,
          natural=True, user_events_readend=None, daily_cap=0):
    mail = EventMailStore(tmp_path / "eventmail.db")
    mail_ids: list[str] = []
    for i in range(3):
        receipt = mail.submit_content("weekly", f"b{i}",
                                      [_item(f"推荐算法的新文章{i}")],
                                      now=OLD)
        mail_ids.extend(receipt["mail_ids"])
    affect = AffectStore(tmp_path / "affect.db")
    states = SelfStateStore(tmp_path / "exploration.db")
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                              clock=lambda: BASE)
    plugin = WakePlugin(
        targets=[TARGET], governance=gov, wake_state=WakeState(
            tmp_path / "wake.db"),
        eventmail=mail, clock=lambda: BASE, daily_cap=daily_cap,
        expression_v2_enabled=True,
        concern_readend=lambda: ConcernStack(
            interests_readend=lambda: ["推荐算法"], half_life_hours=72.0),
        recall_readend=recall_readend,
        affect_store=affect, reaction_ttl_hours=72, affect_enabled=True,
        self_state_store=states, natural_expression_enabled=natural,
        user_events_readend=user_events_readend,
        expression_log_path=tmp_path / "expr.jsonl")
    plugin.initialize(PluginContext(
        bus=FakeBus(), provider=provider or FakeProvider(),
        model="fake-model", max_tokens=512))
    plugin._fixture_mail_ids = mail_ids
    return plugin, affect, states


# ── wake 侧：admission 与表达决策 ────────────────────────────────

class TestWakeAdmissionAndExpression:
    def test_reaction_admits_state_and_natural_share_marks_expressed(
            self, tmp_path):
        """①无记忆关联（memory_link=none）照常生成消息并发布；admission
        建状态 relation=none；P1 投递语义：入队后状态不是 expressed
        （必须覆盖⑦），delivered 回执才 mark_expressed + 治理记账。"""
        provider = FakeProvider(reaction_blocks=[REACTION_NONE_LINK],
                                drafts=[NATURAL_CLEAN])
        plugin, affect, states = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 1
        msg = plugin._ctx.bus.inbound[0]
        assert msg.content == NATURAL_CLEAN
        assert msg.metadata["expression_path"] == "natural"
        assert msg.metadata["final_expression"] is True  # P1 直投定稿
        assert msg.metadata["used_memory_ids"] == []
        assert msg.metadata["expression_id"].startswith("wake:mail_")
        assert msg.metadata["source_kind"] == "wake"
        assert len(states.list_states()) == 1
        state = states.list_states()[0]
        assert state["origin"] == "feed"
        assert state["relation_strength"] == "none"
        assert state["related_memory_ids"] == []
        # 必须⑦：入队后状态不是 expressed（queued 生命周期）
        assert state["status"] == "simmering"
        assert state["last_expressed_at"] is None
        ledger_row = plugin.ledger.get(msg.metadata["expression_id"])
        assert ledger_row["status"] == "queued"
        assert ledger_row["state_id"] == state["state_id"]
        # 必须⑩：delivered 回执后才结算（expressed + 治理计数）
        asyncio.run(plugin._on_delivery_receipt(
            msg.metadata["expression_id"], "delivered"))
        state = states.list_states()[0]
        assert state["status"] == "expressed"
        assert state["last_expressed_at"] is not None
        assert plugin.governance.last_push_at == BASE
        assert [p for p in affect.list_pushes(source="wake")]

    def test_not_noticed_creates_no_state(self, tmp_path):
        """必须覆盖⑤：noticed=no 不创建 self_state（反应照记可审计）。"""
        provider = FakeProvider(reaction_blocks=[REACTION_NOT_NOTICED] * 3)
        plugin, affect, states = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 0
        assert plugin._ctx.bus.inbound == []
        assert states.list_states() == []  # 零状态
        saved = [affect.get_reaction(mid)
                 for mid in plugin._fixture_mail_ids]
        assert [r for r in saved if r is not None]  # 反应照记

    def test_motive_none_keeps_thinking_with_state(self, tmp_path):
        """motive=none → 不进入主动分享，但状态已建（keep thinking 语义
        ——念头留在后台）。"""
        motive_none = REACTION_NONE_LINK.replace(
            "expression_motive: self_reaction", "expression_motive: none")
        provider = FakeProvider(reaction_blocks=[motive_none] * 3)
        plugin, _affect, states = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 0
        assert plugin._ctx.bus.inbound == []
        assert len(states.list_states()) >= 1  # 状态在，沉默
        assert all(s["status"] == "simmering" for s in states.list_states())

    def test_recall_chosen_none_not_injected_into_expression(self,
                                                             tmp_path):
        """必须覆盖②：有候选记忆但 reaction 选 none → 表达 prompt 不
        注入记忆、used_memory_ids 空、状态不带记忆 ID。"""
        provider = FakeProvider(reaction_blocks=[REACTION_NONE_LINK],
                                drafts=[NATURAL_CLEAN])
        plugin, _affect, states = _wake(
            tmp_path, provider=provider,
            recall_readend=lambda q: "用户之前聊过被算法困住的经历")
        asyncio.run(plugin.tick(BASE))
        natural_calls = [c for c in provider.calls
                         if c["system"] == NATURAL_EXPRESSION_SYSTEM]
        assert natural_calls, "自然表达回合存在"
        assert "被算法困住的经历" not in natural_calls[0]["prompt"]
        msg = plugin._ctx.bus.inbound[0]
        assert msg.metadata["used_memory_ids"] == []
        assert states.list_states()[0]["related_memory_ids"] == []

    def test_weak_link_carries_real_ids(self, tmp_path):
        """memory_link=weak + 真实 ID：记忆进状态与表达溯源。"""
        provider = FakeProvider(reaction_blocks=[REACTION_WEAK_LINK],
                                drafts=[NATURAL_CLEAN])
        plugin, affect, states = _wake(
            tmp_path, provider=provider,
            recall_readend=lambda q: "相关回忆文本")
        assert asyncio.run(plugin.tick(BASE)) == 1
        state = states.list_states()[0]
        assert state["relation_strength"] == "weak"
        assert state["related_memory_ids"] == ["mem_real_1"]
        assert plugin._ctx.bus.inbound[0].metadata["used_memory_ids"] == \
            ["mem_real_1"]

    def test_quality_rejection_silences_without_marking(self, tmp_path):
        """必须覆盖⑨：质量检查在改写一次后仍拒绝 → 不发送，状态不标记已表达
        （last_expressed_at 空）。"""
        provider = FakeProvider(
            reaction_blocks=[REACTION_NONE_LINK, REACTION_NOT_NOTICED, REACTION_NOT_NOTICED],
            drafts=[NATURAL_DIRTY, NATURAL_DIRTY])  # 首稿与改写稿均违规
        plugin, _affect, states = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 0
        assert plugin._ctx.bus.inbound == []
        natural_calls = [c for c in provider.calls
                         if c["system"] == NATURAL_EXPRESSION_SYSTEM]
        assert len(natural_calls) == 2  # 首稿 + 针对性改写 1 次
        state = states.list_states()[0]
        assert state["last_expressed_at"] is None
        assert state["status"] == "simmering"

    def test_generation_failure_not_marked(self, tmp_path):
        """生成异常（provider 抛错）→ tick 异常路径，状态不标记。"""
        class BoomProvider(FakeProvider):
            async def chat(self, **kwargs):
                if kwargs.get("system") == NATURAL_EXPRESSION_SYSTEM:
                    raise RuntimeError("provider down")
                return await super().chat(**kwargs)
        provider = BoomProvider(reaction_blocks=[REACTION_NONE_LINK])
        plugin, _affect, states = _wake(tmp_path, provider=provider)
        with pytest.raises(RuntimeError):
            asyncio.run(plugin.tick(BASE))
        assert states.list_states()[0]["last_expressed_at"] is None

    def test_response_recording_reactivates_expressed(self, tmp_path):
        """表达后用户真实回应 → expressed→active（state reinforcement
        接线经 tick 回应记录钩子；daily_cap=1 隔离第二拍不再分享）。
        P1：先经 delivered 回执结算为 expressed，回应钩子才有判定对象。"""
        provider = FakeProvider(reaction_blocks=[REACTION_NONE_LINK],
                                drafts=[NATURAL_CLEAN])
        plugin, _affect, states = _wake(
            tmp_path, provider=provider,
            user_events_readend=lambda s, e: [
                {"ts": BASE + 5 * 60, "text": "有点意思"}],
            daily_cap=1)
        assert asyncio.run(plugin.tick(BASE)) == 1
        assert states.list_states()[0]["status"] == "simmering"  # 入队未投递
        asyncio.run(plugin._on_delivery_receipt(
            plugin._ctx.bus.inbound[0].metadata["expression_id"],
            "delivered"))
        assert states.list_states()[0]["status"] == "expressed"
        # 下一拍：回应记录钩子消费（日上限 1 已结算 → 拍内只做回应判定）
        assert asyncio.run(plugin.tick(BASE + 10 * 60)) == 0
        state = states.list_states()[0]
        assert state["status"] == "active"
        assert state["metadata"]["response_recorded_at"]


# ── P0：候选注意源不再硬闸（audit 修复契约） ─────────────────────

class TestNoConcernHardGate:
    def test_reaction_runs_without_concern_hit(self, tmp_path):
        """必须①：新模式无 ConcernStack 命中仍进入 reaction——反应回
        合照常发生（noticed=yes 建状态），与候选命中与否无关。"""
        provider = FakeProvider(reaction_blocks=[REACTION_NONE_LINK],
                                drafts=[NATURAL_CLEAN])
        plugin, _affect, states = _wake(tmp_path, provider=provider)
        plugin._concern_readend = lambda: ConcernStack(
            interests_readend=lambda: ["量子计算"],  # 与条目无交集
            half_life_hours=72.0)
        assert asyncio.run(plugin.tick(BASE)) == 1
        reaction_calls = [c for c in provider.calls
                          if "entry_reaction" in (c["prompt"] or "")]
        assert reaction_calls, "无候选命中仍进入反应回合"
        # 无候选命中：注入面无候选行（不硬造上下文），反应照常进行
        assert "此刻心里可能相关的一个念头" not in reaction_calls[0]["prompt"]
        assert len(states.list_states()) == 1  # noticed=yes 照建状态
        msg = plugin._ctx.bus.inbound[0]
        assert msg.metadata["concern_ref"] == ""  # 零硬造关联
        asyncio.run(plugin._on_delivery_receipt(
            msg.metadata["expression_id"], "delivered"))
        assert states.list_states()[0]["status"] == "expressed"

    def test_memory_callback_without_ids_rejected(self, tmp_path):
        """必须⑥（wake 面）：memory_callback 无真实记忆 ID → 机械拒绝
        （沉默不发送，状态保留后台）。"""
        callback_no_ids = REACTION_WEAK_LINK.replace(
            "memory_link: weak", "memory_link: none").replace(
            "related_memory_ids: mem_real_1", "related_memory_ids: ")
        provider = FakeProvider(
            reaction_blocks=[callback_no_ids, REACTION_NOT_NOTICED, REACTION_NOT_NOTICED])
        plugin, _affect, states = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 0
        assert plugin._ctx.bus.inbound == []
        assert len(states.list_states()) == 1  # noticed=yes 状态在
        natural_calls = [c for c in provider.calls
                         if c["system"] == NATURAL_EXPRESSION_SYSTEM]
        assert natural_calls == []  # 生成回合未发生（先行机械拒绝）

    def test_motive_none_silence_records_revisit_shadow(self, tmp_path):
        """P2 重访 shadow：沉默周期里 active/simmering 高能量念头进
        候选、只记录 shadow decision（零发送零新状态）。"""
        motive_none = REACTION_NONE_LINK.replace(
            "expression_motive: self_reaction", "expression_motive: none")
        provider = FakeProvider(
            reaction_blocks=[motive_none, REACTION_NOT_NOTICED, REACTION_NOT_NOTICED])
        plugin, _affect, states = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 0
        assert plugin._ctx.bus.inbound == []
        rows = [json.loads(line) for line in
                (tmp_path / "expr.jsonl").read_text(
                    encoding="utf-8").splitlines()]
        shadows = [r for r in rows if r.get("type") == "revisit_shadow"]
        assert len(shadows) == 1
        assert shadows[0]["state_id"] == states.list_states()[0]["state_id"]
        assert shadows[0]["would_express"] is True  # 能量达门槛的候选
        assert len(states.list_states()) == 1  # 重访不创建重复状态


# ── 探索侧：memory_callback 校验与复盘 admission ────────────────

_PROPOSAL = {"track": "relationship", "worth_telling": "yes",
             "initial_belief": "预处理问题", "stop_condition": "两处证据"}


def _reflection(next_action="remember_fact",
                persona_candidate=""):
    return ("<exploration_reflection>\n"
            "initial_belief: 我原来以为只是脚本问题\n"
            "observed: 多数案例指向数据预处理\n"
            "trust_assessment: 中等\n"
            "belief_change: 判断改变：不只是脚本\n"
            "remaining_uncertainty: 样本仍少\n"
            f"next_action: {next_action}\n"
            "result_kind: world_knowledge\n"
            "memory_candidate: 论文实验多与预处理相关\n"
            f"persona_candidate: {persona_candidate}\n"
            "share_suggestion: \n"
            "</exploration_reflection>")


_SHARE_CALLBACK_NO_IDS = ("<exploration_share>\nshare: yes\naudience: user\n"
                          "timeliness: now\nmotivation: memory_callback\n"
                          "relation_strength: strong\n"
                          "opening_angle: 从之前聊到的说起\n"
                          "confidence: high\n</exploration_share>")
_SHARE_PLAIN = ("<exploration_share>\nshare: yes\naudience: user\n"
                "timeliness: now\nmotivation: self_reaction\n"
                "relation_strength: none\n"
                "opening_angle: 从判断本身说起\n"
                "confidence: high\n</exploration_share>")


class _FakeService:
    def execute_intent_search(self, query, limit=None):
        return {"ok": True, "entries": [], "errors": []}


class _Bus:
    def __init__(self):
        self.published = []

    async def publish_inbound(self, msg):
        self.published.append(msg)

    def stop(self):
        pass


def _exploration(tmp_path, reflections, shares, drafts=(), *, natural=True):
    store = ExplorationStore(tmp_path / "exploration.db")
    states = SelfStateStore(tmp_path / "exploration.db")
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                              clock=lambda: BASE)
    plugin = ExplorationPlugin(
        store=store, service=_FakeService(), governance=gov,
        clock=lambda: BASE, loop_interval_s=60, daily_cap=2,
        self_state_store=states, natural_expression_enabled=natural,
        expression_log_path=tmp_path / "expr.jsonl")
    plugin.initialize(PluginContext(
        bus=_Bus(), provider=FakeProvider(reflections=list(reflections),
                                          shares=list(shares),
                                          drafts=list(drafts)),
        model="fake-model", max_tokens=512))
    return plugin, store, states


def _reviewing_intent(store, *, question="用户的论文实验为什么对不上",
                      memory_ids=None):
    created = store.create_intent(
        track="relationship", origin="conversation", question=question,
        why_now="用户连续提到", proposal=_PROPOSAL,
        related_memory_ids=memory_ids or [], now=BASE)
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


class TestExplorationShareDecision:
    def test_memory_callback_without_ids_forced_background(self, tmp_path):
        """必须覆盖③：memory_callback 没有真实 ID → 拒绝（强制后台，
        零推送；决策照记 motivation/relation_strength 审计列）。"""
        plugin, store, _states = _exploration(
            tmp_path, [_reflection()], [_SHARE_CALLBACK_NO_IDS])
        intent_id = _reviewing_intent(store)  # 无 related_memory_ids
        assert asyncio.run(plugin.review_cycle(BASE)) == CYCLE_REFLECTED
        assert plugin._ctx.bus.published == []
        decision = store.list_share_decisions(intent_id)[0]
        assert decision["share"] == 0
        assert "memory_callback" in decision["reason"]
        assert decision["motivation"] == "memory_callback"
        assert decision["relation_strength"] == "strong"

    def test_relation_none_is_legal_share(self, tmp_path):
        """relation_strength=none 合法：无关联也能分享（不为满足理由
        寻找用户记忆）。"""
        plugin, store, _states = _exploration(
            tmp_path, [_reflection()], [_SHARE_PLAIN])
        intent_id = _reviewing_intent(store)
        assert asyncio.run(plugin.review_cycle(BASE)) == CYCLE_SHARED
        assert len(plugin._ctx.bus.published) == 1
        decision = store.list_share_decisions(intent_id)[0]
        assert decision["share"] == 1
        assert decision["relation_strength"] == "none"

    def test_natural_expression_with_template_fallback(self, tmp_path):
        """必须覆盖④：无关联表达不被改写成共同经历（自然表达默认路径
        产出 NATURAL_CLEAN）；生成异常回退旧模板（旧模板只作回退）。"""
        plugin, store, _states = _exploration(
            tmp_path, [_reflection()], [_SHARE_PLAIN])
        _reviewing_intent(store)
        assert asyncio.run(plugin.review_cycle(BASE)) == CYCLE_SHARED
        msg = plugin._ctx.bus.published[0]
        assert msg.content == NATURAL_CLEAN
        assert msg.metadata["expression_path"] == "natural"
        assert msg.metadata["final_expression"] is True  # P1 直投定稿
        assert "我们之前提到" not in msg.content
        # 回退：自然表达生成异常 → 旧模板兜底（P2 四路径分型：
        # template_fallback，不再与兼容模板共用 template）
        import dataclasses
        plugin2, store2, _s2 = _exploration(tmp_path / "b", [_reflection()],
                                            shares=[])

        class BoomNatural(FakeProvider):
            async def chat(self, **kwargs):
                if kwargs.get("system") == NATURAL_EXPRESSION_SYSTEM:
                    raise RuntimeError("generator down")
                return await super().chat(**kwargs)
        boom = BoomNatural(reaction_blocks=[], reflections=[_reflection()],
                           shares=[_SHARE_PLAIN])
        plugin2._ctx = dataclasses.replace(plugin2._ctx, provider=boom)
        _reviewing_intent(store2)
        assert asyncio.run(plugin2.review_cycle(BASE)) == CYCLE_SHARED
        msg2 = plugin2._ctx.bus.published[0]
        assert "我刚才在继续想" in msg2.content  # 旧模板回退
        assert msg2.metadata["expression_path"] == "template_fallback"

    def test_template_path_when_natural_off(self, tmp_path):
        """natural_expression_enabled=False → 现状模板路径逐位同旧
        （P2 分型：compat_template；不带 final_expression——旧
        programmatic 语义）。"""
        plugin, store, _states = _exploration(
            tmp_path, [_reflection()], [_SHARE_PLAIN], natural=False)
        _reviewing_intent(store)
        assert asyncio.run(plugin.review_cycle(BASE)) == CYCLE_SHARED
        msg = plugin._ctx.bus.published[0]
        assert "我刚才在继续想" in msg.content
        assert msg.metadata["expression_path"] == "compat_template"
        assert "final_expression" not in msg.metadata

    def test_quality_rejection_background_and_not_marked(self, tmp_path):
        """质量拒绝（改写后仍不合格）→ 不发送落后台；已建状态不被标记已表达。"""
        plugin, store, states = _exploration(
            tmp_path, [_reflection()], [_SHARE_PLAIN],
            drafts=[NATURAL_DIRTY, NATURAL_DIRTY])
        intent_id = _reviewing_intent(store)
        assert asyncio.run(plugin.review_cycle(BASE)) == CYCLE_REFLECTED
        assert plugin._ctx.bus.published == []
        decision = store.list_share_decisions(intent_id)[0]
        assert "质量拒绝" in decision["reason"]
        # 状态未被标记表达（remember_fact 不建状态；零状态恒未标记）
        assert all(s["last_expressed_at"] is None
                   for s in states.list_states())


class TestReflectionAdmission:
    def test_deferred_reflection_admits_state(self, tmp_path):
        """复盘 admission：未完成念头（continue_or_observe + 判断变化/
        仍然未知）建状态 origin=reflection source_ref=intent_id。"""
        plugin, store, states = _exploration(
            tmp_path, [_reflection("continue_or_observe")], [])
        intent_id = _reviewing_intent(store)
        asyncio.run(plugin.review_cycle(BASE))
        state = next(s for s in states.list_states()
                     if s["source_ref"] == intent_id)
        assert state["origin"] == "reflection"
        assert state["status"] == "simmering"
        assert "不只是脚本" in (state["stance"] or "")
        assert "样本仍少" in (state["unresolved_question"] or "")

    def test_same_question_reflection_updates_not_duplicates(self,
                                                             tmp_path):
        """同一问题再次复盘 → 更新同一状态（不无限重复建行）。"""
        plugin, store, states = _exploration(
            tmp_path, [_reflection("continue_or_observe"),
                       _reflection("continue_or_observe")], [])
        intent_id = _reviewing_intent(store)
        asyncio.run(plugin.review_cycle(BASE))
        # 同一意图再走一轮复盘（reviewing 态可重复完成）
        store.set_intent_status(intent_id, "deferred", now=BASE)
        store.set_intent_status(intent_id, "approved", now=BASE + HOUR)
        store.claim_next_intent(now=BASE + HOUR)
        store.set_intent_status(intent_id, "reviewing", now=BASE + HOUR)
        asyncio.run(plugin.review_cycle(BASE + HOUR))
        reflection_states = [s for s in states.list_states()
                             if s["origin"] == "reflection"]
        assert len(reflection_states) == 1  # 去重：更新而非重复
        assert reflection_states[0]["energy"] > 0

    def test_completed_fact_reflection_no_state(self, tmp_path):
        """纯事实（remember_fact/completed）→ 只进世界知识不建状态。"""
        plugin, store, states = _exploration(tmp_path, [_reflection()], [])
        _reviewing_intent(store)
        asyncio.run(plugin.review_cycle(BASE))
        assert states.list_states() == []


# ── 阶段 4：人格候选沉淀（证据链 + 升级四条件） ─────────────────

class TestPersonaDeposit:
    def test_candidate_deposit_with_evidence_chain(self, tmp_path):
        """沉淀机制：四条件达标候选（finalize 已闸的形态）经 deposit
        落库并携带 metadata 证据链；proposed 起点（零自动晋升零 VEDA
        写入）。四条件闸在 v1 恒 False（night28：reappeared_after 无
        观察窗），故本测直调 deposit 单元——review_cycle 接线见
        _deposit_persona_candidate 调用点。"""
        plugin, store, states = _exploration(tmp_path, [_reflection()], [])
        intent_id = _reviewing_intent(store)
        asyncio.run(plugin.review_cycle(BASE))  # 完成复盘（候选闸拦下）
        assert store.list_persona_candidates() == []  # 四条件未满足零沉淀
        finalized = {"persona_candidate": {"content": "我对方法论的怀疑反复出现",
                                           "conditions": {"met": True}}}
        plugin._deposit_persona_candidate(store.get_intent(intent_id),
                                          finalized, "state_x", BASE)
        candidates = store.list_persona_candidates()
        assert len(candidates) == 1
        meta = json.loads(candidates[0]["metadata_json"])
        assert meta["candidate_type"] == "recurring_attention"
        assert meta["supporting_state_ids"] == ["state_x"]
        assert candidates[0]["status"] == "proposed"
        # 溯源链路：候选 → 意图 → 证据可回查
        trace = store.trace_persona_candidate(candidates[0]["candidate_id"])
        assert trace["intent"]["intent_id"] == intent_id
        assert len(trace["evidence"]) == 2

    def test_upgrade_verdict_four_conditions(self, tmp_path):
        """升级四条件纯函数：≥2 独立状态 + 跨 ≥24h 两窗口 + 无反例 +
        非情绪高峰；任一不满足/时间锚损坏 → 不升级。"""
        ok = persona_upgrade_verdict(
            distinct_state_count=2, first_seen_at="2026-10-09T12:00:00",
            last_verified_at="2026-10-11T12:00:00", conflict_count=0,
            max_energy=1.0, now=BASE)
        assert ok["met"] is True and all(ok["conditions"].values())
        single = persona_upgrade_verdict(
            distinct_state_count=1, first_seen_at="2026-10-09T12:00:00",
            last_verified_at="2026-10-11T12:00:00", conflict_count=0,
            max_energy=1.0, now=BASE)
        assert single["met"] is False
        conflicted = persona_upgrade_verdict(
            distinct_state_count=2, first_seen_at="2026-10-09T12:00:00",
            last_verified_at="2026-10-11T12:00:00", conflict_count=1,
            max_energy=1.0, now=BASE)
        assert conflicted["met"] is False
        peak = persona_upgrade_verdict(
            distinct_state_count=2, first_seen_at="2026-10-09T12:00:00",
            last_verified_at="2026-10-11T12:00:00", conflict_count=0,
            max_energy=2.0, now=BASE)
        assert peak["met"] is False
        narrow = persona_upgrade_verdict(
            distinct_state_count=2, first_seen_at="2026-10-11T11:00:00",
            last_verified_at="2026-10-11T12:00:00", conflict_count=0,
            max_energy=1.0, now=BASE)
        assert narrow["met"] is False
        broken = persona_upgrade_verdict(
            distinct_state_count=2, first_seen_at="乱码",
            last_verified_at="2026-10-11T12:00:00", conflict_count=0,
            max_energy=1.0, now=BASE)
        assert broken["met"] is False

    def test_reinforce_promotes_to_supported(self, tmp_path):
        """reinforce：证据链达标（两状态两窗口无反例非高峰）→
        supported（候选区推进；零 VEDA 写入）。"""
        plugin, store, states = _exploration(tmp_path, [_reflection()], [])
        intent_id = _reviewing_intent(store)
        asyncio.run(plugin.review_cycle(BASE))  # 意图 completed + 有复盘
        created = store.create_persona_candidate(
            content="反复出现的怀疑", intent_id=intent_id,
            metadata={"supporting_state_ids": ["state_a"]}, now=BASE)
        cid = created["candidate_id"]
        # 首现锚回退 48h（构成两个时间窗口）
        store._conn.execute(
            "UPDATE persona_candidates SET first_seen_at=? WHERE"
            " candidate_id=?",
            (time.strftime("%Y-%m-%dT%H:%M:%S",
                           time.localtime(BASE - 48 * HOUR)), cid))
        store._conn.commit()
        out = store.reinforce_persona_candidate(
            cid, supporting_state_ids=["state_a", "state_b"], now=BASE)
        assert out["verdict"]["met"] is True
        assert out["status"] == "supported"
        assert json.loads(out["metadata_json"])["support_count"] >= 2
