"""night29-scenarios：主动表达轮全链场景硬门（FakeProvider+假时钟全离
线）。

场景逐条（PLAN-subjective-expression §6 验收锚）：撞心事才开口/无心
事沉默/心事在先的开口措辞/禁总结体重试/无钩子分享合法/反应记录为
注入主材料/反应 fail-closed 沉默/反应 TTL 复用/情绪累加与读时衰减/
回应归因 ε 排除/乘数三档与滞回/负信号硬闸凌驾（压制期零内容推送）/
scheduler 豁免/影子模式行为零变化（对照）/决策日志全闸位可推演/既
有 wake 语义零回归抽样/探索分享不受心事闸但受乘数；加可推演链路
demo（进池→心事筛选→反应记录→情绪增量→pace 档位→决策日志行→
开口的全链审计断言）。
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.affect import (
    INCREMENT_CONCERN_HIT_URGE,
    INCREMENT_POOL_ARRIVAL_URGE,
    AdaptivePace,
    AffectStore,
)
from agent.concern import ConcernStack
from agent.eventmail import EventMailStore
from agent.exploration import ExplorationStore
from agent.plugins.base import PluginContext
from agent.plugins.builtin.exploration_plugin import (
    CYCLE_REFLECTED,
    CYCLE_SHARED,
    ExplorationPlugin,
)
from agent.plugins.builtin.wake_plugin import WakePlugin
from agent.proactive_governance import ProactiveGovernance
from agent.wake import WakeState

TARGET = "qqbot:c2c:owner"
BASE = time.mktime(time.strptime("2026-09-30 12:00:00", "%Y-%m-%d %H:%M:%S"))
OLD = BASE - 25 * 3600
HOUR = 3600.0
MIN = 60.0

CLEAN_DRAFT = "我最近一直在想推荐算法。刚刷到一条相关的，跟我想的不太一样。"
SUMMARY_DRAFT = "这篇文章介绍了推荐算法的最新进展。"
GOOD_REACTION = ("<entry_reaction>\n"
                 "noticed: yes\n"
                 "noticed_why: 它正面撞上了我在想的算法透明度问题\n"
                 "stance: 我觉得它的说法太乐观了\n"
                 "doubt: 它没给出任何数据来源\n"
                 "memory_link: none\n"
                 "related_memory_ids: \n"
                 "continue_thinking: yes\n"
                 "expression_motive: self_reaction\n</entry_reaction>")


class V2Provider:
    """反应调用（entry_reaction 契约）与生成稿调用分流。"""
    streams_deltas = False

    def __init__(self, reaction_blocks=(), drafts=()) -> None:
        self.reaction_blocks = list(reaction_blocks)
        self.drafts = list(drafts)
        self.calls = []

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   **kwargs):
        prompt = messages[-1]["content"]
        self.calls.append(prompt)
        if "entry_reaction" in prompt:
            content = (self.reaction_blocks.pop(0)
                       if self.reaction_blocks else GOOD_REACTION)
        else:
            content = self.drafts.pop(0) if self.drafts else CLEAN_DRAFT
        return SimpleNamespace(tool_calls=None, content=content)


class FakeBus:
    def __init__(self) -> None:
        self.inbound: list = []

    async def publish_inbound(self, msg) -> None:
        self.inbound.append(msg)

    def stop(self) -> None:
        pass


def _concern_readend(keywords=("推荐算法",)):
    return lambda: ConcernStack(
        interests_readend=lambda: list(keywords), half_life_hours=72.0)


def _wake(tmp_path, *, provider=None, concerns=("推荐算法",),
          affect_store=None, pace_readend=None, affect_enabled=True,
          expression_v2_enabled=True, daily_cap=0, keywords=None,
          recall_readend=None, items=3, governance_override=None):
    mail = EventMailStore(tmp_path / "eventmail.db")
    mail_ids: list[str] = []
    for i in range(items):
        receipt = mail.submit_content(
            "weekly", f"b{i}",
            [{"title": f"推荐算法的新文章{i}",
              "url": f"https://example.com/{i}", "summary": "摘要"}],
            now=OLD)
        mail_ids.extend(receipt["mail_ids"])
    state = WakeState(tmp_path / "wake.db")
    gov = governance_override or ProactiveGovernance(
        targets=[TARGET], cooldown_seconds=3600, clock=lambda: BASE)
    plugin = WakePlugin(
        targets=[TARGET], governance=gov, wake_state=state, eventmail=mail,
        clock=lambda: BASE, daily_cap=daily_cap, keywords=keywords,
        expression_v2_enabled=expression_v2_enabled,
        concern_readend=_concern_readend(concerns) if concerns else None,
        recall_readend=recall_readend,
        affect_store=affect_store, affect_enabled=affect_enabled,
        pace_readend=pace_readend)
    plugin.initialize(PluginContext(
        bus=FakeBus(), provider=provider or V2Provider(),
        model="fake-model", max_tokens=512))
    plugin._fixture_mail_ids = mail_ids
    return plugin, gov, mail, state


# ── 心事驱动第一原则 ─────────────────────────────────────────────

class TestConcernFirstPrinciple:
    def test_share_only_on_concern_hit(self, tmp_path):
        plugin, _gov, _mail, state = _wake(tmp_path)
        assert asyncio.run(plugin.tick(BASE)) == 1
        assert state.last_attempt()["outcome"] == "shared"

    def test_no_concern_hit_still_shares(self, tmp_path):
        """P0（subjectivity-audit-fix）：ConcernStack 不再是发送前硬闸
        ——旧「撞心事才开口」契约删除；无候选命中仍进入 reaction（兼
        容形态直通生成）并照常表达，日志 candidate_not_selected 分型。"""
        plugin, _gov, _mail, state = _wake(tmp_path, concerns=("量子计算",))
        assert asyncio.run(plugin.tick(BASE)) == 1
        assert len(plugin._ctx.bus.inbound) == 1
        assert state.last_attempt()["outcome"] == "shared"
        assert plugin._ctx.bus.inbound[0].metadata["concern_ref"] == ""

    def test_opening_leads_with_concern_first_person(self, tmp_path):
        """表达面机械 proxy：首句第一人称+含心事文本+无任务书措辞。"""
        draft = "我最近一直在想推荐算法的问题。刚刷到一条相关的说法，我有点存疑。"
        provider = V2Provider(drafts=[draft])
        plugin, _gov, _mail, _state = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 1
        msg = plugin._ctx.bus.inbound[0]
        assert msg.content == draft
        assert msg.content.startswith("我")  # 首句第一人称
        assert "推荐算法" in msg.content  # 含心事文本
        assert "主动分享任务" not in msg.content  # 非任务书
        # 生成 prompt 同样钉住心事在先与纪律行
        assert "我最近一直在想" in provider.calls[-1]
        assert "这篇文章介绍了" in provider.calls[-1]

    def test_summary_style_retry_then_publish(self, tmp_path):
        provider = V2Provider(drafts=[SUMMARY_DRAFT, CLEAN_DRAFT])
        plugin, _gov, _mail, state = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 1
        assert len(provider.calls) == 2  # 确定性重试一次
        assert "上一稿不合格" in provider.calls[1]
        msg = plugin._ctx.bus.inbound[0]
        assert msg.metadata["summary_style_retry"] is True
        assert state.last_attempt()["outcome"] == "shared"

    def test_share_without_memory_hooks_legal(self, tmp_path):
        """无钩子分享合法：recall 缺省 → 硬纪律入 prompt，照常开口。"""
        provider = V2Provider()
        plugin, _gov, _mail, state = _wake(tmp_path, provider=provider,
                                           recall_readend=None)
        assert asyncio.run(plugin.tick(BASE)) == 1
        # 兼容形态（store 缺省=反应阶段未激活）：仅生成稿一次调用，
        # 无钩子硬纪律入注入
        assert "宁可没有关联" in provider.calls[0]
        assert state.last_attempt()["outcome"] == "shared"


# ── 反应记录（先遇见后分享） ─────────────────────────────────────

class TestReactionStage:
    def test_reaction_is_main_material(self, tmp_path):
        provider = V2Provider(reaction_blocks=[GOOD_REACTION])
        plugin, _gov, _mail, _state, store = _wake_with_store(
            tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 1
        draft_prompt = provider.calls[-1]
        assert "撞上了我在想的算法透明度问题" in draft_prompt  # 主材料
        assert "太乐观" in draft_prompt
        msg = plugin._ctx.bus.inbound[0]
        assert msg.metadata["reaction_ref"].startswith("reaction_")
        # P1：推送落账延迟到 delivered 回执（入队零落账）
        assert len(store.list_pushes()) == 0
        asyncio.run(plugin._on_delivery_receipt(
            msg.metadata["expression_id"], "delivered"))
        assert len(store.list_pushes()) == 1

    def test_reaction_fail_closed_silence(self, tmp_path):
        provider = V2Provider(reaction_blocks=["没有结构块的胡话"])
        plugin, _gov, _mail, state, store = _wake_with_store(
            tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 0
        assert plugin._ctx.bus.inbound == []
        assert state.last_attempt()["outcome"] == "model_skip"
        assert len(provider.calls) == 1  # 不进生成稿回合

    def test_reaction_ttl_reuse(self, tmp_path):
        provider = V2Provider()
        plugin, _gov, _mail, _state, store = _wake_with_store(
            tmp_path, provider=provider)
        for mid in plugin._fixture_mail_ids:
            store.save_reaction(mail_id=mid, noticed_why="缓存", stance="缓",
                                doubt="存", memory_hooks=[],
                                share_worthy=True, now=BASE - 2 * HOUR)
        assert asyncio.run(plugin.tick(BASE)) == 1
        assert [c for c in provider.calls
                if "entry_reaction" in c] == []  # TTL 内零重生成


def _wake_with_store(tmp_path, *, provider=None):
    store = AffectStore(tmp_path / "affect.db")
    plugin, gov, mail, state = _wake(tmp_path, provider=provider,
                                     affect_store=store)
    return plugin, gov, mail, state, store


# ── 情绪 / 归因 / 控制器 ─────────────────────────────────────────

class TestEmotionAndPace:
    def test_emotion_accumulate_and_decay(self, tmp_path):
        store = AffectStore(tmp_path / "affect.db")
        store.record_emotion("urge", 0.5, now=BASE - 24 * HOUR)
        store.record_emotion("urge", 0.5, now=BASE)
        assert store.current_emotion("urge", BASE) == pytest.approx(0.75)
        assert store.current_emotion("attachment", BASE) == 0.0  # 维度独立

    def test_reply_attribution_epsilon_exclusion(self, tmp_path):
        store = AffectStore(tmp_path / "affect.db")
        store.record_push(source="wake", now=BASE)
        # 注入回声（+30s < ε=60s）不算回应；真实回应（+10min）算
        events = [{"ts": BASE + 30, "text": "（注入回声）"},
                  {"ts": BASE + 10 * MIN, "text": "这个有意思"}]
        result = store.measure_responsiveness(
            lambda s, e: events, now=BASE + 2 * HOUR, window_hours=24)
        assert result["replied_pushes"] == 1

    def test_three_tiers_and_hysteresis(self, tmp_path):
        pace = AdaptivePace(affect_store=None, user_events_readend=None,
                            affect_enabled=False, clock=lambda: BASE)
        assert pace.target_tier(0.7, False) == "high"
        assert pace.target_tier(0.4, False) == "neutral"
        assert pace.target_tier(0.1, False) == "low"
        # 升 2 降 1：neutral→high 首点不切；neutral→low 单点即降
        assert pace._apply_hysteresis("high") == "neutral"
        assert pace._apply_hysteresis("low") == "low"

    def test_negative_signal_hard_gate_zero_push_in_suppression(
            self, tmp_path):
        """「别推了」→ 硬闸凌驾：active 态压制期乘数 0.2，当日额度即
        满 → 零内容推送（硬闸凌驾一切控制器）。"""
        store = AffectStore(tmp_path / "affect.db")
        pace = AdaptivePace(
            affect_store=store,
            user_events_readend=lambda s, e: [
                {"ts": BASE - 30 * MIN, "text": "别推了，烦"}],
            reply_window_hours=24, shadow=False, affect_enabled=True,
            log_path=tmp_path / "affect.jsonl", clock=lambda: BASE)
        store.record_push(source="wake", now=BASE - HOUR)  # 晨间推送（归因锚）
        plugin, gov, _mail, state = _wake(
            tmp_path / "d1", affect_store=store, pace_readend=pace,
            daily_cap=5)
        plugin._push_counts[time.strftime(
            "%Y-%m-%d", time.localtime(BASE))] = 1  # 当日已推 1 条
        assert asyncio.run(plugin.tick(BASE)) == 0
        assert plugin._ctx.bus.inbound == []  # 压制期零内容推送
        # cap 门在 attempt 开始之前（与静音窗同位）——无 attempt 记录
        assert state.last_attempt() is None
        assert pace.current["tier"] == "hard"
        assert pace.effective_cap(5, source="wake", now=BASE) == 1  # ceil(5×0.2)

    def test_scheduler_exemption_from_multiplier(self, tmp_path):
        """豁免铁律：乘数不进 governance——全局冷却/全局上限语义原
        样（scheduler 共账面不受 pace 影响）。"""
        store = AffectStore(tmp_path / "affect.db")
        pace = AdaptivePace(
            affect_store=store, user_events_readend=lambda s, e: [],
            shadow=False, affect_enabled=True,
            log_path=tmp_path / "affect.jsonl", clock=lambda: BASE)
        gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                                  daily_cap=5, clock=lambda: BASE)
        plugin, gov2, _mail, _state = _wake(
            tmp_path / "e1", affect_store=store, pace_readend=pace,
            daily_cap=0, governance_override=gov)
        assert gov2 is gov
        pace.evaluate(now=BASE)
        pace.evaluate(now=BASE + MIN)
        # 全局面零触：即便 pace high 档，governance 记账语义原样
        gov.mark_pushed(BASE)
        assert gov.pushes_today(BASE) == 1
        assert gov.cooldown_active(BASE + 60) is True
        assert gov.daily_cap == 5

    def test_shadow_mode_behavior_identical(self, tmp_path):
        """影子模式行为零变化（对照断言）：同一初始态，shadow 与无
        pace 的 wake 行为逐位一致（即便度量已到 high 档）。"""
        store = AffectStore(tmp_path / "affect.db")
        for i in range(10):  # 十次历史推送（归因锚）
            store.record_push(source="wake", now=BASE - HOUR + i * MIN)
        pace = AdaptivePace(
            affect_store=store, user_events_readend=lambda s, e: [
                {"ts": BASE - 30 * MIN, "text": f"回应{i}"}
                for i in range(10)],  # 推送后的真实回应（ε 外）
            shadow=True, affect_enabled=True,
            log_path=tmp_path / "affect.jsonl", clock=lambda: BASE)
        plugin, _gov, _mail, state = _wake(
            tmp_path / "f1", affect_store=store, pace_readend=pace,
            daily_cap=1)
        assert asyncio.run(plugin.tick(BASE)) == 1  # 影子照常开口
        assert state.last_attempt()["outcome"] == "shared"
        plugin._push_counts[time.strftime(
            "%Y-%m-%d", time.localtime(BASE))] = 1
        assert asyncio.run(plugin.tick(BASE + 5 * MIN)) == 0  # base cap=1 兜底
        # 影子内全量计算照跑（档位推进但行为零变化）
        pace.evaluate(now=BASE)
        pace.evaluate(now=BASE + MIN)
        assert pace.current["tier"] == "high"
        assert pace.effective_cap(1, source="wake",
                                  now=BASE + 2 * MIN) == 1  # base 原值

    def test_existing_wake_semantics_sample(self, tmp_path):
        """既有语义零回归抽样：池阈值先于心事闸；反回音 serendipity
        位不因 v2 改变。"""
        plugin, _gov, _mail, state = _wake(
            tmp_path / "g1", concerns=("量子计算",), keywords=["量子计算"],
            items=2)  # 2×0.3 兴趣 ≈0.44 < 1.0 池阈值
        assert asyncio.run(plugin.tick(BASE)) == 0
        assert state.last_attempt()["outcome"] == "pool_insufficient"


# ── 决策日志可推演 + 全链 demo ───────────────────────────────────

class TestDecisionLogReplayability:
    def test_full_chain_demo_audit(self, tmp_path):
        """可推演链路 demo：一条内容从进池→心事筛选→反应记录→情绪
        增量→pace 档位→决策日志行→开口的全链审计断言。"""
        store = AffectStore(tmp_path / "affect.db")
        log = tmp_path / "affect.jsonl"
        pace = AdaptivePace(
            affect_store=store, user_events_readend=lambda s, e: [],
            shadow=True, affect_enabled=True, log_path=log,
            clock=lambda: BASE)
        provider = V2Provider(reaction_blocks=[GOOD_REACTION])
        plugin, gov, _mail, state = _wake(
            tmp_path / "h1", provider=provider, affect_store=store,
            pace_readend=pace, daily_cap=5)
        assert asyncio.run(plugin.tick(BASE)) == 1
        msg = plugin._ctx.bus.inbound[0]
        shared_mid = msg.metadata["job_id"][len("wake:"):]

        # ① 情绪增量两笔（池到货 + 撞心事）
        rows = store._conn.execute(
            "SELECT kind, delta FROM emotion_events ORDER BY event_id"
        ).fetchall()
        assert [r["delta"] for r in rows] == pytest.approx(
            [INCREMENT_POOL_ARRIVAL_URGE, INCREMENT_CONCERN_HIT_URGE])
        # ② 反应记录落库（可审计：concern_ref 溯源）
        reaction = store.get_reaction(shared_mid)
        assert reaction is not None
        assert reaction["concern_ref"] == "interest_keyword:推荐算法"
        # ③ 推送落账（P1：延迟到 delivered 回执）
        assert store.list_pushes() == []
        asyncio.run(plugin._on_delivery_receipt(
            msg.metadata["expression_id"], "delivered"))
        assert [p["source"] for p in store.list_pushes()] == ["wake"]
        # ④ wake attempt 终态
        assert state.last_attempt()["outcome"] == "shared"
        # ⑤ 决策日志行：全闸位 + 开口结果
        rows = [json.loads(line) for line in
                log.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1
        row = rows[0]
        assert row["source"] == "wake" and row["outcome"] == "shared"
        gates = row["gates"]
        # P2（PLAN-subjectivity-final-loop）新增 expression_path 位：
        # 决策日志可还原本拍走的表达路径（本测=v2 模板路径）
        assert set(gates) == {"quiet", "throttle", "pool", "concern",
                              "reaction", "emotion_urge", "pace_tier",
                              "multiplier", "expression_path"}
        assert gates["pool"] == "ok" and gates["concern"] == "hit"
        assert gates["reaction"] in ("generated", "cache_yes")
        assert gates["expression_path"] == "v2"
        assert gates["emotion_urge"] > 0
        assert gates["pace_tier"] == "neutral"  # 零回应中性档
        assert gates["multiplier"] == 1.0

    def test_silence_also_replayable(self, tmp_path):
        """沉默可推演（P0 分型后）：reaction 判没注意到 → outcome=
        reaction_noticed_no（旧 no_concern 一刀切删除；无候选命中不
        再沉默，见 TestConcernFirstPrinciple）。"""
        store = AffectStore(tmp_path / "affect.db")
        log = tmp_path / "affect.jsonl"
        pace = AdaptivePace(
            affect_store=store, user_events_readend=lambda s, e: [],
            shadow=True, affect_enabled=True, log_path=log,
            clock=lambda: BASE)
        not_noticed = GOOD_REACTION.replace(
            "noticed: yes", "noticed: no").replace(
            "expression_motive: self_reaction", "expression_motive: none")
        provider = V2Provider(reaction_blocks=[not_noticed] * 3)
        plugin, _gov, _mail, state = _wake(
            tmp_path / "i1", concerns=("量子计算",), affect_store=store,
            pace_readend=pace, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 0
        rows = [json.loads(line) for line in
                log.read_text(encoding="utf-8").splitlines()]
        assert rows[-1]["outcome"] == "reaction_noticed_no"
        assert rows[-1]["gates"]["concern"] == "candidate_not_selected"
        assert rows[-1]["gates"]["reaction"] == "not_noticed"  # 沉默可推演


# ── 探索分享（天然心事源，不受闸但受乘数） ────────────────────────

_PROPOSAL = {"track": "relationship", "worth_telling": "yes",
             "initial_belief": "预处理问题", "stop_condition": "两处证据"}
_QUERY = ("<exploration_query>\nquery: 论文实验失败常见原因\n"
          "reason: 用户反复提到\n</exploration_query>")
_REFLECTION = ("<exploration_reflection>\ninitial_belief: 我原来以为只是脚本问题\n"
               "observed: 多数案例指向数据预处理\n"
               "trust_assessment: 中等\nbelief_change: 判断改变：不只是脚本\n"
               "remaining_uncertainty: 样本仍少\nnext_action: remember_fact\n"
               "result_kind: world_knowledge\nmemory_candidate: 论文实验问题\n"
               "persona_candidate: \nshare_suggestion: \n</exploration_reflection>")
_SHARE_YES = ("<exploration_share>\nshare: yes\naudience: user\n"
              "timeliness: now\n"
              "motivation: practical_relevance\n"
              "relation_strength: weak\n"
              "opening_angle: 我想到一个可能\nconfidence: high\n"
              "</exploration_share>")


class _FakeService:
    def __init__(self, ok=True):
        self.ok = ok

    def execute_intent_search(self, query, limit=None):
        return {"ok": self.ok, "entries": [], "errors": []}


class _ExplorationBus:
    def __init__(self):
        self.published = []

    async def publish_inbound(self, msg):
        self.published.append(msg)

    def stop(self):
        pass


def _exploration(tmp_path, replies, *, pace_readend=None, share_counts=0):
    store = ExplorationStore(tmp_path / "exploration.db")
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                              clock=lambda: BASE)
    plugin = ExplorationPlugin(
        store=store, service=_FakeService(True), governance=gov,
        clock=lambda: BASE, loop_interval_s=60, daily_cap=2,
        pace_readend=pace_readend)
    plugin.initialize(PluginContext(
        bus=_ExplorationBus(), provider=V2Provider(reaction_blocks=[],
                                                   drafts=list(replies)),
        model="fake-model", max_tokens=512))
    plugin._share_counts[time.strftime(
        "%Y-%m-%d", time.localtime(BASE))] = share_counts
    return plugin, store, gov


def _reviewing_intent(store):
    created = store.create_intent(
        track="relationship", origin="conversation",
        question="用户的论文实验为什么对不上", why_now="用户连续提到",
        proposal=_PROPOSAL, now=BASE)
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


class TestExplorationShare:
    def test_expiration_free_share_not_gated_by_concern(self, tmp_path):
        """探索分享天然以意图（=心事）为源：无任何匹配心事也开口
        （不受心事闸）；决策日志 gates.concern=intent_source。"""
        log = tmp_path / "affect.jsonl"
        pace = AdaptivePace(
            affect_store=None, user_events_readend=lambda s, e: [],
            shadow=True, affect_enabled=True, log_path=log,
            clock=lambda: BASE)
        plugin, store, _gov = _exploration(
            tmp_path / "j1", [_REFLECTION, _SHARE_YES],
            pace_readend=pace)
        _reviewing_intent(store)
        assert asyncio.run(plugin.review_cycle(BASE)) == CYCLE_SHARED
        assert len(plugin._ctx.bus.published) == 1
        rows = [json.loads(line) for line in
                log.read_text(encoding="utf-8").splitlines()]
        row = rows[-1]
        assert row["source"] == "exploration" and row["outcome"] == "shared"
        assert row["gates"]["concern"] == "intent_source"

    def test_exploration_share_subject_to_multiplier(self, tmp_path):
        """探索分享受乘数：active 态 low 档（smoothed<0.3 → ×0.5）把
        独立日上限 2 压到 1，当日额度已用 1 → gated（影子态则照
        分享）。"""
        store = AffectStore(tmp_path / "k1" / "affect.db")
        for _ in range(3):
            store.record_push(source="wake", now=BASE - HOUR)  # 无回应
        active_pace = AdaptivePace(
            affect_store=store, user_events_readend=lambda s, e: [],
            shadow=False, affect_enabled=True,
            log_path=tmp_path / "k1" / "affect.jsonl", clock=lambda: BASE)
        plugin, estore, _gov = _exploration(
            tmp_path / "k1", [_REFLECTION, _SHARE_YES],
            pace_readend=active_pace, share_counts=1)
        _reviewing_intent(estore)
        assert active_pace.effective_cap(2, source="exploration",
                                         now=BASE) == 1  # ceil(2×0.5)
        assert asyncio.run(plugin.review_cycle(BASE)) == CYCLE_REFLECTED
        assert plugin._ctx.bus.published == []  # gated 零推送
        decision = estore.list_share_decisions()
        assert decision and decision[-1]["share"] == 1  # 决策照记（gated）

        shadow_pace = AdaptivePace(
            affect_store=store, user_events_readend=lambda s, e: [],
            shadow=True, affect_enabled=True,
            log_path=tmp_path / "k2" / "affect.jsonl", clock=lambda: BASE)
        plugin2, estore2, _g2 = _exploration(
            tmp_path / "k2", [_REFLECTION, _SHARE_YES],
            pace_readend=shadow_pace, share_counts=1)
        _reviewing_intent(estore2)
        assert asyncio.run(plugin2.review_cycle(BASE)) == CYCLE_SHARED
        assert len(plugin2._ctx.bus.published) == 1  # 影子不改行为
