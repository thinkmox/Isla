"""night28-scenarios：主体性探索闭环组合场景套件（§8 十五场景逐条 +
可追溯链路 demo；FakeProvider/FakeBus/FakeService+假时钟全离线）。

场景对号（PLAN-subjective-exploration §8）：
 01 对话未知问题→意图          02 无明确问题不强行搜
 03 双轨正确区分               04 搜索失败不改人格
 05 搜索结果只作证据不写 SELF  06 复盘记录初始判断与变化
 07 可暂缓可放弃               08 完成不值得分享保持后台
 09 积极分享遵守静音窗/冷却/日上限  10 system 分享不伪装用户对话
 11 外部文章不写成 Isla 特质   12 重启后未完成探索恢复
 13 重复搜索/分享不重复建意图  14 候选可溯源
 15 撤销探索后候选隔离         demo why→question→search→evidence→
                                reflection→share_decision→candidate
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

from agent.consolidation import build_consolidation_prompt
from agent.exploration import (
    ExplorationStore,
    finalize_reflection,
    parse_reflection,
)
from agent.plugins.builtin.exploration_plugin import (
    CYCLE_NO_DUE,
    CYCLE_QUERY_UNAVAILABLE,
    CYCLE_QUIET,
    CYCLE_REFLECTED,
    CYCLE_REVIEWING,
    CYCLE_SHARED,
    ExplorationPlugin,
)
from agent.proactive_governance import ProactiveGovernance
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
        self.calls.append({"messages": [dict(m) for m in messages],
                           "system": system})
        content = self.replies.pop(0) if self.replies else ""
        return SimpleNamespace(tool_calls=None, content=content)


class FakeBus:
    def __init__(self) -> None:
        self.published: list = []

    async def publish_inbound(self, msg) -> None:
        self.published.append(msg)


class FakeService:
    def __init__(self, results=None) -> None:
        self.results = list(results or [])
        self.queries: list[str] = []

    def execute_intent_search(self, query, limit=5):
        self.queries.append(query)
        return self.results.pop(0) if self.results else {
            "ok": False, "entries": [], "errors": ["fail"]}


def _entry(i, query="词"):
    return {"source": "feeds:zhihu_search", "mode": "search",
            "title": f"文章{i}", "url": f"https://e/{i}",
            "content_excerpt": f"摘录{i}", "query": query, "stats": {},
            "top_comments": [], "fetched_at": "t"}


_PROPOSAL_REL = (
    "<exploration_proposal>\nhas_intent: yes\n"
    "question: 用户的论文实验为什么对不上\n"
    "why_now: 用户今天第二次提到实验数据对不上\n"
    "track: relationship\ninitial_belief: 预处理脚本的问题\n"
    "stop_condition: 找到两处能解释卡点的证据\nworth_telling: yes\n"
    "</exploration_proposal>")

_PROPOSAL_IND = _PROPOSAL_REL.replace(
    "question: 用户的论文实验为什么对不上\n", "question: 推荐算法的时长权重\n"
).replace("track: relationship", "track: independent").replace(
    "worth_telling: yes", "worth_telling: no")

_NO_INTENT = ("<exploration_proposal>\nhas_intent: no\n"
              "</exploration_proposal>")

_QUERY = ("<exploration_query>\nquery: 论文实验数据对不上 原因\n"
          "reason: 直接对准问题\n</exploration_query>")

_REFLECTION = (
    "<exploration_reflection>\n"
    "initial_belief: 我原来以为只是脚本问题\n"
    "observed: 两篇帖子都提到数据版本不一致的坑\n"
    "trust_assessment: 技术社区帖较可信\n"
    "belief_change: 判断改变：可能是数据版本问题\n"
    "remaining_uncertainty: 具体是哪个版本\n"
    "next_action: remember_fact\nresult_kind: world_knowledge\n"
    "memory_candidate: 数据版本不一致会导致实验结果对不上\n"
    "persona_candidate: \nshare_suggestion: share\n"
    "</exploration_reflection>")

_SHARE_YES = ("<exploration_share>\nshare: yes\naudience: user\n"
              "timeliness: now\nmotivation: practical_relevance\n"
              "relation_strength: weak\n"
              "opening_angle: 从之前聊到的实验说起\nconfidence: high\n"
              "</exploration_share>")

_SHARE_NO = _SHARE_YES.replace("share: yes", "share: no")

# 直建意图走分享路径时的档位锚（relationship+值得说=非随机档）
_REL_PROPOSAL = {"track": "relationship", "worth_telling": "yes",
                 "initial_belief": "预处理问题",
                 "stop_condition": "两处证据"}


def _turn(history=None):
    from agent.plugins.base import TurnHandle
    return TurnHandle(
        msg=SimpleNamespace(content="用户消息", sender="user"),
        session_key="s", channel="cli", history=list(history or []),
        seqs=[], ctx={})


def _plugin(tmp_path, replies, *, service=None, daily_cap=2,
            quiet_hours="", share_mode="active", governance=None,
            search_min_interval_minutes=0):  # 场景默认关节流（节流语义
    # 有专属单测；场景套件专注 §8 原十五场景）
    store = ExplorationStore(tmp_path / "exploration.db")
    gov = governance or ProactiveGovernance(
        targets=[TARGET], cooldown_seconds=3600, clock=lambda: BASE)
    plugin = ExplorationPlugin(
        store=store, service=service or FakeService(), governance=gov,
        clock=lambda: BASE, loop_interval_s=60,
        memory_reader=lambda: "记忆：用户在写论文",
        self_reader=lambda: "## 我的兴趣与关注\n- 推荐系统：好奇",
        query_history=QueryHistory(tmp_path / "history.json"),
        daily_cap=daily_cap, quiet_hours=quiet_hours,
        share_mode=share_mode, min_evidence=2,
        search_min_interval_minutes=search_min_interval_minutes)
    plugin.initialize(SimpleNamespace(bus=FakeBus(), provider=FakeProvider(
        replies), model="fake-model", max_tokens=512))
    return plugin, store, gov


# ── 01 对话未知问题 → 意图 ───────────────────────────────────────

def test_scenario_01_unknown_question_creates_intent(tmp_path):
    plugin, store, _gov = _plugin(tmp_path, [_PROPOSAL_REL])
    turn = _turn(history=[
        {"role": "user", "content": "我论文实验数据老对不上，不知道为啥"}])
    asyncio.run(plugin.before_turn(turn))
    intents = store.list_intents()
    assert len(intents) == 1
    assert intents[0]["status"] == "approved"
    assert intents[0]["proposal"]["why_now"] == \
        "用户今天第二次提到实验数据对不上"  # 为什么想了解已溯源


# ── 02 无明确问题不强行搜 ────────────────────────────────────────

def test_scenario_02_no_question_no_search(tmp_path):
    service = FakeService()
    plugin, store, _gov = _plugin(tmp_path, [_NO_INTENT], service=service)
    asyncio.run(plugin.before_turn(_turn()))
    assert store.list_intents() == []
    assert asyncio.run(plugin.wake_cycle(BASE)) == CYCLE_NO_DUE
    assert service.queries == []  # 零搜索零查询词


# ── 03 双轨正确区分 ──────────────────────────────────────────────

def test_scenario_03_dual_track_distinction(tmp_path):
    plugin, store, _gov = _plugin(tmp_path, [_PROPOSAL_REL])
    asyncio.run(plugin.before_turn(_turn()))
    # 关系轨与自有轨由提案 track 决定并落意图
    assert store.list_intents()[0]["track"] == "relationship"
    plugin2, store2, _gov2 = _plugin(tmp_path / "b", [_PROPOSAL_IND])
    asyncio.run(plugin2.before_turn(_turn()))
    assert store2.list_intents()[0]["track"] == "independent"
    # 独立轨关闭门：配置关 → independent 提案丢弃，关系轨不受影响
    plugin3, store3, _gov3 = _plugin(tmp_path / "c", [_PROPOSAL_IND])
    plugin3._independent_enabled = False
    asyncio.run(plugin3.before_turn(_turn()))
    assert store3.list_intents() == []


# ── 04 搜索失败不改人格 ──────────────────────────────────────────

def test_scenario_04_search_failure_no_persona_change(tmp_path):
    plugin, store, _gov = _plugin(tmp_path, [_QUERY],
                                  service=FakeService())  # 恒失败
    created = store.create_intent(
        track="relationship", origin="conversation",
        question="用户的论文实验为什么对不上", why_now="连续提到",
        now=BASE)
    store.set_intent_status(created["intent_id"], "approved", now=BASE)
    result = asyncio.run(plugin.wake_cycle(BASE))
    assert result == "search_failed"
    # 人格面零变化：零复盘零候选零分享零推送
    assert store.latest_reflection() is None
    assert store.list_persona_candidates() == []
    assert store.list_share_decisions() == []
    assert plugin._ctx.bus.published == []
    assert store.get_intent(created["intent_id"])["status"] == "approved"


# ── 05 搜索结果只作证据不写 SELF ─────────────────────────────────

def test_scenario_05_evidence_never_self(tmp_path):
    service = FakeService(results=[{"ok": True, "entries": [_entry(1)],
                                    "errors": []}])
    plugin, store, _gov = _plugin(tmp_path, [_QUERY], service=service)
    created = store.create_intent(
        track="independent", origin="self_reflection",
        question="推荐算法的时长权重", why_now="反复好奇", now=BASE)
    store.set_intent_status(created["intent_id"], "approved", now=BASE)
    asyncio.run(plugin.wake_cycle(BASE))
    evidence = store.list_evidence(created["intent_id"])
    assert len(evidence) == 1
    assert evidence[0]["source_kind"] == "external"  # 只作证据
    # 探索面零 SELF 写入路径（晋升器不存在的运行时旁证+源断言）
    source = (Path("agent/exploration.py").read_text(encoding="utf-8"))
    assert "apply_draft" not in source and "ProfileStore" not in source


# ── 06 复盘记录初始判断与变化 ────────────────────────────────────

def test_scenario_06_reflection_records_belief_change(tmp_path):
    service = FakeService(results=[{"ok": True, "entries": [_entry(1),
                                                            _entry(2)],
                                    "errors": []}])
    plugin, store, _gov = _plugin(
        tmp_path, [_QUERY, _REFLECTION, _SHARE_NO], service=service)
    created = store.create_intent(
        track="independent", origin="self_reflection",
        question="推荐算法的时长权重", why_now="反复好奇", now=BASE)
    store.set_intent_status(created["intent_id"], "approved", now=BASE)
    asyncio.run(plugin.wake_cycle(BASE))
    asyncio.run(plugin.review_cycle(BASE))
    reflection = store.get_reflection(created["intent_id"])
    assert reflection["initial_belief"] == "我原来以为只是脚本问题"
    assert reflection["belief_change"].startswith("判断改变")


# ── 07 可暂缓可放弃 ──────────────────────────────────────────────

def test_scenario_07_defer_and_abandon(tmp_path):
    service = FakeService(results=[{"ok": True, "entries": [_entry(1),
                                                            _entry(2)],
                                    "errors": []}])
    block = _REFLECTION.replace("next_action: remember_fact",
                                "next_action: continue_or_observe")
    plugin, store, _gov = _plugin(
        tmp_path, [_QUERY, block], service=service)
    created = store.create_intent(
        track="independent", origin="self_reflection",
        question="推荐算法的时长权重", why_now="反复好奇", now=BASE)
    store.set_intent_status(created["intent_id"], "approved", now=BASE)
    asyncio.run(plugin.wake_cycle(BASE))
    asyncio.run(plugin.review_cycle(BASE))
    assert store.get_intent(created["intent_id"])["status"] == "deferred"
    # 暂缓后可复活再入队（deferred→approved）
    store.set_intent_status(created["intent_id"], "approved", now=BASE)
    assert store.get_intent(created["intent_id"])["status"] == "approved"
    # 放弃：abandon 直接终态
    store.set_intent_status(created["intent_id"], "searching", now=BASE)
    store.set_intent_status(created["intent_id"], "reviewing", now=BASE)
    store.complete_reflection(created["intent_id"],
                              initial_belief="x", next_action="abandon",
                              now=BASE)
    assert store.get_intent(created["intent_id"])["status"] == "abandoned"


# ── 08 完成但不值得分享保持后台 ──────────────────────────────────

def test_scenario_08_complete_background_when_not_worth_sharing(tmp_path):
    service = FakeService(results=[{"ok": True, "entries": [_entry(1),
                                                            _entry(2)],
                                    "errors": []}])
    plugin, store, _gov = _plugin(
        tmp_path, [_QUERY, _REFLECTION, _SHARE_NO], service=service)
    created = store.create_intent(
        track="independent", origin="self_reflection",
        question="推荐算法的时长权重", why_now="反复好奇", now=BASE)
    store.set_intent_status(created["intent_id"], "approved", now=BASE)
    asyncio.run(plugin.wake_cycle(BASE))
    result = asyncio.run(plugin.review_cycle(BASE))
    assert result == CYCLE_REFLECTED
    assert store.get_intent(created["intent_id"])["status"] == "completed"
    assert plugin._ctx.bus.published == []  # 零推送
    decision = store.list_share_decisions(created["intent_id"])[0]
    assert decision["share"] == 0  # 后台记录照记
    assert store.get_intent(created["intent_id"])["share_decision"] \
        is not None


# ── 09 积极分享遵守静音窗/冷却/日上限 ────────────────────────────

def test_scenario_09_active_share_respects_governance(tmp_path):
    # 静音窗：整周期短路
    plugin, store, _gov = _plugin(tmp_path, [_QUERY], service=FakeService(
        results=[{"ok": True, "entries": [_entry(1), _entry(2)],
                  "errors": []}]), quiet_hours="23:00-08:00")
    created = store.create_intent(
        track="relationship", origin="conversation",
        question="用户的论文实验为什么对不上", why_now="连续提到", now=BASE)
    store.set_intent_status(created["intent_id"], "approved", now=BASE)
    assert asyncio.run(plugin.wake_cycle(NIGHT)) == CYCLE_QUIET
    assert plugin._ctx.bus.published == []
    # 冷却：一分钟前刚推送 → 分享被闸
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                              clock=lambda: BASE)
    gov.mark_pushed(BASE - 60)
    plugin2, store2, _gov2 = _plugin(
        tmp_path / "b", [_QUERY, _REFLECTION, _SHARE_YES],
        service=FakeService(results=[{"ok": True,
                                      "entries": [_entry(1), _entry(2)],
                                      "errors": []}]), governance=gov)
    created2 = store2.create_intent(
        track="relationship", origin="conversation",
        question="用户的论文实验为什么对不上", why_now="连续提到",
        proposal=_REL_PROPOSAL, now=BASE)
    store2.set_intent_status(created2["intent_id"], "approved", now=BASE)
    asyncio.run(plugin2.wake_cycle(BASE))
    asyncio.run(plugin2.review_cycle(BASE))
    assert plugin2._ctx.bus.published == []
    assert "全局冷却" in store2.list_share_decisions(
        created2["intent_id"])[0]["reason"]
    # 日上限：daily_cap=1 第 2 次拒
    plugin3, store3, _gov3 = _plugin(
        tmp_path / "c", [_QUERY, _REFLECTION, _SHARE_YES, _REFLECTION,
                         _SHARE_YES], daily_cap=1,
        service=FakeService(results=[{"ok": True,
                                      "entries": [_entry(1), _entry(2)],
                                      "errors": []}]))
    created3 = store3.create_intent(
        track="relationship", origin="conversation",
        question="用户的论文实验为什么对不上", why_now="连续提到",
        proposal=_REL_PROPOSAL, now=BASE)
    store3.set_intent_status(created3["intent_id"], "approved", now=BASE)
    asyncio.run(plugin3.wake_cycle(BASE))
    assert asyncio.run(plugin3.review_cycle(BASE)) == CYCLE_SHARED
    plugin3._share_counts[time.strftime(
        "%Y-%m-%d", time.localtime(BASE))] = 1  # 模拟已用完当日额度
    created4 = store3.create_intent(
        track="relationship", origin="conversation",
        question="用户的实验环境配置问题", why_now="换机器",
        proposal=_REL_PROPOSAL, now=BASE)
    store3.set_intent_status(created4["intent_id"], "approved", now=BASE)
    store3.claim_next_intent(now=BASE)
    for i in range(2):
        store3.record_evidence(created4["intent_id"],
                               source_id="feeds:zhihu_search",
                               title=f"配置{i}", url=f"https://c/{i}",
                               excerpt="摘录", source_kind="external",
                               now=BASE)
    store3.set_intent_status(created4["intent_id"], "reviewing", now=BASE)
    asyncio.run(plugin3.review_cycle(BASE))
    assert len(plugin3._ctx.bus.published) == 1  # 第 2 次未推送
    assert "探索日上限" in store3.list_share_decisions(
        created4["intent_id"])[0]["reason"]


# ── 10 system 分享不伪装用户对话 ─────────────────────────────────

def test_scenario_10_system_share_not_disguised(tmp_path):
    service = FakeService(results=[{"ok": True, "entries": [_entry(1),
                                                            _entry(2)],
                                    "errors": []}])
    plugin, store, _gov = _plugin(
        tmp_path, [_QUERY, _REFLECTION, _SHARE_YES], service=service)
    created = store.create_intent(
        track="relationship", origin="conversation",
        question="用户的论文实验为什么对不上", why_now="连续提到",
        proposal=_REL_PROPOSAL, now=BASE)
    store.set_intent_status(created["intent_id"], "approved", now=BASE)
    asyncio.run(plugin.wake_cycle(BASE))
    asyncio.run(plugin.review_cycle(BASE))
    msg = plugin._ctx.bus.published[0]
    assert msg.sender == "exploration"  # 非 user 伪装
    assert msg.metadata["programmatic"] is True
    assert msg.metadata["source_kind"] == "exploration"
    for key in ("intent_id", "exploration_track", "share_reason"):
        assert msg.metadata[key]


# ── 11 外部文章不写成 Isla 特质 ──────────────────────────────────

def test_scenario_11_external_not_isla_trait(tmp_path):
    service = FakeService(results=[{"ok": True, "entries": [_entry(1),
                                                            _entry(2)],
                                    "errors": []}])
    plugin, store, _gov = _plugin(
        tmp_path, [_QUERY, _REFLECTION, _SHARE_NO], service=service)
    created = store.create_intent(
        track="independent", origin="self_reflection",
        question="推荐算法的时长权重", why_now="反复好奇", now=BASE)
    store.set_intent_status(created["intent_id"], "approved", now=BASE)
    asyncio.run(plugin.wake_cycle(BASE))
    asyncio.run(plugin.review_cycle(BASE))
    reflection = store.get_reflection(created["intent_id"])
    candidate = reflection["memory_candidate"]
    assert candidate["source_kind"] == "external"  # 外部来源标注必带
    assert candidate["url"]  # 链接证据行
    # 整理层纪律行在位（外部内容只作用户见闻，不写 Isla 特质）
    prompt = build_consolidation_prompt("M", "S", "T", evolved=True)
    assert "不得写成 Isla 自己的特质、立场、兴趣或关系变化" in prompt


# ── 12 重启后未完成探索恢复 ──────────────────────────────────────

def test_scenario_12_restart_recovery(tmp_path):
    service = FakeService(results=[{"ok": True, "entries": [_entry(1),
                                                            _entry(2)],
                                    "errors": []}])
    plugin, store, _gov = _plugin(tmp_path, [_QUERY], service=service)
    created = store.create_intent(
        track="independent", origin="self_reflection",
        question="推荐算法的时长权重", why_now="反复好奇", now=BASE)
    store.set_intent_status(created["intent_id"], "approved", now=BASE)
    asyncio.run(plugin.wake_cycle(BASE))  # → searching→reviewing
    assert store.get_intent(created["intent_id"])["status"] == "reviewing"
    # 重启：新插件实例同库（store 原样保留）
    store.close()
    plugin2, store2, _gov2 = _plugin(
        tmp_path, [_REFLECTION, _SHARE_NO], service=FakeService())
    assert store2.get_intent(created["intent_id"])["status"] == \
        "reviewing"  # 状态不丢非自动重置
    assert asyncio.run(plugin2.review_cycle(BASE)) == CYCLE_REFLECTED
    assert store2.get_intent(created["intent_id"])["status"] == \
        "completed"  # 重启后可继续完成


# ── 13 重复搜索/分享不重复建意图 ─────────────────────────────────

def test_scenario_13_no_duplicate_intents(tmp_path):
    plugin, store, _gov = _plugin(tmp_path, [_PROPOSAL_REL, _PROPOSAL_REL])
    asyncio.run(plugin.before_turn(_turn()))
    asyncio.run(plugin.before_turn(_turn()))
    assert len(store.list_intents()) == 1  # 幂等：活跃窗口零重复
    # 重复搜索：同查询词第二轮历史去重跳过
    service = FakeService(results=[{"ok": True, "entries": [_entry(1)],
                                    "errors": []}])
    plugin2, store2, _gov2 = _plugin(tmp_path / "b", [_QUERY, _QUERY],
                                     service=service)
    created = store2.create_intent(
        track="independent", origin="self_reflection",
        question="推荐算法的时长权重", why_now="反复好奇", now=BASE)
    store2.set_intent_status(created["intent_id"], "approved", now=BASE)
    asyncio.run(plugin2.wake_cycle(BASE))  # → reviewing
    store2.set_intent_status(created["intent_id"], "deferred", now=BASE)
    store2.set_intent_status(created["intent_id"], "approved", now=BASE)
    result = asyncio.run(plugin2.wake_cycle(BASE))
    assert result == CYCLE_QUERY_UNAVAILABLE  # 近期已搜跳过本轮
    assert service.queries.count("论文实验数据对不上 原因") == 1


# ── 14 候选可溯源 ────────────────────────────────────────────────

def test_scenario_14_candidate_traceable(tmp_path):
    store = ExplorationStore(tmp_path / "exploration.db")
    created = store.create_intent(
        track="independent", origin="self_reflection",
        question="推荐算法的时长权重", why_now="反复好奇", now=BASE)
    intent_id = created["intent_id"]
    store.set_intent_status(intent_id, "approved", now=BASE)
    store.claim_next_intent(now=BASE)
    store.record_evidence(intent_id, source_id="feeds:zhihu_search",
                          title="技术文", url="https://e/1", excerpt="摘",
                          source_kind="external", now=BASE)
    store.record_evidence(intent_id, source_id="feeds:zhihu_search",
                          title="技术文二", url="https://e/2", excerpt="摘",
                          source_kind="external", now=BASE)
    store.set_intent_status(intent_id, "reviewing", now=BASE)
    store.complete_reflection(intent_id, initial_belief="x",
                              next_action="remember_fact", now=BASE)
    candidate = store.create_persona_candidate(
        content="我对推荐机制有持续的好奇", intent_id=intent_id,
        conversation_id="sess_1", now=BASE)
    trace = store.trace_persona_candidate(candidate["candidate_id"])
    assert trace["intent"]["intent_id"] == intent_id
    assert len(trace["evidence"]) == 2
    assert trace["reflection"] is not None


# ── 15 撤销探索后候选隔离 ────────────────────────────────────────

def test_scenario_15_revocation_isolates_candidates(tmp_path):
    store = ExplorationStore(tmp_path / "exploration.db")
    created = store.create_intent(
        track="independent", origin="self_reflection",
        question="推荐算法的时长权重", why_now="反复好奇", now=BASE)
    intent_id = created["intent_id"]
    store.set_intent_status(intent_id, "approved", now=BASE)
    store.claim_next_intent(now=BASE)
    for i in range(2):
        store.record_evidence(intent_id, source_id="feeds:zhihu_search",
                              title=f"文{i}", url=f"https://e/{i}",
                              excerpt="摘", source_kind="external",
                              now=BASE)
    store.set_intent_status(intent_id, "reviewing", now=BASE)
    store.complete_reflection(intent_id, initial_belief="x",
                              next_action="continue_or_observe", now=BASE)
    candidate = store.create_persona_candidate(
        content="候选", intent_id=intent_id, now=BASE)
    store.set_intent_status(intent_id, "abandoned", now=BASE + 3600)
    assert store.get_persona_candidate(
        candidate["candidate_id"])["status"] == "retired"  # 隔离


# ── 可追溯链路 demo（验收锚） ────────────────────────────────────

def test_traceable_chain_demo(tmp_path):
    """一条意图全链：为什么想了解→选择什么问题→为什么执行搜索→
    看到哪些证据→判断怎样变化→为什么分享→是否形成长期候选——审计
    查询逐环断言。"""
    service = FakeService(results=[{"ok": True,
                                    "entries": [_entry(1), _entry(2)],
                                    "errors": []}])
    plugin, store, _gov = _plugin(
        tmp_path, [_PROPOSAL_REL, _QUERY, _REFLECTION, _SHARE_YES],
        service=service)
    # ① why→question：对话出现未知问题 → 提案（why_now 溯源落库）
    asyncio.run(plugin.before_turn(_turn(history=[
        {"role": "user", "content": "论文实验数据对不上"}])))
    intents = store.list_intents()
    assert len(intents) == 1
    intent = intents[0]
    assert intent["proposal"]["why_now"] == \
        "用户今天第二次提到实验数据对不上"
    assert intent["question"] == "用户的论文实验为什么对不上"
    # ② search→evidence：唤醒（approved→查询词→搜索→证据→reviewing）
    assert asyncio.run(plugin.wake_cycle(BASE)) == CYCLE_REVIEWING
    evidence = store.list_evidence(intent["intent_id"])
    assert len(evidence) == 2
    assert all(e["source_kind"] == "external" for e in evidence)
    assert service.queries == ["论文实验数据对不上 原因"]  # 查询词+理由
    # ③ reflection→share_decision→candidate：复盘+分享决策
    assert asyncio.run(plugin.review_cycle(BASE)) == CYCLE_SHARED
    reflection = store.get_reflection(intent["intent_id"])
    assert reflection["initial_belief"] == "我原来以为只是脚本问题"
    assert reflection["belief_change"].startswith("判断改变")
    decision = store.list_share_decisions(intent["intent_id"])[0]
    assert decision["share"] == 1
    # 七字段决策的审计留痕：动机+关联组装进 reason（share_reason 五键
    # 不为空，可推演「为什么分享」）
    assert decision["motivation"] == "practical_relevance"
    assert decision["relation_strength"] == "weak"
    assert "motivation=practical_relevance" in decision["reason"]
    assert len(plugin._ctx.bus.published) == 1
    # ④ 长期候选：复盘产出的记忆候选带来源；候选行可创建并全链溯源
    assert reflection["memory_candidate"]["source_kind"] == "external"
    candidate = store.create_persona_candidate(
        content="我对知识如何被验证有持续的好奇",
        intent_id=intent["intent_id"], conversation_id="sess_demo",
        now=BASE)
    trace = store.trace_persona_candidate(candidate["candidate_id"])
    assert trace["candidate"]["content"].startswith("我对知识")
    assert trace["intent"]["intent_id"] == intent["intent_id"]
    assert len(trace["evidence"]) == 2
    assert trace["reflection"]["reflection_id"] == \
        reflection["reflection_id"]
    assert trace["share_decisions"][0]["share"] == 1
