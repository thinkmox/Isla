"""night28-exploration-plugin：探索插件接线套件（全离线假时钟）。

覆盖：before_turn 提案接线（FakeProvider+装配闭包读端）/无问题零动
作/独立轨关闭门/在飞唯一性门（每轮最多批准一个）/幂等提案零重复；
唤醒循环假时钟（approved→查询生成→搜索→证据落库→reviewing 全链）/
静音窗跳过/查询生成失败回队列/近期已搜去重跳过/搜索失败回队列不触
人格/证据落库上限；feeds.service execute_intent_search（双平台按
enabled/熔断复用/单平台失败隔离/空查询/未启用/结果不进候选池）；
兼容模式语义钉（定时抓取照旧进候选池且永不产生意图）；main 装配门
（关态零装配/开态装配/无 targets 不装配）。
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import main as main_module
from agent.exploration import ExplorationStore
from agent.plugins.base import TurnHandle
from agent.plugins.builtin.exploration_plugin import (
    CYCLE_NO_DUE,
    CYCLE_QUIET,
    CYCLE_QUERY_UNAVAILABLE,
    CYCLE_REVIEWING,
    CYCLE_SEARCH_FAILED,
    CYCLE_SEARCH_THROTTLED,
    MAX_EVIDENCE_PER_CYCLE,
    ExplorationPlugin,
    build_query_prompt,
    parse_exploration_query,
)
from agent.proactive_governance import ProactiveGovernance
from agent.eventmail import EventMailStore
from conftest import ensure_event_loop
from feeds.queries import QueryHistory
from feeds.service import FeedsService, RiskControlSignal
from feeds.store import FeedStore

REPO_ROOT = Path(__file__).resolve().parents[1]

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
            "messages": [dict(m) for m in messages], "tools": tools,
            "model": model, "max_tokens": max_tokens, "system": system,
        })
        content = self.replies.pop(0) if self.replies else ""
        return SimpleNamespace(tool_calls=None, content=content)


class FakeService:
    """execute_intent_search 同形桩：可脚本化返回或抛异常。"""

    def __init__(self, results=None, exc=None) -> None:
        self.results = list(results or [])
        self.exc = exc
        self.queries: list[str] = []

    def execute_intent_search(self, query, limit=5):
        self.queries.append(query)
        if self.exc is not None:
            raise self.exc
        return self.results.pop(0) if self.results else {
            "ok": False, "entries": [], "errors": ["（桩默认失败）"]}


def _entry(i: int, query: str = "推荐算法",
           source: str = "feeds:zhihu_search") -> dict:
    return {"source": source, "mode": "search",
            "title": f"讲推荐算法的文章{i}", "url": f"https://e/{i}",
            "content_excerpt": f"摘录{i}", "query": query, "stats": {},
            "top_comments": [], "fetched_at": "2026-09-29T12:00:00"}


_GOOD_PROPOSAL = (
    "<exploration_proposal>\n"
    "has_intent: yes\n"
    "question: 用户的论文实验为什么对不上\n"
    "why_now: 用户连续两天提到\n"
    "track: relationship\n"
    "initial_belief: 预处理脚本问题\n"
    "stop_condition: 找到两处证据\n"
    "worth_telling: yes\n"
    "</exploration_proposal>")

_INDEPENDENT_PROPOSAL = (
    "<exploration_proposal>\n"
    "has_intent: yes\n"
    "question: 推荐算法的时长权重\n"
    "why_now: 反复好奇\n"
    "track: independent\n"
    "initial_belief: 时长权重高\n"
    "stop_condition: 两篇技术文佐证\n"
    "worth_telling: no\n"
    "</exploration_proposal>")

_GOOD_QUERY = (
    "<exploration_query>\n"
    "query: 论文实验数据对不上 原因\n"
    "reason: 直接对准问题\n"
    "</exploration_query>")

_GOOD_QUERY_2 = (
    "<exploration_query>\n"
    "query: 实验数据版本不一致\n"
    "reason: 换个角度验证\n"
    "</exploration_query>")


def _turn(history=None) -> TurnHandle:
    return TurnHandle(
        msg=SimpleNamespace(content="用户消息", sender="user"),
        session_key="s", channel="cli", history=list(history or []),
        seqs=[], ctx={})


def _ctx(provider) -> SimpleNamespace:
    return SimpleNamespace(bus=SimpleNamespace(published=[]),
                           provider=provider, model="fake-model",
                           max_tokens=512)


def _plugin(tmp_path, provider, *, service=None, quiet_hours="",
            independent_enabled=True, clock=None, config=None,
            history=None, search_min_interval_minutes=None):
    store = ExplorationStore(tmp_path / "exploration.db")
    gov = ProactiveGovernance(targets=[TARGET], clock=lambda: BASE)
    plugin = ExplorationPlugin(
        store=store, service=service, governance=gov,
        clock=clock or (lambda: BASE), loop_interval_s=60,
        memory_reader=lambda: "记忆：用户在读研究生",
        self_reader=lambda: "## 我的兴趣与关注\n- 推荐系统：好奇",
        query_history=history or QueryHistory(tmp_path / "history.json"),
        daily_cap=2, quiet_hours=quiet_hours,
        share_mode="active", independent_enabled=independent_enabled,
        min_evidence=2,
        **({"search_min_interval_minutes": search_min_interval_minutes}
           if search_min_interval_minutes is not None else {}))
    plugin.initialize(_ctx(provider))
    return plugin, store, gov


def _approved_intent(store, *, question="用户的论文实验为什么对不上",
                     now=BASE):
    created = store.create_intent(
        track="relationship", origin="conversation", question=question,
        why_now="用户连续提到", now=now)
    store.set_intent_status(created["intent_id"], "approved", now=now)
    return created["intent_id"]


# ── before_turn 提案接线 ─────────────────────────────────────────

class TestBeforeTurnProposal:
    def test_proposal_creates_and_approves(self, tmp_path):
        provider = FakeProvider([_GOOD_PROPOSAL])
        plugin, store, _gov = _plugin(tmp_path, provider)
        turn = _turn(history=[
            {"role": "user", "content": "我论文实验数据老对不上"},
            {"role": "assistant", "content": "可能看看预处理？"}])
        asyncio.run(plugin.before_turn(turn))
        intents = store.list_intents()
        assert len(intents) == 1
        assert intents[0]["status"] == "approved"
        assert intents[0]["track"] == "relationship"
        assert intents[0]["proposal"]["question"] == \
            "用户的论文实验为什么对不上"
        call = provider.calls[0]
        assert call["system"] is not None  # 独立 system 提示词
        prompt = call["messages"][0]["content"]
        assert "我论文实验数据老对不上" in prompt  # 对话摘要入 prompt
        assert "用户在读研究生" in prompt          # 记忆读端闭包注入
        assert "推荐系统" in prompt                # SELF 读端闭包注入

    def test_no_intent_marker_zero_action(self, tmp_path):
        provider = FakeProvider([
            "<exploration_proposal>\nhas_intent: no\n"
            "</exploration_proposal>"])
        plugin, store, _gov = _plugin(tmp_path, provider)
        asyncio.run(plugin.before_turn(_turn()))
        assert store.list_intents() == []  # 零动作
        assert len(provider.calls) == 1    # 评估发生但无副作用

    def test_independent_track_gate(self, tmp_path):
        provider = FakeProvider([_INDEPENDENT_PROPOSAL])
        plugin, store, _gov = _plugin(tmp_path, provider,
                                      independent_enabled=False)
        asyncio.run(plugin.before_turn(_turn()))
        assert store.list_intents() == []

    def test_independent_track_allowed_by_default(self, tmp_path):
        provider = FakeProvider([_INDEPENDENT_PROPOSAL])
        plugin, store, _gov = _plugin(tmp_path, provider)
        asyncio.run(plugin.before_turn(_turn()))
        intents = store.list_intents()
        assert len(intents) == 1
        assert intents[0]["track"] == "independent"

    def test_in_flight_uniqueness_keeps_new_proposed(self, tmp_path):
        provider = FakeProvider([_GOOD_PROPOSAL])
        plugin, store, _gov = _plugin(tmp_path, provider)
        _approved_intent(store, question="已在飞的问题")
        asyncio.run(plugin.before_turn(_turn()))
        intents = store.list_intents()
        assert len(intents) == 2
        new = [i for i in intents if i["question"] ==
               "用户的论文实验为什么对不上"][0]
        assert new["status"] == "proposed"  # 继续观察不批准
        assert [i for i in intents if i["question"] == "已在飞的问题"][0][
            "status"] == "approved"

    def test_duplicate_proposal_dedups(self, tmp_path):
        provider = FakeProvider([_GOOD_PROPOSAL, _GOOD_PROPOSAL])
        plugin, store, _gov = _plugin(tmp_path, provider)
        asyncio.run(plugin.before_turn(_turn()))
        asyncio.run(plugin.before_turn(_turn()))
        assert len(store.list_intents()) == 1  # 幂等零重复

    def test_reader_failure_fail_open(self, tmp_path):
        provider = FakeProvider([_GOOD_PROPOSAL])
        store = ExplorationStore(tmp_path / "exploration.db")
        plugin = ExplorationPlugin(
            store=store, service=FakeService(), governance=ProactiveGovernance(
                targets=[TARGET], clock=lambda: BASE),
            clock=lambda: BASE, loop_interval_s=60,
            memory_reader=lambda: 1 / 0,  # 读端炸
            query_history=QueryHistory(tmp_path / "h.json"))
        plugin.initialize(_ctx(provider))
        asyncio.run(plugin.before_turn(_turn()))  # 不应上抛
        assert len(store.list_intents()) == 1

    def test_proposal_llm_error_does_not_break_turn(self, tmp_path):
        class BoomProvider:
            async def chat(self, **kwargs):
                raise RuntimeError("provider down")

        plugin, store, _gov = _plugin(tmp_path, BoomProvider())
        asyncio.run(plugin.before_turn(_turn()))  # 异常被隔离
        assert store.list_intents() == []


# ── 唤醒循环（假时钟） ───────────────────────────────────────────

class TestWakeCycle:
    def test_full_cycle_to_reviewing(self, tmp_path):
        provider = FakeProvider([_GOOD_QUERY])
        service = FakeService(results=[
            {"ok": True, "entries": [_entry(1), _entry(2)], "errors": []}])
        history_path = tmp_path / "history.json"
        plugin, store, _gov = _plugin(
            tmp_path, provider, service=service,
            history=QueryHistory(history_path))
        intent_id = _approved_intent(store)
        result = asyncio.run(plugin.wake_cycle(BASE))
        assert result == CYCLE_REVIEWING
        assert store.get_intent(intent_id)["status"] == "reviewing"
        evidence = store.list_evidence(intent_id)
        assert len(evidence) == 2
        assert all(e["source_kind"] == "external" for e in evidence)
        assert service.queries == ["论文实验数据对不上 原因"]
        # 查询历史同账本落账
        assert "论文实验数据对不上 原因" in QueryHistory(history_path).recent()
        # 查询生成走独立 system 提示词
        assert provider.calls[0]["system"] is not None
        assert "论文实验为什么对不上" in provider.calls[0]["messages"][0][
            "content"]  # 查询 prompt 带意图问题

    def test_quiet_window_skips(self, tmp_path):
        provider = FakeProvider([_GOOD_QUERY])
        plugin, store, _gov = _plugin(tmp_path, provider,
                                      quiet_hours="23:00-08:00")
        intent_id = _approved_intent(store)
        result = asyncio.run(plugin.wake_cycle(NIGHT))
        assert result == CYCLE_QUIET
        assert store.get_intent(intent_id)["status"] == "approved"

    def test_no_approved_intent(self, tmp_path):
        plugin, store, _gov = _plugin(tmp_path, FakeProvider([]))
        assert asyncio.run(plugin.wake_cycle(BASE)) == CYCLE_NO_DUE

    def test_query_parse_fail_returns_to_approved(self, tmp_path):
        provider = FakeProvider(["模型入戏说了一堆"])
        plugin, store, _gov = _plugin(tmp_path, provider,
                                      service=FakeService())
        intent_id = _approved_intent(store)
        result = asyncio.run(plugin.wake_cycle(BASE))
        assert result == CYCLE_QUERY_UNAVAILABLE
        assert store.get_intent(intent_id)["status"] == "approved"

    def test_recent_query_dedup_skips_search(self, tmp_path):
        history = QueryHistory(tmp_path / "history.json")
        history.record(["论文实验数据对不上 原因"])
        provider = FakeProvider([_GOOD_QUERY])  # 生成的词与历史撞
        service = FakeService()
        plugin, store, _gov = _plugin(tmp_path, provider, service=service,
                                      history=history)
        intent_id = _approved_intent(store)
        result = asyncio.run(plugin.wake_cycle(BASE))
        assert result == CYCLE_QUERY_UNAVAILABLE
        assert service.queries == []  # 未烧抓取额度
        assert store.get_intent(intent_id)["status"] == "approved"
        assert store.list_evidence(intent_id) == []

    def test_search_failure_returns_to_approved(self, tmp_path):
        provider = FakeProvider([_GOOD_QUERY])
        service = FakeService(results=[
            {"ok": False, "entries": [], "errors": ["search: boom"]}])
        plugin, store, _gov = _plugin(tmp_path, provider, service=service)
        intent_id = _approved_intent(store)
        result = asyncio.run(plugin.wake_cycle(BASE))
        assert result == CYCLE_SEARCH_FAILED
        assert store.get_intent(intent_id)["status"] == "approved"
        assert store.list_evidence(intent_id) == []
        # 不触兴趣与人格：零复盘零候选零分享
        assert store.latest_reflection() is None
        assert store.list_persona_candidates() == []
        assert store.list_share_decisions() == []

    def test_search_throttle_within_interval(self, tmp_path):
        # owner 控频（2026-09-29）：两次探索搜索最小间隔内，第二轮不
        # 认领不生成查询不请求（意图保持 approved 原样）
        class TickClock:
            def __init__(self, t):
                self.now = t

            def __call__(self):
                return self.now

        clock = TickClock(BASE)
        provider = FakeProvider([_GOOD_QUERY, _GOOD_QUERY_2])
        service = FakeService(results=[
            {"ok": True, "entries": [_entry(1)], "errors": []},
            {"ok": True, "entries": [_entry(2)], "errors": []}])
        plugin, store, _gov = _plugin(
            tmp_path, provider, service=service, clock=clock,
            search_min_interval_minutes=30)
        first = _approved_intent(store, question="问题一")
        assert asyncio.run(plugin.wake_cycle(BASE)) == CYCLE_REVIEWING
        assert service.queries == ["论文实验数据对不上 原因"]
        # 10 分钟后第二个 approved 意图 → 节流，意图原样、零请求
        clock.now = BASE + 10 * 60
        second = _approved_intent(store, question="问题二")
        result = asyncio.run(plugin.wake_cycle(clock.now))
        assert result == CYCLE_SEARCH_THROTTLED
        assert store.get_intent(second)["status"] == "approved"
        assert service.queries == ["论文实验数据对不上 原因"]  # 零新请求
        # 超过间隔 → 正常搜索
        clock.now = BASE + 31 * 60
        result = asyncio.run(plugin.wake_cycle(clock.now))
        assert result == CYCLE_REVIEWING
        assert len(service.queries) == 2

    def test_search_throttle_zero_disables(self, tmp_path):
        # 0 = 不限速：背靠背两轮都可搜索
        provider = FakeProvider([_GOOD_QUERY, _GOOD_QUERY_2])
        service = FakeService(results=[
            {"ok": True, "entries": [_entry(1)], "errors": []},
            {"ok": True, "entries": [_entry(2)], "errors": []}])
        plugin, store, _gov = _plugin(
            tmp_path, provider, service=service,
            search_min_interval_minutes=0)
        _approved_intent(store, question="问题一")
        assert asyncio.run(plugin.wake_cycle(BASE)) == CYCLE_REVIEWING
        _approved_intent(store, question="问题二")
        assert asyncio.run(plugin.wake_cycle(BASE)) == CYCLE_REVIEWING
        assert len(service.queries) == 2

    def test_search_not_enabled_abandons_intent(self, tmp_path):
        # 2026-09-29 热修：feeds search 未启用属持久配置态非瞬态失败
        # ——意图 abandoned 终态，不再每 5min 空转重试同一意图
        provider = FakeProvider([_GOOD_QUERY])
        service = FakeService(results=[
            {"ok": False, "entries": [],
             "errors": ["search 未启用（feeds 配置）"]}])
        plugin, store, _gov = _plugin(
            tmp_path, provider, service=service,
            search_min_interval_minutes=0)
        intent_id = _approved_intent(store)
        result = asyncio.run(plugin.wake_cycle(BASE))
        assert result == "intent_abandoned"
        assert store.get_intent(intent_id)["status"] == "abandoned"
        # abandoned 后不再被认领（唤醒循环零空转）
        assert asyncio.run(plugin.wake_cycle(BASE)) == CYCLE_NO_DUE

    def test_search_exception_returns_to_approved(self, tmp_path):
        provider = FakeProvider([_GOOD_QUERY])
        service = FakeService(exc=RuntimeError("service 炸了"))
        plugin, store, _gov = _plugin(tmp_path, provider, service=service)
        intent_id = _approved_intent(store)
        result = asyncio.run(plugin.wake_cycle(BASE))
        assert result == CYCLE_SEARCH_FAILED
        assert store.get_intent(intent_id)["status"] == "approved"

    def test_service_missing_counts_as_failure(self, tmp_path):
        provider = FakeProvider([_GOOD_QUERY])
        plugin, store, _gov = _plugin(tmp_path, provider, service=None)
        intent_id = _approved_intent(store)
        result = asyncio.run(plugin.wake_cycle(BASE))
        assert result == CYCLE_SEARCH_FAILED
        assert store.get_intent(intent_id)["status"] == "approved"

    def test_evidence_cap_per_cycle(self, tmp_path):
        provider = FakeProvider([_GOOD_QUERY])
        service = FakeService(results=[{
            "ok": True,
            "entries": [_entry(i) for i in range(20)],
            "errors": []}])
        plugin, store, _gov = _plugin(tmp_path, provider, service=service)
        intent_id = _approved_intent(store)
        asyncio.run(plugin.wake_cycle(BASE))
        assert len(store.list_evidence(intent_id)) == \
            MAX_EVIDENCE_PER_CYCLE

    def test_empty_entries_still_reviewing(self, tmp_path):
        # 空手而归不是异常：进复盘走证据不足门槛（step4）
        provider = FakeProvider([_GOOD_QUERY])
        service = FakeService(results=[{"ok": True, "entries": [],
                                        "errors": []}])
        plugin, store, _gov = _plugin(tmp_path, provider, service=service)
        intent_id = _approved_intent(store)
        result = asyncio.run(plugin.wake_cycle(BASE))
        assert result == CYCLE_REVIEWING
        assert store.list_evidence(intent_id) == []


class TestQueryPrompt:
    def test_query_prompt_carries_intent(self):
        intent = {"question": "论文实验为什么对不上",
                  "proposal": {"initial_belief": "预处理问题",
                               "stop_condition": "两处证据"}}
        prompt = build_query_prompt(intent)
        assert "论文实验为什么对不上" in prompt
        assert "预处理问题" in prompt
        assert "两处证据" in prompt
        assert "<exploration_query>" in prompt

    def test_parse_query_valid_and_invalid(self):
        parsed = parse_exploration_query(_GOOD_QUERY)
        assert parsed == {"query": "论文实验数据对不上 原因",
                          "reason": "直接对准问题"}
        assert parse_exploration_query("垃圾输出") is None
        assert parse_exploration_query(
            "<exploration_query>\nquery: \n</exploration_query>") is None
        # 全角冒号宽容
        assert parse_exploration_query(
            _GOOD_QUERY.replace("query: ", "query：")) is not None


# ── feeds.service execute_intent_search ──────────────────────────

def _service(tmp_path, config, monkeypatch=None):
    em = EventMailStore(tmp_path / "eventmail.db")
    service = FeedsService(config, FeedStore(em), clock=lambda: BASE)
    return service, em


_BASE_CFG = {"enabled": True,
             "search": {"enabled": True,
                        "zhihu": {"enabled": True},
                        "xhs": {"enabled": False}},
             "circuit_hours": 24}


class TestExecuteIntentSearch:
    def test_zhihu_only_returns_entries_not_into_pool(self, tmp_path,
                                                      monkeypatch):
        import feeds.zhihu
        monkeypatch.setattr(
            feeds.zhihu, "search_entries",
            lambda query, fetcher=None, now=None: [_entry(1, query)])
        service, em = _service(tmp_path, _BASE_CFG)
        result = service.execute_intent_search("推荐算法", limit=5)
        assert result["ok"] is True
        assert len(result["entries"]) == 1
        assert result["entries"][0]["query"] == "推荐算法"
        # 语义钉：意图搜索结果不进 eventmail 候选池（兼容模式供池语义
        # 零改——进池只归定时抓取）
        assert em.unsettled_content() == []

    def test_circuit_reused_across_calls(self, tmp_path, monkeypatch):
        import feeds.zhihu
        calls = []

        def boom(query, fetcher=None, now=None):
            calls.append(query)
            raise RiskControlSignal("验证码")

        monkeypatch.setattr(feeds.zhihu, "search_entries", boom)
        service, _em = _service(tmp_path, _BASE_CFG)
        first = service.execute_intent_search("词")
        assert first["ok"] is False
        assert any("RiskControlSignal" in e for e in first["errors"])
        second = service.execute_intent_search("词二")
        assert any("circuit_open" in e for e in second["errors"])
        assert len(calls) == 1  # 熔断中不再触适配器（绝不硬闯）

    def test_xhs_path_and_isolation(self, tmp_path, monkeypatch):
        import feeds.xhs
        import feeds.zhihu

        def zhihu_boom(query, fetcher=None, now=None):
            raise RuntimeError("zhihu down")

        monkeypatch.setattr(feeds.zhihu, "search_entries", zhihu_boom)
        monkeypatch.setattr(
            feeds.xhs, "search_entries",
            lambda query, profile, now=None: [
                _entry(9, query, source="feeds:xhs_search")])
        cfg = {"enabled": True,
               "profile_root": str(tmp_path / "profiles"),
               "search": {"enabled": True, "zhihu": {"enabled": True},
                          "xhs": {"enabled": True}}}
        service, _em = _service(tmp_path, cfg)
        result = service.execute_intent_search("词", limit=3)
        assert result["ok"] is True  # 单平台失败不拖另一平台
        assert [e["source"] for e in result["entries"]] == \
            ["feeds:xhs_search"]
        assert any("search:" in e for e in result["errors"])

    def test_search_disabled_fails_closed(self, tmp_path):
        service, _em = _service(tmp_path, {"enabled": True})
        result = service.execute_intent_search("词")
        assert result["ok"] is False
        assert result["errors"] == ["search 未启用（feeds 配置）"]

    def test_empty_query_rejected(self, tmp_path):
        service, _em = _service(tmp_path, _BASE_CFG)
        assert service.execute_intent_search("   ")["ok"] is False


class TestCompatibleModePinned:
    def test_scheduled_fetch_feeds_pool_but_never_creates_intents(
            self, tmp_path, monkeypatch):
        """兼容模式语义钉：定时抓取照旧进 eventmail 候选池；候选池产
        物永不产生探索意图（意图只出自 before_turn 提案）。"""
        import feeds.zhihu
        monkeypatch.setattr(
            feeds.zhihu, "hotlist_entries",
            lambda fetcher=None, now=None, limit=None, budget=None: [
                {"source": "feeds:zhihu_hot", "mode": "hotlist",
                 "title": "热榜问题", "url": "https://h/1",
                 "content_excerpt": "摘录", "query": "", "stats": {},
                 "top_comments": [], "fetched_at": "t"}])
        cfg = {"enabled": True,
               "hotlist": {"enabled": True, "limit": 5},
               "search": {"enabled": False}}
        service, em = _service(tmp_path, cfg)
        results = service.run_once()
        assert results[0]["status"] == "ok"
        assert len(em.unsettled_content()) == 1  # 照旧进候选池
        # 候选池产物不产生意图：唤醒循环无 approved → no_due，库零意图
        provider = FakeProvider([])
        plugin, store, _gov = _plugin(tmp_path, provider, service=service)
        assert asyncio.run(plugin.wake_cycle(BASE)) == CYCLE_NO_DUE
        assert store.list_intents() == []


# ── main 装配门 ──────────────────────────────────────────────────

def _write_cfg(tmp_path, extra=None) -> str:
    cfg = tmp_path / "config.json"
    data = {"provider": "qwen", "model": "qwen-max", "api_key": "k",
            "db_path": str(tmp_path / "isla.db"),
            "schedule_targets": [TARGET],
            "schedule_db_path": str(tmp_path / "schedules.db")}
    data.update(extra or {})
    cfg.write_text(json.dumps(data, ensure_ascii=False),
                   encoding="utf-8")
    return str(cfg)


class TestAssemblyGate:
    def _build(self, tmp_path, monkeypatch, extra=None):
        ensure_event_loop()
        cfg = _write_cfg(tmp_path, extra)
        monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
        loop, bus = main_module.build_agent(cfg)
        names = [p.name for p in loop._plugins.plugins]
        return loop, bus, names

    def test_default_off_zero_assembly(self, tmp_path, monkeypatch):
        loop, bus, names = self._build(tmp_path, monkeypatch)
        assert "exploration" not in names
        assert not (tmp_path / "data" / "exploration.db").exists()  # 零建库
        loop.stop()
        bus.stop()

    def test_enabled_with_targets_assembles(self, tmp_path, monkeypatch):
        loop, bus, names = self._build(
            tmp_path, monkeypatch, {"exploration_enabled": True})
        assert "exploration" in names
        assert (tmp_path / "data" / "exploration.db").exists()
        plugin = next(p for p in loop._plugins.plugins
                      if p.name == "exploration")
        assert plugin._share_mode == "active"
        # governance 共账本：与 scheduler 同一实例
        scheduler = next(p for p in loop._plugins.plugins
                         if p.name == "scheduler")
        assert plugin.governance is scheduler._governance
        loop.stop()
        bus.stop()

    def test_enabled_without_targets_not_assembled(self, tmp_path,
                                                   monkeypatch):
        ensure_event_loop()
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({
            "provider": "qwen", "model": "qwen-max", "api_key": "k",
            "db_path": str(tmp_path / "isla.db"),
            "exploration_enabled": True,
        }, ensure_ascii=False), encoding="utf-8")
        monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
        loop, bus = main_module.build_agent(str(cfg))
        names = [p.name for p in loop._plugins.plugins]
        assert "exploration" not in names
        assert not (tmp_path / "data" / "exploration.db").exists()
        loop.stop()
        bus.stop()

    def test_share_mode_invalid_fails_loud(self, tmp_path):
        with pytest.raises(ValueError, match="exploration_share_mode"):
            ExplorationPlugin(
                store=ExplorationStore(tmp_path / "x.db"),
                share_mode="aggressive")


# ── start/terminate 生命周期 ─────────────────────────────────────

class TestLifecycle:
    def test_start_creates_loop_and_terminate_cancels(self, tmp_path):
        plugin, _store, _gov = _plugin(tmp_path, FakeProvider([]))
        ctx = _ctx(FakeProvider([]))
        asyncio.run(plugin.start(ctx))
        assert plugin._task is not None
        plugin.terminate()
        assert plugin._task is None
        plugin.terminate()  # 幂等
        assert plugin._terminated is True
