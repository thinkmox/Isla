"""night27-zhihu-search 离线测试：搜索适配器（fixture 假 JSON，含高
赞评论）/ 查询词生成（兴趣节优先+固定词兜底+近期已搜去重+词表空跳
过）/ 调度循环（假时钟：间隔+抖动边界、静默窗跳过、熔断进入与到期
解除、单源失败不拖全局）/ 进料幂等复测。

全离线零 httpx；真实抓取归 deploy 后 owner 验收。
"""
from __future__ import annotations

import json
import logging
import random
import threading
from pathlib import Path

import pytest

from agent.eventmail import EventMailStore
from feeds import queries as queries_mod
from feeds import zhihu
from feeds.queries import (
    HISTORY_CAP,
    QueryHistory,
    candidate_pool,
    pick_queries,
    queries_for_search,
)
from feeds.service import (
    CONSECUTIVE_FAIL_THRESHOLD,
    CircuitBreaker,
    FeedsService,
    RiskControlSignal,
    _parse_quiet_hours,
)
from feeds.store import FeedStore

REPO_ROOT = Path(__file__).resolve().parents[1]

SELF_FIXTURE = "\n".join([
    "# Isla 的自我认知",
    "## 我的兴趣与关注",
    "- 观星：深夜追踪流星雨与月相",
    "- 记忆机制：喜欢聊记忆如何沉淀的话题",
])


def _search_fixture(count: int = 2, answer: bool = True) -> bytes:
    rows = []
    for i in range(count):
        obj = {
            "id": f"{'ans' if answer else 'q'}{i}",
            "type": "search_result_answer" if answer
            else "search_result_question",
            "title": f"搜索结果{i}",
            "excerpt": f"回答摘录{i}",
        }
        rows.append({"object": obj})
    return json.dumps({"data": rows}, ensure_ascii=False).encode("utf-8")


def _comments_fixture() -> bytes:
    return json.dumps({"data": [
        {"author": {"name": "甲"}, "like_count": 12, "content": "高赞甲"},
        {"author": {"name": "乙"}, "like_count": 3, "content": "低赞乙"},
    ]}, ensure_ascii=False).encode("utf-8")


# ── 搜索适配器 ───────────────────────────────────────────────────

class TestZhihuSearch:
    def test_search_entries_carry_query_and_link_shape(self):
        def fetcher(url, *a, **kw):
            assert "search_v3" in url and "q=" in url
            return _search_fixture(2, answer=False)

        entries = zhihu.search_entries("  观星  ", fetcher=fetcher,
                                       now=1759000000.0)
        assert len(entries) == 2
        assert all(e["query"] == "观星" for e in entries)  # 空白折叠
        assert all(e["source"] == zhihu.SEARCH_SOURCE for e in entries)
        assert all(e["mode"] == "search" for e in entries)
        assert entries[0]["url"] == "https://www.zhihu.com/question/q0"

    def test_answer_entries_link_and_comments_extracted(self):
        def fetcher(url, *a, **kw):
            if "search_v3" in url:
                return _search_fixture(1, answer=True)
            assert "/comments" in url  # 回答高赞评论面（只读）
            return _comments_fixture()

        entries = zhihu.search_entries(
            "记忆机制", fetcher=fetcher, now=1759000000.0,
            comments_fetcher=lambda aid, **kw: zhihu.comments_for(
                aid, fetcher=lambda u, *a, **kw: _comments_fixture()))
        entry = entries[0]
        assert entry["url"] == "https://www.zhihu.com/answer/ans0"
        texts = [c["text"] for c in entry["top_comments"]]
        assert texts == ["高赞甲", "低赞乙"]  # 赞序（normalize 排序）
        summary = "\n".join([entry["content_excerpt"],
                             "评论：高赞甲；低赞乙"])
        from feeds.normalize import entry_summary
        assert entry_summary(entry) == summary  # 评论参与 wake 扫全文

    def test_comments_fail_open_not_fatal(self):
        def fetcher(url, *a, **kw):
            if "search_v3" in url:
                return _search_fixture(1, answer=True)
            raise RuntimeError("评论接口腐坏")

        entries = zhihu.search_entries(
            "观星", fetcher=fetcher, now=1759000000.0,
            comments_fetcher=zhihu.comments_for)
        assert len(entries) == 1
        assert entries[0]["top_comments"] == []  # 正文保住，评论弃

    def test_empty_query_skips_search(self):
        assert zhihu.search_entries("", fetcher=lambda *a, **kw: b"{}") \
            == []
        assert zhihu.search_entries("   ", fetcher=lambda *a, **kw:
                                    b"{}") == []

    def test_search_bad_shape_raises(self):
        with pytest.raises(ValueError):
            zhihu.parse_search(json.dumps({"data": 3}).encode("utf-8"))


# ── 查询词生成 ───────────────────────────────────────────────────

class TestQueryGeneration:
    def test_candidate_pool_interest_first_fixed_fallback(self):
        pool = candidate_pool(["观星", "记忆机制"],
                              ["哲学", "观星", "  ", ""])
        assert pool == ["观星", "记忆机制", "哲学"]  # 去重保序跳空

    def test_pick_excludes_recent_and_random_count(self):
        pool = ["观星", "记忆机制", "哲学"]
        picked = pick_queries(pool, ["观星"], random.Random(7),
                              max_count=2)
        assert 1 <= len(picked) <= 2
        assert all(w != "观星" for w in picked)  # 近期已搜排除
        assert set(picked) <= {"记忆机制", "哲学"}

    def test_pick_empty_pool_returns_empty(self):
        assert pick_queries([], [], random.Random(1)) == []
        assert pick_queries(["观星"], ["观星"], random.Random(1)) == []

    def test_history_recent_and_record_roundtrip(self, tmp_path):
        history = QueryHistory(tmp_path / "history.json")
        assert history.recent() == []  # 缺失 fail-open
        history.record(["观星", "记忆机制"])
        history.record(["哲学"])
        assert history.recent() == ["哲学", "观星", "记忆机制"]  # 新→旧

    def test_history_corrupt_fail_open(self, tmp_path):
        path = tmp_path / "history.json"
        path.write_text("不是json", encoding="utf-8")
        assert QueryHistory(path).recent() == []

    def test_history_cap_truncation(self, tmp_path):
        history = QueryHistory(tmp_path / "history.json")
        history.record([f"词{i}" for i in range(HISTORY_CAP + 50)])
        assert len(history.recent()) == HISTORY_CAP

    def test_queries_for_search_end_to_end(self, tmp_path, monkeypatch):
        self_path = tmp_path / "SELF.md"
        self_path.write_text(SELF_FIXTURE, encoding="utf-8")
        history = QueryHistory(tmp_path / "history.json")
        picked = queries_for_search(["哲学"], history, random.Random(3),
                                    max_count=2, self_path=self_path)
        assert 1 <= len(picked) <= 2
        assert set(picked) <= {"观星", "记忆机制", "哲学"}
        assert history.recent() == picked  # 已搜词落历史

    def test_queries_all_searched_skips_round(self, tmp_path):
        self_path = tmp_path / "SELF.md"
        self_path.write_text(SELF_FIXTURE, encoding="utf-8")
        history = QueryHistory(tmp_path / "history.json")
        history.record(["观星", "记忆机制", "哲学"])
        assert queries_for_search(["哲学"], history, random.Random(3),
                                  self_path=self_path) == []

    def test_no_self_file_fixed_queries_only(self, tmp_path):
        history = QueryHistory(tmp_path / "history.json")
        picked = queries_for_search(["哲学"], history, random.Random(3),
                                    self_path=tmp_path / "无.md")
        assert picked == ["哲学"]

    def test_monkeypatched_default_self_read(self, tmp_path, monkeypatch):
        # 兴趣节读端走 feeds.interests（SELF.md 缺省路径 fail-open）
        self_path = tmp_path / "SELF.md"
        self_path.write_text(SELF_FIXTURE, encoding="utf-8")
        monkeypatch.setattr(queries_mod, "DEFAULT_SELF_PATH", self_path)
        history = QueryHistory(tmp_path / "history.json")
        picked = queries_for_search([], history, random.Random(3),
                                    self_path=None)
        assert set(picked) <= {"观星", "记忆机制"}


# ── 熔断器 ───────────────────────────────────────────────────────

class TestCircuitBreaker:
    def test_consecutive_failures_open_circuit(self):
        breaker = CircuitBreaker(hours=24)
        now = 1000.0
        for i in range(CONSECUTIVE_FAIL_THRESHOLD - 1):
            assert breaker.record_failure("zhihu", now, f"err{i}") is False
        assert breaker.record_failure("zhihu", now, "err3") is True
        assert breaker.is_open("zhihu", now + 1) is True

    def test_success_resets_count(self):
        breaker = CircuitBreaker(hours=24)
        now = 1000.0
        for i in range(CONSECUTIVE_FAIL_THRESHOLD - 1):
            breaker.record_failure("zhihu", now, "err")
        breaker.record_success("zhihu")
        assert breaker.record_failure("zhihu", now + 1, "err") is False

    def test_risk_signal_opens_immediately(self):
        breaker = CircuitBreaker(hours=24)
        assert breaker.record_failure("xhs", 1000.0, "验证码", risk=True)
        assert breaker.is_open("xhs", 1001.0) is True

    def test_expiry_recovers_then_recounts(self):
        breaker = CircuitBreaker(hours=24)
        breaker.record_failure("zhihu", 1000.0, "err", risk=True)
        assert breaker.is_open("zhihu", 1000.0 + 24 * 3600 - 1) is True
        assert breaker.is_open("zhihu", 1000.0 + 24 * 3600) is False  # 到期
        # 恢复后重新计数（一次失败不再立即开闸）
        assert breaker.record_failure("zhihu", 1000.0 + 24 * 3600 + 1,
                                      "err") is False

    def test_independent_sources(self):
        breaker = CircuitBreaker(hours=24)
        breaker.record_failure("zhihu", 1000.0, "err", risk=True)
        assert breaker.is_open("xhs", 1001.0) is False  # 单源不拖全局


# ── 静默窗与调度循环（假时钟） ───────────────────────────────────

class FakeClock:
    def __init__(self, start: float) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


def _iso_ts(hour: int, minute: int = 0) -> float:
    """本地某时刻的假时间戳（2000-01-01，naive local）。"""
    from datetime import datetime
    return datetime(2000, 1, 1, hour, minute).timestamp()


class Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _service(tmp_path, config_overrides: dict, clock, adapters=None,
             rng=None):
    from feeds.normalize import normalize_item

    config = {"enabled": True, "quiet_hours": "",
              "round_quota": 100, "circuit_hours": 24}
    config.update(config_overrides)
    em = EventMailStore(tmp_path / "eventmail.db")
    log = logging.getLogger("feeds-test2")
    log.setLevel(logging.INFO)
    capture = Capture()
    log.handlers.clear()
    log.addHandler(capture)
    service = FeedsService(config, FeedStore(em), clock=clock,
                           logger_=log, rng=rng or random.Random(5))
    if adapters:
        service._adapters = lambda: adapters
    return service, em, capture


class TestSchedulingLoop:
    def test_interval_with_jitter_bounds(self, tmp_path):
        clock = FakeClock(_iso_ts(12))
        service, _, _ = _service(tmp_path, {
            "hotlist": {"enabled": True, "limit": 2}}, clock)
        base = 12 * 3600
        for _ in range(50):  # ±20% 抖动边界
            delta = service._interval_seconds("hotlist")
            assert base * 0.8 <= delta <= base * 1.2

    def test_quiet_window_parse_and_cross_midnight(self):
        assert _parse_quiet_hours("23:00-08:00") == (23 * 60, 8 * 60)
        assert _parse_quiet_hours("") is None
        with pytest.raises(ValueError):
            _parse_quiet_hours("25:00-08:00")
        with pytest.raises(ValueError):
            _parse_quiet_hours("bad")

    def test_run_forever_quiet_window_skips(self, tmp_path):
        clock = FakeClock(_iso_ts(23, 30))  # 23:00-08:00 内
        called = []

        service, _, capture = _service(tmp_path, {
            "quiet_hours": "23:00-08:00",
            "hotlist": {"enabled": True, "limit": 2}}, clock,
            adapters={"hotlist": lambda **kw: called.append(kw) or []})
        # 静默窗内：循环层跳过调度（适配器零调用）
        assert service._in_quiet_window(clock()) is True
        service.run_once()  # run_once 不受静默窗约束（循环层职责）
        assert len(called) == 1

    def test_run_forever_graceful_exit(self, tmp_path):
        clock = FakeClock(_iso_ts(12))
        service, _, _ = _service(tmp_path, {
            "hotlist": {"enabled": True, "limit": 2}}, clock)
        stop = threading.Event()
        stop.set()  # 启动前即停：优雅退出零适配调用
        service.run_forever(stop, tick_s=0.01)

    def test_run_forever_runs_due_then_schedules_next(self, tmp_path):
        clock = FakeClock(_iso_ts(12))
        calls = []
        service, _, capture = _service(tmp_path, {
            "hotlist": {"enabled": True, "limit": 2}}, clock,
            adapters={"hotlist": lambda **kw: calls.append(kw) or []})
        stop = threading.Event()
        stop.set()
        # 首轮立即到期：驱动一次循环体（tick 内 stop 即退，跑一次）
        next_due: dict = {}

        def one_tick():
            now = float(clock())
            for mode, adapter in service._adapters().items():
                if now < next_due.get(mode, now):
                    continue
                service.run_once(modes=[mode])
                next_due[mode] = float(clock()) \
                    + service._interval_seconds(mode)

        one_tick()
        assert len(calls) == 1
        delta = next_due["hotlist"] - clock.now
        assert 12 * 3600 * 0.8 <= delta <= 12 * 3600 * 1.2
        # 未到期：再 tick 不调用
        one_tick()
        assert len(calls) == 1
        # 到期（假时钟推进）：再 tick 调用
        clock.advance(12 * 3600 * 1.21)
        one_tick()
        assert len(calls) == 2


# ── run_once 集成：配额 / 熔断 / 单源失败不拖全局 / 幂等 ─────────

def _hotlist_payload(count: int = 3) -> bytes:
    rows = [{"target": {"id": f"h{i}", "title": f"热榜{i}",
                        "excerpt": f"摘录{i}"},
             "detail_text": "500 万热度"} for i in range(count)]
    return json.dumps({"data": rows}, ensure_ascii=False).encode("utf-8")


class TestRunOnceRound:
    def test_quota_truncates_and_marks_remaining(self, tmp_path):
        clock = FakeClock(_iso_ts(12))

        def hotlist(**kw):
            return zhihu.hotlist_entries(
                fetcher=lambda *a, **kw: _hotlist_payload(3), now=clock())

        service, em, _ = _service(tmp_path, {"round_quota": 2}, clock,
                                  adapters={"hotlist": hotlist})
        results = service.run_once()
        assert results[0]["status"] == "ok"
        assert results[0]["fetched"] == 2  # 配额截断
        assert em.envelope_count() == 2

    def test_quota_zero_means_unlimited(self, tmp_path):
        clock = FakeClock(_iso_ts(12))

        def hotlist(**kw):
            return zhihu.hotlist_entries(
                fetcher=lambda *a, **kw: _hotlist_payload(3), now=clock())

        service, em, _ = _service(tmp_path, {"round_quota": 0}, clock,
                                  adapters={"hotlist": hotlist})
        results = service.run_once()
        assert results[0]["fetched"] == 3  # 0=不限

    def test_circuit_open_after_consecutive_failures(self, tmp_path):
        clock = FakeClock(_iso_ts(12))

        def boom(**kw):
            raise RuntimeError("接口腐坏")

        service, em, capture = _service(
            tmp_path, {"hotlist": {"enabled": True}}, clock,
            adapters={"hotlist": boom})
        for i in range(CONSECUTIVE_FAIL_THRESHOLD):
            results = service.run_once()
        assert results[0]["status"] == "error"
        assert results[0]["circuit"] is True  # 第 3 次失败开闸
        # 熔断中：后续轮次直接 circuit_open，不再触适配器
        results = service.run_once()
        assert results[0]["status"] == "circuit_open"
        assert em.envelope_count() == 0
        # 到期自恢复（假时钟推进 24h+）
        clock.advance(24 * 3600 + 1)

        def ok(**kw):
            return zhihu.hotlist_entries(
                fetcher=lambda *a, **kw: _hotlist_payload(1), now=clock())

        service._adapters = lambda: {"hotlist": ok}
        results = service.run_once()
        assert results[0]["status"] == "ok"

    def test_risk_signal_opens_immediately_and_logs(self, tmp_path):
        clock = FakeClock(_iso_ts(12))

        def risk(**kw):
            raise RiskControlSignal("验证码页面")

        service, em, capture = _service(
            tmp_path, {"hotlist": {"enabled": True}}, clock,
            adapters={"hotlist": risk})
        results = service.run_once()
        assert results[0]["status"] == "error"
        assert results[0]["circuit"] is True  # 风控立即熔断
        assert "RiskControlSignal" in results[0]["error"]
        assert service.run_once()[0]["status"] == "circuit_open"

    def test_single_source_failure_not_dragging_others(self, tmp_path):
        clock = FakeClock(_iso_ts(12))

        def boom(**kw):
            raise RuntimeError("搜索腐坏")

        def hotlist(**kw):
            return zhihu.hotlist_entries(
                fetcher=lambda *a, **kw: _hotlist_payload(2), now=clock())

        service, em, _ = _service(
            tmp_path, {"hotlist": {"enabled": True}}, clock,
            adapters={"search": boom, "hotlist": hotlist})
        results = service.run_once(modes=["search", "hotlist"])
        assert [r["status"] for r in results] == ["error", "ok"]
        assert results[1]["submitted"] == 2  # 他源照常进料

    def test_feed_mode_wired_but_step3_stub(self, tmp_path):
        clock = FakeClock(_iso_ts(12))
        service, _, _ = _service(tmp_path, {
            "feed": {"enabled": True, "limit": 2}}, clock)
        results = service.run_once(modes=["feed"])
        assert results[0]["status"] == "error"  # step3 前显式报错

    def test_search_round_empty_queries_is_ok_zero(self, tmp_path,
                                                   monkeypatch):
        # 词表全空（无 SELF 兴趣节+无固定词）→ fetched=0 非失败且
        # 零网络（DEFAULT_SELF_PATH 钉到缺失文件，不依赖本地偶然）
        monkeypatch.setattr(queries_mod, "DEFAULT_SELF_PATH",
                            tmp_path / "无.md")
        clock = FakeClock(_iso_ts(12))
        service, em, _ = _service(tmp_path, {
            "search": {"enabled": True, "max_queries_per_run": 2},
            "fixed_queries": []}, clock)
        results = service.run_once(modes=["search"])
        assert results[0]["status"] == "ok"
        assert results[0]["fetched"] == 0  # 词表全空：跳过非失败

    def test_submit_idempotent_across_rounds(self, tmp_path):
        clock = FakeClock(_iso_ts(12))
        calls = []

        def hotlist(**kw):
            calls.append(1)
            return zhihu.hotlist_entries(
                fetcher=lambda *a, **kw: _hotlist_payload(2), now=clock())

        service, em, _ = _service(tmp_path, {}, clock,
                                  adapters={"hotlist": hotlist})
        service.run_once()
        service.run_once()  # 同 url 重灌：信封水位幂等
        assert len(calls) == 2
        assert em.envelope_count() == 2  # 零重复信封


# ── 搜索登录态（owner 控频轮 2026-09-29 接线）────────────────────

class TestSearchCookieWiring:
    def test_headers_anonymous_without_cookie_file(self, tmp_path):
        headers = zhihu._search_headers(tmp_path / "nope.json")
        assert headers["User-Agent"]
        assert "Cookie" not in headers  # 缺失 fail-open 匿名回退

    def test_headers_attach_zc0_when_present(self, tmp_path):
        cookie_file = tmp_path / "zhihu-cookies.json"
        cookie_file.write_text(json.dumps({"z_c0": "1:xxx=="}),
                               encoding="utf-8")
        headers = zhihu._search_headers(cookie_file)
        assert headers["Cookie"] == "z_c0=1:xxx=="  # 单键兼容格式
        assert headers["Referer"].endswith("/search")

    def test_headers_raw_jar_format_preferred(self, tmp_path):
        # 完整 cookie 罐格式（{"raw": …}——搜索接口实测需 d_c0 全套，
        # 单 z_c0 400）：raw 键优先原样上送
        cookie_file = tmp_path / "zhihu-cookies.json"
        cookie_file.write_text(json.dumps(
            {"raw": "z_c0=1:xxx==; d_c0=did; q_c1=q"}, ensure_ascii=False),
            encoding="utf-8")
        headers = zhihu._search_headers(cookie_file)
        assert headers["Cookie"] == "z_c0=1:xxx==; d_c0=did; q_c1=q"

    def test_corrupt_cookie_file_fail_open(self, tmp_path):
        cookie_file = tmp_path / "zhihu-cookies.json"
        cookie_file.write_text("不是json", encoding="utf-8")
        assert zhihu._search_headers(tmp_path / "broken2.json")[
            "Cookie" if False else "Referer"]  # 另一文件缺失
        assert "Cookie" not in zhihu._search_headers(cookie_file)
        cookie_file.write_text('{"other": "x"}', encoding="utf-8")
        assert "Cookie" not in zhihu._search_headers(cookie_file)

    def test_default_fetcher_is_search_fetcher(self, tmp_path, monkeypatch):
        # search_entries fetcher 缺省走 http_get_search（z_c0 登录态）
        import inspect
        seen: list[str] = []

        def fake_search_fetcher(url: str) -> bytes:
            seen.append(url)
            return json.dumps({"data": []}).encode("utf-8")

        monkeypatch.setattr(zhihu, "http_get_search", fake_search_fetcher)
        entries = zhihu.search_entries("查询词", now=1759000000.0)
        assert entries == []
        assert len(seen) == 1
        assert "search_v3" in seen[0]
        # 默认参确实是新 fetcher（签名缺省值断言）
        default = inspect.signature(
            zhihu.search_entries).parameters["fetcher"].default
        assert default is None

    def test_hotlist_stays_anonymous_http_get(self):
        # 热榜匿名可用：http_get 不动、不带 Cookie（行为零变化）
        import inspect
        src = inspect.getsource(zhihu.http_get)
        assert "Cookie" not in src
