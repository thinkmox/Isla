"""night27-xhs-browser 离线测试：帖子/评论 HTML fixture 解析纯函数 /
mode/source 命名 / 风控信号判定表 / profile 路径解析 / 扫码登录纯函
数 / requirements 纪律（主仓无 playwright）。

Playwright 真浏览器路径不进单测（真实跑归 owner 验收——PLAN 第
0.5；主 venv 无 playwright 由 import 冒烟钉住）。
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

import feeds.login as login_mod
import feeds.xhs
from feeds.normalize import CONTENT_TOTAL_BUDGET, entry_summary
from feeds.service import CircuitBreaker, RiskControlSignal
from feeds.xhs import (
    FEED_LIMIT_DEFAULT,
    FEED_SOURCE,
    PLATFORMS,
    SEARCH_SOURCE,
    browse_feed,
    card_entries,
    detect_risk_signal,
    parse_cn_count,
    parse_comments,
    parse_feed_cards,
    parse_note_detail,
    profile_dir,
    search_result_entries,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

FEED_HTML = """
<html><body>
<section class="note-item" data-note-id="abc123">
  <div>
    <a href="/explore/abc123" style="display: none;"></a>
    <a class="cover mask ld" href="/explore/abc123"><img src="c.jpg"></a>
    <a class="title" href="/explore/abc123?xsec_token=T1">
      <span>观星入门笔记</span></a>
    <div class="author-wrapper">
      <a><span class="name">甲</span></a>
      <span class="like-wrapper like-active">
        <span class="count">1.2万</span></span>
    </div>
  </div>
</section>
<section class="note-item" data-note-id="def456">
  <div>
    <a class="title" href="/explore/def456?xsec_token=T2">
      <span>  折叠  空格 标题 </span></a>
    <span class="like-wrapper"><span class="count">856</span></span>
  </div>
</section>
<section class="note-item" data-note-id="0f9e8d">
  <a class="title" href="/discovery/item/0f9e8d"><span>另一个笔记</span></a>
  <span class="like-wrapper"><span class="count">2,300赞</span></span>
</section>
</body></html>
"""

DETAIL_HTML = """
<html><body>
<h1 class="title">观星入门笔记</h1>
<div class="desc">深夜追踪流星雨的完整指南，含月相历表与器材清单。</div>
</body></html>
"""

COMMENTS_HTML = """
<html><body>
<div class="comment-item" data-author="甲">
  <p class="content">高赞评论甲</p><span class="like">1,500</span>
</div>
<div class="comment-item" data-author="乙">
  <p class="content">低赞评论乙</p><span class="like">12</span>
</div>
<div class="comment-item" data-author="丙">
  <p class="content">中赞评论丙</p><span class="like">300</span>
</div>
</body></html>
"""


# ── 解析纯函数 ───────────────────────────────────────────────────

class TestParsers:
    def test_parse_cn_count(self):
        assert parse_cn_count("1.2万") == 12000
        assert parse_cn_count("856") == 856
        assert parse_cn_count("2,300赞") == 2300
        assert parse_cn_count("3w") == 30000
        assert parse_cn_count("") == 0
        assert parse_cn_count("赞") == 0
        assert parse_cn_count(None) == 0

    def test_parse_feed_cards(self):
        cards = parse_feed_cards(FEED_HTML)
        assert [c["note_id"] for c in cards] == \
            ["abc123", "def456", "0f9e8d"]  # explore 与 discovery 双链型
        assert cards[0]["title"] == "观星入门笔记"
        assert cards[0]["likes"] == 12000
        assert cards[1]["title"] == "折叠 空格 标题"  # 空白折叠
        assert cards[1]["likes"] == 856
        assert cards[2]["likes"] == 2300

    def test_parse_feed_cards_empty(self):
        assert parse_feed_cards("<html><body>空页面</body></html>") == []

    def test_parse_note_detail(self):
        detail = parse_note_detail(DETAIL_HTML)
        assert detail["title"] == "观星入门笔记"
        assert detail["content"].startswith("深夜追踪流星雨")

    def test_parse_comments(self):
        comments = parse_comments(COMMENTS_HTML)
        assert [(c["author"], c["likes"], c["text"]) for c in comments] \
            == [("甲", 1500, "高赞评论甲"), ("乙", 12, "低赞评论乙"),
                ("丙", 300, "中赞评论丙")]

    def test_card_entries_enrich_and_schema(self):
        cards = parse_feed_cards(FEED_HTML)
        details = {"abc123": parse_note_detail(DETAIL_HTML)}
        comments = {"abc123": parse_comments(COMMENTS_HTML)}
        entries = card_entries(cards, details, comments, now=1759000000.0)
        assert len(entries) == 3
        first = entries[0]
        assert first["source"] == FEED_SOURCE  # feeds:xhs_feed
        assert first["mode"] == "feed"
        assert first["url"] == \
            "https://www.xiaohongshu.com/explore/abc123"
        assert first["content_excerpt"].startswith("深夜追踪流星雨")
        # 评论赞序（normalize 排序）：甲(1500) > 丙(300) > 乙(12)
        assert [c["author"] for c in first["top_comments"]] == \
            ["甲", "丙", "乙"]
        # 未 enrich 的卡也成条目（卡片标题兜底，正文/评论空）
        assert entries[1]["content_excerpt"] == ""
        assert entries[1]["title"] == "折叠 空格 标题"
        # 预算约束贯通
        total = len(first["content_excerpt"]) + sum(
            len(c["text"]) for c in first["top_comments"])
        assert total <= CONTENT_TOTAL_BUDGET

    def test_card_entries_skips_titleless_cards(self):
        cards = [{"note_id": "vid1", "title": "", "likes": 5},
                 {"note_id": "abc123", "title": "有标题", "likes": 1}]
        entries = card_entries(cards, {}, {}, now=1759000000.0)
        assert [e["title"] for e in entries] == ["有标题"]

    def test_search_result_entries_naming_and_query(self):
        items = [{"note_id": "abc123", "title": "搜索命中",
                  "likes": 5, "query": "观星"}]
        entries = search_result_entries(items, now=1759000000.0)
        entry = entries[0]
        assert entry["source"] == SEARCH_SOURCE  # feeds:xhs_search
        assert entry["mode"] == "search"
        assert entry["query"] == "观星"
        assert entry["url"].endswith("/explore/abc123")
        assert entry_summary(entry) == entry["content_excerpt"]

    def test_summary_scans_comments_for_wake(self):
        cards = parse_feed_cards(FEED_HTML)
        comments = {"abc123": [{"author": "甲", "likes": 1,
                                "text": "评论里提到量子计算"}]}
        entry = card_entries(cards, {}, comments)[0]
        assert "量子计算" in entry_summary(entry)  # 评论关键词参与打分


# ── 风控信号判定表 ───────────────────────────────────────────────

class TestRiskSignals:
    def test_decision_table(self):
        assert detect_risk_signal("请输入验证码以继续") == "captcha"
        assert detect_risk_signal("", url="https://x/captcha?next=/") \
            == "captcha"
        assert detect_risk_signal("扫码登录后查看") == "login_wall"
        assert detect_risk_signal("该内容登录查看") == "login_wall"
        assert detect_risk_signal("您的操作过于频繁，稍后再试") \
            == "rate_limit"
        assert detect_risk_signal("一篇完全正常的笔记正文") == ""

    def test_case_insensitive(self):
        assert detect_risk_signal("CAPTCHA required") == "captcha"

    def test_risk_signal_feeds_circuit_immediately(self, tmp_path):
        # 判定函数抛 RiskControlSignal → service 风控立即熔断（复用
        # step2 熔断器语义，此处只验信号类型面）
        breaker = CircuitBreaker(hours=24)
        assert breaker.record_failure(
            "feed", 1000.0, "小红书风控信号[captcha]", risk=True) is True
        assert breaker.is_open("feed", 1001.0) is True
        assert RiskControlSignal("验证码").args


# ── profile 路径与平台面 ─────────────────────────────────────────

class TestProfile:
    def test_profile_dir_resolution(self):
        path = profile_dir("xhs", root=REPO_ROOT)
        assert path == REPO_ROOT / "data" / "feeds-profile" / "xhs"
        assert path.as_posix().startswith(
            (REPO_ROOT / "data").as_posix())  # gitignore 面
        assert profile_dir("zhihu", root=REPO_ROOT).name == "zhihu"

    def test_profile_dir_unknown_platform_fails_loud(self):
        with pytest.raises(ValueError):
            profile_dir("weibo")

    def test_profile_root_is_gitignored_area(self):
        from feeds.xhs import PROFILE_ROOT
        assert PROFILE_ROOT.as_posix() == "data/feeds-profile"
        r = subprocess.run(["git", "check-ignore", "-q",
                            str(PROFILE_ROOT / "xhs")], cwd=REPO_ROOT)
        assert r.returncode == 0  # cookie/profile 永不入库


# ── 扫码登录纯函数 ───────────────────────────────────────────────

class TestLogin:
    def test_logged_in_cookie_markers(self):
        assert login_mod.logged_in(
            [{"name": "web_session", "value": "010234..."},
             {"name": "a1", "value": "x"}], "xhs") is True
        assert login_mod.logged_in(
            [{"name": "a1", "value": "x"}], "xhs") is False
        assert login_mod.logged_in(
            [{"name": "web_session", "value": ""}], "xhs") is False
        assert login_mod.logged_in(
            [{"name": "z_c0", "value": "2|1:0|10:..."}], "zhihu") is True
        assert login_mod.logged_in([], "zhihu") is False

    def test_logged_in_baseline_change_semantics(self):
        """night27 上线当晚实测修复：小红书匿名访客也发 web_session
        （38 字符追踪会话）——真实登录判据=值相对基线变化，基线判据
        对知乎（匿名无 z_c0）天然兼容。"""
        anon = [{"name": "web_session", "value": "anon123"}]
        # 匿名值等于基线：不算登录（旧判定在此误报 True）
        assert login_mod.logged_in(anon, "xhs",
                                   baseline_value="anon123") is False
        # 扫码后值变化：登录
        assert login_mod.logged_in(anon, "xhs",
                                   baseline_value="old456") is True
        # 知乎基线为空串：z_c0 出现即登录（兼容）
        assert login_mod.logged_in(
            [{"name": "z_c0", "value": "2|1:0|10:..."}], "zhihu",
            baseline_value="") is True

    def test_logged_in_unknown_platform_fails_loud(self):
        with pytest.raises(ValueError):
            login_mod.logged_in([], "weibo")

    def test_qr_path_alongside_profile(self, tmp_path):
        path = login_mod.qr_path("xhs", tmp_path / "profiles" / "xhs")
        assert path.name == "night27-xhs-login-qr.png"
        assert path.parent == tmp_path / "profiles"

    def test_login_urls_cover_both_platforms(self):
        assert set(login_mod.LOGIN_URLS) == set(PLATFORMS)
        assert set(login_mod.LOGIN_COOKIE_MARKERS) == set(PLATFORMS)


# ── 依赖纪律 ─────────────────────────────────────────────────────

class TestDependencyDiscipline:
    def test_main_requirements_has_no_playwright(self):
        # 主仓 requirements.txt 零变化纪律钉住（爬取依赖只进 feeds 面）
        text = (REPO_ROOT / "requirements.txt").read_text(
            encoding="utf-8").lower()
        assert "playwright" not in text

    def test_feeds_requirements_has_playwright(self):
        text = (REPO_ROOT / "feeds" / "requirements.txt").read_text(
            encoding="utf-8").lower()
        assert "playwright" in text
        assert "httpx" in text

    def test_playwright_absent_in_main_venv(self):
        # 测试环境（主 venv）无 playwright——真浏览器路径不进单测的
        # 环境锚（浏览器面 import 即 RuntimeError 提示装独立 venv）
        with pytest.raises(RuntimeError, match="playwright"):
            browse_feed("unused-profile")

    def test_no_interaction_api_surface(self):
        # 只读不互动红线：页面动作白名单（goto/读 DOM/截图/等待/读
        # cookie）+ 互动方法黑名单（点赞/评论/关注/发布零调用位）
        import re
        text = (REPO_ROOT / "feeds" / "xhs.py").read_text(
            encoding="utf-8")
        page_calls = set(re.findall(r"\bpage\.(\w+)\(", text))
        assert page_calls <= {"goto", "content", "wait_for_timeout"}, \
            page_calls
        for forbidden in (".click(", ".fill(", ".type(", ".press(",
                          ".tap(", ".hover(", ".check(", ".evaluate(",
                          ".post(", "requests.post", "httpx.post"):
            assert forbidden not in text, forbidden
        login_text = (REPO_ROOT / "feeds" / "login.py").read_text(
            encoding="utf-8")
        login_calls = set(re.findall(r"\bpage\.(\w+)\(", login_text))
        assert login_calls <= {"goto", "screenshot", "wait_for_timeout"}, \
            login_calls
        assert ".click(" not in login_text


# ── service 接线 ─────────────────────────────────────────────────

class TestServiceWiring:
    def _service(self, tmp_path, config):
        from feeds.service import FeedsService
        from feeds.store import FeedStore
        from agent.eventmail import EventMailStore
        return FeedsService(config, FeedStore(EventMailStore(
            tmp_path / "eventmail.db")), clock=lambda: 1759000000.0)

    def test_xhs_search_adapter_registered(self, tmp_path):
        service = self._service(tmp_path, {
            "hotlist": {"enabled": False},
            "search": {"enabled": True, "zhihu": {"enabled": False},
                       "xhs": {"enabled": True}}})
        adapters = service._adapters()
        assert list(adapters) == ["xhs_search"]

    def test_feed_adapter_registered(self, tmp_path):
        service = self._service(tmp_path, {
            "hotlist": {"enabled": False},
            "feed": {"enabled": True, "limit": 15}})
        assert list(service._adapters()) == ["feed"]

    def test_xhs_search_interval_follows_search_section(self, tmp_path):
        import random
        service = self._service(tmp_path, {
            "search": {"enabled": True, "interval_hours": 6,
                       "zhihu": {"enabled": False},
                       "xhs": {"enabled": True}}})
        service._rng = random.Random(11)
        for _ in range(30):
            delta = service._interval_seconds("xhs_search")
            assert 6 * 3600 * 0.8 <= delta <= 6 * 3600 * 1.2

    def test_feed_limit_clamped_to_10_20(self, tmp_path, monkeypatch):
        captured = {}

        def fake_browse(profile, limit=FEED_LIMIT_DEFAULT):
            captured["limit"] = limit
            return []

        import feeds.xhs
        monkeypatch.setattr(feeds.xhs, "browse_feed", fake_browse)
        for configured, expected in ((2, 10), (15, 15), (99, 20)):
            service = self._service(tmp_path, {
                "feed": {"enabled": True, "limit": configured}})
            results = service.run_once(modes=["feed"])
            assert results[0]["status"] == "ok"
            assert captured["limit"] == expected  # 10~20 条语义

    def test_xhs_entries_flow_into_eventmail(self, tmp_path, monkeypatch):
        # feed 一路端到端（browser 面替换为 fixture 卡片）
        cards = parse_feed_cards(FEED_HTML)
        details = {"abc123": parse_note_detail(DETAIL_HTML)}

        def fake_browse(profile, limit=FEED_LIMIT_DEFAULT):
            return card_entries(cards, details, {}, now=1759000000.0)

        import feeds.xhs
        monkeypatch.setattr(feeds.xhs, "browse_feed", fake_browse)
        from feeds.service import FeedsService
        from feeds.store import FeedStore
        from agent.eventmail import EventMailStore
        em = EventMailStore(tmp_path / "eventmail.db")
        service = FeedsService(
            {"enabled": True, "feed": {"enabled": True, "limit": 15}},
            FeedStore(em), clock=lambda: 1759000000.0)
        results = service.run_once(modes=["feed"])
        assert results[0]["status"] == "ok"
        assert results[0]["submitted"] == 3
        pending = em.unsettled_content()
        assert pending[0]["source_id"] == FEED_SOURCE
        em.close()
