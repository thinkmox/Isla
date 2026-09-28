"""小红书适配器（night27-xhs-browser）：随机刷/搜索/帖子详情+评论。

Playwright **延迟 import**（依赖只在 feeds 独立 venv；主 venv 离线
pytest 只走解析纯函数与 fixture）——真浏览器路径不进单测（真实跑
归 owner 验收，PLAN 第 0.5）。解析逻辑全部抽纯函数（stdlib
HTMLParser，机械提取零 LLM）。

登录态：持久化 profile 目录（cookie 跨重启复用；目录在 gitignored
data/ 下）。风控信号（验证码/登录墙/频控文案）→ detect_risk_signal
判定 → 抛 RiskControlSignal → service 该源立即熔断 24h，绝不重试
硬闯、绝不自动解验证码。

**只读不互动红线**：本模块绝不实现点赞/评论/关注/发布/私信——页
面只 goto 与读 DOM，不 click 任何互动元素。
"""
from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from feeds.normalize import normalize_item

# source 命名契约：feeds:<platform>_<mode>
FEED_SOURCE = "feeds:xhs_feed"
SEARCH_SOURCE = "feeds:xhs_search"

# 随机刷取 10~20 条（默认 15）；搜索/评论同知乎面量级
FEED_LIMIT_DEFAULT = 15
SEARCH_LIMIT = 10
COMMENTS_LIMIT = 5
# 随机刷里抓详情+评论的帖子数（正文+高赞评论 enrich）
FEED_DETAIL_COUNT = 5

BASE = "https://www.xiaohongshu.com"
FEED_URL = BASE + "/explore"
SEARCH_URL = BASE + "/search_result?keyword={query}"
PROFILE_ROOT = Path("data") / "feeds-profile"  # 仓库根相对（data/ gitignore）

PLATFORMS = ("xhs", "zhihu")

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")

# ── 风控信号判定（纯函数，fixture 文本即测） ─────────────────────

# 判定表：信号名 → 命中文案（页面文本/URL 包含即判）
RISK_SIGNALS: dict[str, tuple] = {
    "captcha": ("验证码", "captcha", "安全验证"),
    "login_wall": ("请登录", "扫码登录", "登录后操作", "登录查看"),
    "rate_limit": ("操作频繁", "过于频繁", "稍后再试", "访问异常"),
}


def detect_risk_signal(text: str, url: str = "") -> str:
    """页面文本/URL → 风控信号名（"" = 无信号）。按判定表顺序取首
    个命中；大小写不敏感。"""
    haystack = f"{url}\n{text or ''}".lower()
    for name, markers in RISK_SIGNALS.items():
        for marker in markers:
            if marker.lower() in haystack:
                return name
    return ""


# ── 数字解析（机械） ─────────────────────────────────────────────

_CN_COUNT_RE = re.compile(r"^([\d,.]+)\s*(万|w|W)?$")
_THOUSANDS_SEP = re.compile(r",")


def parse_cn_count(text) -> int:
    """「1.2万」/「856」/「1,234」→ int（无法解析 → 0）。"""
    raw = " ".join(str(text or "").split()).replace("赞", "").strip()
    m = _CN_COUNT_RE.match(raw)
    if not m:
        return 0
    number = _THOUSANDS_SEP.sub("", m.group(1))
    try:
        value = float(number)
    except ValueError:
        return 0
    if m.group(2):  # 万/w 单位
        value *= 10000
    return int(value)


# ── 解析纯函数（HTML fixture 驱动，stdlib HTMLParser） ────────────

class _CardCollector(HTMLParser):
    """探索 feed 卡片（2026-09-29 对真实 DOM 校准——上线实测 fixture
    形态失配，见 NOTES）：<section class="note-item" data-note-id=
    "{id}"> 承载卡片；标题在 <a class="title"><span>文本</span></a>；
    赞数在 like-wrapper 内 <span class="count">数字</span>。字段与
    id 是 section 内兄弟/嵌套节点（旧版按 a 内嵌假设全空）。"""

    def __init__(self) -> None:
        super().__init__()
        self.cards: list[dict] = []
        self._note_id = ""
        self._title = ""
        self._likes = 0
        self._field = ""
        self._buffer: list[str] = []

    def _emit(self) -> None:
        if self._note_id:
            self.cards.append({"note_id": self._note_id,
                               "title": self._title,
                               "likes": self._likes})
        self._note_id = ""

    def handle_starttag(self, tag, attrs):
        attrs_d = dict(attrs)
        cls = attrs_d.get("class", "")
        if tag == "section" and "note-item" in cls:
            self._emit()  # 未闭合 section 容错：先落上一张
            self._note_id = attrs_d.get("data-note-id", "")
            self._title, self._likes = "", 0
            return
        if not self._note_id:
            return
        if tag == "a" and "title" in cls:
            self._field, self._buffer = "title", []
        elif tag == "span" and "count" in cls:
            self._field, self._buffer = "like", []

    def handle_data(self, data):
        if self._field:
            self._buffer.append(data)

    def handle_endtag(self, tag):
        if self._field and tag in ("a", "span"):
            text = " ".join("".join(self._buffer).split())
            if self._field == "title":
                self._title = text
            else:
                self._likes = parse_cn_count(text)
            self._field, self._buffer = "", []
        elif tag == "section" and self._note_id:
            self._emit()


class _DetailCollector(HTMLParser):
    """帖子详情：<h1 class="title"> 标题 + <div class="desc"> 正文。"""

    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self.content = ""
        self._field = ""
        self._buffer: list[str] = []

    def handle_starttag(self, tag, attrs):
        cls = dict(attrs).get("class", "")
        if tag == "h1" and "title" in cls:
            self._field, self._buffer = "title", []
        elif tag == "div" and "desc" in cls:
            self._field, self._buffer = "content", []

    def handle_data(self, data):
        if self._field:
            self._buffer.append(data)

    def handle_endtag(self, tag):
        if self._field and tag in ("h1", "div"):
            text = " ".join("".join(self._buffer).split())
            if self._field == "title":
                self.title = text
            else:
                self.content = text
            self._field, self._buffer = "", []


class _CommentCollector(HTMLParser):
    """评论：<div class="comment-item" data-author="甲"> 内
    <span class="like"> 赞 + <p class="content"> 文本。字段先后序
    不敏感——评论块在闭合 </div> 时统一落地（div 计深）。"""

    def __init__(self) -> None:
        super().__init__()
        self.comments: list[dict] = []
        self._author = ""
        self._depth = 0
        self._likes = 0
        self._text = ""
        self._field = ""
        self._buffer: list[str] = []

    def handle_starttag(self, tag, attrs):
        attrs_d = dict(attrs)
        cls = attrs_d.get("class", "")
        if tag == "div" and "comment-item" in cls:
            self._author = attrs_d.get("data-author", "")
            self._depth = 1
            self._likes, self._text = 0, ""
            return
        if not self._author:
            return
        if tag == "div":
            self._depth += 1
        elif tag == "span" and "like" in cls:
            self._field, self._buffer = "like", []
        elif tag == "p" and "content" in cls:
            self._field, self._buffer = "text", []

    def handle_data(self, data):
        if self._field:
            self._buffer.append(data)

    def handle_endtag(self, tag):
        if not self._author:
            return
        if self._field and tag in ("span", "p"):
            text = " ".join("".join(self._buffer).split())
            if self._field == "like":
                self._likes = parse_cn_count(text)
            else:
                self._text = text
            self._field, self._buffer = "", []
        elif tag == "div":
            self._depth -= 1
            if self._depth <= 0:
                self.comments.append({
                    "author": self._author, "likes": self._likes,
                    "text": self._text,
                })
                self._author = ""


def parse_feed_cards(html: str) -> list[dict]:
    parser = _CardCollector()
    parser.feed(html)
    parser.close()
    return parser.cards


def parse_note_detail(html: str) -> dict:
    parser = _DetailCollector()
    parser.feed(html)
    return {"title": parser.title, "content": parser.content}


def parse_comments(html: str) -> list[dict]:
    parser = _CommentCollector()
    parser.feed(html)
    return parser.comments


# ── profile 路径解析（纯函数） ───────────────────────────────────

def profile_dir(platform: str, root: str | Path | None = None) -> Path:
    """平台 → 持久化 profile 目录（<root>/data/feeds-profile/
    <platform>，root 缺省仓库根；gitignore 面；cookie 跨重启复用）。
    未知平台 fail-loud。"""
    if platform not in PLATFORMS:
        raise ValueError(f"未知平台: {platform!r}（须为 {PLATFORMS}）")
    base = (Path(root) if root is not None
            else Path(__file__).resolve().parents[1]) / PROFILE_ROOT
    return base / platform


# ── 正常化组装（解析 → schema 条目） ─────────────────────────────

def card_entries(cards: list[dict], details: dict[str, dict] | None = None,
                 comments: dict[str, list] | None = None,
                 now: float | None = None) -> list[dict]:
    """feed 卡片（+可选详情/评论 enrich）→ 规范条目（mode=feed）。
    无标题卡（视频卡等）跳过——normalize title 非空契约，单卡缺标题
    不炸整轮（2026-09-29 实测校准补强）。"""
    details = details or {}
    comments = comments or {}
    entries: list[dict] = []
    for card in cards:
        detail = details.get(card["note_id"], {})
        title = detail.get("title") or card.get("title") or ""
        if not " ".join(str(title).split()):
            continue
        entries.append(normalize_item({
            "source": FEED_SOURCE,
            "mode": "feed",
            "title": title,
            "content": detail.get("content") or "",
            "comments": comments.get(card["note_id"], []),
            "url": f"{BASE}/explore/{card['note_id']}",
            "stats": {"likes": card.get("likes", 0)},
        }, now=now))
    return entries


def search_result_entries(items: list[dict],
                          now: float | None = None) -> list[dict]:
    """搜索结果（note_id/title/likes）→ 规范条目（mode=search，
    query 由调用方附上——同知乎查询词源）。"""
    entries: list[dict] = []
    for item in items:
        entries.append(normalize_item({
            "source": SEARCH_SOURCE,
            "mode": "search",
            "query": item.get("query") or "",
            "title": item.get("title") or "",
            "content": item.get("content") or "",
            "comments": item.get("comments") or [],
            "url": f"{BASE}/explore/{item.get('note_id', '')}",
            "stats": {"likes": item.get("likes", 0)},
        }, now=now))
    return entries


# ── 浏览器路径（Playwright 延迟 import；不进单测） ────────────────

def _require_playwright():
    try:
        from playwright.sync_api import sync_playwright  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "playwright 未安装（feeds/requirements.txt 独立 venv 安装；"
            "Chromium 二进制 `playwright install chromium` 归 deploy 步）"
        ) from e


def _check_risk_or_raise(page, context: str) -> None:
    """页面文本/URL → 风控信号 → RiskControlSignal（绝不重试硬闯）。"""
    signal = detect_risk_signal(page.url, page.content()[:8000])
    if signal:
        from feeds.service import RiskControlSignal
        raise RiskControlSignal(
            f"小红书风控信号[{signal}]@{context}: {page.url}")


def browse_feed(profile: str | Path, limit: int = FEED_LIMIT_DEFAULT,
                detail_count: int = FEED_DETAIL_COUNT) -> list[dict]:
    """随机刷：探索 feed 取卡（10~20 条语义由 limit 表达）→ 前
    detail_count 条抓详情+高赞评论 enrich → 规范条目。只 goto/读
    DOM，绝不 click 互动元素。"""
    _require_playwright()
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch_persistent_context(
            user_data_dir=str(Path(profile)), headless=True,
            user_agent=_UA, viewport={"width": 1280, "height": 800})
        page = browser.pages[0] if browser.pages \
            else browser.new_page()
        page.goto(FEED_URL, timeout=30000, wait_until="domcontentloaded")
        page.wait_for_timeout(2500)
        _check_risk_or_raise(page, "feed")
        cards = parse_feed_cards(page.content())[:limit]
        details: dict[str, dict] = {}
        comments: dict[str, list] = {}
        for card in cards[:detail_count]:
            note_url = f"{BASE}/explore/{card['note_id']}"
            page.goto(note_url, timeout=30000,
                      wait_until="domcontentloaded")
            page.wait_for_timeout(1500)
            _check_risk_or_raise(page, f"note:{card['note_id']}")
            details[card["note_id"]] = parse_note_detail(page.content())
            comments[card["note_id"]] = parse_comments(
                page.content())[:COMMENTS_LIMIT]
        browser.close()
    return card_entries(cards, details, comments)


def search(query: str, profile: str | Path,
           limit: int = SEARCH_LIMIT) -> list[dict]:
    """搜索：查询词源同知乎 feeds/queries.py（service 组装）。"""
    query = " ".join(str(query or "").split())
    if not query:
        return []
    _require_playwright()
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch_persistent_context(
            user_data_dir=str(Path(profile)), headless=True,
            user_agent=_UA, viewport={"width": 1280, "height": 800})
        page = browser.pages[0] if browser.pages \
            else browser.new_page()
        page.goto(SEARCH_URL.format(query=query), timeout=30000,
                  wait_until="domcontentloaded")
        page.wait_for_timeout(2500)
        _check_risk_or_raise(page, "search")
        cards = parse_feed_cards(page.content())[:limit]
        browser.close()
    return [{"query": query, **card} for card in cards]


def search_entries(query: str, profile: str | Path,
                   limit: int = SEARCH_LIMIT) -> list[dict]:
    """搜索 → 规范条目（source=feeds:xhs_search，mode=search）。"""
    return search_result_entries(
        search(query, profile, limit=limit))
