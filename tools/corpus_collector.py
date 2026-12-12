"""多平台真实口语语料轻量搜集与分型工具（主动表达去定型文用）。

设计定位：
- **小样本、低频、只读不互动**：目标不是批量爬虫，而是从 B站 / 知乎 / 虎扑 /
  贴吧 / 小红书（或本地剪贴/导出文件）按 Topic 轻量采集少量真实用户评论，
  经清洗、过滤、按「表达切入类型」自动初分型后，进入「待初筛池（staging）」，
  由人工在本地 Web 工作台（tools/corpus_workbench.py）初筛后正式入库。
- **原句 + 极简节奏注（混合形态）**：保留清洗后的真实短原评（保留口语断句与
  自然节奏），辅以一句极简 `rhythm_note` 标注骨架，并在渲染 few-shot 片段时
  显式隔离原评论主题，防止模型串味。
- **风控红线**：严格只读，不点赞/不评论/不发帖；单次请求数量极少且带礼貌间隔；
  遇到验证码、登录墙或频控立即停止该平台，绝不重试硬闯或绕过验证。
- **纯函数可离线单测**：所有解析、清洗、过滤、分型、待筛/审核状态迁移与 prompt
  渲染均为纯函数，HTTP / Playwright 依赖延迟 import。
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Iterable, Sequence
from urllib.parse import quote

WORKSPACE = Path(__file__).resolve().parent.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

logger = logging.getLogger("corpus_collector")

DEFAULT_OUT_PATH = WORKSPACE / "data" / "expression_corpus.json"
PROFILE_ROOT = WORKSPACE / "data" / "feeds-profile"

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

# ── 表达类型定义（贴合“有话题的随手聊天”，6 类） ─────────────────

EXPRESSION_CATEGORIES: dict[str, dict[str, str]] = {
    "direct_detail": {
        "label": "直抛细节/反差",
        "description": "不铺垫来源播报，直接抛一个具体细节、数字或反常识反差。",
        "rhythm_note": "直接抛出具体细节或反差，不铺垫来源，结尾利落收住。",
    },
    "short_rant": {
        "label": "短吐槽/情绪反应",
        "description": "带轻微好笑、无语、佩服或扎心的真实口语反应，点到为止。",
        "rhythm_note": "先给自然的情绪反应再顺带点出原因，像跟朋友随口吐槽。",
    },
    "specific_question": {
        "label": "带背景抛问",
        "description": "简短带出背景后抛出一个具体问题，自然邀请对方接话或发表看法。",
        "rhythm_note": "一句背景接一个具体问题，问题贴着细节问，不空泛。",
    },
    "dry_fact": {
        "label": "干货切口/门道分享",
        "description": "用口语顺嘴分享一个有意思的冷知识、规律、实测经验或底层原因。",
        "rhythm_note": "用聊天口吻讲清一个小门道或事实，避免科普报告和总结腔。",
    },
    "skeptical_poke": {
        "label": "轻挑刺/补视角",
        "description": "不杠不吵，顺嘴指出一个容易忽略的漏洞、前提条件或另一面视角。",
        "rhythm_note": "温和地补一个反面视角或前提条件，短句推进，不长篇说教。",
    },
    "casual_connect": {
        "label": "联想/日常挂钩",
        "description": "把眼前话题顺嘴联想到常见日常体验、身边类似情况或形象类比。",
        "rhythm_note": "把话题拉到日常体感或熟悉类比上，语气松弛自然。",
    },
}

# 针对 6 类表达更容易出现的干净中性兴趣/观察/知识搜索词（避开带货软广与键政戾气）
RECOMMENDED_TOPICS: dict[str, list[str]] = {
    "direct_detail": ["博物馆 细节", "老建筑 细节", "历史 真实 巧合", "电影 细节 彩蛋"],
    "short_rant": ["做饭 翻车 搞笑", "养猫 奇怪行为", "软件 离谱 bug", "路标 翻译 搞笑"],
    "specific_question": ["最被低估 电影", "冷门 好书 讨论", "老设计 为什么好用", "旅行 难忘 瞬间"],
    "dry_fact": ["科学现象 常识", "动植物 冷知识", "天文 观测 原理", "语言 词源 冷知识"],
    "skeptical_poke": ["老设计 比现在好用", "看似合理 其实反常识", "经典电影 重看 细节", "科普 误区 纠正"],
    "casual_connect": ["小时候 记忆 瞬间", "坐高铁 飞机 观察", "下雨天 日常", "深夜 散步 偶遇"],
}

CATEGORY_ORDER: tuple[str, ...] = tuple(EXPRESSION_CATEGORIES.keys())
SUPPORTED_PLATFORMS: tuple[str, ...] = (
    "bilibili",
    "zhihu",
    "xhs",
    "hupu",
    "tieba",
)


@dataclass
class RawComment:
    """采集到的单条原始评论（未清洗）。"""

    text: str
    platform: str
    likes: int = 0
    topic_hint: str = ""
    source_url: str = ""
    search_topic: str = ""


@dataclass
class CorpusExample:
    """语料样例（清洗后的真实原句 + 极简节奏注）。"""

    id: str
    text: str
    category: str
    rhythm_note: str
    platform: str
    likes: int = 0
    topic_hint: str = ""
    source_url: str = ""
    search_topic: str = ""
    approved: bool = True


class RiskControlAbort(RuntimeError):
    """遇到平台风控、验证码或登录墙时抛出，立即礼貌停止该平台采集。"""


# ── 账号登录态检测与读取（零打印凭据） ────────────────────────────

def _read_cookie_file(path: Path) -> str:
    """读取 JSON cookie 文件（{"raw": "k=v; ..."} 或 {"z_c0": "..."}），缺失返回空串。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    raw = str(data.get("raw") or "").strip()
    if raw:
        return raw
    pairs = [f"{k}={v}" for k, v in data.items() if isinstance(v, str) and v.strip()]
    return "; ".join(pairs)


def load_platform_cookie(platform: str, profile_root: Path = PROFILE_ROOT) -> str:
    """按平台名读取可选本地 cookie 文件（绝不打印或写日志）。"""
    if platform == "zhihu":
        return _read_cookie_file(profile_root / "zhihu-cookies.json")
    if platform == "bilibili":
        return _read_cookie_file(profile_root / "bilibili-cookies.json")
    if platform == "tieba":
        return _read_cookie_file(profile_root / "tieba-cookies.json")
    if platform == "hupu":
        return _read_cookie_file(profile_root / "hupu-cookies.json")
    return ""


def get_platform_auth_status(profile_root: Path = PROFILE_ROOT) -> dict[str, dict]:
    """返回各平台当前登录态状态（仅状态与指引，不含任何凭据内容）。"""
    xhs_dir = profile_root / "xhs"
    xhs_ready = xhs_dir.exists() and any(xhs_dir.iterdir()) if xhs_dir.exists() else False
    zhihu_ready = bool(load_platform_cookie("zhihu", profile_root))
    bili_ready = bool(load_platform_cookie("bilibili", profile_root))
    tieba_ready = bool(load_platform_cookie("tieba", profile_root))
    return {
        "bilibili": {
            "logged_in": bili_ready,
            "anonymous_ok": True,
            "note": "已加载登录 Cookie" if bili_ready else "热门/评论匿名可用；按 Topic 搜索如遇风控可补 bilibili-cookies.json",
        },
        "zhihu": {
            "logged_in": zhihu_ready,
            "anonymous_ok": False,
            "note": "已加载知乎登录态，支持按 Topic 搜索与评论" if zhihu_ready else "未登录（搜索和回答评论会 403），可运行 python -m feeds.login --platform zhihu 扫码登录",
        },
        "xhs": {
            "logged_in": xhs_ready,
            "anonymous_ok": False,
            "note": "已检测到持久化浏览器登录态（data/feeds-profile/xhs）" if xhs_ready else "未检测到登录态，可运行 python -m feeds.login --platform xhs 扫码登录",
        },
        "hupu": {
            "logged_in": False,
            "anonymous_ok": True,
            "note": "步行街热帖亮评匿名可用（无需登录）",
        },
        "tieba": {
            "logged_in": tieba_ready,
            "anonymous_ok": False,
            "note": "已加载贴吧 Cookie" if tieba_ready else "匿名常触发 403/百度安全验证，建议配置 tieba-cookies.json 或使用粘贴导入",
        },
    }


# ── 文本清洗与质量过滤（纯函数） ──────────────────────────────────

_REPLY_PREFIX_RE = re.compile(r"^\s*回复\s*@?[^:：\s]{1,30}\s*[:：]\s*")
_AT_MENTION_RE = re.compile(r"@[\w\u4e00-\u9fff\-_]{1,30}\s*")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BRACKET_EMOJI_RE = re.compile(r"\[[^\]]{1,12}\]")
_MULTI_SPACE_RE = re.compile(r"[ \t\u3000]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{2,}")
_PURE_PUNCT_OR_DIGIT_RE = re.compile(r"^[\W\d_a-zA-Z]+$")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_NOISE_PATTERNS: tuple[str, ...] = (
    # 水贴/刷屏/引流/软广带货
    "点赞过", "热评第一", "前排", "火钳刘明", "蹲一个", "踢我一下",
    "互粉", "私信我", "私我", "加我微信", "加v", "加V", "主页有", "置顶",
    "点击链接", "抽奖", "转发抽奖", "求赞", "借楼", "插眼", "带货",
    "闭眼入", "冲就完了", "已下单", "已回购", "无限回购", "求链接", "发链接",
    "拼夕夕", "某宝", "某东", "旗舰店", "优惠券", "领券", "薅羊毛", "种草",
    "广子", "恰饭", "团购", "代购", "微商", "扫码", "客服", "下单",
    # 脏话/人身攻击/引战仇恨/群体对立
    "傻逼", "煞笔", "脑残", "智障", "滚蛋", "妈的", "草泥马",
    "nmsl", "sb", "操你", "死妈", "去死", "恶心死了", "垃圾人", "下头",
    "普信", "蝻", "拳师", "女拳", "田园女", "舔狗", "龟男", "国男", "国女",
    "捞女", "彩礼", "汉奸", "卖国", "狗腿子", "滚出中国", "低端人口",
    "蠢货", "废物", "神经病", "有病吧", "闭嘴", "晦气",
)

_TEMPLATE_LIKE_PREFIXES: tuple[str, ...] = (
    "这篇文章", "文章介绍了", "文章讲了", "报道称", "总而言之", "综上所述",
    "第一，", "1.", "一、",
)


def clean_comment(text: str) -> str:
    """清洗原始评论：去 HTML、去回复头/@提及/URL/平台表情标签，规范空白。"""
    s = html.unescape(str(text or ""))
    s = _HTML_TAG_RE.sub(" ", s)
    s = _REPLY_PREFIX_RE.sub("", s)
    s = _AT_MENTION_RE.sub("", s)
    s = _URL_RE.sub("", s)
    s = _BRACKET_EMOJI_RE.sub("", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _MULTI_SPACE_RE.sub(" ", s)
    s = _MULTI_NEWLINE_RE.sub("\n", s)
    s = s.strip().strip("「」『』\"'")
    return s.strip()


def is_good_candidate(
    text: str,
    *,
    min_chars: int = 20,
    max_chars: int = 160,
) -> bool:
    """判断清洗后的评论是否适合作为主动表达语料样例。"""
    if not text:
        return False
    length = len(text)
    if length < min_chars or length > max_chars:
        return False
    cjk_count = len(_CJK_RE.findall(text))
    if cjk_count < 10 or (cjk_count / max(length, 1)) < 0.45:
        return False
    if _PURE_PUNCT_OR_DIGIT_RE.match(text):
        return False
    if text.count("\n") >= 3:
        return False
    lowered = text.lower()
    if any(pat.lower() in lowered for pat in _NOISE_PATTERNS):
        return False
    if any(text.startswith(prefix) for prefix in _TEMPLATE_LIKE_PREFIXES):
        return False
    return True


def text_fingerprint(text: str) -> str:
    """用于去重与淘汰记忆的归一化指纹（去标点空白后取前 12 位 sha1）。"""
    norm = re.sub(r"[\W_]+", "", text.lower())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:12]


# ── 表达类型启发式分型（纯函数，零 LLM 依赖） ─────────────────────

_QUESTION_CUES = ("吗", "呢", "嘛", "啥", "怎么", "为啥", "为什么", "有没有", "有人", "是不是", "到底")
_SKEPTICAL_CUES = (
    "但是", "不过", "其实", "问题在于", "前提是", "话虽如此", "未必",
    "不一定", "别忘了", "忽略了", "反过来", "另一面", "说白了", "本质上",
)
_RANT_CUES = (
    "离谱", "笑死", "绷不住", "无语", "绝了", "真服了", "太抽象", "好家伙",
    "离大谱", "头大", "破防", "受不了", "救命", "离谱到", "哈哈", "难绷",
)
_CONNECT_CUES = (
    "想起", "让我想起", "就跟", "就像", "跟我", "我身边", "之前也", "以前也",
    "每次", "一到", "简直就是", "妥妥的", "一样", "似曾相识",
)
_DRY_FACT_CUES = (
    "原理", "因为", "原因", "实际上", "其实是因为", "成本", "底层", "机制",
    "逻辑", "数据", "测试", "实测", "经验", "业内", "行业", "一般都是", "主要是",
)
_DETAIL_CUES = (
    "居然", "竟然", "没想到", "才发现", "仔细看", "关键是", "最搞笑的是",
    "最离谱的是", "甚至", "连", "直接", "硬是", "结果",
)
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:%|倍|万|亿|块|元|年|天|小时|分钟|次|个)")


def classify_comment(text: str) -> tuple[str, str]:
    """根据口语特征将清洗后的评论归入 6 类表达切入方式，返回 (category, rhythm_note)。"""
    scores: dict[str, float] = {cat: 0.0 for cat in CATEGORY_ORDER}

    q_marks = text.count("？") + text.count("?")
    if q_marks >= 1:
        scores["specific_question"] += 2.2
    if any(cue in text for cue in _QUESTION_CUES):
        scores["specific_question"] += 1.0
    if text.endswith(("？", "?")):
        scores["specific_question"] += 1.2

    scores["skeptical_poke"] += sum(1.1 for cue in _SKEPTICAL_CUES if cue in text)
    scores["short_rant"] += sum(1.2 for cue in _RANT_CUES if cue in text)
    if "！" in text or "!" in text:
        scores["short_rant"] += 0.6

    scores["casual_connect"] += sum(1.2 for cue in _CONNECT_CUES if cue in text)
    scores["dry_fact"] += sum(1.1 for cue in _DRY_FACT_CUES if cue in text)
    if _NUMBER_RE.search(text):
        scores["dry_fact"] += 0.8
        scores["direct_detail"] += 1.0

    scores["direct_detail"] += sum(1.1 for cue in _DETAIL_CUES if cue in text)

    best_cat = max(CATEGORY_ORDER, key=lambda c: scores[c])
    if scores[best_cat] <= 0.0:
        best_cat = "direct_detail" if len(text) <= 75 else "casual_connect"
    return best_cat, EXPRESSION_CATEGORIES[best_cat]["rhythm_note"]


# ── HTTP 轻量封装（延迟 import httpx） ────────────────────────────

def default_http_get(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> bytes:
    """默认只读 HTTP GET（httpx 延迟 import，测试可注入 stub）。"""
    import httpx  # noqa: PLC0415

    req_headers = {"User-Agent": _UA}
    if headers:
        req_headers.update(headers)
    resp = httpx.get(
        url,
        headers=req_headers,
        timeout=timeout,
        follow_redirects=True,
    )
    resp.raise_for_status()
    return resp.content


# ── 平台 1：B站（热门 + 按 Topic 搜索视频热评，纯只读） ──────────

BILI_POPULAR_URL = "https://api.bilibili.com/x/web-interface/popular?ps={ps}&pn=1"
BILI_SEARCH_URL = (
    "https://api.bilibili.com/x/web-interface/search/type"
    "?search_type=video&keyword={kw}&page=1&page_size={ps}"
)
BILI_REPLY_URL = "https://api.bilibili.com/x/v2/reply?type=1&oid={aid}&sort=2&ps={ps}&pn=1"


def parse_bilibili_popular(data: dict) -> list[dict]:
    """解析 B站热门视频列表 JSON → [{"aid": int, "title": str, "url": str}]。"""
    if not isinstance(data, dict):
        return []
    code = data.get("code")
    if code not in (None, 0):
        raise RiskControlAbort(f"bilibili popular returned code={code}: {data.get('message', '')}")
    items = (data.get("data") or {}).get("list") or []
    out: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        aid = item.get("aid")
        title = str(item.get("title") or "").strip()
        bvid = str(item.get("bvid") or "").strip()
        if aid:
            out.append({
                "aid": int(aid),
                "title": title,
                "url": f"https://www.bilibili.com/video/{bvid}" if bvid else f"https://www.bilibili.com/video/av{aid}",
            })
    return out


def parse_bilibili_search(data: dict) -> list[dict]:
    """解析 B站视频搜索 JSON → [{"aid": int, "title": str, "url": str}]。"""
    if not isinstance(data, dict):
        return []
    code = data.get("code")
    if code not in (None, 0):
        raise RiskControlAbort(f"bilibili search returned code={code}: {data.get('message', '')}")
    items = (data.get("data") or {}).get("result") or []
    out: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        aid = item.get("aid") or item.get("id")
        title = _HTML_TAG_RE.sub("", html.unescape(str(item.get("title") or ""))).strip()
        bvid = str(item.get("bvid") or "").strip()
        if aid:
            out.append({
                "aid": int(aid),
                "title": title,
                "url": f"https://www.bilibili.com/video/{bvid}" if bvid else f"https://www.bilibili.com/video/av{aid}",
            })
    return out


def parse_bilibili_replies(
    data: dict,
    *,
    topic_hint: str = "",
    source_url: str = "",
    search_topic: str = "",
) -> list[RawComment]:
    """解析 B站热评 JSON → list[RawComment]。"""
    if not isinstance(data, dict):
        return []
    code = data.get("code")
    if code not in (None, 0):
        raise RiskControlAbort(f"bilibili reply returned code={code}: {data.get('message', '')}")
    payload = data.get("data") or {}
    replies = list(payload.get("hots") or []) + list(payload.get("replies") or [])
    out: list[RawComment] = []
    seen_rpid: set[int] = set()
    for rep in replies:
        if not isinstance(rep, dict):
            continue
        rpid = rep.get("rpid")
        if isinstance(rpid, int):
            if rpid in seen_rpid:
                continue
            seen_rpid.add(rpid)
        msg = str(((rep.get("content") or {}).get("message")) or "").strip()
        likes = int(rep.get("like") or 0)
        if msg:
            out.append(RawComment(
                text=msg,
                platform="bilibili",
                likes=likes,
                topic_hint=topic_hint,
                source_url=source_url,
                search_topic=search_topic,
            ))
    return out


def collect_bilibili(
    *,
    topic: str = "",
    max_posts: int = 2,
    comments_per_post: int = 12,
    delay_s: float = 1.0,
    fetcher: Callable[..., bytes] = default_http_get,
) -> list[RawComment]:
    """轻量采集 B站视频下的高赞评论（支持按 topic 搜索，或默认热门视频）。"""
    cookie = load_platform_cookie("bilibili")
    base_headers = {"Referer": "https://www.bilibili.com/"}
    if cookie:
        base_headers["Cookie"] = cookie

    topic = topic.strip()
    if topic:
        search_headers = dict(base_headers, Referer="https://search.bilibili.com/")
        # B站搜索接口若无 buvid3 可能返回 -412，优雅提示登录
        raw = fetcher(
            BILI_SEARCH_URL.format(kw=quote(topic), ps=max(max_posts, 5)),
            headers=search_headers,
        )
        posts = parse_bilibili_search(json.loads(raw.decode("utf-8", errors="replace")))[:max_posts]
    else:
        raw = fetcher(
            BILI_POPULAR_URL.format(ps=max(max_posts, 5)),
            headers=dict(base_headers, Referer="https://www.bilibili.com/v/popular/all"),
        )
        posts = parse_bilibili_popular(json.loads(raw.decode("utf-8", errors="replace")))[:max_posts]

    results: list[RawComment] = []
    for idx, post in enumerate(posts):
        if idx > 0 and delay_s > 0:
            time.sleep(delay_s)
        reply_raw = fetcher(
            BILI_REPLY_URL.format(aid=post["aid"], ps=comments_per_post),
            headers=dict(base_headers, Referer=post["url"]),
        )
        reply_json = json.loads(reply_raw.decode("utf-8", errors="replace"))
        results.extend(parse_bilibili_replies(
            reply_json,
            topic_hint=post["title"],
            source_url=post["url"],
            search_topic=topic,
        ))
    return results


# ── 平台 2：知乎（复用 feeds/zhihu.py 搜索与评论，纯只读） ────────

ZHIHU_HOTLIST_URL = "https://api.zhihu.com/topstory/hot-list"
ZHIHU_SEARCH_URL = "https://www.zhihu.com/api/v4/search_v3?t=general&q={q}&correlation=0&limit={limit}"
ZHIHU_QUESTION_ANSWERS_URL = (
    "https://www.zhihu.com/api/v4/questions/{qid}/answers"
    "?limit={limit}&offset=0&sort_by=default&include=content,voteup_count"
)
ZHIHU_ANSWER_COMMENTS_URL = (
    "https://api.zhihu.com/answers/{aid}/comments?limit={limit}&order=agree"
)


def parse_zhihu_hotlist_questions(data: dict | list) -> list[dict]:
    items = data.get("data", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    out: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        target = item.get("target") or item
        if not isinstance(target, dict):
            continue
        qid = str(target.get("id") or "").strip()
        title = str(target.get("title") or "").strip()
        excerpt = str(target.get("excerpt") or "").strip()
        if qid and title:
            out.append({
                "qid": qid,
                "title": title,
                "excerpt": excerpt,
                "url": f"https://www.zhihu.com/question/{qid}",
            })
    return out


def parse_zhihu_search_answers(data: dict) -> list[dict]:
    """解析知乎 search_v3 JSON → [{"answer_id": str, "title": str, "url": str}]。"""
    if not isinstance(data, dict):
        return []
    if data.get("error"):
        raise RiskControlAbort(f"zhihu search error: {data['error']}")
    out: list[dict] = []
    for row in data.get("data") or []:
        obj = row.get("object") if isinstance(row, dict) else None
        if not isinstance(obj, dict):
            continue
        if obj.get("type") not in ("answer", "search_result_answer"):
            continue
        aid = str(obj.get("id") or "").strip()
        raw_title = (
            obj.get("title")
            or (obj.get("question") or {}).get("name")
            or (row.get("highlight") or {}).get("title")
            or ""
        )
        title = _HTML_TAG_RE.sub("", html.unescape(str(raw_title))).strip()
        if aid:
            out.append({
                "answer_id": aid,
                "title": title,
                "url": f"https://www.zhihu.com/answer/{aid}",
            })
    return out


def parse_zhihu_comments(
    data: dict,
    *,
    topic_hint: str = "",
    source_url: str = "",
    search_topic: str = "",
) -> list[RawComment]:
    if not isinstance(data, dict):
        return []
    if data.get("error"):
        raise RiskControlAbort(f"zhihu api error: {data['error']}")
    rows = data.get("data") or []
    out: list[RawComment] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        content = str(row.get("content") or "").strip()
        likes = int(row.get("vote_count") or row.get("like_count") or 0)
        if content:
            out.append(RawComment(
                text=content,
                platform="zhihu",
                likes=likes,
                topic_hint=topic_hint,
                source_url=source_url,
                search_topic=search_topic,
            ))
    return out


def collect_zhihu(
    *,
    topic: str = "",
    max_posts: int = 2,
    comments_per_post: int = 12,
    delay_s: float = 1.0,
    fetcher: Callable[..., bytes] = default_http_get,
) -> list[RawComment]:
    """轻量采集知乎评论：有 topic 时走 search_v3 找高赞回答的评论（需登录态）；否则走热榜。"""
    cookie = load_platform_cookie("zhihu")
    headers = {"Referer": "https://www.zhihu.com/search" if topic else "https://www.zhihu.com/hot"}
    if cookie:
        headers["Cookie"] = cookie

    topic = topic.strip()
    results: list[RawComment] = []

    if topic:
        if not cookie:
            raise RiskControlAbort("知乎按 Topic 搜索需要登录态，请先运行 python -m feeds.login --platform zhihu")
        raw = fetcher(ZHIHU_SEARCH_URL.format(q=quote(topic), limit=max(max_posts * 2, 6)), headers=headers)
        answers = parse_zhihu_search_answers(json.loads(raw.decode("utf-8", errors="replace")))[:max_posts]
        for idx, ans in enumerate(answers):
            if idx > 0 and delay_s > 0:
                time.sleep(delay_s)
            c_raw = fetcher(
                ZHIHU_ANSWER_COMMENTS_URL.format(aid=ans["answer_id"], limit=comments_per_post),
                headers=headers,
            )
            results.extend(parse_zhihu_comments(
                json.loads(c_raw.decode("utf-8", errors="replace")),
                topic_hint=ans["title"],
                source_url=ans["url"],
                search_topic=topic,
            ))
        return results

    raw = fetcher(ZHIHU_HOTLIST_URL, headers=headers)
    questions = parse_zhihu_hotlist_questions(json.loads(raw.decode("utf-8", errors="replace")))[:max_posts]
    for idx, q in enumerate(questions):
        if idx > 0 and delay_s > 0:
            time.sleep(delay_s)
        try:
            ans_raw = fetcher(
                ZHIHU_QUESTION_ANSWERS_URL.format(qid=q["qid"], limit=2),
                headers=headers,
            )
            ans_data = json.loads(ans_raw.decode("utf-8", errors="replace"))
            for ans in (ans_data.get("data") or [])[:2]:
                aid = ans.get("id")
                if not aid:
                    continue
                if delay_s > 0:
                    time.sleep(delay_s * 0.5)
                c_raw = fetcher(
                    ZHIHU_ANSWER_COMMENTS_URL.format(aid=aid, limit=comments_per_post),
                    headers=headers,
                )
                results.extend(parse_zhihu_comments(
                    json.loads(c_raw.decode("utf-8", errors="replace")),
                    topic_hint=q["title"],
                    source_url=q["url"],
                ))
        except RiskControlAbort:
            raise
        except Exception as exc:
            logger.info("zhihu answers/comments skipped for qid=%s: %s", q["qid"], exc)
            if q["excerpt"]:
                results.append(RawComment(
                    text=q["excerpt"],
                    platform="zhihu",
                    likes=0,
                    topic_hint=q["title"],
                    source_url=q["url"],
                ))
    return results


# ── 平台 3：虎扑（步行街热帖亮评，纯只读） ────────────────────────

HUPU_HOT_URL = "https://bbs.hupu.com/bxj-hot"
_HUPU_THREAD_RE = re.compile(r'href="(/(?:\d+)\.html)"[^>]*>([^<]{4,120})<', re.I)


class _HupuReplyParser(HTMLParser):
    """提取虎扑帖子页中的亮评/回帖正文（跳过 quote-thread 引用与操作栏，提取亮了赞数）。"""

    def __init__(self) -> None:
        super().__init__()
        self.replies: list[tuple[str, int]] = []
        self._in_reply_item = 0
        self._skip_depth = 0
        self._content_depth = 0
        self._todo_depth = 0
        self._cur_chunks: list[str] = []
        self._cur_todo: list[str] = []
        self._buf: list[str] = []

    def _flush_reply(self) -> None:
        deduped: list[str] = []
        for chunk in self._cur_chunks:
            norm = " ".join(chunk.split())
            if norm and norm not in deduped:
                deduped.append(norm)
        text = " ".join(deduped).strip()
        likes = 0
        m = re.search(r"亮了\(\s*(\d+)\s*\)", "".join(self._cur_todo))
        if m:
            likes = int(m.group(1))
        if text:
            self.replies.append((text, likes))
        self._cur_chunks = []
        self._cur_todo = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_d = dict(attrs)
        cls = attrs_d.get("class") or ""

        if self._in_reply_item == 0:
            if "post-reply-list-content" in cls:
                self._in_reply_item = 1
                self._cur_chunks = []
                self._cur_todo = []
            return

        self._in_reply_item += 1

        if self._skip_depth > 0:
            self._skip_depth += 1
            return
        if "quote-thread" in cls or "index_quote" in cls:
            self._skip_depth = 1
            return

        if self._todo_depth > 0:
            self._todo_depth += 1
            return
        if "todo-list" in cls:
            self._todo_depth = 1
            return

        if self._content_depth > 0:
            self._content_depth += 1
            if tag in ("p", "br", "div"):
                self._buf.append(" ")
            return
        if "thread-content-detail" in cls or "reply-content" in cls:
            self._content_depth = 1
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if self._in_reply_item == 0:
            return
        if self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._todo_depth > 0:
            self._todo_depth -= 1
        elif self._content_depth > 0:
            self._content_depth -= 1
            if self._content_depth == 0:
                piece = "".join(self._buf).strip()
                if piece:
                    self._cur_chunks.append(piece)
                self._buf = []

        self._in_reply_item -= 1
        if self._in_reply_item == 0:
            self._flush_reply()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._todo_depth > 0:
            self._cur_todo.append(data)
        elif self._content_depth > 0:
            self._buf.append(data)


def parse_hupu_hot_threads(page_html: str) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for path, title in _HUPU_THREAD_RE.findall(page_html or ""):
        url = f"https://bbs.hupu.com{path}"
        if url in seen:
            continue
        seen.add(url)
        clean_title = html.unescape(title).strip()
        if clean_title:
            out.append({"url": url, "title": clean_title})
    return out


def parse_hupu_thread_replies(
    page_html: str,
    *,
    topic_hint: str = "",
    source_url: str = "",
    search_topic: str = "",
) -> list[RawComment]:
    lowered = (page_html or "").lower()
    if "验证码" in lowered or "安全验证" in lowered:
        raise RiskControlAbort("hupu triggered verification page")

    m = re.search(r'<script[^>]+id="__NEXT_DATA__"[^>]*>(.*?)</script>', page_html or "", re.S)
    out: list[RawComment] = []
    if m:
        try:
            next_data = json.loads(m.group(1))
            out.extend(_extract_hupu_next_data_replies(
                next_data, topic_hint=topic_hint, source_url=source_url, search_topic=search_topic,
            ))
        except ValueError:
            pass

    if not out:
        parser = _HupuReplyParser()
        parser.feed(page_html or "")
        for text, likes in parser.replies:
            out.append(RawComment(
                text=text,
                platform="hupu",
                likes=likes,
                topic_hint=topic_hint,
                source_url=source_url,
                search_topic=search_topic,
            ))
    return out


def _extract_hupu_next_data_replies(
    node: object,
    *,
    topic_hint: str,
    source_url: str,
    search_topic: str = "",
) -> list[RawComment]:
    found: list[RawComment] = []
    if isinstance(node, dict):
        for key in ("lightReplies", "light_replies", "replies"):
            val = node.get(key)
            if isinstance(val, list):
                for item in val:
                    if not isinstance(item, dict):
                        continue
                    content = str(item.get("content") or "").strip()
                    likes = int(item.get("lightCount") or item.get("light_count") or 0)
                    if content:
                        found.append(RawComment(
                            text=content,
                            platform="hupu",
                            likes=likes,
                            topic_hint=topic_hint,
                            source_url=source_url,
                            search_topic=search_topic,
                        ))
        for val in node.values():
            if isinstance(val, (dict, list)):
                found.extend(_extract_hupu_next_data_replies(
                    val, topic_hint=topic_hint, source_url=source_url, search_topic=search_topic,
                ))
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, (dict, list)):
                found.extend(_extract_hupu_next_data_replies(
                    item, topic_hint=topic_hint, source_url=source_url, search_topic=search_topic,
                ))
    return found


def collect_hupu(
    *,
    topic: str = "",
    max_posts: int = 2,
    comments_per_post: int = 12,
    delay_s: float = 1.0,
    fetcher: Callable[..., bytes] = default_http_get,
) -> list[RawComment]:
    """轻量采集虎扑步行街热帖亮评（若指定 topic 则优先匹配标题含关键词的热帖）。"""
    raw = fetcher(HUPU_HOT_URL, headers={"Referer": "https://bbs.hupu.com/"})
    threads = parse_hupu_hot_threads(raw.decode("utf-8", errors="replace"))
    topic = topic.strip()
    if topic:
        terms = [t for t in re.split(r"\s+", topic) if t]
        matched = [th for th in threads if any(t.lower() in th["title"].lower() for t in terms)]
        selected = (matched + [th for th in threads if th not in matched])[:max_posts]
    else:
        selected = threads[:max_posts]

    results: list[RawComment] = []
    for idx, th in enumerate(selected):
        if idx > 0 and delay_s > 0:
            time.sleep(delay_s)
        page_raw = fetcher(th["url"], headers={"Referer": HUPU_HOT_URL})
        replies = parse_hupu_thread_replies(
            page_raw.decode("utf-8", errors="replace"),
            topic_hint=th["title"],
            source_url=th["url"],
            search_topic=topic,
        )
        results.extend(replies[:comments_per_post])
    return results


# ── 平台 4：贴吧（公开贴吧列表 + 帖子楼层，纯只读） ───────────────

TIEBA_LIST_URL = "https://tieba.baidu.com/f?kw={kw}&ie=utf-8"
_TIEBA_THREAD_RE = re.compile(r'href="(/p/\d+)"[^>]*title="([^"]{4,120})"', re.I)


class _TiebaPostParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.posts: list[str] = []
        self._depth = 0
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_d = dict(attrs)
        cls = attrs_d.get("class") or ""
        if self._depth > 0:
            self._depth += 1
            if tag == "br":
                self._buf.append("\n")
            return
        if "d_post_content" in cls:
            self._depth = 1
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if self._depth > 0:
            self._depth -= 1
            if self._depth == 0:
                text = "".join(self._buf).strip()
                if text:
                    self.posts.append(text)
                self._buf = []

    def handle_data(self, data: str) -> None:
        if self._depth > 0:
            self._buf.append(data)


def _check_tieba_risk(page_html: str) -> None:
    lowered = (page_html or "").lower()
    if any(k in lowered for k in ("百度安全验证", "wappass.baidu.com", "请完成安全验证", "captcha")):
        raise RiskControlAbort("tieba triggered baidu security verification")


def parse_tieba_threads(page_html: str) -> list[dict]:
    _check_tieba_risk(page_html)
    seen: set[str] = set()
    out: list[dict] = []
    for path, title in _TIEBA_THREAD_RE.findall(page_html or ""):
        url = f"https://tieba.baidu.com{path}"
        if url in seen:
            continue
        seen.add(url)
        out.append({"url": url, "title": html.unescape(title).strip()})
    return out


def parse_tieba_posts(
    page_html: str,
    *,
    topic_hint: str = "",
    source_url: str = "",
    search_topic: str = "",
) -> list[RawComment]:
    _check_tieba_risk(page_html)
    parser = _TiebaPostParser()
    parser.feed(page_html or "")
    replies = parser.posts[1:] if len(parser.posts) > 1 else parser.posts
    return [
        RawComment(
            text=text,
            platform="tieba",
            likes=0,
            topic_hint=topic_hint,
            source_url=source_url,
            search_topic=search_topic,
        )
        for text in replies
    ]


TIEBA_MG_LIST_URL = "https://tieba.baidu.com/mg/f/getFrsData?kw={kw}&rn=10&pn=1&is_good=0&cid=0&sort_type=0"
TIEBA_MG_POST_URL = "https://tieba.baidu.com/mg/p/getPbData?kz={tid}&pn=1&rn={rn}"


def parse_tieba_mg_threads(data: dict) -> list[dict]:
    """解析贴吧移动版 JSON 吧列表 → [{"tid": str, "url": str, "title": str}]。"""
    if not isinstance(data, dict):
        return []
    tlist = (data.get("data") or {}).get("thread_list") or []
    out: list[dict] = []
    for item in tlist:
        if not isinstance(item, dict):
            continue
        tid = str(item.get("tid") or item.get("id") or "").strip()
        title = str(item.get("title") or "").strip()
        if tid and title:
            out.append({"tid": tid, "url": f"https://tieba.baidu.com/p/{tid}", "title": title})
    return out


def parse_tieba_mg_posts(
    data: dict,
    *,
    topic_hint: str = "",
    source_url: str = "",
    search_topic: str = "",
) -> list[RawComment]:
    """解析贴吧移动版 JSON 帖子楼层回复 → list[RawComment]。"""
    if not isinstance(data, dict):
        return []
    plist = (data.get("data") or {}).get("post_list") or []
    # 跳过 1 楼主贴，优先取楼层回复
    replies = plist[1:] if len(plist) > 1 else plist
    out: list[RawComment] = []
    for post in replies:
        if not isinstance(post, dict):
            continue
        chunks: list[str] = []
        for seg in (post.get("content") or []):
            if isinstance(seg, dict) and seg.get("type") in (0, "0"):
                txt = str(seg.get("text") or "").strip()
                if txt:
                    chunks.append(txt)
        text = " ".join(chunks).strip()
        likes = int((post.get("agree") or {}).get("agree_num") or 0) if isinstance(post.get("agree"), dict) else 0
        if text:
            out.append(RawComment(
                text=text,
                platform="tieba",
                likes=likes,
                topic_hint=topic_hint,
                source_url=source_url,
                search_topic=search_topic,
            ))
    return out


def collect_tieba(
    *,
    topic: str = "数码",
    max_posts: int = 2,
    comments_per_post: int = 12,
    delay_s: float = 1.2,
    fetcher: Callable[..., bytes] = default_http_get,
) -> list[RawComment]:
    kw = (topic or "数码").strip().split()[0]
    cookie = load_platform_cookie("tieba")
    headers = {"Referer": "https://tieba.baidu.com/"}
    if cookie:
        headers["Cookie"] = cookie

    # 优先走移动版 JSON 接口（PC 页现为 JS 壳子）
    mg_raw = fetcher(TIEBA_MG_LIST_URL.format(kw=quote(kw)), headers=headers)
    try:
        mg_json = json.loads(mg_raw.decode("utf-8", errors="replace"))
        threads = parse_tieba_mg_threads(mg_json)
    except ValueError:
        threads = []

    if threads:
        # 优先跳过置顶水贴/练级楼，挑真实讨论帖
        normal = [t for t in threads if not any(w in t["title"] for w in ("练级", "水楼", "吧规", "交易"))]
        chosen = (normal + [t for t in threads if t not in normal])[:max_posts]
        results: list[RawComment] = []
        for idx, th in enumerate(chosen):
            if idx > 0 and delay_s > 0:
                time.sleep(delay_s)
            p_raw = fetcher(
                TIEBA_MG_POST_URL.format(tid=th["tid"], rn=max(comments_per_post + 2, 10)),
                headers=dict(headers, Referer=th["url"]),
            )
            p_json = json.loads(p_raw.decode("utf-8", errors="replace"))
            results.extend(parse_tieba_mg_posts(
                p_json,
                topic_hint=th["title"],
                source_url=th["url"],
                search_topic=kw,
            )[:comments_per_post])
        return results

    # 兜底 PC HTML
    list_url = TIEBA_LIST_URL.format(kw=quote(kw))
    raw = fetcher(list_url, headers=headers)
    html_threads = parse_tieba_threads(raw.decode("utf-8", errors="replace"))[:max_posts]
    results = []
    for idx, th in enumerate(html_threads):
        if idx > 0 and delay_s > 0:
            time.sleep(delay_s)
        page_raw = fetcher(th["url"], headers=dict(headers, Referer=list_url))
        posts = parse_tieba_posts(
            page_raw.decode("utf-8", errors="replace"),
            topic_hint=th["title"],
            source_url=th["url"],
            search_topic=kw,
        )
        results.extend(posts[:comments_per_post])
    return results


# ── 平台 5：小红书（复用 feeds/xhs.py 持久化登录态，支持按 Topic 搜索） ──

def collect_xhs(
    *,
    topic: str = "",
    max_posts: int = 2,
    comments_per_post: int = 10,
) -> list[RawComment]:
    """复用 feeds/xhs.py 持久化登录态只读采集：有 topic 走搜索→读少量帖子评论；否则走 browse_feed。"""
    try:
        from feeds import xhs as feeds_xhs  # noqa: PLC0415
    except Exception as exc:
        raise RiskControlAbort(f"feeds.xhs unavailable: {exc}") from exc

    profile_dir = PROFILE_ROOT / "xhs"
    if not profile_dir.exists():
        raise RiskControlAbort(
            f"未找到小红书持久化登录态 ({profile_dir})，请先运行 python -m feeds.login --platform xhs"
        )

    topic = topic.strip()
    results: list[RawComment] = []

    if not topic:
        try:
            items = feeds_xhs.browse_feed(
                profile=profile_dir,
                limit=max(max_posts, 4),
                detail_count=max_posts,
            )
        except Exception as exc:
            raise RiskControlAbort(f"小红书只读浏览中止: {exc}") from exc
        for item in items:
            title = str(item.get("title") or "").strip()
            url = str(item.get("url") or "").strip()
            for c in (item.get("comments") or [])[:comments_per_post]:
                text = str(c.get("text") if isinstance(c, dict) else c or "").strip()
                likes = int(c.get("likes") or 0) if isinstance(c, dict) else 0
                if text:
                    results.append(RawComment(
                        text=text,
                        platform="xhs",
                        likes=likes,
                        topic_hint=title,
                        source_url=url,
                    ))
        return results

    # 按 Topic 搜索并只打开前 max_posts 条帖子读取评论（单浏览器会话，减少风控）
    try:
        feeds_xhs._require_playwright()
        from playwright.sync_api import sync_playwright  # noqa: PLC0415
    except Exception as exc:
        raise RiskControlAbort(f"Playwright 不可用: {exc}") from exc

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch_persistent_context(
                user_data_dir=str(profile_dir),
                headless=True,
                user_agent=_UA,
                viewport={"width": 1280, "height": 800},
            )
            try:
                page = browser.pages[0] if browser.pages else browser.new_page()
                page.goto(
                    feeds_xhs.SEARCH_URL.format(query=quote(topic)),
                    timeout=30000,
                    wait_until="domcontentloaded",
                )
                page.wait_for_timeout(3000)
                feeds_xhs._check_risk_or_raise(page, "search")
                # 提取带 xsec_token 的真实笔记链接（裸 /explore/{id} 无 token 不渲染评论区）
                dom_cards = page.eval_on_selector_all(
                    "section.note-item",
                    """els => els.map(sec => {
                        const aTok = sec.querySelector("a[href*='xsec_token']");
                        const aExp = sec.querySelector("a[href*='/explore/']");
                        const titleEl = sec.querySelector("a.title, .title span, .footer .title");
                        const href = (aTok && aTok.getAttribute('href')) || (aExp && aExp.getAttribute('href')) || '';
                        const title = titleEl ? (titleEl.innerText || '').trim() : '';
                        return {href, title};
                    }).filter(x => x.href)""",
                )
                targets: list[tuple[str, str]] = []
                seen_urls: set[str] = set()
                for c in dom_cards:
                    href = str(c.get("href") or "")
                    if href.startswith("/search_result/"):
                        href = "/explore/" + href[len("/search_result/"):]
                    full_url = href if href.startswith("http") else (feeds_xhs.BASE + href)
                    if full_url not in seen_urls:
                        seen_urls.add(full_url)
                        targets.append((full_url, str(c.get("title") or "").strip()))
                    if len(targets) >= max_posts:
                        break

                if not targets:
                    for card in feeds_xhs.parse_feed_cards(page.content())[:max_posts]:
                        nid = card.get("note_id")
                        if nid:
                            targets.append((f"{feeds_xhs.BASE}/explore/{nid}", str(card.get("title") or "").strip()))

                for note_url, card_title in targets:
                    page.goto(note_url, timeout=30000, wait_until="domcontentloaded")
                    page.wait_for_timeout(2500)
                    feeds_xhs._check_risk_or_raise(page, "note")
                    html_doc = page.content()
                    detail = feeds_xhs.parse_note_detail(html_doc)
                    title = str(detail.get("title") or card_title or "").strip()
                    comments = feeds_xhs.parse_comments(html_doc)[:comments_per_post]
                    if not comments:
                        dom_c = page.eval_on_selector_all(
                            ".comment-item .content, .comment-item .note-text",
                            "els => els.map(e => (e.innerText || '').trim()).filter(Boolean)",
                        )
                        comments = [{"text": t, "likes": 0} for t in dom_c[:comments_per_post]]
                    for c in comments:
                        text = str(c.get("text") if isinstance(c, dict) else c or "").strip()
                        likes = int(c.get("likes") or 0) if isinstance(c, dict) else 0
                        if text:
                            results.append(RawComment(
                                text=text,
                                platform="xhs",
                                likes=likes,
                                topic_hint=title,
                                source_url=note_url.split("?")[0],
                                search_topic=topic,
                            ))
            finally:
                browser.close()
    except Exception as exc:
        raise RiskControlAbort(f"小红书搜索中止: {exc}") from exc

    return results


# ── 本地导入（txt / jsonl / json / 原始粘贴文本） ────────────────

def parse_pasted_comments(raw_text: str, *, platform: str = "manual", topic: str = "") -> list[RawComment]:
    """将粘贴的多行文本（每行一条，忽略空行和 # 注释）转为 RawComment 列表。"""
    out: list[RawComment] = []
    for line in (raw_text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        out.append(RawComment(text=line, platform=platform, search_topic=topic))
    return out


def load_comments_from_file(path: Path, *, default_platform: str = "manual") -> list[RawComment]:
    raw_text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    out: list[RawComment] = []

    if suffix == ".json":
        data = json.loads(raw_text)
        rows = data if isinstance(data, list) else data.get("comments", [])
        for row in rows:
            if isinstance(row, str):
                out.append(RawComment(text=row, platform=default_platform))
            elif isinstance(row, dict):
                text = str(row.get("text") or row.get("content") or "").strip()
                if text:
                    out.append(RawComment(
                        text=text,
                        platform=str(row.get("platform") or default_platform),
                        likes=int(row.get("likes") or 0),
                        topic_hint=str(row.get("topic_hint") or row.get("title") or ""),
                        source_url=str(row.get("source_url") or row.get("url") or ""),
                    ))
        return out

    if suffix == ".jsonl":
        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                text = str(row.get("text") or row.get("content") or "").strip()
                if text:
                    out.append(RawComment(
                        text=text,
                        platform=str(row.get("platform") or default_platform),
                        likes=int(row.get("likes") or 0),
                        topic_hint=str(row.get("topic_hint") or row.get("title") or ""),
                        source_url=str(row.get("source_url") or row.get("url") or ""),
                    ))
        return out

    return parse_pasted_comments(raw_text, platform=default_platform)


# ── 语料库结构、待初筛池（staging）与人工审核状态迁移 ─────────────

def empty_corpus() -> dict:
    """创建空的语料库结构（含正式 categories、待初筛 staging 与淘汰指纹 rejected_ids）。"""
    categories = {
        cat: {
            "label": EXPRESSION_CATEGORIES[cat]["label"],
            "description": EXPRESSION_CATEGORIES[cat]["description"],
            "examples": [],
        }
        for cat in CATEGORY_ORDER
    }
    return {
        "version": 2,
        "updated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "usage_note": (
            "每次主动表达只随机抽取 1–2 条不同分类的样例注入 prompt；"
            "明确要求模型只借鉴说话节奏、断句与切入方式，绝不借用样例的话题内容与梗。"
        ),
        "total_examples": 0,
        "categories": categories,
        "staging": [],
        "rejected_ids": [],
    }


def ensure_corpus_schema(corpus: dict | None) -> dict:
    """兼容 v1/v2 语料库 JSON，补齐缺失字段并重算计数。"""
    base = empty_corpus()
    if not isinstance(corpus, dict):
        return base
    cats = corpus.get("categories") or {}
    total = 0
    for cat in CATEGORY_ORDER:
        exs = list((cats.get(cat) or {}).get("examples") or [])
        base["categories"][cat]["examples"] = exs
        total += len(exs)
    base["total_examples"] = total
    base["staging"] = list(corpus.get("staging") or [])
    base["rejected_ids"] = list(corpus.get("rejected_ids") or [])
    base["updated_at"] = str(corpus.get("updated_at") or base["updated_at"])
    return base


def load_corpus_file(path: Path = DEFAULT_OUT_PATH) -> dict:
    if not path.exists():
        return empty_corpus()
    return ensure_corpus_schema(json.loads(path.read_text(encoding="utf-8")))


def save_corpus_file(corpus: dict, path: Path = DEFAULT_OUT_PATH) -> dict:
    norm = ensure_corpus_schema(corpus)
    norm["updated_at"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(norm, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return norm


def _collect_known_fingerprints(corpus: dict) -> set[str]:
    fps: set[str] = set(str(fp) for fp in (corpus.get("rejected_ids") or []))
    for cat in CATEGORY_ORDER:
        for ex in (corpus.get("categories", {}).get(cat, {}).get("examples") or []):
            if isinstance(ex, dict) and ex.get("text"):
                fps.add(text_fingerprint(str(ex["text"])))
    for item in (corpus.get("staging") or []):
        if isinstance(item, dict) and item.get("text"):
            fps.add(text_fingerprint(str(item["text"])))
    return fps


def add_to_staging(
    corpus: dict,
    raw_comments: Iterable[RawComment],
    *,
    min_chars: int = 20,
    max_chars: int = 160,
) -> tuple[dict, int]:
    """将新采集的原始评论清洗、去重、初分型后加入 staging 待初筛队列，返回 (corpus, added_count)。"""
    norm = ensure_corpus_schema(corpus)
    known = _collect_known_fingerprints(norm)
    added = 0
    for rc in raw_comments:
        cleaned = clean_comment(rc.text)
        if not is_good_candidate(cleaned, min_chars=min_chars, max_chars=max_chars):
            continue
        fp = text_fingerprint(cleaned)
        if fp in known:
            continue
        known.add(fp)
        cat, rhythm = classify_comment(cleaned)
        ex = CorpusExample(
            id=f"{cat}_{fp}",
            text=cleaned,
            category=cat,
            rhythm_note=rhythm,
            platform=rc.platform,
            likes=int(rc.likes or 0),
            topic_hint=str(rc.topic_hint or "").strip(),
            source_url=str(rc.source_url or "").strip(),
            search_topic=str(rc.search_topic or "").strip(),
            approved=False,
        )
        norm["staging"].append(asdict(ex))
        added += 1
    # 按赞数倒序，优先把高赞自然评论排在待筛前面
    norm["staging"].sort(key=lambda x: (int(x.get("likes") or 0), -abs(len(str(x.get("text") or "")) - 65)), reverse=True)
    return norm, added


def review_staging_item(
    corpus: dict,
    item_id: str,
    *,
    decision: str,
    category: str | None = None,
    text: str | None = None,
    rhythm_note: str | None = None,
) -> tuple[dict, bool]:
    """初筛单条待审评论：approve → 正式入库；reject → 记录指纹淘汰。"""
    norm = ensure_corpus_schema(corpus)
    staging = norm["staging"]
    target_idx = next((i for i, it in enumerate(staging) if it.get("id") == item_id), -1)
    if target_idx < 0:
        return norm, False

    item = dict(staging.pop(target_idx))
    fp = text_fingerprint(str(item.get("text") or ""))

    if decision == "reject":
        if fp not in norm["rejected_ids"]:
            norm["rejected_ids"].append(fp)
        return norm, True

    if decision == "approve":
        final_cat = category if category in EXPRESSION_CATEGORIES else item.get("category", "direct_detail")
        final_text = clean_comment(text) if text is not None else str(item.get("text") or "")
        if not final_text:
            return norm, False
        final_rhythm = (
            str(rhythm_note).strip()
            if rhythm_note is not None and str(rhythm_note).strip()
            else EXPRESSION_CATEGORIES[final_cat]["rhythm_note"]
        )
        item["category"] = final_cat
        item["text"] = final_text
        item["rhythm_note"] = final_rhythm
        item["approved"] = True
        item["id"] = f"{final_cat}_{text_fingerprint(final_text)}"
        norm["categories"][final_cat]["examples"].append(item)
        norm["total_examples"] = sum(
            len(norm["categories"][c]["examples"]) for c in CATEGORY_ORDER
        )
        return norm, True

    # 未知 decision，放回队列
    staging.insert(target_idx, item)
    return norm, False


def update_approved_item(
    corpus: dict,
    item_id: str,
    *,
    category: str | None = None,
    text: str | None = None,
    rhythm_note: str | None = None,
    delete: bool = False,
) -> tuple[dict, bool]:
    """修改或删除已正式入库的样例（支持跨分类移动、编辑文本/节奏注或移出）。"""
    norm = ensure_corpus_schema(corpus)
    found_cat = ""
    found_idx = -1
    for cat in CATEGORY_ORDER:
        exs = norm["categories"][cat]["examples"]
        for i, ex in enumerate(exs):
            if ex.get("id") == item_id:
                found_cat, found_idx = cat, i
                break
        if found_idx >= 0:
            break
    if found_idx < 0:
        return norm, False

    item = dict(norm["categories"][found_cat]["examples"].pop(found_idx))
    if delete:
        fp = text_fingerprint(str(item.get("text") or ""))
        if fp not in norm["rejected_ids"]:
            norm["rejected_ids"].append(fp)
    else:
        final_cat = category if category in EXPRESSION_CATEGORIES else found_cat
        if text is not None and clean_comment(text):
            item["text"] = clean_comment(text)
        if rhythm_note is not None and str(rhythm_note).strip():
            item["rhythm_note"] = str(rhythm_note).strip()
        elif final_cat != found_cat:
            item["rhythm_note"] = EXPRESSION_CATEGORIES[final_cat]["rhythm_note"]
        item["category"] = final_cat
        item["id"] = f"{final_cat}_{text_fingerprint(str(item['text']))}"
        norm["categories"][final_cat]["examples"].append(item)

    norm["total_examples"] = sum(len(norm["categories"][c]["examples"]) for c in CATEGORY_ORDER)
    return norm, True


def curate_corpus(
    raw_comments: Iterable[RawComment],
    *,
    per_category: int = 5,
    min_chars: int = 20,
    max_chars: int = 160,
    existing_corpus: dict | None = None,
) -> dict:
    """一次性自动筛选入库（CLI 快速模式，保留向后兼容）。"""
    buckets: dict[str, list[CorpusExample]] = {cat: [] for cat in CATEGORY_ORDER}
    seen_fps: set[str] = set()

    if isinstance(existing_corpus, dict):
        cats = existing_corpus.get("categories") or {}
        for cat in CATEGORY_ORDER:
            for item in (cats.get(cat) or {}).get("examples") or []:
                if not isinstance(item, dict) or not item.get("text"):
                    continue
                fp = text_fingerprint(str(item["text"]))
                if fp in seen_fps:
                    continue
                seen_fps.add(fp)
                buckets[cat].append(CorpusExample(
                    id=str(item.get("id") or f"{cat}_{fp}"),
                    text=str(item["text"]),
                    category=cat,
                    rhythm_note=str(item.get("rhythm_note") or EXPRESSION_CATEGORIES[cat]["rhythm_note"]),
                    platform=str(item.get("platform") or "manual"),
                    likes=int(item.get("likes") or 0),
                    topic_hint=str(item.get("topic_hint") or ""),
                    source_url=str(item.get("source_url") or ""),
                    search_topic=str(item.get("search_topic") or ""),
                    approved=bool(item.get("approved", True)),
                ))

    for rc in raw_comments:
        cleaned = clean_comment(rc.text)
        if not is_good_candidate(cleaned, min_chars=min_chars, max_chars=max_chars):
            continue
        fp = text_fingerprint(cleaned)
        if fp in seen_fps:
            continue
        seen_fps.add(fp)
        cat, rhythm = classify_comment(cleaned)
        buckets[cat].append(CorpusExample(
            id=f"{cat}_{fp}",
            text=cleaned,
            category=cat,
            rhythm_note=rhythm,
            platform=rc.platform,
            likes=int(rc.likes or 0),
            topic_hint=str(rc.topic_hint or "").strip(),
            source_url=str(rc.source_url or "").strip(),
            search_topic=str(rc.search_topic or "").strip(),
            approved=True,
        ))

    out = empty_corpus()
    if isinstance(existing_corpus, dict):
        out["staging"] = list(existing_corpus.get("staging") or [])
        out["rejected_ids"] = list(existing_corpus.get("rejected_ids") or [])

    total_examples = 0
    for cat in CATEGORY_ORDER:
        selected = _pick_diverse_top(buckets[cat], limit=per_category)
        total_examples += len(selected)
        out["categories"][cat]["examples"] = [asdict(ex) for ex in selected]
    out["total_examples"] = total_examples
    return out


def _pick_diverse_top(examples: list[CorpusExample], *, limit: int) -> list[CorpusExample]:
    if len(examples) <= limit:
        return list(examples)

    def _quality_key(ex: CorpusExample) -> tuple[int, float]:
        return (ex.likes, -float(abs(len(ex.text) - 65)))

    by_platform: dict[str, list[CorpusExample]] = {}
    for ex in sorted(examples, key=_quality_key, reverse=True):
        by_platform.setdefault(ex.platform, []).append(ex)

    picked: list[CorpusExample] = []
    platforms = list(by_platform.keys())
    while len(picked) < limit and platforms:
        next_platforms: list[str] = []
        for plat in platforms:
            if len(picked) >= limit:
                break
            queue = by_platform[plat]
            if queue:
                picked.append(queue.pop(0))
            if queue:
                next_platforms.append(plat)
        platforms = next_platforms
    return picked


def sample_style_examples(
    corpus: dict,
    *,
    k: int = 2,
    exclude_categories: Sequence[str] = (),
    rng: random.Random | None = None,
) -> list[dict]:
    """从语料库随机抽取 k 条不同分类的已审核样例，供主动表达 prompt 注入。"""
    if k <= 0 or not isinstance(corpus, dict):
        return []
    rand = rng or random
    cats = corpus.get("categories") or {}
    eligible: list[tuple[str, list[dict]]] = []
    for cat_name, cat_obj in cats.items():
        if cat_name in exclude_categories or not isinstance(cat_obj, dict):
            continue
        approved = [
            ex for ex in (cat_obj.get("examples") or [])
            if isinstance(ex, dict) and ex.get("approved", True) and str(ex.get("text") or "").strip()
        ]
        if approved:
            eligible.append((cat_name, approved))

    if not eligible:
        return []
    chosen_cats = rand.sample(eligible, min(k, len(eligible)))
    return [rand.choice(examples) for _, examples in chosen_cats]


def format_fewshot_block(examples: Sequence[dict]) -> str:
    """将抽样结果渲染为可直接插入 self_expression prompt 的防串味 few-shot 段落。"""
    if not examples:
        return ""
    lines = [
        "以下仅作为「说话节奏、断句和切入方式」的口语参考（绝不要借用里面的具体话题、事实或用词梗）："
    ]
    for idx, ex in enumerate(examples, 1):
        rhythm = str(ex.get("rhythm_note") or "").strip()
        text = str(ex.get("text") or "").strip()
        if rhythm:
            lines.append(f"{idx}. [{rhythm}] {text}")
        else:
            lines.append(f"{idx}. {text}")
    return "\n".join(lines)


# ── 统一采集调度（CLI & Web 工作台共用） ─────────────────────────

def collect_from_platform(
    platform: str,
    *,
    topic: str = "",
    max_posts: int = 2,
    comments_per_post: int = 12,
    tieba_kw: str = "数码",
) -> list[RawComment]:
    if platform == "bilibili":
        return collect_bilibili(topic=topic, max_posts=max_posts, comments_per_post=comments_per_post)
    if platform == "zhihu":
        return collect_zhihu(topic=topic, max_posts=max_posts, comments_per_post=comments_per_post)
    if platform == "hupu":
        return collect_hupu(topic=topic, max_posts=max_posts, comments_per_post=comments_per_post)
    if platform == "tieba":
        return collect_tieba(topic=topic or tieba_kw, max_posts=max_posts, comments_per_post=comments_per_post)
    if platform == "xhs":
        return collect_xhs(topic=topic, max_posts=max_posts, comments_per_post=comments_per_post)
    raise ValueError(f"Unsupported platform: {platform}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="轻量搜集多平台真实评论并按表达类型构建去定型文样例库",
    )
    parser.add_argument("--platforms", nargs="+", choices=SUPPORTED_PLATFORMS, default=[])
    parser.add_argument("--topic", default="", help="按指定 Topic 关键词精准搜索（空则走默认热帖/探索流）")
    parser.add_argument("--max-posts", type=int, default=2, help="每平台最多读取帖子数（默认 2，极低频防风控）")
    parser.add_argument("--comments-per-post", type=int, default=12, help="每帖最多读取评论数（默认 12）")
    parser.add_argument("--tieba-kw", default="数码", help="贴吧吧名（未指定 --topic 时生效）")
    parser.add_argument("--import-file", type=Path, default=None, help="从本地 txt/jsonl/json 文件导入评论")
    parser.add_argument("--platform", default="manual", help="配合 --import-file 使用的平台标记")
    parser.add_argument("--to-staging", action="store_true", help="采集结果进入待初筛池（供 Web 工作台审核），不直接覆盖正式库")
    parser.add_argument("--per-category", type=int, default=5, help="非 staging 模式下每类自动保留条数")
    parser.add_argument("--merge", type=Path, default=None, help="合并已有语料库路径")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help=f"输出路径（默认：{DEFAULT_OUT_PATH}）")
    parser.add_argument("--sample", type=int, default=0, help="随机抽样 K 条并打印 few-shot 预览")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_OUT_PATH, help="配合 --sample 使用的语料库路径")
    parser.add_argument("--auth-status", action="store_true", help="查看各平台登录态检测结果")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    if args.auth_status:
        print(json.dumps(get_platform_auth_status(), ensure_ascii=False, indent=2))
        return 0

    if args.sample > 0:
        if not args.corpus.exists():
            print(f"语料库不存在：{args.corpus}", file=sys.stderr)
            return 1
        corpus = load_corpus_file(args.corpus)
        print(format_fewshot_block(sample_style_examples(corpus, k=args.sample)))
        return 0

    if not args.platforms and not args.import_file:
        parser.error("请至少指定 --platforms 或 --import-file（或使用 --sample / --auth-status）")

    raw_all: list[RawComment] = []
    platform_stats: dict[str, str] = {}

    if args.import_file:
        imported = load_comments_from_file(args.import_file, default_platform=args.platform)
        raw_all.extend(imported)
        platform_stats[f"import:{args.import_file.name}"] = f"{len(imported)} raw"

    for plat in args.platforms:
        try:
            got = collect_from_platform(
                plat,
                topic=args.topic,
                max_posts=args.max_posts,
                comments_per_post=args.comments_per_post,
                tieba_kw=args.tieba_kw,
            )
            raw_all.extend(got)
            platform_stats[plat] = f"{len(got)} raw"
        except RiskControlAbort as exc:
            platform_stats[plat] = f"stopped ({exc})"
            logger.warning("platform=%s stopped: %s", plat, exc)
        except Exception as exc:
            platform_stats[plat] = f"error ({exc})"
            logger.warning("platform=%s failed: %s", plat, exc)

    existing = load_corpus_file(args.merge or args.out) if (args.merge or args.out).exists() else None
    if args.to_staging:
        corpus, added = add_to_staging(existing or empty_corpus(), raw_all)
        save_corpus_file(corpus, args.out)
        print(f"采集汇总: {platform_stats}")
        print(f"已入待初筛池: +{added} 条（当前待筛总计 {len(corpus['staging'])} 条，正式库 {corpus['total_examples']} 条）")
        return 0

    corpus = curate_corpus(raw_all, per_category=args.per_category, existing_corpus=existing)
    save_corpus_file(corpus, args.out)
    print(f"采集汇总: {platform_stats}")
    print(f"输出语料库: {args.out}（共 {corpus['total_examples']} 条）")
    for cat in CATEGORY_ORDER:
        info = corpus["categories"][cat]
        print(f"  - {cat} ({info['label']}): {len(info['examples'])} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
