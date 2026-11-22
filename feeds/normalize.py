"""条目 schema 与正常化（night27-feed-kernel）。

机械提取零 LLM：适配器只产出结构化字段，本模块负责字段完整性与
截断预算，**注入文本只能落数据字段**（无指令执行位——防投毒第一
层，PLAN-night27 第 0.1 记忆投毒条目）。

条目 schema（单条正文+评论总预算 ≤ CONTENT_TOTAL_BUDGET 字截断）：
    source          "feeds:<platform>_<mode>"（如 feeds:zhihu_hot）
    title           非空（eventmail submit_content 硬要求）
    content_excerpt 正文摘录（截断后）
    top_comments    [{author?, likes, text}] 按赞数降序取 top N
    url             条目链接（eventmail event_id = url，跨轮幂等锚）
    stats           dict（点赞/热度等，原样数据）
    mode            hotlist | search | feed
    query           搜索词（仅 search 模式，其余空串）
    fetched_at      ISO 本地时间串

正文与评论经 entry_summary 拼接为 eventmail 的 summary（wake 兴趣
匹配扫 title+summary 全文，评论关键词天然参与打分）。
"""
from __future__ import annotations
from datetime import datetime


def independent_preference_source(source_id):
    """Only the public, non-personalized hotlist is currently verified independent.

    Search and personalized/unknown feeds may inform current judgments, but their
    repeated exposure must not qualify as independent preference evidence.
    This is transport provenance, never a claim made by external content.
    """
    return source_id == 'feeds:zhihu_hot'

# 模式枚举与 source 前缀（后续所有步骤的契约，一次定准）
MODES = ("hotlist", "search", "feed")
SOURCE_PREFIX = "feeds:"

# 截断预算（字）：正文+评论总预算；正文字段单独上限；单条评论上限
CONTENT_TOTAL_BUDGET = 2000
CONTENT_MAX = 1200
COMMENT_MAX = 200
# 赞数排序取 top N
TOP_COMMENTS_LIMIT = 5

_FIELDS = ("source", "title", "content_excerpt", "top_comments", "url",
           "stats", "mode", "query", "fetched_at")


def _iso(now: float | None) -> str:
    if now is None:
        now = datetime.now().timestamp()
    return datetime.fromtimestamp(now).isoformat(timespec="seconds")


def _clean(text) -> str:
    """机械清洗：str 化 + 空白折叠（截断预算按字计，折叠不丢词）。"""
    return " ".join(str(text or "").split())


def normalize_item(raw: dict, now: float | None = None) -> dict:
    """适配器原始条目 → 规范条目（字段完整 + 截断预算 + 评论排序）。

    fail-loud：source 前缀、mode 枚举、title 非空三处违反即 ValueError
    ——上游契约错误不留到进料期静默吞。
    """
    source = str(raw.get("source") or "")
    if not source.startswith(SOURCE_PREFIX):
        raise ValueError(
            f"条目 source 须以 {SOURCE_PREFIX!r} 开头: {source!r}")
    mode = str(raw.get("mode") or "hotlist")
    if mode not in MODES:
        raise ValueError(f"条目 mode 须为 {MODES}: {mode!r}")
    title = _clean(raw.get("title"))
    if not title:
        raise ValueError(f"条目 title 不能为空（source={source}）")

    content = _clean(raw.get("content"))
    content_excerpt = content[:CONTENT_MAX]

    comments = []
    for c in (raw.get("comments") or []):
        if not isinstance(c, dict):
            continue
        likes = c.get("likes")
        if isinstance(likes, bool) or not isinstance(likes, int):
            likes = 0
        comments.append({
            "author": _clean(c.get("author")),
            "likes": likes,
            "text": _clean(c.get("text")),
        })
    comments.sort(key=lambda c: c["likes"], reverse=True)

    # 预算填充：赞序逐条纳入，单条 ≤ COMMENT_MAX，末条按剩余预算截断
    top_comments: list[dict] = []
    remaining = CONTENT_TOTAL_BUDGET - len(content_excerpt)
    for c in comments[:TOP_COMMENTS_LIMIT]:
        if remaining <= 0:
            break
        text = c["text"][:min(COMMENT_MAX, remaining)]
        if not text:
            continue
        top_comments.append({"author": c["author"], "likes": c["likes"],
                             "text": text})
        remaining -= len(text)

    return {
        "source": source,
        "title": title,
        "content_excerpt": content_excerpt,
        "top_comments": top_comments,
        "url": str(raw.get("url") or "").strip(),
        "stats": dict(raw.get("stats") or {}),
        "mode": mode,
        "query": str(raw.get("query") or "").strip(),
        "fetched_at": str(raw.get("fetched_at") or _iso(now)),
    }


def entry_summary(entry: dict) -> str:
    """正文+评论拼接为 summary（wake 兴趣匹配扫全文；纯数据拼接，
    评论只取 text 字段——注入文本无执行位）。"""
    parts = [str(entry.get("content_excerpt") or "")]
    texts = [str(c.get("text") or "")
             for c in (entry.get("top_comments") or [])]
    texts = [t for t in texts if t]
    if texts:
        parts.append("评论：" + "；".join(texts))
    return "\n".join(p for p in parts if p)


def to_mail_item(entry: dict) -> dict:
    """规范条目 → eventmail item（payload 全量数据字段 + summary 拼接；
    title/url/summary 三键为 wake 消费面依赖）。"""
    item = dict(entry)
    item["summary"] = entry_summary(entry)
    return item


def experience_body(entry: dict) -> str:
    """Stable material text shared by feed and lookup; ignore fetch/query/stat noise."""
    summary=entry.get('summary') if 'summary' in entry else entry_summary(entry)
    return '\n'.join(' '.join(str(part or '').split()) for part in (entry.get('title'),summary)).strip()
