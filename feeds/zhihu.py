"""知乎适配器（night27-feed-kernel：热榜；night27-zhihu-search：搜索）。

接口细节隔离在本模块内（爬取面工程现实：签名/接口必然腐坏，坏了
快修不拖全局——PLAN-night27 第 0.1）。httpx 延迟 import（依赖只在
feeds 独立 venv；主 venv 离线 pytest 经注入 fetcher 走 fixture）。
解析为纯函数零 LLM，机械提取标题/热度/链接/摘录/高赞评论。

只读不互动红线：本模块绝不实现点赞/评论/关注/发布/私信（评论面
只读抓取，绝不发评）。
"""
from __future__ import annotations

import json
from pathlib import Path

from feeds.normalize import normalize_item

# source 命名契约：feeds:<platform>_<mode>
HOTLIST_SOURCE = "feeds:zhihu_hot"
SEARCH_SOURCE = "feeds:zhihu_search"

# 热榜/搜索默认取前 N 条（远低于人类活跃度，风控压力最小化）
HOTLIST_LIMIT = 10
SEARCH_LIMIT = 10
# 单条回答高赞评论抓取上限（赞序截取归 normalize top N）
COMMENTS_LIMIT = 5

# 公开接口（以实际可用为准；腐坏→熔断语义见 service，适配器只抛异常）
HOTLIST_URL = "https://api.zhihu.com/topstory/hot-list"
SEARCH_URL = "https://www.zhihu.com/api/v4/search_v3"
COMMENTS_URL = "https://api.zhihu.com/answers/{id}/comments"

# 搜索登录态（owner 控频轮 2026-09-29 接线）：搜索接口匿名 403（热
# 榜接口匿名可用）——z_c0 经扫码登录 profile 导出的 cookie 文件供给
# （zhihu-cookies.json，凭据纪律：gitignore 面、零打印零入库；缺失
# /损坏 fail-open 匿名回退，熔断语义兜底）
REPO = Path(__file__).resolve().parents[1]
DEFAULT_COOKIE_PATH = REPO / "data" / "feeds-profile" / "zhihu-cookies.json"

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


def http_get(url: str, timeout: float = 30.0) -> bytes:
    """默认拉取实现（httpx 延迟 import；测试注入 fetcher 替换）。"""
    import httpx  # noqa: PLC0415 — feeds 独立 venv 依赖，主仓零新增
    resp = httpx.get(url, timeout=timeout, headers={
        "User-Agent": _UA,
        "Referer": "https://www.zhihu.com/hot",
    }, follow_redirects=True)
    resp.raise_for_status()
    return resp.content


def _load_search_cookie(cookie_path: str | Path | None = None) -> str:
    """搜索登录态读取：cookie 文件（zhihu-cookies.json，Playwright
    persistent profile 导出产物）。两种格式：{"raw": "k=v; …"}（完整
    cookie 罐串——搜索接口实测需 d_c0 全套，单 z_c0 400）或
    {"z_c0": …}（单键兼容）。缺失/损坏/为空 → 空串（匿名回退
    fail-open，凭据零打印零日志）。"""
    path = Path(cookie_path) if cookie_path else DEFAULT_COOKIE_PATH
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    raw = str(data.get("raw") or "").strip()
    if raw:
        return raw
    z = str(data.get("z_c0") or "").strip()
    return f"z_c0={z}" if z else ""


def _search_headers(cookie_path: str | Path | None = None) -> dict:
    """搜索请求头：UA+Referer 基础上，cookie 在位时附 Cookie（登录
    态整罐）。纯函数（cookie 路径可注入），测试全离线。"""
    headers = {
        "User-Agent": _UA,
        "Referer": "https://www.zhihu.com/search",
    }
    cookie = _load_search_cookie(cookie_path)
    if cookie:
        headers["Cookie"] = cookie
    return headers


def http_get_search(url: str, timeout: float = 30.0) -> bytes:
    """搜索拉取实现（http_get 的搜索专用版：带 z_c0 登录态——搜索
    接口匿名 403）。httpx 延迟 import 同款。"""
    import httpx  # noqa: PLC0415 — feeds 独立 venv 依赖，主仓零新增
    resp = httpx.get(url, timeout=timeout,
                     headers=_search_headers(), follow_redirects=True)
    resp.raise_for_status()
    return resp.content


def _question_url(obj: dict) -> str:
    """target.question.id / target.id → question 页链接；缺失空串。"""
    for path in (("question", "id"), ("id",)):
        node: object = obj
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
        if isinstance(node, (str, int)) and str(node):
            return f"https://www.zhihu.com/question/{node}"
    return ""


def _heat(detail_text) -> str:
    """热榜 detail_text（如「594 万热度」）机械保留为数据字段。"""
    return " ".join(str(detail_text or "").split())


def parse_hotlist(data) -> list[dict]:
    """热榜 JSON（fixture 或真实响应）→ 原始条目列表（未正常化）。

    兼容两形态：{data: [...]}（api.zhihu.com）与裸 list。条目取
    target.title/target.excerpt（回答摘录），热度取 detail_text；
    热榜无高赞评论面（comments 恒空）。解析异常上抛（调用方记失败
    并走熔断语义，不静默吞）。
    """
    payload = json.loads(data.decode("utf-8")) \
        if isinstance(data, (bytes, bytearray, str)) else data
    rows = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError(f"热榜响应形态异常：{type(payload).__name__}")

    items: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        target = row.get("target") if isinstance(row.get("target"), dict) \
            else {}
        title = " ".join(str(target.get("title") or "").split())
        if not title:
            continue
        items.append({
            "source": HOTLIST_SOURCE,
            "mode": "hotlist",
            "title": title,
            "content": target.get("excerpt") or "",
            "comments": [],
            "url": _question_url(target),
            "stats": {"heat": _heat(row.get("detail_text"))},
        })
        if len(items) >= HOTLIST_LIMIT:
            break
    return items


def hotlist_entries(fetcher=http_get, now: float | None = None,
                    limit: int = HOTLIST_LIMIT) -> list[dict]:
    """拉取+解析+正常化：热榜一路的完整适配（service 调用面）。"""
    data = fetcher(HOTLIST_URL)
    items = parse_hotlist(data)[:limit]
    return [normalize_item(item, now=now) for item in items]


# ── 搜索（night27-zhihu-search） ─────────────────────────────────

def parse_comments(data) -> list[dict]:
    """回答评论 JSON → 原始评论（{author, likes, text}，未排序未截
    断——排序与预算归 normalize）。响应缺失/形态异常上抛（调用方
    fail-open 决策）。"""
    payload = json.loads(data.decode("utf-8")) \
        if isinstance(data, (bytes, bytearray, str)) else data
    rows = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError(f"评论响应形态异常：{type(payload).__name__}")
    comments: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        author = row.get("author")
        comments.append({
            "author": (author or {}).get("name", "")
            if isinstance(author, dict) else str(author or ""),
            "likes": row.get("like_count") or 0,
            "text": row.get("content") or "",
        })
    return comments


def comments_for(answer_id: str, fetcher=http_get,
                 limit: int = COMMENTS_LIMIT) -> list[dict]:
    """单条回答高赞评论（只读抓取；失败上抛，调用方 fail-open）。"""
    url = COMMENTS_URL.format(id=answer_id) + f"?limit={limit}&order=agree"
    return parse_comments(fetcher(url))


def parse_search(data) -> list[dict]:
    """搜索 v3 JSON → 原始条目列表（schema 同热榜；query 由调用方
    附上）。条目形态：{data: [{object: {title, excerpt, id, type}}]}。

    object.type 为 search_result_answer 时 id 是回答 id——链接用
    /answer/{id}（高赞评论挂回答面）；question 类型链接 /question/
    {id}（问题本体无评论面）。"""
    payload = json.loads(data.decode("utf-8")) \
        if isinstance(data, (bytes, bytearray, str)) else data
    rows = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError(f"搜索响应形态异常：{type(payload).__name__}")

    items: list[dict] = []
    for row in rows:
        obj = row.get("object") if isinstance(row, dict) else None
        if not isinstance(obj, dict):
            continue
        title = " ".join(str(obj.get("title") or "").split())
        if not title:
            continue
        obj_type = str(obj.get("type") or "")
        oid = str(obj.get("id") or "").strip()
        url = ""
        if oid:
            if obj_type == "search_result_answer":
                url = f"https://www.zhihu.com/answer/{oid}"
            else:
                url = f"https://www.zhihu.com/question/{oid}"
        items.append({
            "source": SEARCH_SOURCE,
            "mode": "search",
            "title": title,
            "content": obj.get("excerpt") or "",
            "comments": [],
            "url": url,
            "stats": {"obj_type": obj_type},
            "_answer_id": oid if obj_type == "search_result_answer" else "",
        })
        if len(items) >= SEARCH_LIMIT:
            break
    return items


def search_entries(query: str, fetcher=None, now: float | None = None,
                   limit: int = SEARCH_LIMIT,
                   comments_fetcher=None) -> list[dict]:
    """关键词搜索一路（mode=search，条目携带 query 字段）。query 空
    → 跳过搜索返回 []（词表全空不打无的之矢）。fetcher 缺省用
    http_get_search（z_c0 登录态——搜索接口匿名 403；测试注入 fetcher
    替换）。回答条目高赞评论 fail-open（comments_fetcher 注入可测；
    评论面腐坏不影响正文进料，该路记 debug 日志——正文已保住，不为
    此触熔断）。"""
    query = " ".join(str(query or "").split())
    if not query:
        return []
    if fetcher is None:
        fetcher = http_get_search
    url = f"{SEARCH_URL}?t=general&q={query}&correlation=0&limit={limit}"
    items = parse_search(fetcher(url))[:limit]
    entries: list[dict] = []
    for item in items:
        answer_id = item.pop("_answer_id", "")
        if answer_id and comments_fetcher is not None:
            try:
                item["comments"] = comments_fetcher(answer_id)
            except Exception as e:  # 评论面腐坏：fail-open 只记日志
                import logging
                logging.getLogger(__name__).debug(
                    "zhihu 评论抓取失败（fail-open）answer=%s: %s",
                    answer_id, e)
        entries.append(normalize_item(dict(item, query=query), now=now))
    return entries
