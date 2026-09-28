"""知乎适配器（night27-feed-kernel：热榜；搜索归 night27-zhihu-search）。

接口细节隔离在本模块内（爬取面工程现实：签名/接口必然腐坏，坏了
快修不拖全局——PLAN-night27 第 0.1）。httpx 延迟 import（依赖只在
feeds 独立 venv；主 venv 离线 pytest 经注入 fetcher 走 fixture）。
解析为纯函数零 LLM，机械提取标题/热度/链接/摘录。

只读不互动红线：本模块绝不实现点赞/评论/关注/发布/私信。
"""
from __future__ import annotations

import json

from feeds.normalize import normalize_item

# source 命名契约：feeds:<platform>_<mode>
HOTLIST_SOURCE = "feeds:zhihu_hot"

# 热榜默认取前 N 条（远低于人类活跃度，风控压力最小化）
HOTLIST_LIMIT = 10

# 公开接口（以实际可用为准；腐坏→熔断语义见 service，适配器只抛异常）
HOTLIST_URL = "https://api.zhihu.com/topstory/hot-list"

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
