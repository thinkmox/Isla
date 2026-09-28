"""查询词生成（night27-zhihu-search）。

语义（PLAN-night27 2②）：兴趣节关键词（feeds.interests 读
memory/SELF.md——人格闭环入口）优先 + owner 固定词表（feeds 配置
fixed_queries）兜底；每次搜索随机取 1~max_count 词；近期已搜词去
重（本地历史 JSON 文件，避免重复搜同词）；候选池去重去历史后为空
→ 返回 []（词表全空跳过搜索，不打无的之矢）。

「对话主题延伸查询」不做（挂 night28——需要会话面与 LLM，PLAN 第
3 节不做清单）。

历史文件是运行态（缺省 data/ 下，gitignore 面）：损坏/缺失 fail-open
视为空历史；写失败只 warning 不炸抓取。
"""
from __future__ import annotations

import json
import logging
import random
import tempfile
from datetime import datetime
from pathlib import Path

from feeds.interests import DEFAULT_SELF_PATH, self_keywords_from_file

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
DEFAULT_HISTORY_PATH = REPO / "data" / "feeds-query-history.json"

# 历史文件容量上限（FIFO 截断；~200 词滚动遗忘窗口）
HISTORY_CAP = 200


def candidate_pool(interest_keywords: list[str],
                   fixed_queries: list[str]) -> list[str]:
    """候选池：兴趣节关键词优先 + 固定词表兜底，去重保序，跳过空词。"""
    pool: list[str] = []
    seen: set[str] = set()
    for word in list(interest_keywords or []) + list(fixed_queries or []):
        text = " ".join(str(word or "").split())
        if text and text not in seen:
            seen.add(text)
            pool.append(text)
    return pool


def pick_queries(pool: list[str], recent: list[str], rng: random.Random,
                 max_count: int = 2) -> list[str]:
    """从候选池排除近期已搜词后随机取 1~max_count 个；池空 → []。"""
    seen_recent = {str(w) for w in (recent or [])}
    fresh = [w for w in (pool or []) if w not in seen_recent]
    if not fresh:
        return []
    count = rng.randint(1, max(1, int(max_count)))
    return rng.sample(fresh, min(count, len(fresh)))


class QueryHistory:
    """近期已搜词历史（JSON 文件，本地运行态）。"""

    def __init__(self, path: str | Path = DEFAULT_HISTORY_PATH) -> None:
        self.path = Path(path)

    def recent(self) -> list[str]:
        """已搜词列表（新→旧；损坏/缺失 fail-open 为空）。"""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        if not isinstance(data, list):
            return []
        return [str(w) for w in data if isinstance(w, str)]

    def record(self, queries: list[str], now: float | None = None) -> None:
        """追加本轮已搜词（FIFO 截断 HISTORY_CAP；写失败只 warning）。"""
        words = [" ".join(str(q or "").split())
                 for q in (queries or [])]
        words = [w for w in words if w]
        if not words:
            return
        try:
            history = self.recent()
            updated = words + [w for w in history if w not in set(words)]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(updated[:HISTORY_CAP], ensure_ascii=False,
                              indent=0)
            fd = tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=str(self.path.parent),
                prefix=self.path.name + ".", suffix=".tmp", delete=False)
            try:
                fd.write(text)
                fd.flush()
            finally:
                fd.close()
            import os
            os.replace(fd.name, self.path)
        except OSError as e:
            logger.warning("feeds 查询历史写失败（忽略）: %s", e)


def queries_for_search(fixed_queries: list[str],
                       history: QueryHistory,
                       rng: random.Random,
                       max_count: int = 2,
                       self_path: str | Path | None = None) -> list[str]:
    """服务面组装：SELF 兴趣节关键词 + 固定词表 → 去近期已搜 → 随机
    取词。两表皆空或全在历史中 → []（本轮跳过搜索）。"""
    keywords = self_keywords_from_file(
        self_path if self_path is not None else DEFAULT_SELF_PATH)
    pool = candidate_pool(keywords, fixed_queries)
    picked = pick_queries(pool, history.recent(), rng, max_count=max_count)
    if picked:
        history.record(picked)
    return picked
