"""主动表达动态口语范本库（去定型文，零外部依赖，fail-open）。

核心解决两个真实评论的固有短板：
1. **评论默认看过原帖（缺背景引入）**：原句来自论坛/评论区，省略了前情。
   本模块在渲染范本区块时，显式隔离原帖话题，并指令模型「先用半句到一句
   自然口语带出具体对象和关键背景（让没看过来源的朋友立刻听懂），再接范
   本里的口语质感、断句与反应节奏」。
2. **评论大多偏短（中位数 ~38 字）**：直接喂两条 25 字短评会导致模型篇幅塌
   缩或被迫注水。本模块采用**长度分层配对抽样**：默认每次抽 k=2 条不同分
   类样例，优先配对「1 条展开型口语（≥55 字，锚定 60–160 字聊天气场）+
   1 条短切口/反应型口语（提供真实开口与情绪质感）」，并维护近期分类与样
   例 ID 滑窗防重复。

热更新与容错：
- 基于文件 mtime 自动重载，人工在工作台调整语料库后无需重启服务；
- 文件缺失、格式损坏或正式库为空时静默返回空结果，绝不阻断主动表达。
"""
from __future__ import annotations

import json
import logging
import random
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)

EXPANDED_MIN_CHARS = 55
DEFAULT_RECENT_CATEGORIES = 3
DEFAULT_RECENT_IDS = 12


@dataclass(frozen=True)
class StyleExample:
    """单条已审核通过的真实口语范本。"""

    id: str
    text: str
    category: str
    category_label: str
    rhythm_note: str
    platform: str = ""

    @property
    def is_expanded(self) -> bool:
        return len(self.text) >= EXPANDED_MIN_CHARS


@dataclass(frozen=True)
class StyleSampleBundle:
    """一次抽样结果：多轮对话 few-shot 消息 + 文本回退块 + 观测留痕元数据。"""

    examples: tuple[StyleExample, ...]
    rendered: str

    @property
    def example_ids(self) -> list[str]:
        return [ex.id for ex in self.examples]

    @property
    def categories(self) -> list[str]:
        return [ex.category for ex in self.examples]

    def to_fewshot_messages(self) -> list[dict[str, str]]:
        """构造真正的 user/assistant 多轮语调示范消息（零原帖话题注入，纯锚定声线与短句节奏）。"""
        msgs: list[dict[str, str]] = []
        for idx, ex in enumerate(self.examples, 1):
            msgs.append({
                "role": "user",
                "content": f"（语调示例 {idx} · {ex.category_label}，仅参考口吻与短句节奏，与当前话题无关）随口说一句。",
            })
            msgs.append({
                "role": "assistant",
                "content": ex.text,
            })
        return msgs


def parse_corpus_examples(data: dict) -> dict[str, list[StyleExample]]:
    """纯函数：从语料库 JSON 解析出按分类分组的已审核 StyleExample 列表。"""
    if not isinstance(data, dict):
        return {}
    cats = data.get("categories")
    if not isinstance(cats, dict):
        return {}
    out: dict[str, list[StyleExample]] = {}
    for cat_key, cat_obj in cats.items():
        if not isinstance(cat_obj, dict):
            continue
        label = str(cat_obj.get("label") or cat_key).strip()
        items: list[StyleExample] = []
        for raw in (cat_obj.get("examples") or []):
            if not isinstance(raw, dict):
                continue
            if raw.get("approved") is False:
                continue
            text = " ".join(str(raw.get("text") or "").split())
            if not text:
                continue
            ex_id = str(raw.get("id") or f"{cat_key}_{len(items)}").strip()
            rhythm = str(raw.get("rhythm_note") or "").strip()
            platform = str(raw.get("platform") or "").strip()
            items.append(StyleExample(
                id=ex_id,
                text=text,
                category=str(cat_key),
                category_label=label,
                rhythm_note=rhythm,
                platform=platform,
            ))
        if items:
            out[str(cat_key)] = items
    return out


def format_style_examples_block(examples: Sequence[StyleExample]) -> str:
    """将抽样出的 Isla 语调范本渲染为极简文本参考块（用于单轮回退或预览）。"""
    if not examples:
        return ""
    lines = [
        "以下是你平时跟熟人随口聊天的语调参考（只借口吻、断句和切入方式，绝不借里面的话题）："
    ]
    for idx, ex in enumerate(examples, 1):
        lines.append(f"{idx}. [{ex.category_label}] {ex.text}")
    return "\n".join(lines)


class ExpressionStyleBank:
    """线程安全、支持 mtime 热更新、带长度分层配对与防重复滑窗的风格范本库。"""

    def __init__(
        self,
        corpus_path: str | Path,
        *,
        sample_count: int = 2,
        recent_category_window: int = DEFAULT_RECENT_CATEGORIES,
        recent_id_window: int = DEFAULT_RECENT_IDS,
        rng: random.Random | None = None,
    ) -> None:
        self._path = Path(corpus_path) if corpus_path else None
        self._sample_count = max(0, min(int(sample_count), 4))
        self._recent_cats: deque[str] = deque(maxlen=max(0, int(recent_category_window)))
        self._recent_ids: deque[str] = deque(maxlen=max(0, int(recent_id_window)))
        self._rng = rng or random.Random()
        self._lock = threading.Lock()
        self._cached_mtime: float | None = None
        self._by_category: dict[str, list[StyleExample]] = {}

    @property
    def corpus_path(self) -> Path | None:
        return self._path

    def _reload_if_needed(self) -> dict[str, list[StyleExample]]:
        if self._path is None:
            return {}
        try:
            stat = self._path.stat()
        except OSError:
            self._cached_mtime = None
            self._by_category = {}
            return {}
        if self._cached_mtime is not None and stat.st_mtime == self._cached_mtime:
            return self._by_category
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            self._by_category = parse_corpus_examples(data)
            self._cached_mtime = stat.st_mtime
        except Exception as exc:
            logger.warning("[style_bank] 语料库读取失败（fail-open）%s: %s", self._path, exc)
            self._by_category = {}
            self._cached_mtime = None
        return self._by_category

    def _pick_from_pool(
        self,
        pool: Sequence[StyleExample],
        *,
        prefer_expanded: bool | None = None,
    ) -> StyleExample:
        """从候选池中优先避开近期已用 ID，并按需偏好展开档或短切口档。"""
        fresh = [ex for ex in pool if ex.id not in self._recent_ids]
        candidates = fresh if fresh else list(pool)
        if prefer_expanded is not None:
            matched = [ex for ex in candidates if ex.is_expanded == prefer_expanded]
            if matched:
                candidates = matched
        return self._rng.choice(candidates)

    def sample(self, k: int | None = None) -> StyleSampleBundle:
        """抽取 k 条不同分类的风格范本（默认 k=2 时优先「1 条展开档 + 1 条短切口档」）。"""
        count = self._sample_count if k is None else max(0, min(int(k), 4))
        if count <= 0:
            return StyleSampleBundle(examples=(), rendered="")

        with self._lock:
            by_cat = self._reload_if_needed()
            if not by_cat:
                return StyleSampleBundle(examples=(), rendered="")

            all_cats = list(by_cat.keys())
            fresh_cats = [c for c in all_cats if c not in self._recent_cats]
            chosen: list[StyleExample] = []
            used_cats: set[str] = set()

            # 第 1 条：优先选有展开档（≥55 字）的分类，锚定 60–160 字聊天气场
            expanded_fresh = [c for c in fresh_cats if any(ex.is_expanded for ex in by_cat[c])]
            expanded_any = [c for c in all_cats if any(ex.is_expanded for ex in by_cat[c])]
            first_cat_pool = expanded_fresh or expanded_any or fresh_cats or all_cats
            first_cat = self._rng.choice(first_cat_pool)
            chosen.append(self._pick_from_pool(by_cat[first_cat], prefer_expanded=True))
            used_cats.add(first_cat)

            # 第 2..k 条：跨分类配对，第 2 条偏好短切口/反应档以提供鲜活口语质感
            while len(chosen) < count:
                rem_fresh = [c for c in fresh_cats if c not in used_cats]
                rem_any = [c for c in all_cats if c not in used_cats]
                cat_pool = rem_fresh or rem_any
                if not cat_pool:
                    break
                prefer_exp: bool | None = False if len(chosen) == 1 else None
                if prefer_exp is False:
                    hook_cats = [c for c in cat_pool if any(not ex.is_expanded for ex in by_cat[c])]
                    if hook_cats:
                        cat_pool = hook_cats
                next_cat = self._rng.choice(cat_pool)
                chosen.append(self._pick_from_pool(by_cat[next_cat], prefer_expanded=prefer_exp))
                used_cats.add(next_cat)

            for ex in chosen:
                self._recent_cats.append(ex.category)
                self._recent_ids.append(ex.id)

            examples_tuple = tuple(chosen)
            return StyleSampleBundle(
                examples=examples_tuple,
                rendered=format_style_examples_block(examples_tuple),
            )
