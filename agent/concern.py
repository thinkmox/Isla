"""候选注意源栈读模型（night29-concern-kernel；PLAN-subjectivity-state
改造为候选注意源，纯函数零落库）。

主动表达轮的第一道闸：「心事栈」改称**候选注意源**——栈内条目只是
候选（Isla 可能正在想的事），内容撞上候选只说明相关，不代表正在想
它；命中后必须经 reaction/admission 才可能表达，沉默是默认态。本模
块是**纯读模型**：每次 refresh 现算、零落库、零 LLM——供源四类读
端全部构造参闭包注入（self_state 自我状态 / exploration 活跃意图 /
SELF 兴趣节关键词 / 近期用户消息，main 装配归装配点）；匹配是确定
性机械函数（keyword casefold 子串 + 字符二元组 Jaccard 阈值），LLM
的判断力留给反应阶段（night29-reaction-record）。

- 衰减：priority = base(kind) × 2^(-age_hours/half_life)；无时间
  锚按 age=0 不衰减（兴趣/话题由读端自身限定「近期」范围）。
- 栈上限 8 是工程宽容（§1：同时只有 2~3 件是真实的），按优先级降
  序截断。
- 读端异常 fail-open 记 warning 跳过该源，绝不炸评估（wake
  keywords_provider 先例）。
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# kind 枚举与基准优先级（PLAN-subjectivity-state ConcernStack 改造：
# 心事栈改称「候选注意源」——命中只说明候选相关，不代表正在想它，
# 命中后必须经 reaction/admission；优先级=active 自我状态 > simmering
# 自我状态 > 未完成探索意图 > 用户明确近期话题 > 稳定兴趣关键词 >
# 随机内容——契约一次定准）
KINDS = ("self_state_active", "self_state_simmering", "exploration_intent",
         "recent_topic", "interest_keyword")
BASE_PRIORITY = {
    "self_state_active": 1.4,
    "self_state_simmering": 1.2,
    "exploration_intent": 1.0,
    "recent_topic": 0.8,
    "interest_keyword": 0.6,
}

# 栈上限（工程宽容，§1）
STACK_LIMIT = 8

# 近期话题原文机械截断（§1：粗糙但可测，语义化提炼挂账）
RECENT_TOPIC_MAX_CHARS = 80


def _to_epoch(text) -> Optional[float]:
    """ISO 串 → 本地 epoch 秒；缺失/解析失败 → None（按无时间锚处
    理：age=0 不衰减——宁可不衰减不可误算）。"""

    if not text:
        return None
    t = str(text)
    if t.endswith("Z"):
        t = t[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(t)
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.replace(tzinfo=None)  # 落盘串均为本地 naive
    return parsed.timestamp()


def _bigrams(text: str) -> set:
    """字符二元组集合：只保留字母数字字符（str.isalnum 对 CJK 汉字
    同为真，即 CJK+alnum 同域）后相邻成对；不足两字 → 空集。"""

    chars = [c for c in str(text or "") if c.isalnum()]
    return {chars[i] + chars[i + 1] for i in range(len(chars) - 1)}


def _jaccard(a: set, b: set) -> float:
    """Jaccard 相似度；任一侧空集 → 0.0（不命中——空文本沉默）。"""

    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def decay_priority(concern: dict, now: float, half_life_hours: float) -> float:
    """priority = base × 2^(-age_hours/half_life)；无时间锚 age=0
    不衰减（纯函数，测试直调锚定衰减数学）。"""

    base = float(concern["base_priority"])
    anchor = concern.get("updated_at")
    if anchor is None:
        return base
    age_hours = max(0.0, (now - anchor) / 3600.0)
    return base * (2.0 ** (-age_hours / half_life_hours))


def screen(text, stack, threshold: float) -> list:
    """筛选纯函数：内容文本 → 命中候选注意源列表（保持栈序，每个命
    中项带 ``score`` 匹配分：keyword 类=1.0，Jaccard 类=相似度值）。

    **筛选只产生候选**：分数与 source_ref 供决策与审计，命中本身不
    得直接生成表达（PLAN ConcernStack 改造红线——命中后必须经
    reaction/admission）。keyword 类 = casefold 子串命中；其余类 =
    字符二元组 Jaccard ≥ threshold（边界含：恰等于 threshold 命中）。
    空文本/空栈 → []（沉默是默认态）。threshold 出域 (0,1] →
    ValueError fail-loud（=0 时 Jaccard 恒命中、>1 恒不命中，都违背
    「候选相关」语义）。"""

    t = float(threshold)
    if not 0 < t <= 1:
        raise ValueError(
            f"concern threshold 须在 (0,1]，实际 {threshold!r}")
    content = str(text or "").casefold()
    if not content or not stack:
        return []
    content_grams = _bigrams(content)
    matched = []
    for concern in stack:
        if concern["kind"] == "interest_keyword":
            if concern["text"].casefold() in content:
                matched.append(dict(concern, score=1.0))
        else:
            score = _jaccard(content_grams,
                             _bigrams(concern["text"]))
            if score >= t:
                matched.append(dict(concern, score=score))
    return matched


class ConcernStack:
    """候选注意源栈（原「心事栈」——PLAN-subjectivity-state 改造：
    栈内条目只是**候选**，命中不代表 Isla 正在想它，命中后必须经
    reaction/admission 才可能表达）：纯读模型零落库（每次 refresh
    现算）。

    供源四读端全部构造参闭包注入（main 装配归装配点，本步测试直构）：
      self_state_readend  → 自我状态列表（SelfStateStore.list_active
        同形 dict：state_id/content/status/energy/last_updated_at）
        ——active/simmering 状态为最高优先候选源（原「心事」语义的
        升级：先有内部状态，外来内容才可能撞上）
      exploration_readend → 活跃意图列表（exploration.list_intents
        active_only 同形 dict：intent_id/question/created_at）
      interests_readend   → 兴趣关键词列表（persona_interests 解析
        产物同形 str 列表）
      recents_readend     → 近期用户消息文本列表（str 列表）
    时间锚=状态 last_updated_at / 意图 created_at（ISO→epoch）；兴
    趣/话题无锚不衰减。
    """

    def __init__(self, self_state_readend: Optional[Callable] = None,
                 exploration_readend: Optional[Callable] = None,
                 interests_readend: Optional[Callable] = None,
                 recents_readend: Optional[Callable] = None,
                 half_life_hours: float = 72.0,
                 clock: Callable[[], float] = time.time) -> None:
        half = float(half_life_hours)
        if half <= 0:
            raise ValueError(
                f"half_life_hours 须正数（衰减数学要求），实际 {half_life_hours!r}")
        self._self_state_readend = self_state_readend
        self._exploration_readend = exploration_readend
        self._interests_readend = interests_readend
        self._recents_readend = recents_readend
        self._half_life_hours = half
        self._clock = clock

    # ── 供源（读端 fail-open：异常记 warning 跳过该源） ──────────

    def _from_self_states(self) -> list:
        if self._self_state_readend is None:
            return []
        try:
            states = list(self._self_state_readend() or [])
        except Exception as e:
            logger.warning("[concern] self_state 读端异常（本轮跳过）: %s",
                           e, exc_info=True)
            return []
        out = []
        for state in states:
            state = state or {}
            content = str(state.get("content") or "").strip()
            if not content:
                continue
            status = str(state.get("status") or "")
            kind = ("self_state_active" if status == "active"
                    else "self_state_simmering")
            out.append({
                "concern_id": f"self_state:"
                              f"{state.get('state_id') or ''}",
                "kind": kind,
                "text": content,
                "source_ref": str(state.get("state_id") or ""),
                "base_priority": BASE_PRIORITY[kind],
                "updated_at": _to_epoch(state.get("last_updated_at")),
            })
        return out

    def _from_exploration(self) -> list:
        if self._exploration_readend is None:
            return []
        try:
            intents = list(self._exploration_readend() or [])
        except Exception as e:
            logger.warning("[concern] exploration 读端异常（本轮跳过）: %s",
                           e, exc_info=True)
            return []
        out = []
        for intent in intents:
            question = str((intent or {}).get("question") or "").strip()
            if not question:
                continue
            out.append({
                "concern_id": f"exploration_intent:"
                              f"{(intent or {}).get('intent_id') or ''}",
                "kind": "exploration_intent",
                "text": question,
                "source_ref": str((intent or {}).get("intent_id") or ""),
                "base_priority": BASE_PRIORITY["exploration_intent"],
                "updated_at": _to_epoch((intent or {}).get("created_at")),
            })
        return out

    def _from_interests(self) -> list:
        if self._interests_readend is None:
            return []
        try:
            keywords = list(self._interests_readend() or [])
        except Exception as e:
            logger.warning("[concern] interests 读端异常（本轮跳过）: %s",
                           e, exc_info=True)
            return []
        out = []
        for keyword in keywords:
            text = str(keyword or "").strip()
            if not text:
                continue
            out.append({
                "concern_id": f"interest_keyword:{text}",
                "kind": "interest_keyword",
                "text": text,
                "source_ref": "self:interests",
                "base_priority": BASE_PRIORITY["interest_keyword"],
                "updated_at": None,  # 无时间锚：不衰减
            })
        return out

    def _from_recents(self) -> list:
        if self._recents_readend is None:
            return []
        try:
            messages = list(self._recents_readend() or [])
        except Exception as e:
            logger.warning("[concern] recents 读端异常（本轮跳过）: %s",
                           e, exc_info=True)
            return []
        out = []
        for message in messages:
            text = str(message or "").strip()
            if not text:
                continue
            if len(text) > RECENT_TOPIC_MAX_CHARS:
                text = text[:RECENT_TOPIC_MAX_CHARS]  # 机械截断（§1）
            out.append({
                "concern_id": f"recent_topic:{text}",
                "kind": "recent_topic",
                "text": text,
                "source_ref": "session:recent",
                "base_priority": BASE_PRIORITY["recent_topic"],
                "updated_at": None,  # 无时间锚：近期性由读端保证
            })
        return out

    # ── 栈合成（衰减 → 排序 → 截断） ─────────────────────────────

    def refresh(self, now: Optional[float] = None) -> list:
        """现算心事栈（优先级降序，上限 STACK_LIMIT）：零落库，每次
        调用独立重算。now 注入（epoch 秒），缺省走构造时钟。"""

        if now is None:
            now = float(self._clock())
        raw = []
        raw.extend(self._from_self_states())
        raw.extend(self._from_exploration())
        raw.extend(self._from_interests())
        raw.extend(self._from_recents())
        seen = set()
        deduped = []
        for concern in raw:  # 同 kind 同文本去重保先者（供源交叠防御）
            key = (concern["kind"], concern["text"].casefold())
            if key in seen:
                continue
            seen.add(key)
            concern["priority"] = decay_priority(
                concern, now, self._half_life_hours)
            deduped.append(concern)
        deduped.sort(key=lambda c: -c["priority"])  # stable：同分保供源序
        return deduped[:STACK_LIMIT]

    def screen(self, text: str, threshold: float) -> list:
        """便捷筛位：现算栈后走模块级 screen 纯函数（同名全局函数，
        类属性不在方法体作用域——显式语义）。"""

        return screen(text, self.refresh(), threshold)
