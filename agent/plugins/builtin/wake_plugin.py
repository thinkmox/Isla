"""wake 兴趣池插件（night14 wake14-plugin）。

主动推送四件套的最后一件"活"件——scheduler 是时间驱动（"你让我
说我就说"），wake 是内容驱动（"我觉得有东西值得说我就说"）：内容
源（night13 feed-watch 每小时入箱）攒进 eventmail，wake 每 5 分钟
（EVALUATE_INTERVAL_MINUTES，时钟注入）节流评估一次：

    tick(now)：
      1. 静音窗 → 跳过本次评估（**只约束 wake**，scheduler 不受约
         束——instant/digest 是用户主动要求的行为，裁剪见 PLAN 0.4）；
      2. 每日上限（按注入时钟本地日期计数，0=不限）；
      3. attempt begin（先 close_interrupted 崩溃恢复）；
      4. unsettled_content 过滤 seen 与滞留（first_seen 距 now <24h
         不合格——内容至少滞留一天才可能被分享，冲动抑制）；
      5. keyword 命中映射 interest（命中 0.8 / 未命中 0.3 / 表空
         全部 0.5）→ 一次性打分持久化 → measure_pool（新增=未 seen）；
      6. 不开口 → finish(no_due/pool_insufficient)；
      7. 开口 → rank top-1 → programmatic 注入（走完整 _process 管
         线，照常进记忆）→ mark_seen + governance.mark_pushed（全局
         冷却与 scheduler 共账——wake 的推送推进冷却，scheduler 到
         期任务据此 defer）→ finish(shared)。
      异常 → finish(failed) 后上抛（循环记日志继续）。

治理语义（对照偏离，记 NOTES/proactive-assumptions.md）：wake 记账
推进全局冷却但不读冷却——池阈值 + 24h 滞留 + 每日上限 + 5min 节拍
已构成 wake 自己的四重节流；scheduler 侧尊重全局冷却不变。
LLM 复核对照偏离：常规设计有独立 screen_content 筛选回合（share/skip
工具 + 调查预算），Isla 裁剪为在注入模板中授权生成回合自主判断
（"实在不值得就一两句带过"）——省一个 LLM 回合。

置信度裁剪说明：Isla 内容源必带 first_seen 时间锚（eventmail
created_at），打分恒按 has_published_at=True——常规设计"缺发表时间
低置信 ×0.03"乘数在 Isla 数据面永不触发（语义保留在内核）。条目身
份 identity = mail_id（eventmail 提交幂等已按 (source,event,rev)
去重；wake 只读不消费，digest 照旧 settle）。
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from datetime import datetime
from typing import Callable, Optional, Tuple

from agent.affect import (
    INCREMENT_CONCERN_HIT_URGE,
    INCREMENT_POOL_ARRIVAL_URGE,
    REACTION_SYSTEM,
    build_reaction_prompt,
    parse_entry_reaction,
)
from agent.eventmail import EventMailStore
from agent.plugins.base import Plugin, PluginContext
from agent.proactive_governance import ProactiveGovernance
from agent.wake import (
    CONTENT_MIN_RESIDENCE_HOURS,
    EVALUATE_INTERVAL_MINUTES,
    ContentScore,
    WakeState,
    build_initial_score,
    measure_pool,
    rank_events,
)
from bus.events import InboundMessage

logger = logging.getLogger(__name__)

# 评估循环兜底睡眠（tick 间隔 = 评估节流 5 分钟，时钟注入只在 tick 内）
_LOOP_INTERVAL_S = EVALUATE_INTERVAL_MINUTES * 60

# keyword 命中/未命中/表空 的兴趣概率（PLAN-night14 第②步锚点）
_INTEREST_HIT = 0.8
_INTEREST_MISS = 0.3
_INTEREST_NEUTRAL = 0.5

# 反回音随机刷条目判定（night27-wake-anti-echo）：source 前缀 =
# feeds 随机刷面（feeds:xhs_feed 等）→ mode=feed 语义。条目 mode
# 字段不进 unsettled_content 消费面（payload 全量在信封里，wake 只
# 读投影子集）——source 命名契约即判定位。
FEED_SOURCE_PREFIX = "feeds:xhs_feed"


def _is_feed_mode(source_id) -> bool:
    return str(source_id or "").startswith(FEED_SOURCE_PREFIX)

# programmatic 注入模板：LLM 复核揉进生成回合的授权语（对照偏离）。
# night21 soft-tools-policy：分享从"凭摘要想象"升级为"读过再说"——
# 结尾放开只读工具（web_fetch 读原文/inbox），推送与调度四件照剔。
_WAKE_TEMPLATE = (
    "【主动分享任务】最近攒到一条值得说的：{title}（{summary}）。\n"
    "来源：{source}。请结合你的记忆判断值不值得展开说；若实在不值得，"
    "就用一两句自然带过。如需核实或展开可使用工具；推送与调度类工具"
    "不可用。"
)

_QUIET_RE = re.compile(r"^(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})$")

# ── night29 表达 v2（心事驱动，PLAN-subjective-expression §2）────
# 主体性模板：心事在先、条目至多一句带过、自己的反应/存疑为主语；
# 断言不含「主动分享任务」——注入是表达纪律不是任务书。生成在插件
# 内完成（exploration 结构化调用先例），禁总结体走确定性机械重试。

EXPRESSION_V2_SYSTEM = (
    "你在和熟悉的朋友私聊。只输出要说的话本身：口语、两三句、"
    "不要标题不要列表不要解释。"
)

_EXPRESSION_V2_TEMPLATE = (
    "你最近一直在想：{concern}\n"
    "刚刷到一条和它相关的内容：《{title}》。内容要点：{summary}\n"
    "现在把这条内容分享给朋友，只写要说的话，两三句：\n"
    "第一句以「我最近一直在想」开头，说出上面那件心事；\n"
    "第二句至多一句带过这条内容（它说了什么跟心事相关的点）；\n"
    "最后一句说你的反应，或你对它的存疑。\n"
    "{memory_line}"
    "纪律：第一人称开头；条目信息至多一句；禁止以条目标题开头，"
    "禁止「这篇文章介绍了」式的总结体；不要提到这条指令本身。"
)

# 反应记录为注入主材料的变体（night29-reaction-record 两段式）：为
# 什么停下/立场/存疑三行进模板参数（用自己的话讲，不照抄字段），
# 原文摘要降为附注——先遇见后分享。
_EXPRESSION_V2_REACTION_TEMPLATE = (
    "你最近一直在想：{concern}\n"
    "刚刷到一条和它相关的内容：《{title}》。内容要点：{summary}\n"
    "你停下来看它，是因为：{noticed_why}\n"
    "你对它的立场：{stance}\n"
    "你的存疑：{doubt}\n"
    "现在把这条内容分享给朋友，只写要说的话，两三句：\n"
    "第一句以「我最近一直在想」开头，说出上面那件心事；\n"
    "接着用你自己的话讲你为什么停下来、你怎么看、你存疑什么（上面"
    "三行是你的真实反应，用自己的口气讲，不要照抄）；\n"
    "条目本身至多一句带过。\n"
    "{memory_line}"
    "纪律：第一人称开头；条目信息至多一句；禁止以条目标题开头，"
    "禁止「这篇文章介绍了」式的总结体；不要提到这条指令本身。"
)

# 记忆钩子行（宁可没有关联，不许编造关联）：有真实 recall 读端提供
# 才给「可自然提及」位；无 recall 给硬纪律——绝不强行挂记忆。
_EXPRESSION_V2_MEMORY_WITH_RECALL = (
    "若与心事真实相关、且提起来自然，可以提到这段回忆：{recall}\n"
    "仅当真的相关才提，不自然就不提。\n"
)
_EXPRESSION_V2_MEMORY_NO_RECALL = (
    "若没有真实想起的相关记忆，就完全不提过去的事"
    "（宁可没有关联，不许编造关联）。\n"
)

# 禁总结体强约束重试行（确定性重试一次；仍命中照发并如实记日志）
_EXPRESSION_V2_RETRY_LINE = (
    "\n\n【重申（上一稿不合格）】必须以「我最近一直在想」的第一人称"
    "心事句开头；不得以条目标题开头；不得出现「这篇文章」「文章介绍"
    "了」等总结句式；条目信息只允许一句。"
)

# 禁总结体模式表（模块常数，NOTES 登记）：生成稿 casefold 后命中任
# 一子串，或以条目标题开头 → 判为总结体（hits_summary_style）
SUMMARY_STYLE_PATTERNS = (
    "这篇文章", "文章介绍了", "文章讲了", "文中提到", "报道称",
)


def hits_summary_style(draft: str, title: str) -> bool:
    """禁总结体机械判定（纯函数）：空稿视为命中（触发重试）；命中
    模式表任一子串（casefold）或以条目标题开头 → True。"""

    text = str(draft or "").strip()
    if not text:
        return True
    t = str(title or "").strip()
    if t and text.startswith(t):
        return True
    folded = text.casefold()
    return any(pattern in folded for pattern in SUMMARY_STYLE_PATTERNS)


def build_expression_v2_prompt(*, concern: str, title: str, summary: str,
                               recall: str = "", reaction: dict | None = None
                               ) -> str:
    """主体性模板 v2 组装（纯函数）：心事开场 + 条目一句带过 + 注入
    纪律行；记忆钩子仅当真实 recall 读端提供，允许为零。reaction
    （反应记录）非空时为注入主材料（noticed_why/stance/doubt 进模
    板参数，原文摘要降为附注——先遇见后分享）。"""

    recall_text = str(recall or "").strip()
    if recall_text:
        memory_line = _EXPRESSION_V2_MEMORY_WITH_RECALL.format(
            recall=recall_text)
    else:
        memory_line = _EXPRESSION_V2_MEMORY_NO_RECALL
    params = {
        "concern": concern,
        "title": title,
        "summary": str(summary or "").strip() or "（无摘要）",
        "memory_line": memory_line,
    }
    if reaction is not None:
        params.update({
            "noticed_why": reaction.get("noticed_why") or "",
            "stance": reaction.get("stance") or "",
            "doubt": reaction.get("doubt") or "",
        })
        return _EXPRESSION_V2_REACTION_TEMPLATE.format(**params)
    return _EXPRESSION_V2_TEMPLATE.format(**params)


def _iso(now: float) -> str:
    return datetime.fromtimestamp(now).isoformat(timespec="seconds")


class WakePlugin(Plugin):
    """wake 兴趣池插件：池阈值语义 + 静音窗 + 每日上限 + 持久去重。"""

    name = "wake"

    def __init__(self, targets=None,
                 governance: Optional[ProactiveGovernance] = None,
                 wake_state: Optional[WakeState] = None,
                 eventmail: Optional[EventMailStore] = None,
                 clock: Callable[[], float] = time.time,
                 daily_cap: int = 1, quiet_hours: str = "",
                 keywords=None,
                 keywords_provider: Optional[Callable[[], list]] = None,
                 serendipity_every: int = 3,
                 residence_hours: float = CONTENT_MIN_RESIDENCE_HOURS,
                 expression_v2_enabled: bool = False,
                 concern_readend: Optional[Callable] = None,
                 recall_readend: Optional[Callable[[str], str]] = None,
                 concern_match_threshold: float = 0.2,
                 affect_store=None,
                 reaction_ttl_hours: float = 72,
                 affect_enabled: bool = False,
                 pace_readend=None) -> None:
        # 共享治理（night14 wake14-governance）：与 SchedulerPlugin
        # 注入同一实例；未注入时自建（targets 白名单，冷却默认 3600s）
        self._governance = (
            governance if governance is not None else ProactiveGovernance(
                targets=targets, clock=clock))
        self._wake_state = wake_state
        self._wake_state_path = "data/wake.db"  # 未注入时的惰性缺省路径
        self._eventmail = eventmail
        self._clock = clock
        self._daily_cap = max(0, int(daily_cap))  # 0 = 不设上限
        self._quiet = self._parse_quiet_hours(quiet_hours)
        self._keywords = [str(k) for k in (keywords or [])]
        # night26-interest-wake：兴趣画像读端（SELF 兴趣节实时提取）。
        # 默认 None 行为逐位不变；provider 存在时 _interest 取词优先走
        # provider，异常回退静态表（fail-open）。
        self._keywords_provider = keywords_provider
        # 反回音配额（night27-wake-anti-echo）：每 N 次分享 1 次随机
        # 刷低兴趣匹配"意外发现"；0/负=关闭（选品逐位同旧）。计数为
        # 分享序列号（进程内存，重启归零）。
        self._serendipity_every = max(0, int(serendipity_every))
        self._share_seq = 0
        # 滞留门槛（owner 轮后调整 2026-09-29 键化）：内容入箱后须滞
        # 留满 N 小时才可被分享（冲动抑制）；0/负=不滞留；默认取
        # CONTENT_MIN_RESIDENCE_HOURS=24 与原语义一致（零回归）。
        self._residence_hours = max(0.0, float(residence_hours))
        # night29 表达 v2（心事驱动）：默认关=零回归（tick 逐位走旧
        # 路径）。concern_readend 返回 ConcernStack（concern.screen 消
        # 费），recall_readend 返回真实 recall 文本（空=无钩子，绝不
        # 强行挂记忆）；两读端装配闭包注入（night26 keywords_provider
        # 先例），main 接线归 step3。心事匹配阈值随构造注入。
        self._expression_v2_enabled = bool(expression_v2_enabled)
        self._concern_readend = concern_readend
        self._recall_readend = recall_readend
        self._concern_match_threshold = float(concern_match_threshold)
        # night29-reaction-record：反应记录库（两段式「先遇见后分
        # 享」）——注入才激活反应阶段（main 装配在 expression_v2 开
        # 态必注入；缺省 None=兼容形态仅心事闸+模板，行为同 step2）。
        self._affect_store = affect_store
        self._reaction_ttl_hours = float(reaction_ttl_hours)
        # night29-emotion-state：affect 总闸（情绪/度量/控制器/决策
        # 日志共同门）——情绪埋点在 affect_enabled 开态才记（关态零
        # 开销）；store 未注入时埋点同样无效。
        self._affect_enabled = bool(affect_enabled)
        # night29-pace-controller：pace 读端（AdaptivePace 实例，main
        # 装配注入；缺省 None=关态构造参逐位同旧）。消费面唯二：effective_cap
        # （日上限有效值，active 态乘数生效）+ log_decision（决策日志）。
        # 全部交互 fail-open：pace/日志故障不挡评估。乘数只作用本读端
        # ——scheduler/Alert/静音窗/全局冷却/全局上限零触（豁免铁律）。
        self._pace_readend = pace_readend
        # 每日本地日期 → 已分享条数（进程内存计数；重启清零 = 宽松上
        # 限，池阈值/滞留/去重仍兜底）
        self._push_counts: dict = {}
        self._ctx: PluginContext | None = None
        self._task: asyncio.Task | None = None
        self._terminated = False

    # ── 生命周期（契约 v1.1：无新钩子，wake 不贡献工具） ──────────

    def initialize(self, ctx: PluginContext) -> None:
        self._ctx = ctx

    async def start(self, ctx: PluginContext) -> None:
        """常驻宿主（v1.1）：起评估 timer 循环（幂等）。"""
        self._ctx = ctx
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.create_task(self._loop())

    def terminate(self) -> None:
        """同步幂等（契约）：cancel 循环 + 关自有 wake_state。"""
        if self._terminated:
            return
        self._terminated = True
        if self._task is not None:
            self._task.cancel()
            self._task = None
        if self._wake_state is not None:
            self._wake_state.close()
            self._wake_state = None

    @property
    def governance(self) -> ProactiveGovernance:
        return self._governance

    @property
    def state(self) -> WakeState:
        """惰性建 state：未注入时按缺省路径自建（直调测试/工具面同
        一实例）。"""
        if self._wake_state is None:
            self._wake_state = WakeState(self._wake_state_path)
        return self._wake_state

    # ── 静音窗（只约束 wake） ─────────────────────────────────────

    @staticmethod
    def _parse_quiet_hours(spec: str) -> Optional[Tuple[int, int]]:
        """"HH:MM-HH:MM" → (start_min, end_min)；空 = 不启用；非法
        fail-loud（配置错误不留到运行期静默吞）。"""

        text = (spec or "").strip()
        if not text:
            return None
        m = _QUIET_RE.match(text)
        if not m:
            raise ValueError(
                f"wake_quiet_hours 格式非法（须 \"HH:MM-HH:MM\"）: {spec!r}")
        h1, m1, h2, m2 = (int(g) for g in m.groups())
        if not (h1 <= 23 and h2 <= 23 and m1 <= 59 and m2 <= 59):
            raise ValueError(f"wake_quiet_hours 时刻越界: {spec!r}")
        return h1 * 60 + m1, h2 * 60 + m2

    def _in_quiet_window(self, now: float) -> bool:
        if self._quiet is None:
            return False
        start, end = self._quiet
        if start == end:
            return False  # 零长窗不静音
        local = datetime.fromtimestamp(now)
        tod = local.hour * 60 + local.minute
        if start < end:
            return start <= tod < end
        return tod >= start or tod < end  # 跨夜（如 23:00-08:00）

    # ── 评估循环 ──────────────────────────────────────────────────

    async def _loop(self) -> None:
        logger.info("[wake] 评估循环启动（targets=%d, daily_cap=%d, "
                    "quiet=%s, keywords=%d）",
                    self._governance.count_targets(), self._daily_cap,
                    bool(self._quiet), len(self._keywords))
        try:
            while not self._terminated:
                now = float(self._clock())
                try:
                    await self.tick(now)
                except Exception as e:
                    logger.warning("[wake] tick 异常（循环继续）: %s", e,
                                   exc_info=True)
                await asyncio.sleep(_LOOP_INTERVAL_S)
        except asyncio.CancelledError:
            logger.info("[wake] 评估循环停止")
            raise

    # ── tick（公开方法：测试直调 + 循环体）；返回本次分享条数 ─────

    def _current_keywords(self) -> list:
        """_interest 取词（night26-interest-wake）：provider 存在则实时
        取兴趣画像词表，provider 抛异常 → 回退静态表并 warning（
        fail-open）；否则静态表原路径。命中/未命中/表空三档语义不动。"""

        if self._keywords_provider is not None:
            try:
                return list(self._keywords_provider())
            except Exception as e:
                logger.warning("[wake] keywords_provider 异常（回退静态兴趣表）: %s",
                               e, exc_info=True)
                return self._keywords
        return self._keywords

    def _interest(self, item: dict) -> float:
        """keyword 命中映射兴趣：命中 0.8 / 未命中 0.3 / 表空 0.5。"""

        keywords = self._current_keywords()
        if not keywords:
            return _INTEREST_NEUTRAL
        text = (f"{item.get('title') or ''}\n{item.get('summary') or ''}"
                ).lower()
        for kw in keywords:
            if kw.lower() in text:
                return _INTEREST_HIT
        return _INTEREST_MISS

    # ── night29 表达 v2（心事驱动） ──────────────────────────────

    def _record_emotion(self, kind: str, delta: float, now: float) -> None:
        """情绪埋点（affect_enabled 开态才记，关态零开销；落库失败只
        warning 不挡分享评估——埋点是观测面）：池到货+urge、撞心事
        +urge（增量常数=affect 模块显式假设，NOTES 登记）。"""

        if not self._affect_enabled or self._affect_store is None:
            return
        try:
            self._affect_store.record_emotion(kind, delta, now=now)
        except Exception as e:
            logger.warning("[wake] 情绪埋点失败（不挡评估）: %s", e)

    def _concern_gate(self, source_item: dict):
        """心事闸（v2 开态才有）：选中条目过 concern.screen——命中返
        回栈内最高优先心事，无命中返回 None（沉默，条目留池）。读端
        未装配/栈空/读端异常（warning fail-open）→ None：沉默是默认
        态，宁可不开口不硬造关联。"""

        if self._concern_readend is None:
            return None
        try:
            stack = self._concern_readend()
            text = (f"{source_item.get('title') or ''}\n"
                    f"{source_item.get('summary') or ''}")
            matches = stack.screen(text, self._concern_match_threshold)
        except Exception as e:
            logger.warning("[wake] 心事读端异常（按无命中沉默处理）: %s",
                           e, exc_info=True)
            return None
        return matches[0] if matches else None

    def _safe_recall(self, query: str) -> str:
        """真实 recall 钩子读端（query=命中心事文本）：空=无钩子（合
        法，绝不强行挂记忆）；读端异常 warning 降级为无钩子
        （fail-open）。"""

        if self._recall_readend is None:
            return ""
        try:
            return str(self._recall_readend(str(query or "")) or "").strip()
        except Exception as e:
            logger.warning("[wake] recall 读端异常（按无钩子处理）: %s",
                           e, exc_info=True)
            return ""

    async def _entry_reaction(self, source_item: dict, concern: dict,
                              recall: str):
        """两段式反应记录（先遇见后分享）：同 mail_id 未过期反应直接
        复用（reaction_ttl_hours）；无则反应 LLM 生成并落库。
        fail-closed：解析失败=无反应；share_worthy=no=不值得说——
        两类都沉默（绝不静默采信）。
        返回 (reaction|None, silenced: bool, reason: str)：
          store 未注入 → (None, False, "inactive")（反应阶段未激活—
          兼容形态，行为同 step2：心事闸+模板直接生成，零 LLM 零落
          库）；复用缓存 yes → (reaction, False, "cache_yes")；复用
          缓存 no → (None, True, "cache_no")；新生成解析失败 →
          (None, True, "parse_fail")；新生成 no → (None, True,
          "not_worthy")；新生成 yes → (reaction, False, "generated")。
          reason 进决策日志 gates.reaction（可推演）。
        """

        if self._affect_store is None:
            return None, False, "inactive"
        item_id = source_item["mail_id"]
        cached = self._affect_store.get_valid_reaction(
            item_id, now=float(self._clock()),
            ttl_hours=self._reaction_ttl_hours)
        if cached is not None:
            if not cached.get("share_worthy"):
                return None, True, "cache_no"  # 已判不值得说 → 沉默
            return cached, False, "cache_yes"  # 未过期复用：零 LLM 零重写
        prompt = build_reaction_prompt(
            title=str(source_item.get("title") or ""),
            summary=str(source_item.get("summary") or ""),
            concern=concern.get("text") or "", recall=recall)
        response = await self._ctx.provider.chat(
            messages=[{"role": "user", "content": prompt}],
            tools=[], model=self._ctx.model,
            max_tokens=self._ctx.max_tokens, system=REACTION_SYSTEM)
        parsed = parse_entry_reaction(response.content or "")
        if parsed is None:
            logger.info(
                "[wake] no_reaction 反应解析失败（fail-closed 沉默）："
                "条目 %s", item_id)
            return None, True, "parse_fail"  # 无反应=不开口，绝不静默采信
        reaction = self._affect_store.save_reaction(
            mail_id=item_id, concern_ref=concern.get("concern_id") or "",
            noticed_why=parsed["noticed_why"], stance=parsed["stance"],
            doubt=parsed["doubt"], memory_hooks=([recall] if recall else []),
            share_worthy=parsed["share_worthy"], now=float(self._clock()))
        if not parsed["share_worthy"]:
            logger.info(
                "[wake] no_reaction 反应判不值得说（沉默，条目留池）："
                "条目 %s", item_id)
            return None, True, "not_worthy"
        return reaction, False, "generated"

    async def _generate_draft(self, prompt: str) -> str:
        """v2 生成稿（插件内生成，exploration 结构化调用先例）：独立
        system 提示词 + 表达模板，零工具。"""

        response = await self._ctx.provider.chat(
            messages=[{"role": "user", "content": prompt}],
            tools=[], model=self._ctx.model,
            max_tokens=self._ctx.max_tokens,
            system=EXPRESSION_V2_SYSTEM)
        return str(response.content or "")

    async def _compose_share_v2(self, source_item: dict, concern: dict,
                                recall: str = "", reaction: dict | None = None
                                ):
        """主体性模板 v2 生成 + 禁总结体确定性机械重试一次：生成稿命
        中模式表 → 更强约束重试一次；仍命中照发并如实记日志（不靠
        LLM 自觉）。reaction（反应记录）非空时为注入主材料。返回
        (分享稿, 是否触发过重试)。"""

        title = str(source_item.get("title") or "").strip()
        prompt = build_expression_v2_prompt(
            concern=concern.get("text") or "", title=title,
            summary=str(source_item.get("summary") or ""),
            recall=recall, reaction=reaction)
        draft = await self._generate_draft(prompt)
        retried = hits_summary_style(draft, title)
        if retried:
            draft = await self._generate_draft(
                prompt + _EXPRESSION_V2_RETRY_LINE)
            if hits_summary_style(draft, title):
                logger.info(
                    "[wake] 禁总结体重试后仍命中（照发，如实留痕）")
        if not (draft or "").strip():
            raise ValueError("wake v2 生成稿为空（重试后仍为空）")
        logger.info("[wake] v2 分享稿就绪（summary_style_retry=%s，"
                    "reaction_main_material=%s）",
                    retried, reaction is not None)
        return draft.strip(), retried

    def _share_target(self) -> Tuple[str, str]:
        """分享目标：白名单第一项（主通道语义；全量播报是 Alert 的
        语义，wake 单发不轰炸）。白名单空不应发生（装配门），防御
        报错。"""

        targets = self._governance.targets
        if not targets:
            raise ValueError("wake 白名单为空（schedule_targets 未配置）")
        channel, _, chat_id = str(targets[0]).partition(":")
        if not channel or not chat_id:
            raise ValueError(f"wake 白名单目标格式非法（须 "
                             f"\"channel:chat_id\"）: {targets[0]}")
        return channel, chat_id

    async def tick(self, now: float) -> int:
        if self._terminated:
            return 0
        # night29 统一决策日志：全闸位状态线程化（gates 随评估推进，
        # 每个出口落一行——影子期可推演锚：每次开口/沉默必须能从日志
        # 行还原全部闸位状态）。pace 缺省 None=关态零日志零开销。
        gates: dict = {"quiet": False, "throttle": None, "pool": None,
                       "concern": None, "reaction": None,
                       "emotion_urge": None, "pace_tier": None,
                       "multiplier": None}

        def _pace_log(outcome: str) -> None:
            if self._pace_readend is None:
                return
            try:
                if self._affect_enabled and self._affect_store is not None:
                    gates["emotion_urge"] = round(
                        self._affect_store.current_emotion("urge", now), 4)
                current = getattr(self._pace_readend, "current", None)
                current = current() if callable(current) else current
                gates["pace_tier"] = (current or {}).get("tier")
                gates["multiplier"] = (current or {}).get("multiplier")
            except Exception as e:
                logger.warning("[wake] gates 快照失败（日志照落）: %s", e)
            try:
                self._pace_readend.log_decision(source="wake", gates=gates,
                                                outcome=outcome, now=now)
            except Exception as e:
                logger.warning("[wake] 决策日志失败（fail-open）: %s", e)

        # 1. 静音窗：直接跳过本次评估（无 attempt——评估未开始）
        if self._in_quiet_window(now):
            gates["quiet"] = True
            _pace_log("quiet")
            logger.info("[wake] 静音窗内，跳过本次评估")
            return 0
        # 2. 每日上限（按注入时钟的本地日期计数；0=不限）。night29
        # pace：effective_cap 读端注入——active 态乘数生效（ceil(base×
        # multiplier)），shadow/关态原值（行为逐位同旧）；读端失败按
        # 原上限（fail-open）。
        today = datetime.fromtimestamp(now).strftime("%Y-%m-%d")
        effective_cap = self._daily_cap
        if self._pace_readend is not None:
            try:
                effective_cap = int(self._pace_readend.effective_cap(
                    self._daily_cap, source="wake", now=now))
            except Exception as e:
                logger.warning("[wake] pace 读端失败（按原上限）: %s", e)
                effective_cap = self._daily_cap
        if 0 < effective_cap <= self._push_counts.get(today, 0):
            _pace_log("daily_cap")
            logger.info("[wake] 已达每日上限（%d/%d），跳过本次评估",
                        self._push_counts.get(today, 0), effective_cap)
            return 0
        # 2.5 全局每日主动上限（owner 指示 2026-09-23）：与 scheduler
        # 共享 governance 账本（本插件 mark_pushed 亦计入）；达限跳过
        # 本次评估（池条目留待新账本日，不丢）——night29 豁免铁律：
        # 全局上限零触（乘数不作用于此）
        if self._governance.daily_cap_active(now):
            _pace_log("global_cap")
            logger.info("[wake] 达全局每日主动上限（%d/%d），跳过本次评估",
                        self._governance.pushes_today(now),
                        self._governance.daily_cap)
            return 0
        # 3. attempt begin（先崩溃恢复：遗留 checking 置 failed）
        state = self.state
        state.close_interrupted(now)
        state.begin_attempt(f"wake-{int(now)}", now)
        state.note_evaluation(now)
        try:
            # 4. unsettled 过滤 seen + 滞留（age < residence_hours
            # 不合格；0=不滞留，键化见构造参 residence_hours）
            seen_filtered = [i for i in self._eventmail.unsettled_content()
                             if not state.is_seen(i["mail_id"])]
            now_dt = datetime.fromtimestamp(now)
            eligible = []
            for item in seen_filtered:
                first_seen = _parse_iso(item.get("created_at"))
                age_hours = ((now_dt - first_seen).total_seconds() / 3600
                             if first_seen is not None else 0.0)
                if age_hours >= self._residence_hours:
                    eligible.append(item)
            if not eligible:
                gates["pool"] = "empty"
                state.finish_attempt("no_due", now)
                _pace_log("no_due")
                return 0
            # night29 情绪埋点：池到货 +urge（有新料入池即记；增量常
            # 数=显式假设非真理，affect.py 模块声明+NOTES 登记）
            self._record_emotion("urge", INCREMENT_POOL_ARRIVAL_URGE, now)
            # 5. keyword 兴趣 → 一次性打分 → measure_pool
            events = []
            scores = []
            interest_by_id: dict = {}
            for item in eligible:
                interest = self._interest(item)
                interest_by_id[item["mail_id"]] = interest
                initial = build_initial_score(
                    interest, has_published_at=True, wake_eligible=True)
                events.append({
                    "id": item["mail_id"],
                    "source_id": item.get("source_id") or "unknown",
                    "first_seen_at": item.get("created_at"),
                    "_wake_initial_score": initial,
                })
                scores.append(ContentScore(
                    item.get("source_id") or "unknown", item["mail_id"],
                    "1", initial, 0.0, _iso(now)))
            state.record_scores(scores)
            result = measure_pool(events, now_dt,
                                  {e["id"] for e in events})
            if not result.should_wake:
                # eligible 非空必含新增 → 不开口即池不足
                gates["pool"] = "insufficient"
                state.finish_attempt("pool_insufficient", now)
                _pace_log("pool_insufficient")
                logger.info(
                    "[wake] 池不足（pool_mass=%.3f <= %.1f），继续攒料",
                    result.pool_mass, result.threshold)
                return 0
            # 6. 开口选品（night27-wake-anti-echo）：每 N 次分享 1 次
            # 随机刷低兴趣匹配"意外发现"——回音壁防御只改"选哪个"，
            # 不改"何时开口、开口几次"（池阈值/滞留/每日上限/冷却全不
            # 动）；该批无随机刷条目 → 回退常规 top-1 且配额计数不推
            # 进（名额顺延）。
            slot = (self._serendipity_every > 0
                    and (self._share_seq + 1) % self._serendipity_every
                    == 0)
            slot_used = False
            source_item = None
            if slot:
                feed_items = [i for i in eligible
                              if _is_feed_mode(i.get("source_id"))]
                if feed_items:
                    source_item = min(
                        feed_items,
                        key=lambda i: interest_by_id.get(i["mail_id"],
                                                         1.0))
                    slot_used = True
            if source_item is None:
                ranked = rank_events(events, now=now_dt)
                top = ranked[0]
                source_item = next(
                    (i for i in eligible if i["mail_id"] == top["id"]),
                    None)
            summary = (source_item.get("summary") or "").strip() or "（无摘要）"
            item_id = source_item["mail_id"]
            channel, chat_id = self._share_target()
            # ── night29 表达 v2（心事驱动，默认关=零回归）：选品之后
            # 的否决位——撞不上心事栈不开口（条目留池）；命中心事 →
            # 主体性模板生成稿（禁总结体机械重试在 _compose_share_v2
            # 内）。心事闸在三档打分/池阈值/反回音选品全部完成之后，
            # 只否决不开口，不动任何既有闸位。
            # 沉默槽位说明：wake.db outcome CHECK 白名单（agent/wake
            # .py，本轮 allow 清单外零触）无 no_concern 值——按休眠槽
            # 位 model_skip（常规设计 LLM 复核跳过语义，Isla 从未产出）
            # 落地，沉默原因以日志行 no_concern 显式留痕（可推演锚在
            # step6 决策日志 outcome 字段，jsonl 自由格式）。──
            if self._expression_v2_enabled:
                concern = self._concern_gate(source_item)
                if concern is None:
                    gates["concern"] = "miss"
                    state.finish_attempt("model_skip", now)
                    _pace_log("no_concern")
                    logger.info(
                        "[wake] no_concern 心事闸沉默：条目 %s 未撞上"
                        "任何心事（留池）", item_id)
                    return 0
                # night29 情绪埋点：撞心事 +urge（v2 开态闸位命中即记）
                self._record_emotion(
                    "urge", INCREMENT_CONCERN_HIT_URGE, now)
                gates["concern"] = "hit"
                recall = self._safe_recall(concern.get("text") or "")
                reaction, silenced, reaction_reason = \
                    await self._entry_reaction(source_item, concern, recall)
                gates["reaction"] = reaction_reason
                if silenced:
                    # 反应面沉默（fail-closed 解析失败/share_worthy=no
                    # /复用缓存 no）——同 model_skip 槽位，原因 no_
                    # reaction 日志显式留痕（见 step2 槽位说明）
                    state.finish_attempt("model_skip", now)
                    _pace_log("no_reaction")
                    return 0
                content, retried = await self._compose_share_v2(
                    source_item, concern, recall=recall, reaction=reaction)
                await self._ctx.bus.publish_inbound(InboundMessage(
                    channel=channel, sender="wake", chat_id=chat_id,
                    content=content,
                    metadata={"programmatic": True,
                              "job_id": f"wake:{item_id}",
                              "concern_ref": concern.get("concern_id") or "",
                              "summary_style_retry": retried,
                              "reaction_ref": (reaction or {}).get(
                                  "reaction_id") or ""},
                ))
            else:
                await self._ctx.bus.publish_inbound(InboundMessage(
                    channel=channel, sender="wake", chat_id=chat_id,
                    content=_WAKE_TEMPLATE.format(
                        title=source_item.get("title") or item_id,
                        summary=summary,
                        source=source_item.get("source_id") or "unknown"),
                    metadata={"programmatic": True,
                              "job_id": f"wake:{item_id}"},
                ))
            # 7. 去重标记 + 全局冷却记账（scheduler 据此 defer）+ 结算
            # + 反回音序列号（意外发现与常规分享各 +1；名额空放不推进）
            state.mark_seen(item_id)
            self._governance.mark_pushed(now)
            # night29 推送落账（回应归因的锚，step5 消费）：store 注入
            # 才记（main 装配在 expression_v2 开态注入；关态 None 零
            # 开销）。探索侧落账归 step6 pace 时一并。
            if self._affect_store is not None:
                self._affect_store.record_push(source="wake", now=now)
            state.finish_attempt("shared", now)
            self._push_counts[today] = self._push_counts.get(today, 0) + 1
            if slot_used or not slot:
                self._share_seq += 1
            gates["pool"] = "ok"
            if gates["concern"] is None and self._expression_v2_enabled:
                gates["concern"] = "hit"
            if gates["reaction"] is None and self._expression_v2_enabled:
                gates["reaction"] = "cache_yes" if reaction is not None                     else "inactive"
            _pace_log("shared")
            logger.info("[wake] 分享 1 条（driver=%s pool_mass=%.3f%s）",
                        result.driver_item_id, result.pool_mass,
                        " serendipity" if slot_used else "")
            return 1
        except Exception:
            state.finish_attempt("failed", now)
            _pace_log("failed")
            raise


def _parse_iso(text):
    """ISO 串 → naive local datetime；解析失败返回 None（按无时间
    锚处理：滞留过滤视为不合格年龄 0——宁可不分享）。"""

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
    return parsed
