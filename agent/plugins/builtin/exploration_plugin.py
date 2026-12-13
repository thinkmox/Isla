"""探索插件（night28-exploration-plugin）：主体性探索闭环的「活」件。

把 night27 的「定时器决定搜什么」倒转为「意图决定搜什么」（PLAN-
subjective-exploration §2）：

- post_turn（同步模式用 before_turn）：读 turn.history + 装配闭包（记忆读端/SELF 读端由
  main 注入，未完成探索/上次反思读端读 ExplorationStore）→ 意图
  提案评估（独立 system 提示词 LLM 结构化任务）→ 解析通过才创建
  intent 并完成批准决策。无明确问题=零动作零日志噪音（宁缺毋滥）；
  每轮最多批准一个（在飞唯一性门：已有 approved/searching/reviewing
  意图时新提案保持 proposed 继续观察）。
- start()：常驻唤醒循环（间隔默认同 wake 5min 节拍，EVALUATE_
  INTERVAL_MINUTES；时钟注入）。**定时器只唤醒探索代理，不指定查
  询词**——唤醒只对 approved 意图执行「查询生成（LLM，intent 的
  question/initial_belief→query+reason）→ feeds/queries 历史去重
  （近期已搜跳过本轮）→ execute_intent_search 搜索 → 证据落库
  （source_kind=external）→ searching→reviewing」。
- 失败隔离：查询生成失败/近期已搜/搜索失败 → 意图状态回 approved
  可再试（只影响当前意图，不触兴趣与人格）；单条证据落库失败不拖
  整轮；唤醒周期异常记日志循环继续（wake 同款）。
- 治理面（step5 接线，本步占位参数一次定型避免构造面演进）：
  governance 共账本 + exploration_daily_cap 独立计数 + 静音窗复用
  wake_quiet_hours（同 wake._parse_quiet_hours 实现）+ share_mode
  两态（active=积极分享/passive=全后台记录，构造期 fail-loud）。
"""
from __future__ import annotations
from agent.autonomy_delivery import CommunicationDeferred

import asyncio
import json
import logging
import re
import time
from datetime import datetime
from typing import Callable, Optional

from agent.affect import (
    INCREMENT_CONCERN_HIT_URGE,
    INCREMENT_POOL_ARRIVAL_URGE,
)
from agent.exploration import (
    INTENT_PROPOSAL_SYSTEM,
    REFLECTION_SYSTEM,
    SHARE_DECISION_SYSTEM,
    ExplorationStore,
    apply_intent_action,
    build_intent_proposal_prompt,
    build_reflection_prompt,
    build_share_prompt,
    finalize_reflection,
    parse_intent_proposal,
    parse_reflection,
    parse_share_decision,
    validate_share_decision,
)
from agent.expression_delivery import (
    STATUS_DELIVERED,
    STATUS_DELIVERY_FAILED,
    STATUS_GENERATED,
    STATUS_GENERATION_FAILED,
    ExpressionDeliveryLedger,
)
from agent.history_terms import strip_turn_anchors
from agent.plugins.base import Plugin, PluginContext, TurnHandle, chat_structured
from agent.plugins.builtin.wake_plugin import (
    EVALUATE_INTERVAL_MINUTES,
    WakePlugin,
)
from agent.proactive_governance import ProactiveGovernance
from agent.self_expression import (
    FALLBACK_NATURAL_GENERATION_ERROR,
    MAX_EXPRESSION_CHARS,
    NATURAL_EXPRESSION_SYSTEM,
    PATH_COMPAT_TEMPLATE,
    PATH_NATURAL,
    PATH_QUALITY_REJECTED,
    PATH_TEMPLATE_FALLBACK,
    build_expression_prompt as build_natural_expression_prompt,
    build_expression_system,
    compose_expression,
    finalize_expression_draft,
    log_expression,
    parse_expression_text,
)
from bus.events import InboundMessage

logger = logging.getLogger(__name__)

# 唤醒循环间隔（默认同 wake 5min 节拍；测试可注入更短间隔）
_LOOP_INTERVAL_S = EVALUATE_INTERVAL_MINUTES * 60

# 查询生成结构化任务（独立 system 提示词，提案同款纪律）
QUERY_SYSTEM = (
    "你是探索查询词生成器。依据给出的探索意图生成一条适合内容平台"
    "搜索的查询词。只依据意图的问题与初始判断生成，不发散、不追加"
    "平台以外的目标。只输出一个 <exploration_query> 结构化块，"
    "不输出任何其他内容。块内两行：query 行为查询词（同一行），"
    "reason 行为为什么用这个词搜（同一行）。"
)

_QUERY_BLOCK_RE = re.compile(
    r"<exploration_query>(.*?)</exploration_query>", re.DOTALL)

# 唤醒周期结果常量（测试断言用）
CYCLE_QUIET = "quiet"
CYCLE_NO_DUE = "no_due"
CYCLE_QUERY_UNAVAILABLE = "query_unavailable"
CYCLE_SEARCH_FAILED = "search_failed"
CYCLE_REVIEWING = "reviewing"
# 复盘周期结果常量（night28-reflection）
CYCLE_NO_REVIEW = "no_review"
CYCLE_REFLECTION_UNAVAILABLE = "reflection_unavailable"
CYCLE_REFLECTED = "reflected"
# 分享结果常量（night28-share）
CYCLE_SHARED = "shared"
# 搜索不可用放弃常量（2026-09-29 热修）：feeds search 未启用属持久
# 配置态非瞬态失败——重试无意义，意图 abandoned 终态
CYCLE_INTENT_ABANDONED = "intent_abandoned"
# 搜索节流常量（owner 2026-09-29 控频）：距上次探索搜索不足最小间隔
CYCLE_SEARCH_THROTTLED = "search_throttled"

# 探索主体性分享模板（night28 三句式骨架；PLAN-subjectivity-state
# 起**降级为回退**：自然表达器（natural_expression_enabled）开启时
# 默认路径走 self_expression 自然生成，本模板只在生成器异常时兜底
# 回退（旧模板只作回退——PLAN 阶段 3）；断言不含「主动分享任务」，
# 测试钉住）：
# 我刚才在继续想我们之前提到的 X。我原本以为 Y，后来查到 Z，发现
# 这个判断可能不完整。这件事未必现在有用，但我觉得值得告诉你。
SHARE_TEMPLATE = (
    "我刚才在继续想我们之前提到的{topic}。"
    "我原本以为{initial_belief}，后来查到{observed}，"
    "发现这个判断可能不完整。"
    "这件事未必现在有用，但我觉得值得告诉你。"
)

# 分享消息 metadata 必带五键（system-generated 不伪装用户对话——
# 整理器凭 programmatic/source_kind 识别系统生成）：
# programmatic / source_kind / intent_id / exploration_track /
# share_reason
SHARE_SOURCE_KIND = "exploration"

# 表达溯源 source_kind（P1 要求 programmatic 消息携带 source_kind；
# 与 SHARE_SOURCE_KIND 同值——投递账本按它认领结算归属）
EXPRESS_SOURCE_KIND = SHARE_SOURCE_KIND

# 每轮每意图证据落库上限（条目多于预算时按序截断——证据是复盘原料
# 不是全集，min_evidence 门槛管下限、本预算管上限）
MAX_EVIDENCE_PER_CYCLE = 5


def _iso(now: float) -> str:
    return datetime.fromtimestamp(now).isoformat(timespec="seconds")


_WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def _iso_weekday(now: float) -> str:
    """表达面 current_time：ISO 时刻 + 星期（LLM 从日期自行推算星期
    不可靠——样本实测把周二说成周一；材料直接给锚）。"""
    dt = datetime.fromtimestamp(now)
    return f"{dt.isoformat(timespec='seconds')} {_WEEKDAYS[dt.weekday()]}"


def build_query_prompt(intent: dict) -> str:
    """查询生成 prompt：意图 question/初始判断/停止条件 → 一条查询词
    +理由。查询词由已批准意图生成（intent_id 由插件落账本），定时器
    不参与词面。"""
    proposal = intent.get("proposal") or {}
    initial_belief = str(proposal.get("initial_belief") or "").strip()
    stop_condition = str(proposal.get("stop_condition") or "").strip()
    return (
        f"【探索问题】{intent.get('question') or ''}\n"
        f"【初始判断】{initial_belief or '（无）'}\n"
        f"【停止条件】{stop_condition or '（无）'}\n\n"
        "为验证或更新这个判断生成一条搜索查询词：\n"
        "<exploration_query>\n"
        "query: 查询词\n"
        "reason: 为什么用这个词搜\n"
        "</exploration_query>"
    )


def parse_exploration_query(text: str) -> dict | None:
    """查询词结构化解析（fail-closed）：块缺失/query 空 → None
    （本轮不搜索，意图回队列）。reason 宽容（缺省空串）。"""
    raw = str(text or "")
    m = _QUERY_BLOCK_RE.search(raw)
    if m is None:
        return None
    fields = {}
    for line in m.group(1).splitlines():
        line = line.strip()
        for sep in (":", "："):
            if sep in line:
                key, _, value = line.partition(sep)
                key = key.strip()
                if key and " " not in key:
                    fields[key] = value.strip()
                break
    query = " ".join(fields.get("query", "").split())
    if not query:
        return None
    return {"query": query, "reason": fields.get("reason", "")}


class ExplorationPlugin(Plugin):
    """探索插件：回合意图提案 + start 唤醒循环 + 分享治理面。"""

    name = "exploration"

    def __init__(self, *, store: Optional[ExplorationStore] = None,
                 service=None,
                 governance: Optional[ProactiveGovernance] = None,
                 clock: Callable[[], float] = time.time,
                 loop_interval_s: float = _LOOP_INTERVAL_S,
                 memory_reader: Optional[Callable[[], str]] = None,
                 self_reader: Optional[Callable[[], str]] = None,
                 query_history=None,
                 daily_cap: int = 2, quiet_hours: str = "",
                 share_mode: str = "active",
                 independent_enabled: bool = True,
                 min_evidence: int = 2,
                 search_min_interval_minutes: int = 30,
                 affect_store=None,
                 pace_readend=None,
                 affect_enabled: bool = False,
                 self_state_store=None,
                 natural_expression_enabled: bool = False,
                 expression_log_path=None,
                 delivery_ledger=None,
                 persona_readend: Optional[Callable[[], str]] = None,
                 dialogue_readend: Optional[Callable] = None,
                 recall_readend: Optional[Callable[[list], str]] = None,
                 settlement_coordinator=None,
                 interest_search=None,
                 defer_to_post_turn: bool = False,
                 style_bank=None,
                 ) -> None:
        if share_mode not in ("active", "passive"):
            raise ValueError(
                f"exploration_share_mode 非法: {share_mode!r}"
                "（合法: active|passive）")
        # 共享治理（night28 接线）：与 scheduler/wake 注入同一实例
        self._governance = (
            governance if governance is not None else ProactiveGovernance(
                clock=clock))
        self.autonomy_store = None
        self.autonomy_delivery_gate = None
        self.autonomy_attention_selector = None
        self.autonomy_persona_managed = False
        self.autonomy_lookup_permitted = True
        self._store = store
        self._store_path = "data/exploration.db"  # 惰性缺省路径
        self._service = service
        self._interest_search = interest_search
        self._style_bank = style_bank
        self.defer_to_post_turn = defer_to_post_turn
        self._clock = clock
        self._loop_interval_s = float(loop_interval_s)
        # 装配闭包读端（main 注入；fail-open 读失败为空段）
        self._memory_reader = memory_reader
        self._self_reader = self_reader
        # 查询历史（feeds/queries.QueryHistory——与 feeds 定时抓取同
        # 一账本；None 惰性取默认路径）
        self._query_history = query_history
        # 分享治理面（step5 接线；参数本步一次定型）
        self._daily_cap = max(0, int(daily_cap))  # 0 = 不设上限
        self._quiet = WakePlugin._parse_quiet_hours(quiet_hours)
        self._share_mode = share_mode
        self._independent_enabled = bool(independent_enabled)
        self._min_evidence = max(1, int(min_evidence))
        self._share_counts: dict = {}  # 探索分享独立每日计数（进程内存）
        # 搜索节流（owner 2026-09-29 控频）：两次探索搜索的最小间隔；
        # 0/负=不限。计时进程内存（last_search_at 重启归零如实声明）
        self._search_min_interval_s = max(
            0.0, float(search_min_interval_minutes) * 60)
        self._last_search_at: Optional[float] = None
        # night29 affect 面（pace-controller 探索侧全接线）：情感库
        # （推送落账+情绪埋点）与 pace 读端（effective_cap 日上限消
        # 费+决策日志）。缺省 None/False=关态构造参逐位同旧（零回
        # 归）；全部交互 fail-open。乘数只作用探索独立日上限——全局
        # 日上限/冷却/静音窗零触（豁免铁律）；探索分享天然以意图
        # （=心事）为源，不过心事闸但共享乘数与决策日志（PLAN 接线
        # 声明）。
        self._affect_store = affect_store
        self._pace_readend = pace_readend
        self._affect_enabled = bool(affect_enabled)
        # PLAN-subjectivity-state：自我状态库（复盘 admission 落状态/
        # 分享成功 mark_expressed）+ 自然表达器总开关（False=SHARE_
        # TEMPLATE 现状路径逐位同旧）+ 表达留痕路径。缺省零回归。
        self._self_state_store = self_state_store
        self._natural_expression_enabled = bool(natural_expression_enabled)
        self._expression_log_path = expression_log_path
        # P1（PLAN-subjectivity-audit-fix）：投递结算账本——自然表达
        # 开态入队≠投递，只有 delivered 回执才结算（mark_expressed/
        # 治理记账/推送落账/日计数）；模板兼容路径（natural 关）不写
        # 账本、维持旧即时结算语义（零回归）。
        self._delivery_ledger = delivery_ledger
        # 表达人格与对话材料读端（PLAN-proactive-continuity-expression
        # step4，装配闭包注入，与 wake 同形）：persona_readend=装配同
        # 源人格文本（VEDA live 读端；None=纯纪律 system 同旧）；
        # dialogue_readend(channel, chat_id)=目标会话双方近期对话。
        # REVIEW P2：recall_readend(memory_ids)=真实记忆文本读端——
        # used_ids 有关联声明时取可验证文本，取不到文本就不能暗示读到
        # 记忆（ID 不单独入表达面）。
        self._persona_readend = persona_readend
        self._dialogue_readend = dialogue_readend
        self._recall_readend = recall_readend
        # 权威结算协调器（PLAN-proactive-authoritative-settlement §二，
        # keyword-only 尾参）：注入时 initialize 只订阅已验证结果并从
        # 权威成功记录重建日计数——原始回执的成功事实唯一入口在协调
        # 器。None（纯离线测试/显式兼容模式）保留旧原始回执订阅面
        # （生产 main 新模式必须注入，装配错误 fail-loud）。
        self._settlement_coordinator = settlement_coordinator
        self._settled_expressions: set = set()
        self._ctx: PluginContext | None = None
        self._task: asyncio.Task | None = None
        self._terminated = False

    # ── 生命周期 ────────────────────────────────────────────────

    def initialize(self, ctx: PluginContext) -> None:
        self._ctx = ctx
        # P1 投递回执订阅（自然表达开态）；bus 无回执面（旧测试垫片）
        # 时静默跳过——fail-open。
        # 权威结算模式（协调器注入）：订阅已验证结果；不订阅原始回执。
        if self._natural_expression_enabled:
            if self._settlement_coordinator is not None:
                self._settlement_coordinator.subscribe_result(
                    EXPRESS_SOURCE_KIND, self._on_settlement_result)
                self._rebuild_share_counts()
                return
            subscribe = getattr(ctx.bus, "subscribe_receipt", None)
            if callable(subscribe):
                subscribe(self._on_delivery_receipt)

    @property
    def ledger(self) -> ExpressionDeliveryLedger:
        """惰性建投递账本（自然表达开态必有账本；未注入时进程内库兜
        底，持久账本由 main 装配注入）。"""
        if self._delivery_ledger is None:
            self._delivery_ledger = ExpressionDeliveryLedger(":memory:")
        return self._delivery_ledger

    async def start(self, ctx: PluginContext) -> None:
        """常驻宿主（契约 v1.1）：起唤醒循环（幂等）。"""
        self._ctx = ctx
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.create_task(self._loop())

    def terminate(self) -> None:
        """同步幂等（契约）：cancel 循环 + 关自有 store。"""
        if self._terminated:
            return
        self._terminated = True
        if self._task is not None:
            self._task.cancel()
            self._task = None
        if self._store is not None:
            self._store.close()
            self._store = None

    @property
    def store(self) -> ExplorationStore:
        if self._store is None:
            self._store = ExplorationStore(self._store_path)
        return self._store

    @property
    def governance(self) -> ProactiveGovernance:
        return self._governance

    @property
    def query_history(self):
        if self._query_history is None:
            from feeds.queries import DEFAULT_HISTORY_PATH, QueryHistory
            self._query_history = QueryHistory(DEFAULT_HISTORY_PATH)
        return self._query_history

    # ── 静音窗（复用 wake 同一解析实现与语义） ───────────────────

    def _in_quiet_window(self, now: float) -> bool:
        if self._quiet is None:
            return False
        start, end = self._quiet
        if start == end:
            return False
        local = datetime.fromtimestamp(now)
        tod = local.hour * 60 + local.minute
        if start < end:
            return start <= tod < end
        return tod >= start or tod < end

    # ── 回合意图提案评估 ────────────────────────────────────────

    # ── night29 affect 面（情绪埋点/决策日志/pace 上限消费） ────

    def _record_emotion(self, kind: str, delta: float, now: float) -> None:
        """情绪埋点（affect_enabled 开态才记，关态零开销；失败只
        warning 不挡周期）：证据到货+urge（池到货探索侧同源）、分享
        成功+urge（撞心事探索侧同源——分享天然以意图=心事为源）。"""

        if not self._affect_enabled or self._affect_store is None:
            return
        try:
            self._affect_store.record_emotion(kind, delta, now=now)
        except Exception as e:
            logger.warning("[exploration] 情绪埋点失败（不挡周期）: %s", e)

    def _base_gates(self) -> dict:
        """探索侧决策日志 gates 基形：探索分享天然以意图（=心事）为
        源——concern 恒 "intent_source"（不受心事闸，PLAN 接线声明）；
        reaction/pool 与探索面无涉（None）；throttle/pool 语义归
        wake。"""

        return {"quiet": False, "throttle": None, "pool": None,
                "concern": "intent_source", "reaction": None,
                "emotion_urge": None, "pace_tier": None,
                "multiplier": None}

    def _pace_log(self, gates: dict, outcome: str, now: float) -> None:
        """统一决策日志（affect_enabled 即记，shadow 同权重；写失败
        fail-open 不炸周期）。"""

        if self._pace_readend is None:
            return
        try:
            gates = dict(gates or {})
            if self._affect_enabled and self._affect_store is not None:
                gates["emotion_urge"] = round(
                    self._affect_store.current_emotion("urge", now), 4)
            current = getattr(self._pace_readend, "current", None)
            current = current() if callable(current) else current
            gates["pace_tier"] = (current or {}).get("tier")
            gates["multiplier"] = (current or {}).get("multiplier")
            self._pace_readend.log_decision(source="exploration",
                                            gates=gates, outcome=outcome,
                                            now=now)
        except Exception as e:
            logger.warning("[exploration] 决策日志失败（fail-open）: %s", e)

    def _effective_daily_cap(self, now: float) -> int:
        """探索独立日上限有效值：active 态乘数生效（ceil(base×m)），
        shadow/关态原值（行为逐位同旧）；读端失败按原上限。全局日上
        限/冷却/静音窗零触（豁免铁律——乘数只作用本值）。"""

        cap = self._daily_cap
        if self._pace_readend is not None:
            try:
                cap = int(self._pace_readend.effective_cap(
                    self._daily_cap, source="exploration", now=now))
            except Exception as e:
                logger.warning("[exploration] pace 读端失败（按原上限）: %s",
                               e)
                cap = self._daily_cap
        return cap

    async def before_turn(self, turn: TurnHandle) -> None:
        if not self.defer_to_post_turn:
            await self._try_evaluate_proposal(turn)

    async def post_turn(self, turn: TurnHandle) -> None:
        if self.defer_to_post_turn:
            await self._try_evaluate_proposal(turn)

    async def _try_evaluate_proposal(self, turn: TurnHandle) -> None:
        try:
            await self._evaluate_proposal(turn)
        except Exception as e:
            logger.warning(
                "[exploration] 提案评估失败（本轮跳过，不影响回合）: %s",
                e, exc_info=True)

    async def _evaluate_proposal(self, turn: TurnHandle) -> None:
        metadata = getattr(turn.msg, "metadata", None) or {}
        if turn.isolated or metadata.get("programmatic"):
            return
        if self._ctx is None:
            return
        prompt = build_intent_proposal_prompt(
            conversation_summary=self._conversation_summary(turn),
            related_memory=self._safe_read(self._memory_reader),
            unfinished_explorations=self._unfinished_text(),
            self_interests=self._safe_read(self._self_reader),
            last_reflection=self._last_reflection_text())
        response = await chat_structured(
            self._ctx.provider,
            messages=[{"role": "user", "content": prompt}],
            tools=[], model=self._ctx.model,
            max_tokens=min(int(self._ctx.max_tokens or 512), 512),
            system=INTENT_PROPOSAL_SYSTEM)
        proposal = parse_intent_proposal(response.content or "")
        if proposal is None:
            return  # 无明确问题：零动作零日志噪音
        if (proposal["track"] == "independent"
                and not self._independent_enabled):
            logger.debug("[exploration] 自有兴趣轨关闭，丢弃提案")
            return
        store = self.store
        now = float(self._clock())
        # 在飞唯一性门（每轮最多批准一个的落地）：已有在飞意图 →
        # 新提案保持 proposed 继续观察
        in_flight = any(
            i["status"] in ("approved", "searching", "reviewing")
            for i in store.list_intents(active_only=True))
        action = "observe" if in_flight else "search"
        created = store.create_intent(
            track=proposal["track"], origin="conversation",
            question=proposal["question"], why_now=proposal["why_now"],
            proposal=proposal, now=now)
        if created["dedup"]:
            return  # 幂等：活跃窗口内重复提案不重复建不重复批准
        apply_intent_action(store, created["intent_id"], action, now=now)
        logger.info("[exploration] 意图已建（%s 轨，行动=%s）：%s",
                    proposal["track"], action, proposal["question"])

    def _conversation_summary(self, turn: TurnHandle) -> str:
        """从最近的用户与助手消息取最多 8 条、总计最多 1600 字符。"""
        lines = []
        total_chars = 0
        found_user = False
        for item in reversed(turn.history or []):
            if isinstance(item, dict):
                role, content = item.get("role", ""), item.get("content", "")
            else:
                role = getattr(item, "role", "")
                content = getattr(item, "content", "")
            if role not in {"user", "assistant"}:
                continue
            original = str(content or "").lstrip()
            cleaned = strip_turn_anchors(original).lstrip()
            if cleaned.startswith("[对话摘要]"):
                continue
            text = " ".join((cleaned or original).split())
            if not text:
                continue
            limit = 600 if role == "user" and not found_user else 280
            found_user = found_user or role == "user"
            line = f"{role}: {text[:limit]}"
            total_chars += len(line) + bool(lines)
            if total_chars > 1600:
                break
            lines.append(line)
            if len(lines) == 8:
                break
        return "\n".join(reversed(lines))

    @staticmethod
    def _safe_read(reader) -> str:
        if reader is None:
            return ""
        try:
            return str(reader() or "")
        except Exception as e:
            logger.warning("[exploration] 读端失败（空段降级）: %s", e)
            return ""

    def _unfinished_text(self) -> str:
        rows = self.store.list_intents(active_only=True)
        if not rows:
            return ""
        return "\n".join(
            f"- [{r['status']}/{r['track']}] {r['question']}"
            for r in rows[-5:])

    def _last_reflection_text(self) -> str:
        reflection = self.store.latest_reflection()
        if reflection is None:
            return ""
        return (
            f"initial_belief={reflection.get('initial_belief', '')}；"
            f"belief_change={reflection.get('belief_change', '')}；"
            f"next_action={reflection.get('next_action', '')}")

    # ── start：常驻唤醒循环（只唤醒，不指定查询词） ───────────────

    async def _loop(self) -> None:
        logger.info("[exploration] 唤醒循环启动（interval=%.0fs, "
                    "quiet=%s, share_mode=%s）",
                    self._loop_interval_s, bool(self._quiet),
                    self._share_mode)
        try:
            while not self._terminated:
                now = float(self._clock())
                try:
                    await self.wake_cycle(now)
                except Exception as e:
                    logger.warning(
                        "[exploration] 唤醒周期异常（循环继续）: %s",
                        e, exc_info=True)
                try:
                    await self.review_cycle(now)
                except Exception as e:
                    logger.warning(
                        "[exploration] 复盘周期异常（循环继续）: %s",
                        e, exc_info=True)
                await asyncio.sleep(self._loop_interval_s)
        except asyncio.CancelledError:
            logger.info("[exploration] 唤醒循环停止")
            raise

    def _recover_intents(self, now):
        changes=self.store.recover_intents(now=now)
        for change in changes:
            logger.info('[exploration] intent recovery %s: %s -> %s (%s)',
                        change['intent_id'],change['previous'],change['status'],change['reason'])

    async def wake_cycle(self, now: float) -> str:
        """单次唤醒周期（公开方法：测试直调 + 循环体）。只对 approved
        意图执行查询生成→搜索→证据落库→searching→reviewing。night29
        pace：每个出口落统一决策日志（gates 全闸位可推演）。"""
        if not self.autonomy_lookup_permitted:
            return 'autonomous_lookup_disabled'
        gates = self._base_gates()
        if self._terminated:
            return "terminated"
        # 静音窗约束整个探索唤醒周期（搜索面夜间静默——feeds 抓取面
        # 同款纪律；分享治理在 step5 同窗复用）
        if self._in_quiet_window(now):
            gates["quiet"] = True
            self._pace_log(gates, "quiet", now)
            return CYCLE_QUIET
        self._recover_intents(now)
        # 搜索节流（owner 控频）：距上次探索搜索不足最小间隔 → 本轮
        # 不搜索（意图保持 approved 原样，零认领零查询生成零请求）
        if (self._search_min_interval_s > 0
                and self._last_search_at is not None
                and now - self._last_search_at < self._search_min_interval_s):
            gates["throttle"] = True
            self._pace_log(gates, "throttled", now)
            return CYCLE_SEARCH_THROTTLED
        store = self.store
        self._admit_current_curiosity(now)
        intent = store.claim_next_intent(now=now)  # approved → searching
        if intent is None:
            self._pace_log(gates, "no_due", now)
            return CYCLE_NO_DUE
        query_plan = await self._generate_query(intent)
        if query_plan is None:
            # 生成失败或近期已搜：状态回 approved 可再试（只影响当前
            # 意图，不触兴趣与人格）
            store.set_intent_status(intent["intent_id"], "approved",
                                    now=now)
            self._pace_log(gates, "query_unavailable", now)
            return CYCLE_QUERY_UNAVAILABLE
        try:
            self._last_search_at = float(now)  # 尝试即计频（风险面=请求）
            if self._interest_search is not None and self.autonomy_store is not None:
                result = await self._interest_search.run(
                    intent=intent, initial_query=query_plan['query'],
                    provider=self._ctx.provider, model=self._ctx.model,
                    authority=self.autonomy_store, history=self.query_history, now=now,
                    self_text=self._self_reader() if self._self_reader else '',
                    prior_evidence=store.list_evidence(intent['intent_id']))
            else:
                result = self._execute_search(query_plan["query"])
        except Exception as e:
            logger.warning("[exploration] 搜索异常（意图回队列）: %s", e)
            store.set_intent_status(intent["intent_id"], "approved",
                                    now=now)
            self._pace_log(gates, "search_failed", now)
            return CYCLE_SEARCH_FAILED
        if not result.get("ok"):
            errors = [str(e) for e in (result.get("errors") or [])]
            if any("未启用" in e for e in errors):
                # 持久配置态（feeds search 未启用）非瞬态失败：重试无
                # 意义（此前每 5min 空转重试同一意图）——意图 abandoned
                # 终态，换探索方向；owner 开启 feeds search 后新意图
                # 即可正常搜索
                store.set_intent_status(intent["intent_id"], "abandoned",
                                        now=now)
                logger.warning(
                    "[exploration] feeds search 未启用（%s），意图 %s "
                    "放弃——开启 feeds search 后新意图可正常搜索",
                    errors, intent["intent_id"])
                self._pace_log(gates, "intent_abandoned", now)
                return CYCLE_INTENT_ABANDONED
            store.set_intent_status(intent["intent_id"], "approved",
                                    now=now)
            logger.warning(
                "[exploration] 搜索失败（意图 %s 回队列可再试）: %s",
                intent["intent_id"], errors)
            self._pace_log(gates, "search_failed", now)
            return CYCLE_SEARCH_FAILED
        recorded = 0
        for entry in (result.get("entries") or [])[:MAX_EVIDENCE_PER_CYCLE]:
            if self.autonomy_attention_selector is not None:
                material = str(entry.get('url') or entry.get('id') or '')
                if material:
                    from feeds.normalize import experience_body
                    await self.autonomy_attention_selector.observe_external(
                        source='lookup', material=material, body=experience_body(entry),
                        trace='lookup:'+intent['intent_id'],
                        now=datetime.fromtimestamp(now).astimezone())
            try:
                store.record_evidence(
                    intent["intent_id"],
                    source_id=str(entry.get("source") or "unknown"),
                    title=str(entry.get("title") or "（无标题）"),
                    url=str(entry.get("url") or ""),
                    excerpt=str(entry.get("content_excerpt") or ""),
                    source_kind="external", now=now)
                recorded += 1
            except ValueError as e:
                logger.warning("[exploration] 单条证据落库失败（跳过）: %s",
                               e)
        if recorded > 0:
            # night29 情绪埋点：证据到货 +urge（池到货探索侧同源——
            # 供池/证据积累不乘乘数，内在生活不停）
            self._record_emotion("urge", INCREMENT_POOL_ARRIVAL_URGE, now)
        store.set_intent_status(intent["intent_id"], "reviewing", now=now)
        gates["pool"] = "ok"
        self._pace_log(gates, "reviewing", now)
        logger.info(
            "[exploration] 意图 %s 搜索完成（query=%r 证据 %d 条）→ "
            "reviewing", intent["intent_id"], query_plan["query"], recorded)
        return CYCLE_REVIEWING

    # ── review：证据复盘（night28-reflection）─────────────────────

    async def review_cycle(self, now: float) -> str:
        """单次复盘周期（公开方法：测试直调 + 循环体）：取最老
        reviewing 意图 → 六问复盘 LLM → 语义闸（min_evidence/三类
        结果/四条件）→ complete_reflection 落库+状态迁移。解析失败=
        无复盘（绝不静默采信）：意图留在 reviewing 下轮再试。"""
        if self._terminated:
            return "terminated"
        if self._in_quiet_window(now):
            return CYCLE_QUIET
        store = self.store
        reviewing = store.list_intents(status="reviewing")
        if not reviewing:
            return CYCLE_NO_REVIEW
        intent = reviewing[0]
        evidence = store.list_evidence(intent["intent_id"])
        parsed = None
        if self._ctx is not None:
            prompt = build_reflection_prompt(intent, evidence,
                                             self._min_evidence)
            response = await chat_structured(
                self._ctx.provider,
                messages=[{"role": "user", "content": prompt}],
                tools=[], model=self._ctx.model,
                max_tokens=min(int(self._ctx.max_tokens or 1024), 1024),
                system=REFLECTION_SYSTEM)
            parsed = parse_reflection(response.content or "")
        if parsed is None:
            logger.warning(
                "[exploration] 复盘解析失败（意图 %s 留在 reviewing "
                "下轮再试，绝不静默采信）", intent["intent_id"])
            return CYCLE_REFLECTION_UNAVAILABLE
        finalized = finalize_reflection(
            parsed, evidence=evidence, min_evidence=self._min_evidence,
            user_statement_present=False,  # v1 复盘无用户在场：用户理
            # 解类候选只可能来自用户本人在对话中的明确表达，无表达即
            # 丢弃（外部文章不得推断用户偏好——语义闸机械执行）
            same_focus_explorations=self._same_focus_count(intent),
            selected_actively=intent.get("origin") != "serendipity",
            # v1 无后续观察窗：reappeared_after 恒 False——「长期观察
            # 后才影响人格」的第一版落地，四条件机制在位、晋升器轮再开
            reappeared_after=False,
            no_user_negative=True)
        store.complete_reflection(
            intent["intent_id"],
            initial_belief=finalized["initial_belief"],
            next_action=finalized["next_action"],
            new_evidence=finalized["observed"],
            belief_change=finalized["belief_change"],
            remaining_uncertainty=finalized["remaining_uncertainty"],
            memory_candidate=finalized["memory_candidate"],
            persona_candidate=finalized["persona_candidate"],
            share_suggestion={
                "share": finalized["share_suggestion"] == "share",
            },
            now=now)
        logger.info(
            "[exploration] 意图 %s 复盘完成（next=%s kind=%s 闸=%s）",
            intent["intent_id"], finalized["next_action"],
            finalized["result_kind"], finalized["gates"] or "无")
        refreshed = store.get_intent(intent["intent_id"])
        linked_state = (intent.get('proposal') or {}).get('attention_state_id')
        if linked_state and self._self_state_store is not None:
            from agent.autonomy import clip
            self._self_state_store.update_state(linked_state, metadata_merge=dict(
                research_progress=dict(
                    intent_id=intent['intent_id'],
                    discovered=clip(finalized.get('observed', ''), 160),
                    remaining=clip(finalized.get('remaining_uncertainty', ''), 160))), now=now)
        # PLAN 阶段 2/4：复盘 admission（未完成的念头创建/更新自我状
        # 态——同一状态更新而非无限重复；纯事实只进世界知识不建状态）
        # + 人格候选证据链沉淀（四条件达标候选才落，带 supporting_
        # state_ids；零 VEDA 写入）。
        state_id = self._admit_reflection_state(refreshed, finalized,
                                                now)
        self._deposit_persona_candidate(refreshed, finalized, state_id,
                                        now)
        # 分享决策（night28-share）：探索完成后单独决策——completed
        # 意图才有积极分享资格；deferred（未完成）/abandoned 一律后台
        decision = await self._decide_and_share(refreshed, finalized,
                                                now, state_id=state_id)
        return CYCLE_SHARED if decision == "shared" else CYCLE_REFLECTED

    # ── PLAN-subjectivity-state：复盘 admission 与人格候选沉淀 ───

    def _admit_reflection_state(self, intent: dict, finalized: dict,
                                now: float) -> str:
        """复盘 admission：有明确 stance（判断变化）或 unresolved
        question（仍然未知）且探索未完结（continue_or_observe/
        wait_user_feedback）时创建/更新自我状态——同一念头（同问题）
        更新既有行而非无限重复（SelfStateStore.create_state 幂等去
        重）；纯事实/放弃不建状态。origin=reflection、source_ref=
        intent_id；真实关联记忆 ID 随行。全程 fail-open。"""

        if self._self_state_store is None:
            return ""
        if self.autonomy_persona_managed:
            # External evidence already goes through the bounded attention selector.
            # The full reflection remains in exploration_reflections; legacy admission
            # must not create a second, unranked writer into the same eight slots.
            return ""
        try:
            if finalized.get("next_action") not in (
                    "continue_or_observe", "wait_user_feedback"):
                return ""
            stance = (finalized.get("belief_change")
                      or finalized.get("initial_belief") or "").strip()
            unresolved = (finalized.get("remaining_uncertainty")
                          or "").strip()
            if not stance and not unresolved:
                return ""
            memory_ids = [str(m) for m in
                          (intent.get("related_memory_ids") or [])]
            relation = "weak" if memory_ids else "none"
            created = self._self_state_store.create_state(
                content=str(intent.get("question") or "").strip(),
                origin="reflection", source_ref=intent["intent_id"],
                stance=stance, unresolved_question=unresolved,
                relation_strength=relation,
                related_memory_ids=memory_ids, now=now)
            state = self._self_state_store.admit_reaction(
                created["state_id"], stance=stance,
                unresolved_question=unresolved, continue_thinking=True,
                related_memory_ids=memory_ids, now=now)
            logger.info(
                "[exploration] 复盘状态 admission（state=%s dedup=%s）",
                state["state_id"], created.get("dedup", False))
            return state["state_id"]
        except Exception as e:
            logger.warning(
                "[exploration] 复盘状态 admission 失败（fail-open）: %s",
                e)
            return ""

    def _deposit_persona_candidate(self, intent: dict, finalized: dict,
                                   state_id: str, now: float) -> None:
        """人格候选沉淀（PLAN 阶段 4）：四条件达标候选（finalize_
        reflection 已闸）落 persona_candidates 并携带证据链 metadata
        （candidate_type/supporting_state_ids）——外部文章不能直接生
        成稳定人格候选，候选升级须两状态两窗口无反例非情绪高峰
        （reinforce_persona_candidate 判定）；第一版零 VEDA 写入。"""

        if self.autonomy_persona_managed:
            return  # Managed SELF has one bounded pending pool; legacy rows are historical only.
        candidate = finalized.get("persona_candidate") or {}
        if not candidate or self._self_state_store is None:
            return
        try:
            self.store.create_persona_candidate(
                content=candidate.get("content") or "",
                intent_id=intent["intent_id"],
                metadata={
                    "candidate_type": "recurring_attention",
                    "supporting_state_ids": ([state_id] if state_id
                                             else []),
                },
                now=now)
        except ValueError as e:
            logger.info("[exploration] 人格候选未落（%s）", e)

    # ── share：分享决策与治理接线（night28-share）─────────────────

    @staticmethod
    def _priority_tier(proposal: dict) -> str:
        """结构化档位推导（选择优先级五档的插件面映射；select_
        proposal 仍是排序权威，此处供分享治理判定「纯随机兴趣」）：
        relationship+worth_telling=yes→user_current_concern /
        relationship+no→past_contradiction_recurring /
        independent+yes→isla_long_term_interest /
        independent+no→low_interest_random（纯随机兴趣——分享强制
        后台）。"""
        proposal = proposal or {}
        if proposal.get('attention_state_id') and proposal.get('attraction'):
            return 'self_current_interest'
        track = proposal.get("track") or ""
        worth = (proposal.get("worth_telling") or "no") == "yes"
        if track == "relationship":
            return "user_current_concern" if worth \
                else "past_contradiction_recurring"
        return "isla_long_term_interest" if worth \
            else "low_interest_random"

    def _share_target(self) -> tuple:
        """分享目标：白名单第一项（wake 同款主通道语义）。"""
        targets = self._governance.targets
        if not targets:
            raise ValueError("探索分享目标未配置（schedule_targets 空）")
        channel, _, chat_id = str(targets[0]).partition(":")
        if not channel or not chat_id:
            raise ValueError(
                f"探索分享目标格式非法: {targets[0]!r}")
        return channel, chat_id

    def _force_background_reasons(self, decision: dict,
                                  intent_status: str, tier: str) -> list:
        """强制后台清单（全部满足才允许积极分享）：低置信度/纯随机
        兴趣（independent 低优先档来源）/未完成探索。"""
        reasons = []
        if decision.get("confidence") == "low":
            reasons.append("低置信度")
        if tier == "low_interest_random":
            reasons.append("纯随机兴趣（低优先档来源）")
        if intent_status != "completed":
            reasons.append(f"未完成探索（{intent_status}）")
        return reasons

    async def _decide_and_share(self, intent: dict, finalized: dict,
                                now: float, state_id: str = "") -> str:
        """分享决策 + 推送 + 治理记账（PLAN-subjectivity-state 七字
        段决策：motivation/relation_strength/opening_angle）。决策照
        记（share=False 后台记录）；memory_callback 无真实记忆 ID 强
        制后台（宁可没有关联不许编造关联）；推送面默认路径=自然表达
        器（natural_expression_enabled 开态，改写后仍拒绝则不发送），
        生成器异常回退 SHARE_TEMPLATE（旧模板只作回退），关态逐位同
        旧模板路径。metadata 必带五键 + 表达溯源键。"""
        store = self.store
        intent_id = intent["intent_id"]
        tier = self._priority_tier(intent.get("proposal") or {})
        decision = None
        if self._ctx is not None:
            prompt = build_share_prompt(intent, finalized)
            response = await chat_structured(
                self._ctx.provider,
                messages=[{"role": "user", "content": prompt}],
                tools=[], model=self._ctx.model,
                max_tokens=min(int(self._ctx.max_tokens or 1024), 1024),
                system=SHARE_DECISION_SYSTEM)
            decision = parse_share_decision(response.content or "")
        if decision is None:
            # 解析失败=不分享（绝不静默采信），照记后台
            decision = {"share": False, "audience": "internal",
                        "timeliness": "later", "motivation": "none",
                        "relation_strength": "none", "opening_angle": "",
                        "opening": "", "confidence": "low",
                        "reason": "分享决策解析失败，按不分享处理"}
        if not decision["reason"]:
            # 七字段决策无独立 reason——审计原因由动机+关联强度组装
            # （share_reason 五键留痕不为空，可推演）
            decision = dict(decision, reason=(
                f"motivation={decision['motivation']};"
                f"relation={decision['relation_strength']}"))
        validation = validate_share_decision(
            decision, has_memory_ids=bool(
                intent.get("related_memory_ids")))
        forced = self._force_background_reasons(decision,
                                                intent.get("status", ""),
                                                tier)
        if decision["share"] and not validation["ok"]:
            forced = forced + [validation["reject_reason"]]
        if forced:
            decision = dict(decision, share=False, timeliness="later",
                            reason="；".join(
                                [decision["reason"]]
                                + [f"强制后台：{r}" for r in forced]))
        gate_note = ""
        push_allowed = bool(decision["share"]) \
            and self._share_mode == "active"
        natural_result = None
        expression_path = ""  # P2：本周期实际走的表达路径（决策日志）
        if push_allowed:
            # 治理闸（继承全部主动消息治理）：探索独立日上限（night29
            # pace：经读端取有效值——active 态乘数生效，shadow/关态原
            # 值逐位同旧）+ 全局每日上限 + 全局冷却（静音窗已在周期
            # 入口拦截；全局两项零触——豁免铁律）
            today = datetime.fromtimestamp(now).strftime("%Y-%m-%d")
            effective_cap = self._effective_daily_cap(now)
            if 0 < effective_cap <= self._share_counts.get(today, 0):
                push_allowed = False
                gate_note = (f"gated: 探索日上限 "
                             f"{self._share_counts.get(today, 0)}/"
                             f"{effective_cap}")
            elif self._governance.daily_cap_active(now):
                push_allowed = False
                gate_note = (f"gated: 全局日上限 "
                             f"{self._governance.pushes_today(now)}/"
                             f"{self._governance.daily_cap}")
            elif self._governance.cooldown_active(now):
                push_allowed = False
                gate_note = "gated: 全局冷却"
        if push_allowed and self._natural_expression_enabled:
            # 自然表达器默认路径：状态材料+复盘关键事实+动机 → 一条
            # 自然消息 → 机械质量检查。检查失败=不发送不重写（落后
            # 台）；生成异常回退旧模板（只作回退，仍可发送）。
            natural_failed = False
            try:
                _share_channel, _share_chat = self._share_target()
                natural_result = await self._compose_expression(
                    intent, finalized, decision, state_id=state_id,
                    channel=_share_channel, chat_id=_share_chat)
            except Exception as e:
                logger.warning(
                    "[exploration] 自然表达生成异常（回退旧模板）: %s",
                    e)
                natural_failed = True
            if natural_result is None and not natural_failed:
                push_allowed = False
                gate_note = "gated: 自然表达质量拒绝"
        if push_allowed:
            channel, chat_id = self._share_target()
            fallback_reason = ""
            final_expression = False
            if natural_result is not None:
                content = natural_result["content"]
                expression_path = PATH_NATURAL
                # P1 final expression：已过质量检查的自然表达稿就是最
                # 终投递文本——AgentLoop 直投不再二次生成
                final_expression = True
            elif self._natural_expression_enabled:
                # 显式 template_fallback：自然表达生成异常时的唯一回
                # 退路径（PLAN：SHARE_TEMPLATE 只允许作显式回退，须
                # 记录 fallback_reason——template_fallback_rate 守门；
                # P2 起与兼容模板分型，不再共用 expression_path=
                # template）。回退稿同为插件定稿 → final expression
                content = SHARE_TEMPLATE.format(
                    topic=intent.get("question") or "之前的话题",
                    initial_belief=finalized.get("initial_belief")
                    or "不太确定",
                    observed=finalized.get("observed") or "一些新的资料")
                fallback_reason = FALLBACK_NATURAL_GENERATION_ERROR
                expression_path = PATH_TEMPLATE_FALLBACK
                final_expression = True
            else:
                # 兼容模式（natural 关）：旧模板现状路径逐位同旧（旧
                # programmatic 语义——AgentLoop 仍按普通任务加工）
                content = SHARE_TEMPLATE.format(
                    topic=intent.get("question") or "之前的话题",
                    initial_belief=finalized.get("initial_belief")
                    or "不太确定",
                    observed=finalized.get("observed") or "一些新的资料")
                expression_path = PATH_COMPAT_TEMPLATE
            expression_id = f"expl:{intent_id}:{int(now)}"
            state_ref = (natural_result or {}).get("state_id") or state_id
            if self._natural_expression_enabled:
                # P1：入队记账（queued）——结算归 delivered 回执（生
                # 成/投递失败不结算不计数）；P2：表达路径随账本
                # metadata 落账 + 回退显式留痕（jsonl）
                if self.autonomy_delivery_gate is not None:
                    try:
                        self.autonomy_delivery_gate.admit(InboundMessage(
                            channel=channel, sender="exploration", chat_id=chat_id, content=content,
                            metadata=dict(expression_id=expression_id, final_expression=True,
                                          programmatic=True,source_kind='exploration',state_id=state_ref,
                                          intent_id=intent_id,expression_path=expression_path,
                                          motivation=decision['motivation'],relation_strength=decision['relation_strength'],
                                          share_title=str(intent.get('question') or ''),
                                          share_source_ref=intent_id, share_summary=str(finalized.get("observed") or ""),
                                          share_reason=decision["reason"] or gate_note)))
                    except CommunicationDeferred:
                        return

                self.ledger.prepare(
                    expression_id, source=EXPRESS_SOURCE_KIND,
                    state_id=state_ref, intent_id=intent_id, now=now,
                    metadata={"expression_path": expression_path,
                              "fallback_reason": fallback_reason,
                              # 交付模式显式登记（§五旧模式分类）：自然
                              # 表达开态恒为 final expression 直投——
                              # share 事件权威路径
                              "delivery_mode": "final_expression"})
                # step3：分享上下文随 prepare 落账（seq/目标/投递时间
                # 延迟到 delivered 回执由 AgentLoop 结算）
                _t_channel, _t_chat = self._share_target()
                self.ledger.record_share_context(
                    expression_id, source=EXPRESS_SOURCE_KIND,
                    channel=_t_channel, chat_id=_t_chat, content=content,
                    source_ref=intent_id,
                    title=str(intent.get("question") or ""),
                    summary=str(finalized.get("observed") or ""),
                    stance=str(finalized.get("belief_change")
                               or finalized.get("initial_belief") or ""),
                    doubt=str(finalized.get("remaining_uncertainty") or ""),
                    state_id=state_ref, intent_id=intent_id, now=now)
                if expression_path == PATH_TEMPLATE_FALLBACK:
                    log_expression(self._expression_log_path, dict(
                        content=content, state_id=state_ref,
                        motivation=decision["motivation"],
                        relation_strength=decision["relation_strength"],
                        used_memory_ids=[], ts=_iso(now),
                        source="exploration", intent_id=intent_id,
                        expression_path=PATH_TEMPLATE_FALLBACK,
                        expression_id=expression_id, fallback=True,
                        fallback_reason=fallback_reason, ok=True,
                        violations=[]))
            await self._publish_communication(InboundMessage(
                channel=channel, sender="exploration", chat_id=chat_id,
                content=content,
                metadata={
                    "programmatic": True,
                    "source_kind": SHARE_SOURCE_KIND,
                    "intent_id": intent_id,
                    "exploration_track": intent.get("track") or "",
                    "share_reason": decision["reason"] or gate_note,
                    "state_id": state_ref,
                    "motivation": decision["motivation"],
                    "relation_strength": decision["relation_strength"],
                    "used_memory_ids": (natural_result or {}).get(
                        "used_memory_ids") or [],
                    "expression_path": expression_path,
                    "expression_id": expression_id,
                    # 来源字段（身份收口设计三）：经
                    # AgentLoop._process_final_expression 与表达事件原
                    # 子写入 share_sources（与事件同寿命）
                    "share_source_ref": intent_id,
                    "share_title": str(intent.get("question") or ""),
                    "share_summary": str(finalized.get("observed") or ""),
                    "share_context": {
                        "noticed_why": str(intent.get("why_now") or ""),
                        "share_reason": decision["reason"] or gate_note,
                        "stance": str(finalized.get("belief_change")
                                      or finalized.get("initial_belief") or ""),
                        "doubt": str(finalized.get("remaining_uncertainty") or ""),
                        "motivation": decision["motivation"],
                        "relation_strength": decision["relation_strength"],
                        "used_memory_ids": (natural_result or {}).get("used_memory_ids") or [],
                        "recall": (natural_result or {}).get("recall") or "",
                    },
                    "fallback_reason": fallback_reason,
                    # P1：新模式（natural 开态）走 final expression
                    # 直投；兼容模式（natural 关）不带此键——旧
                    # programmatic 语义逐位同旧
                    **({"final_expression": True}
                       if final_expression else {}),
                },
            ))
            if self._natural_expression_enabled:
                # P1：表达结算（mark_expressed/治理记账/推送落账/日计
                # 数）全部延迟到 delivered 回执（_on_delivery_receipt）
                pass
            else:
                # 兼容模式（natural 关）：旧即时结算逐位同旧（不写投
                # 递账本）
                self._governance.mark_pushed(now)  # 共账本（全局冷却+全局日上限）
                self._share_counts[today] = \
                    self._share_counts.get(today, 0) + 1  # 独立日计数
                self._mark_state_expressed(state_ref, now=now)
                if self._affect_store is not None:
                    try:
                        self._affect_store.record_push(
                            source="exploration", now=now)
                    except Exception as e:
                        logger.warning(
                            "[exploration] 推送落账失败（不影响）: %s", e)
            # night29 情绪埋点（分享决策即 +urge——内在冲动在表达面，
            # 与投递结算两层）
            self._record_emotion("urge", INCREMENT_CONCERN_HIT_URGE, now)
            logger.info("[exploration] 意图 %s 主动分享（%s 轨，%s）",
                        intent_id, intent.get("track"), decision["reason"])
        else:
            if decision["share"] and not gate_note \
                    and self._share_mode != "active":
                gate_note = f"passive 模式后台记录（{self._share_mode}）"
            logger.info("[exploration] 意图 %s 后台记录（share=%s %s）",
                        intent_id, decision["share"],
                        gate_note or decision["reason"])
        store.record_share_decision(
            intent_id, share=decision["share"],
            audience=decision["audience"],
            timeliness=("later" if (gate_note or not decision["share"])
                        else decision["timeliness"]),
            reason="；".join(x for x in (decision["reason"], gate_note)
                             if x),
            opening=decision["opening_angle"],
            confidence=decision["confidence"],
            motivation=decision["motivation"],
            relation_strength=decision["relation_strength"], now=now)
        # night29 统一决策日志：分享决策行（outcome=shared/gated/
        # background，gate_note 已含闸位原因——影子期可推演；P2 起
        # expression_path 随行，兼容/回退/自然分型可从日志还原）
        share_outcome = "shared" if (decision["share"] and
                                     self._share_mode == "active"
                                     and not gate_note and not forced)             else ("gated" if gate_note else "background")
        self._pace_log(dict(self._base_gates(), quiet=False,
                            expression_path=expression_path or None),
                       share_outcome, now)
        return "shared" if (decision["share"] and
                            self._share_mode == "active" and not gate_note
                            and not forced) else "background"

    # ── PLAN-subjectivity-state：自然表达与表达标记 ───────────────

    async def _persona_for_recipient(self, channel, chat_id, topic, attention_override=None):
        reader=getattr(self,'_recipient_persona_async_readend',None)
        if reader is not None:
            return await reader(channel,chat_id,topic,attention_override)
        return self._persona_text(channel,chat_id)

    def _persona_text(self, channel=None, chat_id=None) -> str:
        """装配同源人格文本（step4，与 wake 同形）：读端缺省/异常 →
        空串（纯纪律 system 降级，行为同旧）。"""

        recipient_reader=getattr(self,'_recipient_persona_readend',None)
        if recipient_reader is not None and channel is not None:
            return str(recipient_reader(channel,chat_id) or '').strip()
        if self._persona_readend is None:
            return ""
        try:
            return str(self._persona_readend() or "").strip()
        except Exception as e:
            logger.warning("[exploration] 表达人格读端失败（纯纪律降级）:"
                           " %s", e)
            return ""

    def _dialogue_context(self, channel: str, chat_id: str) -> str:
        """双方近期对话（step4 连续性材料）：读端缺省/异常 = 空串
        （材料缺失不挡表达）。"""

        if self._dialogue_readend is None:
            return ""
        try:
            turns = self._dialogue_readend(
                str(channel), str(chat_id)) or []
            texts = []
            for t in list(turns)[-6:]:
                t = t or {}
                who = "你" if str(t.get("role")) == "assistant" else "对方"
                line = " ".join(str(t.get("text") or "").split())[:120]
                if line:
                    texts.append(f"{who}：{line}")
            return "；".join(texts)
        except Exception as e:
            logger.warning("[exploration] 对话读端失败（空段降级）: %s", e)
            return ""

    def _recent_shares_material(self, channel: str, chat_id: str) -> str:
        """最近已投递分享（step3 话题连续性材料）：账本缺省/读失败 =
        空串。"""

        if self._delivery_ledger is None:
            return ""
        try:
            rows = self._delivery_ledger.recent_delivered_shares(
                str(channel), str(chat_id), limit=2)
        except Exception as e:
            logger.warning("[exploration] 最近分享读端失败（空段降级）: %s",
                           e)
            return ""
        items = []
        for r in rows:
            title = " ".join(str(r.get("title") or "").split())[:60]
            text = " ".join(str(r.get("content") or "").split())[:MAX_EXPRESSION_CHARS]
            if title or text:
                items.append(f"「{title}」你说过：「{text}」")
        return "；".join(items)

    def _recall_text_for(self, memory_ids: list) -> str:
        """真实记忆文本读端（REVIEW P2）：按记忆 ID 取可验证文本；读
        端缺省/异常/取不到 → 空串——表达面收到「没有真实想起任何相关
        记忆」的硬纪律，绝不凭 ID 暗示共同经历。"""

        if self._recall_readend is None:
            return ""
        try:
            return str(self._recall_readend(
                [str(m) for m in (memory_ids or [])]) or "").strip()
        except Exception as e:
            logger.warning("[exploration] 记忆文本读端失败（按无记忆处理）:"
                           " %s", e)
            return ""

    async def _compose_expression(self, intent: dict, finalized: dict,
                                  decision: dict, *,
                                  state_id: str = "", channel: str = "",
                                  chat_id: str = "") -> dict | None:
        """Compose and check an exploration share, with one targeted rewrite."""
        state = None
        if state_id and self._self_state_store is not None:
            state = self._self_state_store.get_state(state_id)
        content = (state or {}).get("content") \
            or intent.get("question") or ""
        stance = (state or {}).get("stance") \
            or finalized.get("belief_change") \
            or finalized.get("initial_belief") or ""
        if self.autonomy_persona_managed:
            # Research judgments remain in reflection. The speaker receives a
            # conversational focus, not an obligation to publish an appraisal.
            content=decision.get('opening_angle') or content
            stance=''
        unresolved = (state or {}).get("unresolved_question") \
            or finalized.get("remaining_uncertainty") or ""
        used_ids = list((state or {}).get("related_memory_ids")
                        or intent.get("related_memory_ids") or [])
        relation = decision.get("relation_strength") or "none"
        if decision.get("motivation") == "memory_callback" \
                and not used_ids:
            # 机械校验已在决策面强制后台；双保险
            return None
        # 真实记忆文本（REVIEW P2）：只有关联声明非 none 且取到可验证
        # 文本才注入 recall 位——ID 单独存在不构成「读到了记忆」。
        recall_for_prompt = ""
        if relation != "none" and used_ids:
            recall_for_prompt = self._recall_text_for(used_ids)
        if self.autonomy_persona_managed and not recall_for_prompt:
            used_ids=[]
            relation='none'
            if decision.get('motivation')=='memory_callback':return None
        style_bundle = self._style_bank.sample() if self._style_bank is not None else None
        fewshot_msgs = style_bundle.to_fewshot_messages() if style_bundle else []
        prompt = build_natural_expression_prompt(
            content=content, stance=str(stance or ""),
            unresolved_question=str(unresolved or "") if decision.get('motivation') in {'curiosity','unfinished_thought'} else "",
            title=str(intent.get("question") or ""),
            summary=str(finalized.get("observed") or ""),
            facts=[],  # Trust assessment is audit metadata, not an observed fact.
            motivation=decision.get("motivation") or "self_reaction",
            relation_strength=relation,
            recall=recall_for_prompt,
            user_context=self._dialogue_context(channel, chat_id),
            recent_shares=self._recent_shares_material(channel, chat_id),
            current_time=_iso_weekday(float(self._clock())))
        async def generate(message: str) -> str:
            msgs = [*fewshot_msgs, {"role": "user", "content": message}] if message == prompt else [{"role": "user", "content": message}]
            response = await self._ctx.provider.chat(
                messages=msgs,
                tools=[], model=self._ctx.model,
                max_tokens=self._ctx.max_tokens,
                system=build_expression_system(
                    await self._persona_for_recipient(channel, chat_id, prompt)))
            return parse_expression_text(response.content or "")

        draft = await generate(prompt)
        review_material = prompt
        if self.autonomy_persona_managed:
            review_material = json.dumps(dict(
                question=intent.get("question", ""),
                observed=finalized.get("observed", ""),
                verified_memory=recall_for_prompt,
                dialogue=self._dialogue_context(channel, chat_id),
                current_time=_iso_weekday(float(self._clock()))), ensure_ascii=False)
        draft, verdict = await finalize_expression_draft(
            self._ctx.provider, draft=draft, material=prompt,
            review_material=review_material, model=self._ctx.model,
            generate=generate, used_memory_ids=used_ids, relation_strength=relation)
        result = compose_expression(
            content=draft, state_id=state_id,
            motivation=decision.get("motivation") or "self_reaction",
            relation_strength=relation, used_memory_ids=used_ids)
        log_expression(self._expression_log_path, dict(
            result, ts=_iso(float(self._clock())), source="exploration",
            intent_id=intent.get("intent_id") or "", ok=verdict["ok"],
            violations=verdict["violations"],
            **({"style_example_ids": style_bundle.example_ids,
                "style_categories": style_bundle.categories}
               if (style_bundle and style_bundle.example_ids) else {}),
            # P2 四路径：成功=natural，质量拒绝=quality_rejected（不
            # 发送不回退——拒绝稿零投递零账本）
            expression_path=(PATH_NATURAL if verdict["ok"]
                             else PATH_QUALITY_REJECTED),
            fallback_reason=""))
        if not verdict["ok"]:
            logger.info("[exploration] 自然表达质量拒绝"
                        ": %s", verdict["violations"])
            return None
        result["recall"] = recall_for_prompt
        return result

    def _mark_state_expressed(self, state_id: str, *, now: float = 0.0):
        """表达成功标记（**只有真实投递成功后才调用**——P1 起由
        delivered 回执驱动；simmering 先迁 active；时钟注入与 wake 同
        纪律；fail-open——状态层故障不影响已成功的推送）。"""

        if not state_id or self._self_state_store is None:
            return
        now = float(now) or float(self._clock())
        try:
            state = self._self_state_store.get_state(state_id)
            if state is not None and state["status"] == "simmering":
                self._self_state_store.update_state(state_id,
                                                    status="active",
                                                    now=now)
            self._self_state_store.mark_expressed(state_id, now=now)
        except Exception as e:
            logger.warning(
                "[exploration] mark_expressed 失败（fail-open）: %s", e)

    async def _on_delivery_receipt(self, expression_id: str,
                                   status: str) -> None:
        """统一投递回执结算（P1，自然表达开态，**显式兼容模式**——仅
        离线测试/未注入协调器的旧构造；生产新模式由协调器产生已验证
        结果，本方法不再订阅原始回执）：**只有 delivered 才结算**——
        mark_expressed + governance.mark_pushed + affect.record_push +
        探索日计数；generated 只推进账本生命周期；generation/delivery
        失败不结算也不计数。账本幂等（同一 expression_id 只结算一次）；
        本插件只结算 source=exploration 的行。全程 fail-open。"""

        if not self._natural_expression_enabled:
            return
        try:
            row = self.ledger.get(expression_id)
            if row is None or row["source"] != EXPRESS_SOURCE_KIND:
                return
            now = float(self._clock())
            if status == STATUS_GENERATED:
                self.ledger.mark_generated(expression_id, now=now)
                return
            if status == STATUS_DELIVERED:
                if not self.ledger.settle_delivered(expression_id, now=now):
                    return  # 幂等：已结算过，重复回执抑制
                self._mark_state_expressed(row["state_id"] or "", now=now)
                self._governance.mark_pushed(now)
                if self._affect_store is not None:
                    try:
                        self._affect_store.record_push(
                            source="exploration", now=now)
                    except Exception as e:
                        logger.warning(
                            "[exploration] 推送落账失败（不影响）: %s", e)
                today = datetime.fromtimestamp(now).strftime("%Y-%m-%d")
                self._share_counts[today] = \
                    self._share_counts.get(today, 0) + 1
                logger.info("[exploration] 投递回执 delivered，表达已"
                            "结算（expression=%s）", expression_id)
            elif status in (STATUS_GENERATION_FAILED,
                            STATUS_DELIVERY_FAILED):
                self.ledger.settle_failed(expression_id, stage=status,
                                          now=now)
                logger.info("[exploration] 投递失败不结算（%s，"
                            "expression=%s）", status, expression_id)
        except Exception as e:
            logger.warning(
                "[exploration] 投递回执处理失败（fail-open）: %s", e)

    # ── 已验证结算结果消费面（权威结算收口 §二/§四） ─────────────

    def _on_settlement_result(self, result) -> None:
        """权威结算结果处理器（协调器分发；本插件只处理 source=
        exploration 的结果）：delivered 结果驱动 mark_expressed + 治理
        记账 + 推送落账 + 日计数——每个存储动作各自按表达身份幂等（治
        理/推送/日计数表达键去重，mark_expressed 状态机幂等），重复分
        发/恢复重试零重复增量；时间锚=真实 delivered_at。失败结果零成
        功副作用（失败镜像由协调器同步）。异常上抛给协调器（消费者失
        败记录 + 完成进度不标记 → recover_unfinished 重试补完）。"""

        if not self._natural_expression_enabled:
            return
        if getattr(result, "source_kind", "") != EXPRESS_SOURCE_KIND:
            return  # 只处理本插件责任范围（§四：先校验 source 与类型）
        if result.status != STATUS_DELIVERED:
            return
        expr = str(result.expression_id)
        delivered_epoch = result.delivered_epoch
        if delivered_epoch is None:
            raise ValueError("权威成功结果缺少可信 delivered_at")
        if result.state_id:
            if self._self_state_store is None:
                raise RuntimeError("权威状态应用未装配 self-state 存储")
            self._self_state_store.apply_expression(
                result.state_id, expression_id=expr,
                delivered_epoch=delivered_epoch)
        self._governance.mark_pushed(delivered_epoch, expression_id=expr)
        if self._affect_store is not None:
            # 故障不内吞：上抛协调器形成消费者失败记录（完成进度不标
            # 记 → 恢复重试；record_push 表达键幂等，重试零重复增量）
            self._affect_store.record_push(source="exploration",
                                           now=delivered_epoch,
                                           expression_id=expr)
        # 日计数：表达身份唯一键累计（权威重建已计入的表达不重复计）
        if expr not in self._settled_expressions:
            self._settled_expressions.add(expr)
            today = datetime.fromtimestamp(delivered_epoch).strftime(
                "%Y-%m-%d")
            self._share_counts[today] = self._share_counts.get(today, 0) + 1
        logger.info("[exploration] 权威结算结果 delivered，表达已结算"
                    "（expression=%s delivered_at=%s）",
                    expr, result.delivered_at)

    def _rebuild_share_counts(self) -> None:
        """探索日计数从权威成功记录重建（§四「从已接受成功记录统计」
        ——重启不丢当日成功账；读端故障降级为空）。"""

        if self._settlement_coordinator is None:
            return
        try:
            rows = self._settlement_coordinator.success_settlements(
                EXPRESS_SOURCE_KIND)
        except Exception as e:
            logger.warning("[exploration] 日计数权威重建读端失败（按空"
                           "重建）: %s", e)
            return
        for row in rows:
            expr = str(row.get("expression_id") or "")
            if not expr or expr in self._settled_expressions:
                continue
            delivered_at = row.get("delivered_at") or ""
            try:
                day = datetime.fromisoformat(delivered_at).strftime(
                    "%Y-%m-%d")
            except (TypeError, ValueError):
                continue
            self._share_counts[day] = self._share_counts.get(day, 0) + 1
            self._settled_expressions.add(expr)

    def _same_focus_count(self, intent: dict) -> int:
        """同关注独立探索数（四条件①）：同归一化问题的意图总数
        （含自身；幂等键同源）。"""
        from agent.exploration import normalize_question
        qkey = normalize_question(intent.get("question") or "")
        if not qkey:
            return 1
        return sum(
            1 for row in self.store.list_intents()
            if normalize_question(row.get("question") or "") == qkey)

    async def _generate_query(self, intent: dict) -> dict | None:
        """查询生成：intent(question/initial_belief) → LLM → 历史去重。
        近期已搜跳过本轮（None；不记历史不烧抓取额度）。"""
        if self._ctx is None:
            return None
        prompt = build_query_prompt(intent)
        response = await chat_structured(
            self._ctx.provider,
            messages=[{"role": "user", "content": prompt}],
            tools=[], model=self._ctx.model,
            max_tokens=256, system=(
                '依据探索问题生成开放网页搜索词，允许查原始资料，不限内容平台。'
                '只输出<exploration_query>块，其中query和reason各一行。'
                if self._interest_search is not None else QUERY_SYSTEM))
        plan = parse_exploration_query(response.content or "")
        if plan is None:
            return None
        history = self.query_history
        recent = {str(w).casefold() for w in history.recent()}
        if plan["query"].casefold() in recent:
            logger.info("[exploration] 查询词近期已搜，跳过本轮: %r",
                        plan["query"])
            return None
        if self._interest_search is None:
            history.record([plan["query"]])  # Open research records actual attempts.
        return plan

    def _admit_current_curiosity(self, now):
        """Let an actual self focus initiate research without a new user turn.

        A state is linked once, including when its intent later becomes deferred;
        an explicit pause must never be reopened by this admission path.
        """
        if (self._interest_search is None or not self._independent_enabled
                or self._self_state_store is None or self.autonomy_store is None):
            return
        from agent.autonomy_attention import current_attention
        states = current_attention(self._self_state_store)
        for state in states:
            meta = state.get('metadata', {})
            focus = meta.get('focus') or {}
            if (focus.get('subject') != 'self' or not focus.get('attraction')
                    or not focus.get('question') or not focus.get('stop_condition')
                    or meta.get('curiosity_intent_id')):
                continue
            in_flight = any(i['status'] in {'approved','searching','reviewing'}
                            for i in self.store.list_intents(active_only=True))
            proposal = dict(track='independent', question=focus['question'],
                            why_now=focus['attraction'], initial_belief=state.get('stance',''),
                            stop_condition=focus['stop_condition'], worth_telling='no',
                            attraction=focus['attraction'],
                            attention_state_id=state['state_id'])
            created = self.store.create_intent(
                track='independent', origin='self_reflection', question=focus['question'],
                why_now=focus['attraction'], proposal=proposal, now=now)
            self._self_state_store.update_state(state['state_id'],
                metadata_merge=dict(curiosity_intent_id=created['intent_id']), now=now)
            if not created['dedup']:
                apply_intent_action(self.store, created['intent_id'],
                                    'observe' if in_flight else 'search', now=now)
            break

    def _execute_search(self, query: str) -> dict:
        """经 feeds.service 按 intent 搜索入口执行（熔断语义复用）；
        结果只落探索证据表，不进 eventmail 候选池（兼容模式供池语义
        零改）。"""
        if not self.autonomy_lookup_permitted:
            return {'ok':False,'entries':[],'errors':['autonomous lookup disabled']}
        if self._service is None:
            return {"ok": False, "entries": [],
                    "errors": ["feeds service 未装配"]}
        if self.autonomy_store is not None:
            return self._service.execute_intent_search(query, limit=2, autonomy_store=self.autonomy_store)
        return self._service.execute_intent_search(query)

    async def _publish_communication(self, msg):
        if self.autonomy_delivery_gate is not None:
            await self.autonomy_delivery_gate.publish(self._ctx.bus, msg)
        else:
            await self._ctx.bus.publish_inbound(msg)
