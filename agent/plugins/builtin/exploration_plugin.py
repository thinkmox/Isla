"""探索插件（night28-exploration-plugin）：主体性探索闭环的「活」件。

把 night27 的「定时器决定搜什么」倒转为「意图决定搜什么」（PLAN-
subjective-exploration §2）：

- before_turn：读 turn.history + 装配闭包（记忆读端/SELF 读端由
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

import asyncio
import logging
import re
import time
from datetime import datetime
from typing import Callable, Optional

from agent.exploration import (
    INTENT_PROPOSAL_SYSTEM,
    REFLECTION_SYSTEM,
    ExplorationStore,
    apply_intent_action,
    build_intent_proposal_prompt,
    build_reflection_prompt,
    finalize_reflection,
    parse_intent_proposal,
    parse_reflection,
)
from agent.plugins.base import Plugin, PluginContext, TurnHandle
from agent.plugins.builtin.wake_plugin import (
    EVALUATE_INTERVAL_MINUTES,
    WakePlugin,
)
from agent.proactive_governance import ProactiveGovernance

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

# 每轮每意图证据落库上限（条目多于预算时按序截断——证据是复盘原料
# 不是全集，min_evidence 门槛管下限、本预算管上限）
MAX_EVIDENCE_PER_CYCLE = 5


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
    """探索插件：before_turn 意图提案 + start 唤醒循环 + 分享治理面。"""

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
                 min_evidence: int = 2) -> None:
        if share_mode not in ("active", "passive"):
            raise ValueError(
                f"exploration_share_mode 非法: {share_mode!r}"
                "（合法: active|passive）")
        # 共享治理（night28 接线）：与 scheduler/wake 注入同一实例
        self._governance = (
            governance if governance is not None else ProactiveGovernance(
                clock=clock))
        self._store = store
        self._store_path = "data/exploration.db"  # 惰性缺省路径
        self._service = service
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
        self._ctx: PluginContext | None = None
        self._task: asyncio.Task | None = None
        self._terminated = False

    # ── 生命周期（契约 v1.1：before_turn + start，零新钩子） ─────

    def initialize(self, ctx: PluginContext) -> None:
        self._ctx = ctx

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

    # ── before_turn：意图提案评估 ────────────────────────────────

    async def before_turn(self, turn: TurnHandle) -> None:
        try:
            await self._evaluate_proposal(turn)
        except Exception as e:
            logger.warning(
                "[exploration] 提案评估失败（本轮跳过，不影响回合）: %s",
                e, exc_info=True)

    async def _evaluate_proposal(self, turn: TurnHandle) -> None:
        if self._ctx is None:
            return
        prompt = build_intent_proposal_prompt(
            conversation_summary=self._conversation_summary(turn),
            related_memory=self._safe_read(self._memory_reader),
            unfinished_explorations=self._unfinished_text(),
            self_interests=self._safe_read(self._self_reader),
            last_reflection=self._last_reflection_text())
        response = await self._ctx.provider.chat(
            messages=[{"role": "user", "content": prompt}],
            tools=[], model=self._ctx.model,
            max_tokens=self._ctx.max_tokens,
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
        """当前对话摘要：history 最近 12 条（user/assistant 交替）。"""
        lines = []
        for item in list(turn.history or [])[-12:]:
            if isinstance(item, dict):
                role, content = item.get("role", ""), item.get("content", "")
            else:
                role = getattr(item, "role", "")
                content = getattr(item, "content", "")
            text = " ".join(str(content or "").split())
            if text:
                lines.append(f"{role}: {text}")
        return "\n".join(lines)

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

    async def wake_cycle(self, now: float) -> str:
        """单次唤醒周期（公开方法：测试直调 + 循环体）。只对 approved
        意图执行查询生成→搜索→证据落库→searching→reviewing。"""
        if self._terminated:
            return "terminated"
        # 静音窗约束整个探索唤醒周期（搜索面夜间静默——feeds 抓取面
        # 同款纪律；分享治理在 step5 同窗复用）
        if self._in_quiet_window(now):
            return CYCLE_QUIET
        store = self.store
        intent = store.claim_next_intent(now=now)  # approved → searching
        if intent is None:
            return CYCLE_NO_DUE
        query_plan = await self._generate_query(intent)
        if query_plan is None:
            # 生成失败或近期已搜：状态回 approved 可再试（只影响当前
            # 意图，不触兴趣与人格）
            store.set_intent_status(intent["intent_id"], "approved",
                                    now=now)
            return CYCLE_QUERY_UNAVAILABLE
        try:
            result = self._execute_search(query_plan["query"])
        except Exception as e:
            logger.warning("[exploration] 搜索异常（意图回队列）: %s", e)
            store.set_intent_status(intent["intent_id"], "approved",
                                    now=now)
            return CYCLE_SEARCH_FAILED
        if not result.get("ok"):
            store.set_intent_status(intent["intent_id"], "approved",
                                    now=now)
            logger.warning(
                "[exploration] 搜索失败（意图 %s 回队列可再试）: %s",
                intent["intent_id"], result.get("errors"))
            return CYCLE_SEARCH_FAILED
        recorded = 0
        for entry in (result.get("entries") or [])[:MAX_EVIDENCE_PER_CYCLE]:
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
        store.set_intent_status(intent["intent_id"], "reviewing", now=now)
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
            response = await self._ctx.provider.chat(
                messages=[{"role": "user", "content": prompt}],
                tools=[], model=self._ctx.model,
                max_tokens=self._ctx.max_tokens,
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
        return CYCLE_REFLECTED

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
        response = await self._ctx.provider.chat(
            messages=[{"role": "user", "content": prompt}],
            tools=[], model=self._ctx.model,
            max_tokens=self._ctx.max_tokens, system=QUERY_SYSTEM)
        plan = parse_exploration_query(response.content or "")
        if plan is None:
            return None
        history = self.query_history
        recent = {str(w).casefold() for w in history.recent()}
        if plan["query"].casefold() in recent:
            logger.info("[exploration] 查询词近期已搜，跳过本轮: %r",
                        plan["query"])
            return None
        history.record([plan["query"]])  # 与 feeds 定时抓取同账本
        return plan

    def _execute_search(self, query: str) -> dict:
        """经 feeds.service 按 intent 搜索入口执行（熔断语义复用）；
        结果只落探索证据表，不进 eventmail 候选池（兼容模式供池语义
        零改）。"""
        if self._service is None:
            return {"ok": False, "entries": [],
                    "errors": ["feeds service 未装配"]}
        return self._service.execute_intent_search(query)
