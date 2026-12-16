from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import time
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING

from agent.commands import match_command
from agent.expression_delivery import (
    STATUS_DELIVERED,
    STATUS_DELIVERY_FAILED,
    STATUS_GENERATION_FAILED,
)
from agent.session_store import (
    KIND_SHARE,
    SETTLE_CONFLICT,
    SETTLE_MISSING,
    SETTLE_SETTLED,
)
from bus.events import InboundMessage
from bus.queue import MessageBus
from agent.interrupt import INTERRUPT_MARK
from agent.outbound import OutboundMessage, SCHEDULER_DIGEST
from agent.plugins.base import PluginContext, ToolCallContext, TurnHandle
from agent.plugins.builtin.compaction_plugin import CompactionPlugin
from agent.plugins.builtin.alarm_plugin import AlarmPlugin
from agent.plugins.builtin.consolidation_plugin import (
    ConsolidationPlugin,
    long_term_memory_text,  # 兼容 re-export（既有测试 import 面，随迁插件模块）
)
from agent.plugins.builtin.memory_plugin import (
    MemoryBreaker,  # 兼容 re-export（既有测试 import 面，随迁插件模块）
    MemoryPlugin,
)
from agent.plugins.loader import PluginRegistry
from agent.plugins.builtin.scheduler_plugin import _SOFT_DISABLED_TOOLS
from agent.compaction import estimate_messages_tokens, estimate_tokens
from agent.context_dehydration import (
    DehydrationConfig,
    HistoryDehydrator,
    ReadToolArtifactTool,
    ToolArtifactStore,
    estimate_wire_tokens,
    fold_consumed_tool_output,
)
from agent.multimodal import build_user_content
from agent.prompting import PromptAssembler
from agent.provider import LLMProvider, has_protocol_tool_leak
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from agent.tools.share_recall import ShareRecallTool

if TYPE_CHECKING:
    from agent.compaction import CompactionManager
    from agent.consolidation import ProfileStore
    from agent.memory.engine import MemoryEngine
    from agent.plugins.base import Plugin

logger = logging.getLogger(__name__)

# MemoryBreaker 与熔断常量已随迁 agent/plugins/builtin/memory_plugin.py
# （本模块顶部保留兼容 re-export）。

# 空回复主动重试的修复 user 消息（night11 r11-empty-retry-fallback）：
# 响应无 tool_calls 且 content 非非空字符串时追加进 history 重试一次
_EMPTY_REPLY_REPAIR_PROMPT = "你刚才没有给出正式回复或工具调用。请继续：直接回复用户。"

# 空回复占位文本（96e12a0）：assistant 消息必须有 content 或 tool_calls，
# content=None 进历史会成为"毒消息"——该会话后续每轮请求都被 provider
# 以 400 拒绝（2026-09-19 服务器实测）
_EMPTY_REPLY_PLACEHOLDER = "（无响应）"

# 上下文压力收尾请求（night25-context-pressure，语义等价移植原版
# plugins/context_pressure：步循环内压力超阈值即请求阶段性收尾）。
# 以 system 侧追加实现（不伪造 user 消息，不污染记忆/历史语义）。
_PRESSURE_WRAPUP_PROMPT = "上下文压力较高，请立即停止调用工具并给出最终答复"
_DSML_REPAIR_PROMPT = "你刚才输出了原始工具调用标记，请不要调用任何工具，直接用自然语言回复用户。"

# 会话 LRU 上限（night11 r11-history-hygiene）：_history/_seqs/
# _turn_counts 三平行字典统一上限，访问移末尾、插入超限淘汰最旧。
# 不加 config 键的理由：纯资源上限非业务语义（被淘汰会话下次消息自然
# 走 _restore_history 从事件库重建，语义无损）。
_MAX_TRACKED_SESSIONS = 128

# 自报警常量与模块级 _monotonic 已随迁
# agent/plugins/builtin/alarm_plugin.py（night12，_monotonic 不再保留
# re-export——patch 目标为 agent.plugins.builtin.alarm_plugin._monotonic）。


def _nonempty_content(content) -> bool:
    """「非空白字符串」判定：空回复重试与归一化共用。"""
    return isinstance(content, str) and bool(content.strip())


# 表达生成失败的占位回复文本（PLAN-subjectivity-audit-fix P1）：出现
# 这些正文说明 provider 没有产出真实表达——回合不得携带 expression
# metadata 出站（不产生 delivered 回执，不结算表达）
_FAILED_GENERATION_TEXTS = ("", "（无响应）", "（已达到最大迭代次数）")

# programmatic 回合透传出站的表达溯源键（P1 要求四键：state_id/
# expression_id/intent_id/source_kind）
_EXPRESSION_META_KEYS = ("expression_id", "state_id", "intent_id",
                         "source_kind")

# final expression（PLAN-subjectivity-final-loop P1）：插件内已通过质
# 量检查的自然表达稿就是最终准备投递的文本——不再经普通 agent 回合
# 二次生成。入站 metadata 携带 final_expression=true 时按直投语义处
# 理：不追加 user 历史、不调用 provider、不触发记忆召回/prompt/工具，
# 直接构造带溯源四键的 OutboundMessage 交给既有 outbound dispatcher，
# 由真实渠道回执结算（生成成功≠delivered）。
_FINAL_EXPRESSION_KEY = "final_expression"

# final expression 的会话连续性（PLAN-proactive-continuity-expression
# step2）：assistant 事件先以 delivery_status=pending 落库（渠道真实
# 发送前不得自认 delivered），真实投递回执到达后才 (a) 原地结算事件
# 状态、(b) 把该条 assistant 消息注入目标用户会话缓存——generation_
# failed/delivery_failed/无回执的分享永不进入历史。回合起点另有按事
# 件 seq 游标的对账（_reconcile_delivered_shares），覆盖重启恢复、回
# 执丢失与乱序竞争。_PENDING_SHARES_MAX 为待结算映射上限（防御性——
# 正常流量下远达不到；超限淘汰最旧，仅丢失该条的内存注入路径，事件
# 库结算不受影响）。
_PENDING_SHARES_MAX = 64

# 当前回合目标（PLAN-proactive-complete-remediation §3.2）：recall_share
# 等运行期工具的可信权限范围来源。ContextVar 是 async 任务本地的——
# 并发 handle_message（web 直调/subagent）各自持有自己的范围，不共享
# 可变的 current_channel/current_chat_id（后者保留为实例属性仅供诊断
# 与 ContextTrackingLoop 兼容）。无活动回合时为 None（工具 fail-closed）。
_turn_scope: contextvars.ContextVar = contextvars.ContextVar(
    "agent_turn_scope", default=None)


def current_turn_scope():
    """当前回合的可信目标 (channel, chat_id)；无活动回合返回 None。"""
    return _turn_scope.get()


def _expression_passthrough(metadata: dict | None) -> dict:
    """从 programmatic 入站 metadata 提取表达溯源键（缺省/空值不透传）。"""
    src = metadata or {}
    return {k: src[k] for k in _EXPRESSION_META_KEYS
            if src.get(k) not in (None, "")}


def _iso_now() -> str:
    """当前时刻 ISO 串（事件 delivered_at 落库形态，毫秒精度同
    created_at）。"""
    return datetime.now().isoformat(timespec="milliseconds")


def _is_failed_generation(reply: str) -> bool:
    """表达生成失败判定（P1：provider 异常、空回复、中断截断、迭代
    耗尽、原始工具调用协议标记泄漏——这些正文不是真实表达，不得进入投递结算）。"""
    text = str(reply or "").strip()
    if text in _FAILED_GENERATION_TEXTS:
        return True
    if has_protocol_tool_leak(text):
        return True
    return text.endswith(INTERRUPT_MARK)


def _sanitize_history(history: list[dict]) -> None:
    """发送前终闸（night11 r11-history-hygiene）：就地清洗历史，保证
    出口前必然合法——无论脏消息从哪条路径进来（追加遗漏、存储恢复、
    未来改动）。与追加点归一化（空回复重试耗尽后的占位）互为冗余，
    冗余是确定性防线的一部分。

    规则：assistant 且 content 非非空 str 且无 tool_calls →
    content 置占位文本；user 的 content 须为 str 或合法 list（vision
    组装的 OpenAI content part 列表，night15-vision-kernel 放行），
    其余非 str 置空串；tool 的 content 非 str 置空串。
    """
    for m in history:
        role = m.get("role")
        if role == "assistant":
            if not _nonempty_content(m.get("content")) and not m.get("tool_calls"):
                m["content"] = _EMPTY_REPLY_PLACEHOLDER
        elif role == "user":
            content = m.get("content")
            if not isinstance(content, str) and not _valid_content_parts(content):
                m["content"] = ""
        elif role == "tool":
            if not isinstance(m.get("content"), str):
                m["content"] = ""


def _valid_content_parts(content) -> bool:
    """OpenAI 视觉 list content 合法性：非空列表且元素全为 dict。"""
    return isinstance(content, list) and bool(content) and all(
        isinstance(part, dict) for part in content
    )


def _repair_tool_pairing(history: list[dict]) -> list[dict]:
    """tool 配对修复（2026-09-29 400 热修，终闸第二层）：role=tool 必
    须紧随其 assistant(tool_calls) 且同组数量一致——孤儿 tool 剔除、
    配对不完整的 assistant 降级为普通 assistant 消息（content 空则占
    位）。返回**新列表**不动入参：live history 与平行 seqs 的对齐不
    被破坏，修复只作用于本次 provider 请求（内存里的脏消息无害——
    每次请求都重修；tool 消息不落事件存储，重启即清）。"""
    repaired: list[dict] = []
    i = 0
    n = len(history)
    while i < n:
        message = history[i]
        tool_calls = message.get("tool_calls")
        if message.get("role") == "assistant" and tool_calls:
            group = history[i + 1: i + 1 + len(tool_calls)]
            if (len(group) == len(tool_calls)
                    and all(g.get("role") == "tool" for g in group)):
                repaired.append(message)
                repaired.extend(group)
                i += 1 + len(tool_calls)
                continue
            # 配对不完整（中断/清洗路径产生）：剥 tool_calls 降级，
            # 该 assistant 之后原组的 tool 消息走孤儿剔除
            degraded = dict(message, tool_calls=None)
            if not _nonempty_content(degraded.get("content")):
                degraded["content"] = _EMPTY_REPLY_PLACEHOLDER
            repaired.append(degraded)
            i += 1
            continue
        if message.get("role") == "tool":
            i += 1  # 孤儿 tool（前置非 assistant(tool_calls)）→ 剔除
            continue
        repaired.append(message)
        i += 1
    return repaired


class AgentLoop:
    """
    主循环：从 MessageBus 消费 InboundMessage，
    驱动 LLM + 工具调用，将结构化 OutboundMessage 发回 MessageBus。
    对话历史按 session_key 独立维护，格式为 OpenAI messages；
    同时以事件形式追加进 SessionStore（重启后可恢复）。
    """

    def __init__(
        self,
        bus: MessageBus,
        provider: LLMProvider,
        tools: ToolRegistry,
        model: str = "deepseek-chat",
        max_iterations: int = 10,
        max_tokens: int = 8192,
        prompts: PromptAssembler | None = None,
        session_store: SessionStore | None = None,
        memory: "MemoryEngine | None" = None,
        compaction: "CompactionManager | None" = None,
        consolidation: "ProfileStore | None" = None,
        consolidation_every_turns: int = 10,
        interrupt=None,
        fallback_model: str = "",
        fallback_base_url: str = "",
        alarm_channel: str = "",
        alarm_chat_id: str = "",
        schedule_targets: list | None = None,
        schedule_cooldown_seconds: int = 3600,
        schedule_db_path: str = "data/schedules.db",
        thinking_enabled: bool = False,
        show_thinking: bool = False,
        vision_enabled: bool = False,
        commands_enabled: bool = True,
        context_pressure_enabled: bool = True,
        context_pressure_window_tokens: int = 65536,
        context_pressure_ratio: float = 0.8,
        meme_catalog=None,
        history_time_markers_enabled: bool = True,
        history_gap_marker_minutes: int = 30,
        expression_ledger=None,
        settlement_coordinator=None,
        context_projection_enabled: bool = False,
        context_dehydration_enabled: bool = False,
        conversation_isolation_enabled: bool = False,
        memory_gate_enabled: bool = False,
        dehydration_config: DehydrationConfig | None = None,
        *,
        sidecar_async_enabled: bool = False,
    ) -> None:
        self.bus = bus
        self.provider = provider
        self.tools = tools
        self.model = model
        self.max_iterations = max_iterations
        self.max_tokens = max_tokens
        self.prompts = prompts
        self.session_store = session_store
        self.memory = memory
        self.compaction = compaction
        self.consolidation = consolidation
        self.consolidation_every_turns = consolidation_every_turns
        self.interrupt = interrupt  # InterruptController | None（opt9-stop）
        # fallback 模型（night11 r11-empty-retry-fallback）：主模型调用
        # 失败时改用 fallback 再调一次；空串=不启用（默认关）
        self._fallback_model = fallback_model
        self._fallback_base_url = fallback_base_url
        self._fallback_provider_obj = None  # 独立 fallback provider（懒构造缓存）
        # 自报警状态（night11 r11-self-alarm）：连续失败计数 + 上次告警
        # 时刻（成功清零计数，冷却照算）
        self._alarm_channel = alarm_channel
        self._alarm_chat_id = alarm_chat_id
        self._running = False
        self._sidecar_async_enabled = sidecar_async_enabled
        self._post_turn_lock = asyncio.Lock()
        self._post_turn_tasks: set[asyncio.Task] = set()
        self._pending_post_turn: list[TurnHandle] = []
        self._history: dict[str, list[dict]] = {}  # session_key → OpenAI messages
        # 与 _history 平行的事件 seq（None=非事件条目：摘要前置消息、工具消息）
        self._seqs: dict[str, list[int | None]] = {}
        self._context_projection_enabled = context_projection_enabled
        self._conversation_isolation_enabled = conversation_isolation_enabled
        self._dehydrator = None
        self._tool_artifacts = None
        if context_dehydration_enabled:
            self._dehydrator = HistoryDehydrator(dehydration_config)
            self._tool_artifacts = ToolArtifactStore()
            self.tools.register(ReadToolArtifactTool(self._tool_artifacts, current_turn_scope))
        # 插件注册表（night12 系统功能插件化）：内置四件由迁移步经 kwargs
        # 包装注册，外部插件经 register_plugin/load_external_plugins 注册
        # （不经构造器——本轮不新增构造器参数）。注册表空时全部分发点
        # no-op，行为与无插件逐字节一致。
        # 内置注册顺序 = 现行管线顺序：compaction → memory → consolidation
        # → alarm（本步 compaction+memory+consolidation 在册）。
        self._plugins = PluginRegistry()
        self._memory_plugin = None
        self._plugin_ctx = None  # 惰性初始化构造的 PluginContext（start_all 复用）
        self._idle_memory_breaker = MemoryBreaker()  # 无 memory 插件时兜底
        if compaction is not None:
            self.register_plugin(CompactionPlugin(
                compaction, share_identity_of=self._share_expression_of_seq,
                project_history=self._project_history if self._dehydrator is not None else None))
        if memory is not None:
            self._memory_plugin = MemoryPlugin(
                memory, gate_enabled=memory_gate_enabled,
                session_store=lambda: self.session_store,
            )
            self.register_plugin(self._memory_plugin)
        if consolidation is not None:
            self.register_plugin(ConsolidationPlugin(
                consolidation, consolidation_every_turns))
        if alarm_channel or alarm_chat_id:
            self.register_plugin(AlarmPlugin(alarm_channel, alarm_chat_id))
        # 主动推送调度（night13 sched13-instant，keyword-only 按先例新增）：
        # schedule_targets=None（缺省）= 未配置不注册（逐字节零回归）；
        # list（可空）= 注册 SchedulerPlugin——空 targets = 拒发一切主
        # 动消息（保守起步，语义见 agent/config.py 同名三键注释）
        if schedule_targets is not None:
            from agent.plugins.builtin.scheduler_plugin import SchedulerPlugin
            self.register_plugin(SchedulerPlugin(
                targets=schedule_targets,
                cooldown_seconds=schedule_cooldown_seconds,
                db_path=schedule_db_path,
            ))
        # 思考两键（night15-cot，keyword-only 按先例新增）：均默认关。
        # thinking_enabled=请求侧透传 enable_thinking=True；show_thinking=
        # 思考分片经 bus delta 通道出站展示。思考只观测不沉淀（不进
        # SessionStore/记忆/consolidation）。
        self._thinking_enabled = thinking_enabled
        self._show_thinking = show_thinking
        # 视觉开关（night15-vision-kernel，keyword-only）：默认关——
        # media 不填或开关关时消息通路逐字节零回归
        self._vision_enabled = vision_enabled
        # 命令面开关（night25-commands，keyword-only）：默认开——/undo
        # /status /chatid 在 _process 早期拦截；关态零拦截零变化（有
        # 测试钉住）。created_at 供 /status uptime（只读状态面）。
        self._commands_enabled = commands_enabled
        self.created_at_monotonic = time.monotonic()
        # 上下文压力收尾门（night25-context-pressure，keyword-only）：
        # 默认开（window 不绑定具体模型，owner 按线上模型窗口改键）；
        # 估算复用 compaction 同一函数（estimate_messages_tokens，同源
        # 导入），阈值 = window × ratio，等于阈值不触发（>）。与压缩门
        # 正交：compaction 在 turn 前（transform_history），pressure 在
        # turn 内步循环，互不替代。
        self._pressure_enabled = context_pressure_enabled
        self._pressure_window_tokens = context_pressure_window_tokens
        self._pressure_ratio = context_pressure_ratio
        # meme 表情包（night25-meme-kernel，keyword-only）：默认 None
        # （meme_enabled 关）= 零装饰零 media，逐位零回归。开态在
        # _process 回复产出后剥标记/选图（装饰点见 _process 注释）。
        self._meme_catalog = meme_catalog
        # 历史时间锚（night32-time-anchor，keyword-only）：默认开。
        # enabled 关 = 锚判定整体短路逐字节同旧；gap_minutes=0 = 只留
        # 跨日日期锚、禁用间隔标记。_last_user_append 为 session_key →
        # 上一次 user append wall-clock（epoch 秒）——锚判定基准；
        # 内存无基准时 _restore_history 从 events created_at 恢复。
        # 仅内部状态，开关关态不读不显（行为零回归）。
        self._history_time_markers_enabled = history_time_markers_enabled
        self._history_gap_marker_minutes = history_gap_marker_minutes
        self._last_user_append: dict[str, float] = {}
        # final expression 会话连续性（PLAN-proactive-continuity-
        # expression step2/3；身份收口设计一修订）：待结算分享映射
        # expression_id → (event_id, channel, session_key, chat_id,
        # seq, text)——只是加速索引（设计一：不得缓存旧 seq/正文后直
        # 接写状态），每次终态回执都从事件库按表达身份重新核验并结算
        # ；expression_ledger 为投递账本（可选——share_records 的
        # seq/目标/投递时间结算与分享读端；None=跳过账本面，注入与
        # 事件结算照常）。
        self._expression_ledger = expression_ledger
        self._pending_shares: dict[str, tuple] = {}
        # 当前回合目标（REVIEW P1：recall_share 等运行期工具的可信权限
        # 范围来源——模型不得经参数自选范围）。ContextTrackingLoop 覆
        # 写 _process 时先置后调 super，此处置零冲突。
        self.current_channel: str = ""
        self.current_chat_id: str = ""
        # 权威结算协调器（PLAN-proactive-authoritative-settlement，含
        # keyword-only 尾参）：绑定后历史注入只消费已验证结果，不再
        # 订阅原始回执——原始回执的成功事实唯一入口在协调器（新 share
        # 路径不得存在 ledger-only/原始回执成功旁路）。None（纯离线
        # 测试/显式兼容模式）保留旧 _on_share_receipt 原始回执面——
        # 生产 main 新模式必须装配协调器（装配错误 fail-loud）。
        self._settlement_coordinator = None
        subscribe = getattr(bus, "subscribe_receipt", None)
        if settlement_coordinator is not None:
            self.set_settlement_coordinator(settlement_coordinator)
        elif callable(subscribe):
            subscribe(self._on_share_receipt)
        if callable(subscribe):
            subscribe(self._plugins.dispatch_on_delivery_receipt)

    def set_settlement_coordinator(self, coordinator) -> None:
        """装配权威结算协调器（main 装配点后设，同 session_store/
        _expression_ledger 先例——协调器依赖事件库与投递账本，均在
        loop 构造之后才可用）：本 loop 的历史注入订阅已验证结果。重复
        绑定是装配错误（fail-loud，防两个权威并存）。"""
        if self._settlement_coordinator is not None:
            raise ValueError("结算协调器重复装配（只能有一个权威）")
        self._settlement_coordinator = coordinator
        coordinator.subscribe_result("history",
                                     self._on_validated_share)

    async def run(self) -> None:
        self._running = True
        self._ensure_plugins_initialized()
        # 契约 v1.1（night13）：run() 启动后按注册序恰一次 start——插件
        # 常驻 asyncio 任务的宿主；handle_message 直调路径不触发。
        await self._plugins.start_all(self._plugin_ctx)
        logger.info("AgentLoop 启动")
        while self._running:
            try:
                msg = await asyncio.wait_for(self.bus.consume_inbound(), timeout=1.0)
                try:
                    response = await self.handle_message(msg)
                    pending, self._pending_post_turn = self._pending_post_turn, []
                    # final expression 生成失败（空稿/占位形态）返回空
                    # 文本零溯源载体——不发布（渠道不收空消息；回执已
                    # 按 generation_failed 落账）
                    if response.text.strip() or response.metadata:
                        await self.bus.publish_outbound(response)
                    if self._running:
                        for turn in pending:
                            self._schedule_post_turn(turn)
                except Exception as e:
                    logger.error(f"处理消息出错: {e}", exc_info=True)
                    if (msg.metadata or {}).get("source_kind") != SCHEDULER_DIGEST:
                        await self.bus.publish_outbound(OutboundMessage(
                            channel=msg.channel,
                            role="assistant",
                            text=f"出错：{e}",
                        ))
                    # 插件错误钩子（night12）：自报警等经 on_error 分发
                    await self._plugins.dispatch_on_error(msg, e)
            except asyncio.TimeoutError:
                continue

    def stop(self) -> None:
        self._running = False
        self._pending_post_turn.clear()
        for task in self._post_turn_tasks:
            task.cancel()
        self._plugins.terminate_all()  # 逆序幂等
        logger.info("AgentLoop 停止")

    def _schedule_post_turn(self, turn: TurnHandle) -> None:
        async def dispatch() -> None:
            async with self._post_turn_lock:
                await self._plugins.dispatch_post_turn(turn)

        def on_done(task: asyncio.Task) -> None:
            self._post_turn_tasks.discard(task)
            try:
                task.result()
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.warning("post_turn 后台任务异常", exc_info=True)

        task = asyncio.create_task(dispatch())
        self._post_turn_tasks.add(task)
        task.add_done_callback(on_done)

    async def drain_post_turn(self) -> None:
        """等待已提交的后台回合收尾任务。"""
        while self._post_turn_tasks:
            await asyncio.gather(*self._post_turn_tasks, return_exceptions=True)

    # ── 插件注册（night12：外部插件经方法注册，不经构造器） ────────

    def register_plugin(self, plugin: "Plugin") -> None:
        """注册一个插件（按注册序分发；内置四件由 kwargs 包装注册）。"""
        self._plugins.register(plugin)

    def load_external_plugins(self, path) -> int:
        """转发注册表：外部目录单文件插件加载（目录不存在=静默零加载）。"""
        return self._plugins.load_external_plugins(path)

    @property
    def _memory_breaker(self) -> MemoryBreaker:
        """兼容转发（night12 迁移）：memory 熔断器由 MemoryPlugin 持有，
        既有测试经本属性读取/注入自定义熔断器的路径不变。"""
        if self._memory_plugin is not None:
            return self._memory_plugin.breaker
        return self._idle_memory_breaker

    @_memory_breaker.setter
    def _memory_breaker(self, breaker: MemoryBreaker) -> None:
        if self._memory_plugin is not None:
            self._memory_plugin.breaker = breaker
        else:
            self._idle_memory_breaker = breaker

    def _ensure_plugins_initialized(self) -> None:
        """惰性初始化（首条消息处理前 / run() 启动前各守卫一次）：恰好
        一次执行 initialize 与工具/prompt 块贡献登记。PluginContext
        构造一处完成并保存（night13 start_all 复用同一 ctx）。"""
        if self._plugins.initialized:
            return
        self._plugin_ctx = PluginContext(
            bus=self.bus, provider=self.provider,
            model=self.model, max_tokens=self.max_tokens,
        )
        self._plugins.initialize_all(self._plugin_ctx)
        for plugin in self._plugins.plugins:
            for tool in plugin.contribute_tools():
                self.tools.register(tool)
            for block in plugin.contribute_prompt_blocks():
                if self.prompts is not None:
                    self.prompts.add(block)
        if self._settlement_coordinator is not None:
            self._settlement_coordinator.recover_unfinished()

    async def handle_message(self, msg: InboundMessage, on_delta=None) -> OutboundMessage:
        """处理一条入站消息，返回结构化 turn 输出（供 --once 模式复用）。

        on_delta 非 None 时直传（web 直推，不经 bus）；为 None 且
        provider 具备流式能力时经 bus delta 通道分发。
        P1 投递语义：provider 异常（本方法上抛）= generation_failed——
        回执先落（账本留痕，表达不结算）再上抛。
        """
        try:
            return await self._process(msg, on_delta=on_delta)
        except Exception:
            expr_id = (getattr(msg, "metadata", None) or {}).get(
                "expression_id")
            if expr_id:
                try:
                    if self._settlement_coordinator is not None \
                            and bool((getattr(msg, "metadata", None)
                                      or {}).get(_FINAL_EXPRESSION_KEY)):
                        # final expression 直投异常=生成/发送前失败——
                        # 走内部入口（事件已在场时协调器按事件权威跳过
                        # 补造，失败事实不双写）
                        self._settlement_coordinator \
                            .record_generation_failure(
                                str(expr_id),
                                detail="final_expression_exception")
                    else:
                        await self.bus.emit_delivery_receipt(
                            expr_id, STATUS_GENERATION_FAILED)
                except Exception as e:
                    logger.warning("投递回执（generation_failed）广播失败: %s", e)
            raise

    # ── 私有方法 ──────────────────────────────────────────────────

    async def _process(self, msg: InboundMessage, on_delta=None) -> OutboundMessage:
        self._ensure_plugins_initialized()
        inbound_res = await self._plugins.dispatch_on_inbound(msg)
        if isinstance(inbound_res, OutboundMessage):
            return await self._plugins.dispatch_before_outbound(inbound_res, msg)
        msg = inbound_res
        if msg.metadata is None:
            msg = replace(msg, metadata={})
        # 当前回合目标（§3.2）：ContextVar 每回合隔离（并发 handle_
        # message 各持范围）；实例属性保留供诊断/兼容读。
        self.current_channel = msg.channel
        self.current_chat_id = str(msg.chat_id or "")
        from agent.tools.user_background import active_user, background_budget
        background_token = background_budget.set(0)
        user_identity = None if msg.metadata.get("programmatic") else f"{msg.channel}:{msg.sender}"
        user_token = active_user.set(user_identity)
        token = _turn_scope.set((msg.channel, str(msg.chat_id or "")))
        try:
            response = await self._process_inner(msg, on_delta=on_delta)
            return await self._plugins.dispatch_before_outbound(response, msg)
        finally:
            _turn_scope.reset(token)
            active_user.reset(user_token)
            background_budget.reset(background_token)

    async def _process_inner(self, msg: InboundMessage,
                             on_delta=None) -> OutboundMessage:
        # final expression 直投（PLAN-subjectivity-final-loop P1）：插件
        # 内已定稿的自然表达——一切普通回合加工都不发生（命令拦截也无
        # 意义），见 _process_final_expression。
        if bool((msg.metadata or {}).get(_FINAL_EXPRESSION_KEY)):
            return await self._process_final_expression(msg)
        # night25-commands：命令早期拦截（/undo /status /chatid）——命中
        # 不进 history、不触发记忆/压缩/整合/wake，直返回执 Outbound-
        # Message（回执以 assistant 事件落库保持渠道回放一致，声明）。
        # programmatic 回合不拦截（调度注入的内容不是用户命令）。
        if self._commands_enabled and not bool(
                (msg.metadata or {}).get("programmatic")):
            command = match_command(msg.content)
            if command is not None:
                return await self._handle_command(msg, command)
        # night13 sched13-soft：调度器注入的 programmatic 回合——防套娃
        # 剔除工具 schema，回复定向目标会话（user 事件行也以
        # programmatic_task 类别落库——本值在 user 追加点之前已算好）
        metadata = msg.metadata or {}
        programmatic = bool(metadata.get("programmatic"))
        is_digest = programmatic and metadata.get("source_kind") == SCHEDULER_DIGEST
        isolated = self._conversation_isolation_enabled and programmatic
        history = self._history.get(msg.session_key)
        if history is None:
            # 新会话：从事件存储恢复历史，重启后会话仍在
            history, seqs = self._restore_history(
                msg.channel, session_key=msg.session_key, remember_time=not isolated)
            if not isolated:
                self._history[msg.session_key] = history
                self._seqs[msg.session_key] = seqs
                await self._lru_enforce(msg.session_key)
            # 插件恢复钩子（night12）：checkpoint 前缀插入位置。与现行
            # _restore_history 语义一致：无事件存储时不重建、不分发。
            # checkpoint 按目标会话键精确匹配（§3.2：渠道级旧摘要不复
            # 制给具体会话）。
            if self.session_store is not None:
                await self._plugins.dispatch_on_restore(
                    msg.channel, history, seqs,
                    session_key=msg.session_key)
        elif isolated:
            history = list(history)
            seqs = list(self._seqs.get(msg.session_key, ()))
        else:
            # 已跟踪会话：LRU 访问续期（移末尾）
            self._lru_touch(msg.session_key)
        # 分享对账（step2）：本回合 provider 输入组装前，把事件库中尚
        # 不在内存的已投递 assistant 事件（含刚成功发送的主动分享）按
        # seq 游标补入历史——回执与入站竞争、重启丢回执都由此兜底。
        if not isolated:
            self._reconcile_delivered_shares(msg)
            seqs = self._seqs.setdefault(msg.session_key, [])
        # 多模态组装（night15-vision-kernel）：media 非空且开关开时
        # user content 以 build_user_content 结果（list）进 provider 消息；
        # 开关关或 media 空 → 现状路径逐字节（media 此前本就被忽略）。
        # SessionStore 只存文本：带图回合正文空白时以「[图片]」占位落库
        # （media 不入库——多模态历史挂账）。
        # 历史时间锚（night32-time-anchor）：user 消息进史前做锚判定，
        # 标记写进 content 字符串本体（不引平行结构）——compaction 摘要
        # 输入与 memory commit 的 user_text 自动继承，落库随读路径回放
        # 持久；programmatic 注入（wake 任务书/调度播报）同面。空正文
        # （纯图）不加锚不破「[图片]」占位契约。开关关 = 逐字节同旧
        # （基准仍记录，仅内部状态不可见）。
        now = time.time()
        if not isolated and self._history_time_markers_enabled and _nonempty_content(msg.content):
            anchor = self._time_anchor_prefix(msg.session_key, msg.channel, now)
            if anchor:
                msg = replace(msg, content=anchor + msg.content)
        if not isolated:
            self._last_user_append[msg.session_key] = now
        media = list(getattr(msg, "media", None) or [])
        user_event_text = msg.content
        if media and self._vision_enabled:
            user_content = build_user_content(
                msg.content, media, multimodal=True,
            )
            if not _nonempty_content(msg.content):
                user_event_text = "[图片]"
        else:
            user_content = msg.content
        user_message = {"role": "user", "content": user_content}
        history.append(user_message)
        # 事件类别（§3.1）：普通用户回合 vs 程序任务书（调度器/wake 注
        # 入的 programmatic 回合）——模型上下文读端按它分类，不再靠正
        # 文标题猜来源；chat_id 同行原子落库（真实目标，不是 sender 标
        # 识）。
        stored_user = None
        if not isolated:
            stored_user = self._log_event(
                msg.channel, "user", user_event_text,
                chat_id=str(msg.chat_id or ""),
                event_kind="programmatic_task" if programmatic else "user")
        self._pad_seqs(seqs, history)
        if stored_user is not None:
            seqs[-1] = stored_user.seq

        # 插件回合分发点（night12）：transform_history（特权改写，compaction
        # 压缩门位置）→ before_turn（recall/档案预取注入 ctx 位置）。注册表
        # 空时全部 no-op。
        ctx: dict = {
            "channel": msg.channel,
            "_trusted_user_identity": None if programmatic else f"{msg.channel}:{msg.sender}",
            "_trusted_target": str(msg.chat_id or ""),
        }
        # 最近已投递分享背景（step3）：普通用户回合按当前目标提供简短
        # 已投递分享记录（供「什么意思」「这不是你发的吗」类追问承接
        # ——指代理解与发送史确认）；账本缺席/读失败 = 键缺席（块渲染
        # 为空，零影响）。
        if self._expression_ledger is not None or self.session_store is not None:
            try:
                ctx["recent_shares"] = ShareRecallTool(
                    self._expression_ledger, session_store=self.session_store).recent(
                        msg.channel, str(msg.chat_id or ""), limit=3)
            except Exception as e:
                logger.warning("最近分享读端失败（本回合无分享背景）: %s", e)
        turn = TurnHandle(
            msg=msg, session_key=msg.session_key, channel=msg.channel,
            history=history, seqs=seqs, ctx=ctx, isolated=isolated,
        )
        await self._plugins.dispatch_transform_history(turn)
        await self._plugins.dispatch_before_turn(turn)

        # 压缩门已迁 CompactionPlugin.transform_history（night12 特权钩子，
        # 就地改写 history/seqs）。

        # 记忆召回已迁 MemoryPlugin.before_turn（night12）。

        # 流式分片路由：传入 on_delta 时只用传入者（web 直推，不走 bus）；
        # 否则 provider 具备流式能力时经 bus delta 通道分发（供
        # telegram/qqbot 订阅消费）。非流式 provider 一律不产生回调。
        if is_digest:
            # 分片没有目标 chat_id，定向简报只发送完成的正文。
            on_delta = None
        elif on_delta is None and getattr(self.provider, "streams_deltas", False):
            async def sink(delta: str) -> None:
                await self.bus.publish_delta(msg.channel, delta)
            on_delta = sink

        # 思考分片路由（night15-cot）：show_thinking 开且非 programmatic
        # 回合时经 bus delta 通道分发 kind="thinking"（渠道自行决定展示
        # 或跳过）；关态只 logger.debug（思考不消失，进日志）。回调是否
        # 传给 provider 由 _run_agent_loop 按思考两键与 provider 能力判定
        # ——默认关态不新增 provider 调用参数。
        thinking_to_bus = self._show_thinking and not programmatic

        async def think_sink(piece: str) -> None:
            if thinking_to_bus:
                await self.bus.publish_delta(msg.channel, piece, kind="thinking")
            else:
                logger.debug("thinking: %s", piece)

        reply = await self._run_agent_loop(
            history, ctx=ctx, on_delta=on_delta, session_key=msg.session_key,
            programmatic=programmatic, on_thinking=think_sink,
            turn=turn, active_message=user_message,
        )
        # P1 投递语义：programmatic 回合携带表达溯源键时透传出站（渠道
        # 分发按它产生统一回执）；provider 空回复/占位/中断截断/迭代耗
        # 尽=生成失败——回执 generation_failed（表达不结算、无推送计
        # 数），且出站不携带溯源键（不产生 delivered 回执）
        expr_meta = _expression_passthrough(metadata) if programmatic else {}
        expr_id = expr_meta.get("expression_id")
        if (expr_id or is_digest) and _is_failed_generation(reply):
            if expr_id:
                try:
                    await self.bus.emit_delivery_receipt(
                        expr_id, STATUS_GENERATION_FAILED)
                except Exception as e:
                    logger.warning("投递回执（generation_failed）广播失败: %s", e)
            expr_meta = {}
            if is_digest:
                self._pad_seqs(seqs, history)
                return OutboundMessage(
                    channel=msg.channel, role="assistant", text="", chat_id=msg.chat_id,
                    metadata=None,
                )
        # meme 装饰点（night25-meme-kernel）：回复产出后、_log_event 前
        # ——剥标记后净文本进落库/记忆 commit/consolidation/回放全下
        # 游；media 附 OutboundMessage 出站（不入库，同 night15 入站先
        # 例）。programmatic 回合不装饰；命令回执在拦截路径直返，天然
        # 不经过此处。catalog 为 None（默认关）时此段整体跳过。
        outbound_media: list[str] | None = None
        if self._meme_catalog is not None and not programmatic:
            from agent.meme import extract_meme_tag
            cleaned, meme_tag = extract_meme_tag(reply)
            if meme_tag is not None:
                image = self._meme_catalog.pick_image(meme_tag)
                if image:
                    outbound_media = [image]
                logger.info("meme 装饰: tag=%s image=%s", meme_tag, image)
            reply = cleaned
        self._pad_seqs(seqs, history)
        stored = None
        if not isolated:
            stored = self._log_event(
                msg.channel, "assistant", reply, delivery_status="delivered",
                chat_id=str(msg.chat_id or ""), event_kind="assistant")
        if stored is not None:
            last = history[-1]
            if last.get("role") == "assistant" and not last.get("tool_calls") and seqs[-1] is None:
                seqs[-1] = stored.seq
            else:
                # Interrupts and iteration exhaustion can return a reply before
                # the provider appends a final assistant message.
                history.append({"role": "assistant", "content": reply})
                seqs.append(stored.seq)

        # 插件回合收尾分发（night12）：turn.reply 已填（commit/计数触发
        # 位置）。注册表空时 no-op。
        turn.reply = reply
        await self._plugins.dispatch_after_turn(turn)
        post_turn_handle = TurnHandle(
            msg=turn.msg, session_key=turn.session_key, channel=turn.channel,
            history=[dict(m) if isinstance(m, dict) else m for m in history],
            seqs=list(seqs), ctx=dict(turn.ctx), isolated=turn.isolated,
        )
        post_turn_handle.reply = reply
        post_turn_handle._scratch_store = turn._scratch_store
        if self._running and self._sidecar_async_enabled:
            self._pending_post_turn.append(post_turn_handle)
        else:
            await self._plugins.dispatch_post_turn(post_turn_handle)

        # 记忆 commit 与 Markdown 整理（每 K 个完成回合触发）已分别迁
        # MemoryPlugin.after_turn / ConsolidationPlugin.after_turn（night12）。

        # programmatic 回合（night13 sched13-soft）：回复显式定向回调度
        # 任务的目标会话；普通回合 chat_id=None 保持现状路由（零回归）。
        return OutboundMessage(
            channel=msg.channel, role="assistant", text=reply,
            seq=stored.seq if stored is not None else None,
            delivery_status="delivered",
            chat_id=msg.chat_id if programmatic else None,
            media=outbound_media,
            metadata=expr_meta or None,
        )

    # ── final expression 直投（PLAN-subjectivity-final-loop P1）─────

    async def _process_final_expression(
            self, msg: InboundMessage) -> OutboundMessage:
        """final expression：内容已是最终消息。不追加 user 历史、不调
        provider、不触发记忆召回/普通对话 prompt/工具调用（不进任何插
        件回合分发），直接构造带溯源 metadata 的 OutboundMessage 交给
        既有 outbound bus/channel dispatcher——delivered 与否由渠道回
        执结算（本方法不结算表达）。空稿/占位形态=生成失败：回执
        generation_failed、出站剥键（不产生 delivered）。assistant 事
        件以 delivery_status=pending 落会话库（PLAN-proactive-continu
        ity-expression step2：发送前不自认 delivered），delivered 回执
        到达后由 _on_share_receipt 原地结算并把该条注入目标用户会话
        （history 缓存与恢复读路径都只认 delivered），user 侧零落库零
        入史——没有任何伪造的 user 任务书。"""

        meta = msg.metadata or {}
        expr_meta = _expression_passthrough(meta)
        text = str(msg.content or "").strip()
        if not text or _is_failed_generation(text):
            expr_id = expr_meta.get("expression_id")
            if expr_id:
                if self._settlement_coordinator is not None:
                    # 内部生成失败入口（事件 INSERT 之前的空稿——可信
                    # 准备记录核验；不产生 raw delivered/missing 回执）
                    self._settlement_coordinator.record_generation_failure(
                        str(expr_id), detail="final_expression_empty")
                else:
                    try:
                        await self.bus.emit_delivery_receipt(
                            expr_id, STATUS_GENERATION_FAILED)
                    except Exception as e:
                        logger.warning("投递回执（generation_failed）广播"
                                       "失败: %s", e)
            logger.error("final expression 空稿/失败形态（不投递，"
                         "expression_id=%s）", expr_id or "")
            return OutboundMessage(
                channel=msg.channel, role="assistant", text="",
                chat_id=msg.chat_id, metadata=None)
        # 精简来源字段（设计三）：标题/来源引用与表达事件原子落库
        # （share_sources 与 events 同库同寿命——正文缓存淘汰后标题检
        # 索与作者确认仍有效）。内部身份元数据不经 _expression_
        # passthrough 透传出站（不泄漏给模型 API）。
        source_kind = str(meta.get("source_kind") or "")
        share_source = None
        if any(meta.get(k) for k in ("share_title", "share_summary",
                                     "share_source_ref")) or source_kind:
            share_source = {
                "source_kind": source_kind,
                "source_ref": str(meta.get("share_source_ref") or ""),
                "title": str(meta.get("share_title") or ""),
                "summary": str(meta.get("share_summary") or ""),
                "context": meta.get("share_context") or {},
            }
        stored = self._log_event(
            msg.channel, "assistant", text, delivery_status="pending",
            chat_id=str(msg.chat_id or ""), event_kind="share",
            expression_id=expr_meta.get("expression_id"),
            share_source=share_source)
        expr_id = expr_meta.get("expression_id")
        if expr_id:
            # 待结算映射只是加速索引（设计一）：保存稳定事件 ID 与目
            # 标；每次终态回执都从事件库重新核验（旧 seq/正文不直接
            # 写状态）。session_store 缺席时 seq/event_id=None，分享记
            # 录的投递时间结算照常（事件状态结算跳过）。
            # 协调器在场（新模式）：pending 登记进协调器（终态回执的
            # event_id 交叉核验面）；本 loop 不再消费原始回执。
            if self._settlement_coordinator is not None:
                self._settlement_coordinator.register_pending(
                    str(expr_id),
                    stored.event_id if stored is not None else None)
            else:
                if len(self._pending_shares) >= _PENDING_SHARES_MAX:
                    self._pending_shares.pop(next(iter(self._pending_shares)))
                self._pending_shares[str(expr_id)] = (
                    stored.event_id if stored is not None else None,
                    msg.channel, msg.session_key, str(msg.chat_id or ""),
                    stored.seq if stored is not None else None, text)
            # 正文检索缓存（share_records）的目标关联：内容/标题/反应素
            # 材的检索面用。事件行上的归属已随上方 INSERT 原子落下（§3.1
            # ——归属的权威在这里，不依赖本调用；它失败只损失缓存检索
            # 面，不损失隔离），此处 best-effort。不触碰 delivered_at
            # ，投递与否只由回执结算。
            if stored is not None and self._expression_ledger is not None:
                try:
                    self._expression_ledger.attach_share_target(
                        str(expr_id), channel=msg.channel,
                        chat_id=str(msg.chat_id or ""), seq=stored.seq)
                except Exception as e:
                    logger.warning("分享目标关联落账失败: %s", e)
        return OutboundMessage(
            channel=msg.channel, role="assistant", text=text,
            seq=stored.seq if stored is not None else None,
            delivery_status="delivered",
            chat_id=msg.chat_id,
            metadata=expr_meta or None,
        )

    # ── final expression 投递回执与对账（会话连续性） ─────────────

    def _insert_share_ordered(self, session_key: str, seq: int | None,
                              text: str) -> bool:
        """把已投递分享按事件 seq **有序**注入目标会话缓存（REVIEW P2
        修订：不再按「末条是否 user」猜测插入点——插入点=历史中第一个
        seq 大于本条的既有条目之前，迟到回执、多条回执乱序、回执晚于
        回合完成都收敛到与事件库一致的时间序）。会话未跟踪（未建/被
        LRU 驱逐/刚重启）→ False（下次消息从事件库恢复）；seq 缺失或
        已在史中（重复回执/重复同步）→ False（零重复）。"""
        if seq is None:
            return False
        history = self._history.get(session_key)
        seqs = self._seqs.get(session_key)
        if history is None or seqs is None or seq in seqs:
            return False
        self._pad_seqs(seqs, history)
        at = len(history)
        for i, known in enumerate(seqs):
            if known is not None and known > seq:
                at = i
                break
        history.insert(at, {"role": "assistant", "content": text})
        seqs.insert(at, seq)
        return True

    def _resolve_share_from_ledger(self, expression_id: str):
        """内存映射丢失且**无事件库**时的兼容恢复面（返回 6 元组或
        None）。

        设计一：事件库在场时回执定位一律走
        SessionStore.settle_share_receipt（表达身份 + share 类别 + 稳
        定主键核验）——已删除/身份不符的事件不得经正文缓存找到「替代
        事件」复活，故 store 在场时本方法恒 None。"""
        if self.session_store is not None:
            return None
        if self._expression_ledger is None:
            return None
        try:
            row = self._expression_ledger.get_share(str(expression_id))
        except Exception as e:
            logger.warning("分享关联恢复查询失败: %s", e)
            return None
        if row is None:
            return None
        channel = str(row.get("channel") or "")
        chat_id = str(row.get("chat_id") or "")
        session_key = f"{channel}:{chat_id}" if chat_id else ""
        seq = row.get("seq")
        text = str(row.get("content") or "")
        if not channel or not chat_id or seq is None or not text:
            return None
        return None, channel, session_key, chat_id, int(seq), text

    # ── 统一注入入口（设计二） ───────────────────────────────────

    def ensure_share_visible(self, session_key: str | None,
                             event: OutboundMessage) -> str:
        """已投递分享进入目标会话的唯一入口——回执快路径、回合起点
        对账慢路径与恢复后补入共用同一准入规则。

        event 必须是从事件库取得的权威事件行（不传裸正文和 seq）。
        入口顺序：
        1. 核验事件存在、稳定身份（share 类别 + delivered）、目标与
           当前会话一致；
        2. 目标未知/类别/状态不符 → rejected（不注入）；
        3. 会话未跟踪（未建/被驱逐/刚重启）→ deferred_to_restore
           （不另建孤立会话，下回合恢复+对账补入）；
        4. 已在摘要覆盖集合（精确表达身份；旧代 seq 集合按事件与
           checkpoint 生成时刻的先后保守判定）→ already_summarized；
        5. 已在原文历史（受控平行 seqs 映射，不做正文相等判断）→
           already_present；
        6. 否则按 seq 有序注入（history/seqs 对齐、tool 配对合法）→
           injected。
        """
        if event is None or event.event_kind != KIND_SHARE \
                or event.delivery_status != STATUS_DELIVERED:
            return "rejected"
        channel = str(event.channel or "")
        chat_id = str(event.chat_id or "")
        if not channel or not chat_id:
            return "rejected"  # 目标未知不注入
        if session_key is None:
            session_key = f"{channel}:{chat_id}"
        else:
            want_channel, _, want_chat = str(session_key).partition(":")
            if want_channel != channel or want_chat != chat_id:
                return "rejected"  # 目标与当前会话不一致
        history = self._history.get(session_key)
        seqs = self._seqs.get(session_key)
        if history is None or seqs is None:
            return "deferred_to_restore"
        if self._share_covered(session_key, event):
            return "already_summarized"
        if event.seq is None or event.seq in seqs:
            return "already_present"
        self._insert_share_ordered(session_key, event.seq,
                                   str(event.text or ""))
        return "injected"

    def _session_checkpoint(self, session_key: str):
        """会话当前 checkpoint（无 compaction/读取失败返回 None）。"""
        if self.compaction is None:
            return None
        channel = session_key.split(":", 1)[0] if session_key else ""
        try:
            return self.compaction.latest(channel,
                                          session_key=session_key)
        except Exception as e:
            logger.warning("checkpoint 读取失败（按无覆盖处理）: %s", e)
            return None

    def _session_covered_seqs(self, session_key: str) -> set:
        """会话当前 checkpoint 的精确覆盖 seq 集合（历代摘要实际包含
        的事件 seq，§3.3）。无 compaction/无 checkpoint 返回空集。

        注意（设计二）：covered_seqs 保留用于普通事件恢复与兼容；分
        享回执准入走 _share_covered 的精确表达身份集合。"""
        checkpoint = self._session_checkpoint(session_key)
        if checkpoint is None:
            return set()
        try:
            return {int(s) for s in checkpoint.covered_seqs}
        except (TypeError, ValueError):
            return set()

    def _share_covered(self, session_key: str,
                       event: OutboundMessage) -> bool:
        """分享是否已被摘要覆盖（设计二覆盖身份）：
        - 新代 checkpoint（coverage_version≥1）：精确表达身份集合唯一
          准入依据（covered_seqs 不再作为分享身份）；
        - 旧代（只有 covered_seqs）：同号当前事件不得直接当作已覆盖
          身份——仅当事件创建时刻早于 checkpoint 生成时刻（同目标
          share 行的时序证据）才按已摘要处理；晚于 checkpoint 的同号
          新事件不受旧集合影响（身份歧义留日志，不转换）。"""
        checkpoint = self._session_checkpoint(session_key)
        if checkpoint is None:
            return False
        expr_id = str(event.expression_id or "")
        if expr_id and expr_id in set(
                checkpoint.covered_expression_ids or ()):
            return True
        try:
            covered_seqs = {int(s) for s in checkpoint.covered_seqs or ()}
        except (TypeError, ValueError):
            covered_seqs = set()
        if event.seq is None or event.seq not in covered_seqs:
            return False
        if int(getattr(checkpoint, "coverage_version", 0) or 0) >= 1:
            return False
        ev_created = str(event.created_at or "")
        cp_created = str(checkpoint.created_at or "")
        if ev_created and cp_created and ev_created < cp_created:
            return True
        logger.info(
            "covered_seqs 身份歧义（事件晚于 checkpoint 生成，不当作"
            "已覆盖）: seq=%s expression=%s", event.seq, expr_id)
        return False

    def _share_expression_of_seq(self, channel: str, seq: int) -> str | None:
        """(channel, seq) → 分享表达 ID（压缩覆盖身份的可信事件映射，
        设计二：受控内部读端，seq 永不复用后该地址稳定）。"""
        if self.session_store is None:
            return None
        try:
            return self.session_store.get_expression_by_seq(
                str(channel), int(seq))
        except Exception:
            return None

    async def _on_share_receipt(self, expression_id: str,
                                status: str) -> None:
        """final expression 的统一投递回执处理（与 wake/exploration 的
        结算订阅并行；身份收口设计一回执定位协议）：
        - 非终态回执零消费；
        - 每次终态回执都从事件库按 expression_id 读取 share 事件并核
          验（行存在、类别、身份、内存映射 event_id、目标非未知、状
          态允许转移）——经 settle_share_receipt 在同一事务内读取与
          更新（UPDATE 以稳定主键+表达 ID+share 类别为条件）；
        - 已删除/身份不符 → 只记录忽略：不写镜像、不注入正文、不回
          退 share_records 找替代事件；事件库查询失败 → 保守停止本
          次结算（不猜成功）；
        - settled：delivered 才同步账本镜像（失败不写成功时间；账本
          写失败由对账从事件状态重建）；终态冲突 first-terminal-wins
          留痕；同值重复不改 delivered_at；
        - 注入一律走 ensure_share_visible 统一准入（摘要覆盖/已入史
          判定与对账同规则）。"""
        if self._settlement_coordinator is not None:
            # 协调器在场（新模式）：原始回执的成功事实唯一入口在协调
            # 器——本回调即使仍挂在 bus 订阅列表上（装配点后设无法退
            # 订）也必须零结算，防双权威并存储账本
            return
        expr_key = str(expression_id)
        if status not in (STATUS_DELIVERED, STATUS_DELIVERY_FAILED,
                          STATUS_GENERATION_FAILED):
            return
        info = self._pending_shares.pop(expr_key, None)
        if self.session_store is not None:
            try:
                outcome, event = self.session_store.settle_share_receipt(
                    expr_key, status,
                    expected_event_id=(info[0] if info is not None
                                       else None),
                    delivered_at=_iso_now()
                    if status == STATUS_DELIVERED else None)
            except Exception as e:
                logger.warning(
                    "分享事件结算查询失败（保守停止本次结算，不猜成功）"
                    ": expression=%s %s", expression_id, e)
                return
            if outcome == SETTLE_MISSING:
                logger.info(
                    "分享事件已删除/不存在/身份不符——忽略回执（不写镜"
                    "像、不注入正文、不回退缓存）: expression=%s status=%s",
                    expression_id, status)
                return
            if outcome == SETTLE_CONFLICT:
                logger.warning(
                    "分享事件终态冲突被保守拒绝（保留先确定事实，"
                    "expression=%s status=%s）", expression_id, status)
                return
        else:
            # 无事件库（兼容面）：待结算映射/账本关联是唯一事实源
            outcome, event = SETTLE_SETTLED, None
            if info is not None:
                _eid, channel, session_key, chat_id, seq, text = info
                event = OutboundMessage(
                    channel=channel, role="assistant", text=text,
                    seq=seq, delivery_status=status,
                    chat_id=chat_id, event_kind=KIND_SHARE,
                    expression_id=expr_key, event_id=_eid)
            else:
                resolved = self._resolve_share_from_ledger(expr_key)
                if resolved is None:
                    return
                _eid, channel, session_key, chat_id, seq, text = resolved
                event = OutboundMessage(
                    channel=channel, role="assistant", text=text,
                    seq=seq, delivery_status=status,
                    chat_id=chat_id, event_kind=KIND_SHARE,
                    expression_id=expr_key)
        # 只有事件权威确认 delivered 才同步账本镜像（duplicate=镜像已
        # 在；失败不写成功时间；镜像写失败由对账从事件状态重建）
        if status == STATUS_DELIVERED and outcome == SETTLE_SETTLED \
                and self._expression_ledger is not None:
            try:
                self._expression_ledger.mark_share_delivered(
                    expr_key, channel=str(event.channel),
                    chat_id=str(event.chat_id), seq=event.seq)
            except Exception as e:
                logger.warning("分享记录结算失败（不影响事件结算）: %s", e)
        if status != STATUS_DELIVERED:
            logger.info("分享未投递（%s，expression=%s）——不入会话历史",
                        status, expression_id)
            return
        try:
            self.ensure_share_visible(None, event)
        except Exception as e:
            logger.warning("分享注入会话缓存失败（恢复路径兜底）: %s", e)

    # ── 已验证结算结果消费面（权威结算收口 §二） ─────────────────

    def _on_validated_share(self, result) -> None:
        """历史注入消费者：只有事件权威接受的 delivered 结果才注入目
        标会话（ensure_share_visible 统一准入——摘要覆盖/已入史判定
        与对账慢路径同规则）。失败结果不入史；旧 programmatic 兼容路
        径无会话注入语义；事件已删（已结算成功后删历史）不恢复正文。"""
        if result.status != STATUS_DELIVERED:
            return
        if getattr(result, "mode", "") != "share":
            return
        event = getattr(result, "event", None)
        if event is None:
            return
        self.ensure_share_visible(None, event)

    def _reconcile_delivered_shares(self, msg: InboundMessage) -> None:
        """回合起点对账（PLAN step3/4；设计二统一准入）：只补**当前
        目标**尚未进入原始历史、也未被摘要覆盖的已投递主动分享。

        身份与归属权威 = 事件库（event_kind='share' + chat_id 列）——
        正文缓存（share_records）可有界淘汰，淘汰不影响隔离与补入；
        准入判定与回执快路径共用 ensure_share_visible（摘要覆盖身份
        走精确表达集合；压缩时 pending、之后才成功投递的 seq 空洞照
        常补入且只出现一次）。
        附带自愈：事件已结算而账本投递时间缺失的崩溃窗口，补齐镜像。
        """
        store = self.session_store
        seqs = self._seqs.get(msg.session_key)
        history = self._history.get(msg.session_key)
        if store is None or seqs is None or history is None:
            return
        chat_id = str(msg.chat_id or "")
        try:
            rows = store.load_share_events(msg.channel, chat_id, limit=32)
        except Exception as e:
            logger.warning("分享对账读取失败（本回合跳过）: %s", e)
            return
        for event in rows:
            try:
                self.ensure_share_visible(msg.session_key, event)
            except Exception as e:
                logger.warning("分享对账注入失败（下回合重试）: %s", e)
            if self._expression_ledger is not None and event.expression_id:
                try:  # 自愈：事件已结算、账本投递时间缺失
                    row = self._expression_ledger.get_share(
                        str(event.expression_id))
                    if row is None or not row.get("delivered_at"):
                        self._expression_ledger.mark_share_delivered(
                            str(event.expression_id), channel=msg.channel,
                            chat_id=chat_id, seq=event.seq)
                except Exception as e:
                    logger.warning("分享账本自愈失败: %s", e)

    # ── 命令面（night25-commands）─────────────────────────────────

    async def _handle_command(self, msg: InboundMessage,
                              command: str) -> OutboundMessage:
        """命令回执：直返回执 OutboundMessage，回执以 assistant 事件
        落库（渠道回放一致）；命令消息本身不落库（不进 history）。"""
        from agent import commands as commands_mod
        if command == "/undo":
            reply = self._undo_reply(msg)
        elif command == "/status":
            reply = commands_mod.status_reply(self)
        else:
            reply = commands_mod.chatid_reply(msg.channel, msg.chat_id)
        stored = self._log_event(
            msg.channel, "assistant", reply, delivery_status="delivered",
            chat_id=str(msg.chat_id or ""), event_kind="assistant")
        return OutboundMessage(
            channel=msg.channel, role="assistant", text=reply,
            seq=stored.seq if stored is not None else None,
            delivery_status="delivered",
        )

    def _undo_reply(self, msg: InboundMessage) -> str:
        """/undo：checkpoint 越界预检 → 删末轮事件 → 驱逐内存会话
        （下次消息从事件库重建，后续消息不重放被删轮）。toy 降级：
        记忆不回滚（回执如实声明）。checkpoint 预检与删除都按当前目
        标会话（多目标同渠道不碰他方末轮；checkpoint 按会话键精确匹
        配——渠道级旧摘要无法确认归属，不作为越界依据）。"""
        from agent import commands as commands_mod
        store = self.session_store
        if store is None:
            return commands_mod.UNDO_STORE_MISSING
        events = store.load_history(msg.channel, limit=2,
                                    chat_id=str(msg.chat_id or ""))
        if (len(events) < 2 or events[-1].role != "assistant"
                or events[-2].role != "user"):
            return commands_mod.UNDO_EMPTY
        user_seq = events[-2].seq or 0
        # checkpoint 越界拒绝（fail-loud）：source_from_seq 是被摘要
        # 事件的 seq 精确上界（恢复重放 seq > source_from_seq）——
        # 末轮 user 事件已进摘要即拒绝，杜绝"删了事件、摘要仍引用"。
        checkpoint = (
            self.compaction.latest(msg.channel, session_key=msg.session_key)
            if self.compaction is not None else None
        )
        if checkpoint is not None and checkpoint.source_from_seq >= user_seq:
            return commands_mod.undo_checkpoint_rejected(
                checkpoint.source_from_seq)
        deleted = store.delete_last_turn(msg.channel,
                                         chat_id=str(msg.chat_id or ""))
        if deleted is None:
            return commands_mod.UNDO_EMPTY
        # 内存会话驱逐（不走 on_session_evicted——整理计数保留无碍；
        # 时间锚基准同 pop，下条消息从事件库重恢复基准——被删事件不在
        # 基准内，night32-time-anchor）
        self._history.pop(msg.session_key, None)
        self._seqs.pop(msg.session_key, None)
        self._last_user_append.pop(msg.session_key, None)
        self._clear_context_state(msg.session_key)
        if self.compaction is not None:
            self.compaction.on_evict(msg.session_key)
        logger.info("undo channel=%s deleted_seqs=%s（记忆未回滚）",
                    msg.channel, deleted)
        return commands_mod.undo_ok_text()

    def _lru_touch(self, session_key: str) -> None:
        """会话 LRU 访问续期：已存在的 key 移到末尾（平行字典统一）。"""
        for d in (self._history, self._seqs, self._last_user_append):
            if session_key in d:
                d[session_key] = d.pop(session_key)

    async def _lru_enforce(self, session_key: str) -> None:
        """会话 LRU 插入超限淘汰：新会话插入后超过统一上限时，淘汰最旧
        session_key 在平行字典中的条目；插件 per-session 状态（如整理
        计数/最近轮次）经 on_session_evicted 钩子联动清理（night12）。
        被淘汰会话下次消息自然走 _restore_history 从事件库重建，
        语义无损（时间锚基准同面恢复，night32-time-anchor）。"""
        while len(self._history) > _MAX_TRACKED_SESSIONS:
            oldest = next(iter(self._history))
            for d in (self._history, self._seqs, self._last_user_append):
                d.pop(oldest, None)
            self._clear_context_state(oldest)
            await self._plugins.dispatch_on_session_evicted(oldest)

    def _clear_context_state(self, session_key: str) -> None:
        if self._dehydrator is not None:
            self._dehydrator.on_evict(session_key)
            channel, _, chat_id = session_key.partition(":")
            self._tool_artifacts.clear_scope((channel, chat_id))

    def _restore_history(
        self, channel: str, session_key: str | None = None, *, remember_time: bool = True,
    ) -> "tuple[list[dict], list[int | None]]":
        """恢复 (history, 平行 seqs)。checkpoint 恢复语义（已摘要事件
        截断 + 摘要前置消息前缀）经 on_restore 分发给特权插件处理
        （night12）；无插件时本方法即纯 load+build。
        时间锚基准恢复（night32-time-anchor）：session_key 非空时从
        恢复事件中取最后一条 user 事件的 created_at（load_history 读
        路径顺手带回）写 _last_user_append——重启/驱逐后下一条消息的
        锚判定不丢基准；损坏时刻与缺失一律跳过（fail-open）。

        目标过滤（§3.2）：恢复读端按 channel+chat_id 先过滤再限量——
        事件行 chat_id 与目标精确匹配（load_history SQL 内完成）；
        归属未知的旧行（chat_id 为 NULL）只在目标为空串时可见，不进
        具体目标的会话（回填走 tools/backfill_event_targets.py 显式
        归属映射）。assistant 事件只回放 delivery_status=delivered 的
        行——final expression 以 pending 落库、失败终态（delivery_
        failed/generation_failed）永不冒充「用户看到过的消息」。user
        事件默认回放；启用会话隔离时跳过旧 programmatic 任务书与紧邻的任务回复。"""
        if self.session_store is None:
            return [], []
        chat_id = ""
        if session_key and session_key.startswith(str(channel) + ":"):
            chat_id = session_key[len(channel) + 1:]
        events = self.session_store.load_history(channel, chat_id=chat_id)
        kept = []
        for i, e in enumerate(events):
            if self._conversation_isolation_enabled:
                if e.role == "user" and e.event_kind == "programmatic_task":
                    continue
                # Pair against the raw stream so an intervening share breaks adjacency.
                if (e.role == "assistant" and e.event_kind in (None, "assistant", "task_output")
                        and i > 0 and events[i - 1].role == "user"
                        and events[i - 1].event_kind == "programmatic_task"):
                    continue
            if e.role == "user":
                kept.append(e)
                continue
            if e.role != "assistant" or e.delivery_status != "delivered":
                continue
            kept.append(e)
        history = [
            {"role": e.role, "content": e.text} for e in kept
        ]
        seqs: list[int | None] = [e.seq for e in kept]
        if session_key is not None and remember_time:
            for event in reversed(kept):
                if event.role != "user" or not event.created_at:
                    continue
                try:
                    ts = datetime.fromisoformat(event.created_at).timestamp()
                except (TypeError, ValueError):
                    logger.warning(
                        "时间锚基准恢复跳过损坏 created_at: %r",
                        event.created_at)
                    break
                self._last_user_append[session_key] = ts
                break
        return history, seqs

    def _time_anchor_prefix(
        self, session_key: str, channel: str, now: float | None = None,
    ) -> str:
        """night32-time-anchor：本条 user 消息应携带的时间锚前缀。

        基准 = 本会话上一次 user append 的 wall-clock（内存无基准时已
        由 _restore_history 从 events created_at 恢复）。跨日首条 →
        「[今天 YYYY-MM-DD]」（信息覆盖：跨日不再注间隔）；同日距上条
        ≥ gap 阈值 → 「[距上条消息 N 小时 M 分]」（不足 1 小时只注
        M 分）；无基准或未达阈值 → 空串（零标记）。gap_minutes=0 =
        禁用间隔标记只留日期锚。"""
        if now is None:
            now = time.time()
        baseline = self._last_user_append.get(session_key)
        if baseline is None:
            return ""
        now_dt = datetime.fromtimestamp(now)
        base_dt = datetime.fromtimestamp(baseline)
        if now_dt.date() != base_dt.date():
            return f"[今天 {now_dt:%Y-%m-%d}]\n"
        if self._history_gap_marker_minutes <= 0:
            return ""
        elapsed_s = now - baseline
        if elapsed_s < self._history_gap_marker_minutes * 60:
            return ""
        total_minutes = int(elapsed_s // 60)
        hours, minutes = divmod(total_minutes, 60)
        if hours > 0:
            return f"[距上条消息 {hours} 小时 {minutes} 分]\n"
        return f"[距上条消息 {minutes} 分]\n"

    @staticmethod
    def _pad_seqs(seqs: list[int | None], history: list[dict]) -> None:
        """seqs 与 history 对齐：新增条目先记 None，事件 seq 由调用方回填。"""
        seqs.extend([None] * (len(history) - len(seqs)))

    # _compaction_summarizer 已随迁 CompactionPlugin._summarizer（night12）。

    def _log_event(self, channel: str, role: str, text: str,
                   delivery_status: str = "received", chat_id: str = "",
                   event_kind: str | None = None,
                   expression_id: str | None = None,
                   share_source: dict | None = None) -> OutboundMessage | None:
        if self.session_store is None:
            return None
        return self.session_store.append_event(OutboundMessage(
            channel=channel, role=role, text=text, delivery_status=delivery_status,
            chat_id=str(chat_id or ""),
        ), event_kind=event_kind, expression_id=expression_id,
            share_source=share_source)

    def _interrupt_hit(self, session_key: str | None) -> bool:
        """消费该会话的中断请求（interrupt 未装配或会话未知时恒 False）。"""
        if self.interrupt is None or not session_key:
            return False
        return self.interrupt.consume(session_key)

    async def _chat_with_fallback(self, history: list[dict], system,
                                  chat_kwargs: dict, tools=None):
        """provider 调用 + fallback（night11 r11-empty-retry-fallback）。

        主模型调用失败（provider 瞬态重试耗尽后的异常）且配置了
        fallback_model 时，以 fallback 模型重调一次；再失败才上抛原始
        异常链（raise ... from）。未配置 fallback 时异常照旧上抛。
        tools=None 时用注册表全量 schema；programmatic 回合传过滤后
        的子集（night13 防套娃围栏），主/备两次调用同集。"""
        # 发送前终闸（night11 r11-history-hygiene）：每次 provider 调用
        # 前就地清洗历史——无论脏消息从哪条路径进来，出口前必然合法。
        # 2026-09-29 400 热修：终闸第二层 _repair_tool_pairing 出站副
        # 本修复 tool 配对（compaction 切点等路径产生的孤儿 tool 消息
        # 不再到达 provider——内存脏消息无害，每次请求都重修）。
        _sanitize_history(history)
        messages = _repair_tool_pairing(history)
        if tools is None:
            tools = self.tools.get_schemas()
        try:
            return await self.provider.chat(
                messages=messages,
                tools=tools,
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                **chat_kwargs,
            )
        except Exception as primary_exc:
            if not self._fallback_model:
                raise
            fallback_provider, fallback_model = self._resolve_fallback_provider()
            logger.warning(
                f"主模型 {self.model} 调用失败，改用 fallback 模型 "
                f"{fallback_model} 重试: {primary_exc}")
            try:
                return await fallback_provider.chat(
                    messages=messages,
                    tools=tools,
                    model=fallback_model,
                    max_tokens=self.max_tokens,
                    system=system,
                    **chat_kwargs,
                )
            except Exception as fallback_exc:
                # 再失败才上抛：保留原始异常链（__cause__=主模型异常）
                raise fallback_exc from primary_exc

    def _resolve_fallback_provider(self):
        """fallback 调用目标：fallback_base_url 非空时构造独立 provider
        （与主模型共用 api_key，自主 provider 的 client 提取），空则直接
        沿用主 provider 只换模型名。独立 provider 构造一次后缓存。"""
        if not self._fallback_base_url:
            return self.provider, self._fallback_model
        if self._fallback_provider_obj is None:
            client = getattr(self.provider, "_client", None)
            api_key = getattr(client, "api_key", "") if client is not None else ""
            self._fallback_provider_obj = LLMProvider(
                api_key=api_key, base_url=self._fallback_base_url,
            )
        return self._fallback_provider_obj, self._fallback_model

    def _project_history(self, turn: TurnHandle, active_start: int, *,
                         request_overhead: int = 0, input_limit: int | None = None,
                         persist: bool = True) -> list[dict]:
        scope = turn.channel, str(turn.msg.chat_id or "")
        store = self.session_store
        resolve_event_ids = None
        if store is not None and all(scope):
            resolve_event_ids = lambda seqs: store.resolve_event_ids_by_seqs(*scope, seqs)
        return self._dehydrator.project(
            turn.history, session_key=turn.session_key, active_start=active_start,
            seqs=turn.seqs, resolve_event_ids=resolve_event_ids,
            request_overhead=request_overhead, input_limit=input_limit,
            persist=persist and not turn.isolated,
        )

    def _tool_result_for_history(self, name: str, arguments: dict, result: str) -> str:
        if (self._tool_artifacts is None or not isinstance(result, str)
                or name == ReadToolArtifactTool.name
                or (name == "recall_history" and arguments.get("event_id") is not None)
                or estimate_tokens(result) <= self._dehydrator.config.tool_inline_max_tokens):
            return result
        artifact_id = self._tool_artifacts.put(current_turn_scope(), result)
        if artifact_id is None:
            return result
        return json.dumps({
            "artifact_id": artifact_id, "total_chars": len(result),
            "head": result[:900], "tail": result[-300:],
            "note": f"完整输出请用 read_tool_artifact(artifact_id={artifact_id!r}, offset=0, limit=3000) 分页读取",
        }, ensure_ascii=False)

    async def _run_agent_loop(
        self,
        history: list[dict],
        ctx: dict | None = None,
        on_delta=None,
        session_key: str | None = None,
        programmatic: bool = False,
        on_thinking=None,
        turn: TurnHandle | None = None,
        active_message: dict | None = None,
    ) -> str:
        """迭代调用 LLM，直到无工具调用或达到上限。

        opt9-stop：interrupt 在场时，每轮 provider 调用前与每次工具执行
        后检查 consume(session_key)——命中则立即跳出，返回已累积正文
        （可为空）拼「（已中断）」；记忆 commit/落库由 _process 照常
        记录 partial。

        night13 sched13-soft 防套娃围栏：programmatic 回合（调度器注入
        的 soft 播报）确定性剔除 _SOFT_DISABLED_TOOLS 工具 schema——
        不靠模型自觉，调度回合不可能再调度/推送，杜绝自我套娃。
        """
        ctx = ctx or {}
        # system prompt 由组装块按 priority 渲染；未装配块时退回 provider 默认
        system = None
        local_text = ""
        if self.prompts is not None:
            if self._context_projection_enabled:
                system, local_text = self.prompts.render_request(ctx)
            else:
                system = self.prompts.render_system(ctx)
        # 工具 schema：普通回合全量；programmatic 回合确定性剔除被剔名单
        tool_schemas = self.tools.get_schemas()
        if programmatic:
            tool_schemas = [
                s for s in tool_schemas
                if s["function"]["name"] not in _SOFT_DISABLED_TOOLS
            ]
        # Pin the request prefix once, including the local-context insertion.
        # Tool continuations only extend the active suffix.
        prefix = None
        input_limit = None
        if self._dehydrator is not None or self._context_projection_enabled:
            if active_message is None:
                active_message = next((m for m in reversed(history) if m.get("role") == "user"), None)
            active_start = next(
                (i for i, m in enumerate(history) if m is active_message), len(history))
            local = ([{"role": "user", "content": "[本轮上下文资料]\n" + local_text}]
                     if local_text else [])
            projected = history
            if self._dehydrator is not None and turn is not None:
                window = (self.compaction.config.context_window_tokens if self.compaction is not None
                          else self._pressure_window_tokens)
                input_limit = window - self.max_tokens
                # 第一层防线：回合前为本轮多步工具循环预留跑道，避免起手贴顶
                turn_tool_reserve = (
                    min(6000, max(0, input_limit // 4))
                    if (self._pressure_enabled and tool_schemas and input_limit >= 12000)
                    else 0
                )
                projected = self._project_history(
                    turn, active_start, request_overhead=estimate_wire_tokens(
                        local, system=system, tools=tool_schemas) + turn_tool_reserve,
                    input_limit=input_limit,
                )
            prefix = projected[:active_start] + local

        folded_turn_tools: dict[int, str] = {}

        def _apply_turn_folds(msgs: list[dict]) -> list[dict]:
            if not folded_turn_tools:
                return [dict(m) for m in msgs]
            out: list[dict] = []
            for m in msgs:
                folded = folded_turn_tools.get(id(m))
                out.append(dict(m, content=folded) if folded is not None else dict(m))
            return out

        def request_messages() -> list[dict]:
            if prefix is None:
                # Isolated history shares message dictionaries with the source.
                if folded_turn_tools:
                    return _apply_turn_folds(history)
                return [dict(m) for m in history] if turn is not None and turn.isolated else history
            start = next((i for i, m in enumerate(history) if m is active_message), len(history))
            return [dict(m) for m in prefix] + _apply_turn_folds(history[start:])
        # 关键约束：仅当 provider 声明流式能力时才传 on_delta kwarg——
        # 非流式 provider（含既有全部 FakeProvider）不收到新参数，零改动
        chat_kwargs: dict = {}
        if on_delta is not None and getattr(self.provider, "streams_deltas", False):
            chat_kwargs["on_delta"] = on_delta
        # 思考回调/请求开关（night15-cot）：仅在思考两键任一开启且
        # provider 声明流式能力时传入——默认关态 provider 调用参数零
        # 新增（既有全部假 provider 不收到新 kwarg，逐字节零回归）
        if (
            on_thinking is not None
            and (self._thinking_enabled or self._show_thinking)
            and getattr(self.provider, "streams_deltas", False)
        ):
            chat_kwargs["on_thinking"] = on_thinking
            if self._thinking_enabled:
                chat_kwargs["thinking_enabled"] = True
        accumulated = ""
        broke = False
        # 工具执行后按当前有效上下文估算压力。超阈值时，下一步追加
        # 收尾指令并移除工具 schema。长对话压缩在 turn 前独立判断。
        under_pressure = False
        pressure_threshold = int(
            self._pressure_window_tokens * self._pressure_ratio)
        if input_limit is not None:
            pressure_threshold = min(pressure_threshold, input_limit)
        # 工具环路熔断（night15 loopguard）：回合内私有计数，键=
        # (tool_name, 规范化参数 json)；同键第 3 次调用不再执行，直接
        # 以 role=tool 错误串返回。跨回合不累计（局部变量，回合结束即
        # 弃），programmatic 回合同样生效；不改变 max_iterations 语义。
        tool_call_counts: dict = {}
        def _decompress_midturn(
            eff_sys: str | None, eff_t: list[dict], latest_exchange_len: int,
        ) -> int:
            """第二层防线：回合中撞门槛时先回收可释放空间，再决定是否强制收尾。
            2a. 折叠本轮更早迭代已消费的 role=tool 大输出（保留刚执行完的最新一轮）；
            2b. 二次收缩并按旧回合裁剪 prefix（仅作用于本轮请求视图，不改持久历史）。
            """
            nonlocal prefix
            tokens = estimate_wire_tokens(request_messages(), system=eff_sys, tools=eff_t)
            if tokens <= pressure_threshold:
                return tokens

            # 2a. 折叠本轮更早轮次已消费的工具输出
            start = (
                next((i for i, m in enumerate(history) if m is active_message), len(history))
                if active_message is not None else 0
            )
            consumed_end = max(start, len(history) - latest_exchange_len)
            folded_any = False
            for m in history[start:consumed_end]:
                if m.get("role") != "tool" or id(m) in folded_turn_tools:
                    continue
                body = m.get("content")
                if not isinstance(body, str) or len(body) <= 200:
                    continue
                folded = fold_consumed_tool_output(body)
                if len(folded) < len(body):
                    folded_turn_tools[id(m)] = folded
                    folded_any = True
            if folded_any:
                tokens = estimate_wire_tokens(request_messages(), system=eff_sys, tools=eff_t)
                if tokens <= pressure_threshold:
                    logger.info(
                        "context_pressure: 回合内折叠已消费工具输出后恢复 tokens=%s <= threshold=%s",
                        tokens, pressure_threshold,
                    )
                    return tokens

            # 2b. 二次紧缩 prefix（先非持久重投影，再按旧回合逐轮裁剪非摘要前缀）
            if prefix is not None:
                local_count = 1 if local_text else 0
                hist_prefix = prefix[:-local_count] if local_count else list(prefix)
                local_tail = prefix[-local_count:] if local_count else []
                if self._dehydrator is not None and turn is not None:
                    active_now = _apply_turn_folds(history[start:])
                    tight_overhead = estimate_wire_tokens(
                        [*local_tail, *active_now], system=eff_sys, tools=eff_t,
                    )
                    reprojected = self._project_history(
                        turn, active_start, request_overhead=tight_overhead,
                        input_limit=pressure_threshold, persist=False,
                    )
                    hist_prefix = reprojected[:active_start]
                    prefix = hist_prefix + local_tail
                    tokens = estimate_wire_tokens(request_messages(), system=eff_sys, tools=eff_t)
                    if tokens <= pressure_threshold:
                        logger.info(
                            "context_pressure: 回合内二次脱水前缀后恢复 tokens=%s <= threshold=%s",
                            tokens, pressure_threshold,
                        )
                        return tokens
                # 保留首条摘要（若有），从最旧的非摘要前缀开始逐条/逐轮裁剪
                keep_head = (
                    1 if hist_prefix and hist_prefix[0].get("role") == "user"
                    and isinstance(hist_prefix[0].get("content"), str)
                    and hist_prefix[0]["content"].startswith("[对话摘要]\n")
                    else 0
                )
                head = hist_prefix[:keep_head]
                body_prefix = hist_prefix[keep_head:]
                while body_prefix and tokens > pressure_threshold:
                    # 找下一条 user 消息作为下一回合起点，整回合丢弃以保持配对完整
                    next_user = next(
                        (idx for idx in range(1, len(body_prefix))
                         if body_prefix[idx].get("role") == "user"),
                        len(body_prefix),
                    )
                    body_prefix = body_prefix[next_user:]
                    prefix = head + body_prefix + local_tail
                    tokens = estimate_wire_tokens(request_messages(), system=eff_sys, tools=eff_t)
                if tokens <= pressure_threshold:
                    logger.info(
                        "context_pressure: 回合内裁剪旧历史前缀后恢复 tokens=%s <= threshold=%s",
                        tokens, pressure_threshold,
                    )
            return tokens

        for _ in range(self.max_iterations):
            if self._interrupt_hit(session_key):
                broke = True
                break
            eff_system = system
            eff_tools = tool_schemas
            iter_chat_kwargs = dict(chat_kwargs)
            if under_pressure:
                eff_system = (
                    f"{system}\n\n{_PRESSURE_WRAPUP_PROMPT}"
                    if system else _PRESSURE_WRAPUP_PROMPT
                )
                # 第三层防线：支持 tool_choice 时保留 tools schema 并传 tool_choice="none"，
                # 避免历史含 tool_calls 但 schema 消失导致 DeepSeek 吐 DSML 乱码
                if getattr(self.provider, "supports_tool_choice", False) and tool_schemas:
                    eff_tools = tool_schemas
                    iter_chat_kwargs["tool_choice"] = "none"
                else:
                    eff_tools = []  # 兼容不支持 tool_choice 的离线假 provider
            response = await self._chat_with_fallback(
                request_messages(), eff_system, iter_chat_kwargs, tools=eff_tools)
            if (
                not response.tool_calls
                and not _nonempty_content(response.content)
            ):
                # 空回复主动重试（night11 r11-empty-retry-fallback）：
                # 追加修复 user 消息后同迭代内重试恰好一次（不消耗
                # max_iterations）；重试仍空则走下方「（无响应）」占位
                # 归一化——96e12a0 语义保持，历史里不得出现 None。
                logger.warning("空回复（无 content 无 tool_calls），追加修复提示重试一次")
                history.append({
                    "role": "user", "content": _EMPTY_REPLY_REPAIR_PROMPT,
                })
                response = await self._chat_with_fallback(
                    request_messages(), eff_system, iter_chat_kwargs, tools=eff_tools)
            elif not response.tool_calls and has_protocol_tool_leak(response.content):
                # 协议泄漏闸门：拦截原始 DSML 工具调用文本，不入历史、不流式推渠道，
                # 显式禁工具重试纯文本收尾一次
                logger.warning("检测到原始工具调用协议标记泄漏（DSML），拦截并重试纯文本收尾")
                repair_kwargs = {
                    k: v for k, v in iter_chat_kwargs.items() if k != "on_delta"
                }
                if getattr(self.provider, "supports_tool_choice", False) and tool_schemas:
                    repair_tools = tool_schemas
                    repair_kwargs["tool_choice"] = "none"
                else:
                    repair_tools = []
                repair_messages = [
                    *request_messages(),
                    {"role": "user", "content": _DSML_REPAIR_PROMPT},
                ]
                response = await self._chat_with_fallback(
                    repair_messages, eff_system, repair_kwargs, tools=repair_tools)

            if response.tool_calls and not under_pressure:
                # assistant 消息（含 tool_calls 字段）
                accumulated += response.content or ""
                if (
                    response.content
                    and on_delta is not None
                    and turn is not None
                    and getattr(self.provider, "streams_deltas", False)
                ):
                    # 本轮最终走工具分支而非终局正文，通知流式渠道清空未刷出的中间文本缓冲
                    await self.bus.publish_delta(turn.channel, "", kind="reset")
                tool_exchange = [{
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in response.tool_calls
                    ],
                }]
                # A share receipt can update history while a tool is running.
                # Publish the call and its results together to keep them adjacent.
                try:
                    for tc in response.tool_calls:
                        logger.info(f"调用工具: {tc.name}  参数: {tc.arguments}")
                        sig_key = (tc.name, json.dumps(tc.arguments, sort_keys=True))
                        seen = tool_call_counts.get(sig_key, 0) + 1
                        tool_call_counts[sig_key] = seen
                        if seen >= 3:
                            result = f"tool_loop_guard: 同参数重复调用已熔断（{tc.name} 第 {seen} 次）"
                        elif (programmatic and tc.name == "inbox"
                              and str(tc.arguments.get("action", "")).strip().lower() == "settle"):
                            result = "主动任务只能读取信箱。请输出正文，简报由送达回执结算。"
                        else:
                            call_ctx = ToolCallContext(
                                name=tc.name, arguments=tc.arguments, tool_call_id=tc.id,
                                session_key=session_key or "",
                                channel=turn.channel if turn is not None else "",
                                programmatic=programmatic, turn=turn,
                            )
                            await self._plugins.dispatch_before_tool_call(call_ctx)
                            if call_ctx.blocked_result is not None:
                                result = call_ctx.blocked_result
                            else:
                                result = await self.tools.execute(call_ctx.name, call_ctx.arguments)
                                result = self._tool_result_for_history(
                                    call_ctx.name, call_ctx.arguments, result)
                            call_ctx.result = result
                            await self._plugins.dispatch_after_tool_call(call_ctx)
                            result = call_ctx.result if call_ctx.result is not None else result
                        tool_exchange.append(
                            {"role": "tool", "tool_call_id": tc.id, "content": result})
                        if self._interrupt_hit(session_key):
                            return accumulated + INTERRUPT_MARK
                finally:
                    history.extend(tool_exchange)
                # 每步后压力估算（night25-context-pressure）：仅在本步
                # 工具执行完毕后判定；开态才估算（关态路径零新增调用）
                if self._pressure_enabled:
                    if self._dehydrator is not None:
                        pressure_tokens = _decompress_midturn(
                            eff_system, eff_tools, len(tool_exchange),
                        )
                    else:
                        pressure_tokens = estimate_messages_tokens(history)
                    if pressure_tokens > pressure_threshold:
                        under_pressure = True
                        logger.info(
                            "context_pressure: tokens=%s threshold=%s"
                            " → 转入收尾轮（不再发起新工具调用）",
                            pressure_tokens, pressure_threshold,
                        )
            else:
                # 压力收尾轮（或正常无工具轮）：压力模式下 provider 仍
                # 返回 tool_calls 也一律不再执行（确定性围栏），取其文
                # 本（空或协议泄漏则占位）收尾
                # 空回复归一化：与发送前终闸互为冗余（追加点单点清洗 +
                # 出口终闸，冗余是确定性防线的一部分）
                content = (
                    response.content
                    if (_nonempty_content(response.content)
                        and not has_protocol_tool_leak(response.content))
                    else _EMPTY_REPLY_PLACEHOLDER
                )
                is_digest = (
                    programmatic and turn is not None
                    and (turn.msg.metadata or {}).get("source_kind") == SCHEDULER_DIGEST
                )
                if not is_digest or not _is_failed_generation(content):
                    history.append({"role": "assistant", "content": content})
                return content

        if broke:
            return accumulated + INTERRUPT_MARK
        return "（已达到最大迭代次数）"
