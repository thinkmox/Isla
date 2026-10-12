from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING

from agent.commands import match_command
from agent.expression_delivery import STATUS_GENERATION_FAILED
from bus.events import InboundMessage
from bus.queue import MessageBus
from agent.interrupt import INTERRUPT_MARK
from agent.outbound import OutboundMessage
from agent.plugins.base import PluginContext, TurnHandle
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
from agent.compaction import estimate_messages_tokens
from agent.multimodal import build_user_content
from agent.prompting import PromptAssembler
from agent.provider import LLMProvider
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry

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


def _expression_passthrough(metadata: dict | None) -> dict:
    """从 programmatic 入站 metadata 提取表达溯源键（缺省/空值不透传）。"""
    src = metadata or {}
    return {k: src[k] for k in _EXPRESSION_META_KEYS
            if src.get(k) not in (None, "")}


def _is_failed_generation(reply: str) -> bool:
    """表达生成失败判定（P1：provider 异常、空回复、中断截断、迭代
    耗尽——这些正文不是真实表达，不得进入投递结算）。"""
    text = str(reply or "").strip()
    if text in _FAILED_GENERATION_TEXTS:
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
        self._history: dict[str, list[dict]] = {}  # session_key → OpenAI messages
        # 与 _history 平行的事件 seq（None=非事件条目：摘要前置消息、工具消息）
        self._seqs: dict[str, list[int | None]] = {}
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
            self.register_plugin(CompactionPlugin(compaction))
        if memory is not None:
            self._memory_plugin = MemoryPlugin(memory)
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
                    # final expression 生成失败（空稿/占位形态）返回空
                    # 文本零溯源载体——不发布（渠道不收空消息；回执已
                    # 按 generation_failed 落账）
                    if response.text.strip() or response.metadata:
                        await self.bus.publish_outbound(response)
                except Exception as e:
                    logger.error(f"处理消息出错: {e}", exc_info=True)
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
        self._plugins.terminate_all()  # 逆序幂等
        logger.info("AgentLoop 停止")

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
                    await self.bus.emit_delivery_receipt(
                        expr_id, STATUS_GENERATION_FAILED)
                except Exception as e:
                    logger.warning("投递回执（generation_failed）广播失败: %s", e)
            raise

    # ── 私有方法 ──────────────────────────────────────────────────

    async def _process(self, msg: InboundMessage, on_delta=None) -> OutboundMessage:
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
        history = self._history.get(msg.session_key)
        if history is None:
            # 新会话：从事件存储恢复历史，重启后会话仍在
            history, seqs = self._restore_history(
                msg.channel, session_key=msg.session_key)
            self._history[msg.session_key] = history
            self._seqs[msg.session_key] = seqs
            await self._lru_enforce(msg.session_key)
            # 插件恢复钩子（night12）：checkpoint 前缀插入位置。与现行
            # _restore_history 语义一致：无事件存储时不重建、不分发。
            if self.session_store is not None:
                await self._plugins.dispatch_on_restore(
                    msg.channel, history, seqs)
        else:
            # 已跟踪会话：LRU 访问续期（移末尾）
            self._lru_touch(msg.session_key)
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
        if self._history_time_markers_enabled and _nonempty_content(msg.content):
            anchor = self._time_anchor_prefix(msg.session_key, msg.channel, now)
            if anchor:
                msg = replace(msg, content=anchor + msg.content)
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
        history.append({"role": "user", "content": user_content})
        stored_user = self._log_event(msg.channel, "user", user_event_text)
        self._pad_seqs(msg.session_key, history)
        if stored_user is not None:
            self._seqs[msg.session_key][-1] = stored_user.seq

        # 插件回合分发点（night12）：transform_history（特权改写，compaction
        # 压缩门位置）→ before_turn（recall/档案预取注入 ctx 位置）。注册表
        # 空时全部 no-op。
        self._ensure_plugins_initialized()
        ctx: dict = {"channel": msg.channel}
        turn = TurnHandle(
            msg=msg, session_key=msg.session_key, channel=msg.channel,
            history=history, seqs=self._seqs.get(msg.session_key), ctx=ctx,
        )
        await self._plugins.dispatch_transform_history(turn)
        await self._plugins.dispatch_before_turn(turn)

        # 压缩门已迁 CompactionPlugin.transform_history（night12 特权钩子，
        # 就地改写 history/seqs）。

        # 记忆召回已迁 MemoryPlugin.before_turn（night12）。

        # 流式分片路由：传入 on_delta 时只用传入者（web 直推，不走 bus）；
        # 否则 provider 具备流式能力时经 bus delta 通道分发（供
        # telegram/qqbot 订阅消费）。非流式 provider 一律不产生回调。
        if on_delta is None and getattr(self.provider, "streams_deltas", False):
            async def sink(delta: str) -> None:
                await self.bus.publish_delta(msg.channel, delta)
            on_delta = sink

        # night13 sched13-soft：调度器注入的 programmatic 回合——防套娃
        # 剔除工具 schema，回复定向目标会话
        programmatic = bool((msg.metadata or {}).get("programmatic"))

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
        )
        # P1 投递语义：programmatic 回合携带表达溯源键时透传出站（渠道
        # 分发按它产生统一回执）；provider 空回复/占位/中断截断/迭代耗
        # 尽=生成失败——回执 generation_failed（表达不结算、无推送计
        # 数），且出站不携带溯源键（不产生 delivered 回执）
        expr_meta: dict = {}
        if programmatic:
            expr_meta = _expression_passthrough(msg.metadata)
            if expr_meta.get("expression_id") and _is_failed_generation(reply):
                try:
                    await self.bus.emit_delivery_receipt(
                        expr_meta["expression_id"], STATUS_GENERATION_FAILED)
                except Exception as e:
                    logger.warning("投递回执（generation_failed）广播失败: %s", e)
                expr_meta = {}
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
        self._pad_seqs(msg.session_key, history)
        stored = self._log_event(msg.channel, "assistant", reply, delivery_status="delivered")
        if stored is not None:
            self._seqs[msg.session_key][-1] = stored.seq

        # 插件回合收尾分发（night12）：turn.reply 已填（commit/计数触发
        # 位置）。注册表空时 no-op。
        turn.reply = reply
        await self._plugins.dispatch_after_turn(turn)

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
        件照常落会话库（渠道回放一致：用户看到过这条），user 侧零落
        库零入史。"""

        meta = msg.metadata or {}
        expr_meta = _expression_passthrough(meta)
        text = str(msg.content or "").strip()
        if not text or _is_failed_generation(text):
            expr_id = expr_meta.get("expression_id")
            if expr_id:
                try:
                    await self.bus.emit_delivery_receipt(
                        expr_id, STATUS_GENERATION_FAILED)
                except Exception as e:
                    logger.warning("投递回执（generation_failed）广播失败: %s", e)
            logger.error("final expression 空稿/失败形态（不投递，"
                         "expression_id=%s）", expr_id or "")
            return OutboundMessage(
                channel=msg.channel, role="assistant", text="",
                chat_id=msg.chat_id, metadata=None)
        stored = self._log_event(msg.channel, "assistant", text,
                                 delivery_status="delivered")
        return OutboundMessage(
            channel=msg.channel, role="assistant", text=text,
            seq=stored.seq if stored is not None else None,
            delivery_status="delivered",
            chat_id=msg.chat_id,
            metadata=expr_meta or None,
        )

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
            msg.channel, "assistant", reply, delivery_status="delivered")
        return OutboundMessage(
            channel=msg.channel, role="assistant", text=reply,
            seq=stored.seq if stored is not None else None,
            delivery_status="delivered",
        )

    def _undo_reply(self, msg: InboundMessage) -> str:
        """/undo：checkpoint 越界预检 → 删末轮事件 → 驱逐内存会话
        （下次消息从事件库重建，后续消息不重放被删轮）。toy 降级：
        记忆不回滚（回执如实声明）。"""
        from agent import commands as commands_mod
        store = self.session_store
        if store is None:
            return commands_mod.UNDO_STORE_MISSING
        events = store.load_history(msg.channel, limit=2)
        if (len(events) < 2 or events[-1].role != "assistant"
                or events[-2].role != "user"):
            return commands_mod.UNDO_EMPTY
        user_seq = events[-2].seq or 0
        # checkpoint 越界拒绝（fail-loud）：source_from_seq 是被摘要
        # 事件的 seq 精确上界（恢复重放 seq > source_from_seq）——
        # 末轮 user 事件已进摘要即拒绝，杜绝"删了事件、摘要仍引用"。
        checkpoint = (
            self.compaction.latest(msg.channel)
            if self.compaction is not None else None
        )
        if checkpoint is not None and checkpoint.source_from_seq >= user_seq:
            return commands_mod.undo_checkpoint_rejected(
                checkpoint.source_from_seq)
        deleted = store.delete_last_turn(msg.channel)
        if deleted is None:
            return commands_mod.UNDO_EMPTY
        # 内存会话驱逐（不走 on_session_evicted——整理计数保留无碍；
        # 时间锚基准同 pop，下条消息从事件库重恢复基准——被删事件不在
        # 基准内，night32-time-anchor）
        self._history.pop(msg.session_key, None)
        self._seqs.pop(msg.session_key, None)
        self._last_user_append.pop(msg.session_key, None)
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
            await self._plugins.dispatch_on_session_evicted(oldest)

    def _restore_history(
        self, channel: str, session_key: str | None = None,
    ) -> "tuple[list[dict], list[int | None]]":
        """恢复 (history, 平行 seqs)。checkpoint 恢复语义（已摘要事件
        截断 + 摘要前置消息前缀）经 on_restore 分发给特权插件处理
        （night12）；无插件时本方法即纯 load+build。
        时间锚基准恢复（night32-time-anchor）：session_key 非空时从
        恢复事件中取最后一条 user 事件的 created_at（load_history 读
        路径顺手带回）写 _last_user_append——重启/驱逐后下一条消息的
        锚判定不丢基准；损坏时刻与缺失一律跳过（fail-open）。"""
        if self.session_store is None:
            return [], []
        events = self.session_store.load_history(channel)
        kept = [e for e in events if e.role in ("user", "assistant")]
        history = [
            {"role": e.role, "content": e.text} for e in kept
        ]
        seqs: list[int | None] = [e.seq for e in kept]
        if session_key is not None:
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

    def _pad_seqs(self, session_key: str, history: list[dict]) -> None:
        """seqs 与 history 对齐：新增条目先记 None，事件 seq 由调用方回填。"""
        seqs = self._seqs.setdefault(session_key, [])
        while len(seqs) < len(history):
            seqs.append(None)

    # _compaction_summarizer 已随迁 CompactionPlugin._summarizer（night12）。

    def _log_event(self, channel: str, role: str, text: str,
                   delivery_status: str = "received") -> OutboundMessage | None:
        if self.session_store is None:
            return None
        return self.session_store.append_event(OutboundMessage(
            channel=channel, role=role, text=text, delivery_status=delivery_status,
        ))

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

    async def _run_agent_loop(
        self,
        history: list[dict],
        ctx: dict | None = None,
        on_delta=None,
        session_key: str | None = None,
        programmatic: bool = False,
        on_thinking=None,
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
        system = self.prompts.render_system(ctx) if self.prompts is not None else None
        # 工具 schema：普通回合全量；programmatic 回合确定性剔除被剔名单
        tool_schemas = self.tools.get_schemas()
        if programmatic:
            tool_schemas = [
                s for s in tool_schemas
                if s["function"]["name"] not in _SOFT_DISABLED_TOOLS
            ]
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
        # 上下文压力收尾门（night25-context-pressure）：每步工具执行后
        # 估算上下文 tokens（复用 compaction 的 estimate_messages_tokens
        # ——同源函数，不另造估算器），超阈值（window × ratio，等于不
        # 触发）即置压力标志：下一轮为收尾请求——system 侧追加收尾指
        # 令、不再提供工具 schema（收尾轮发起新工具调用在确定性上不可
        # 能）；收尾轮结果照常走既有出站路径。与压缩门正交：compaction
        # 在 turn 前（transform_history），pressure 在 turn 内步循环。
        under_pressure = False
        pressure_threshold = int(
            self._pressure_window_tokens * self._pressure_ratio)
        # 工具环路熔断（night15 loopguard）：回合内私有计数，键=
        # (tool_name, 规范化参数 json)；同键第 3 次调用不再执行，直接
        # 以 role=tool 错误串返回。跨回合不累计（局部变量，回合结束即
        # 弃），programmatic 回合同样生效；不改变 max_iterations 语义。
        tool_call_counts: dict = {}
        for _ in range(self.max_iterations):
            if self._interrupt_hit(session_key):
                broke = True
                break
            eff_system = system
            eff_tools = tool_schemas
            if under_pressure:
                eff_system = (
                    f"{system}\n\n{_PRESSURE_WRAPUP_PROMPT}"
                    if system else _PRESSURE_WRAPUP_PROMPT
                )
                eff_tools = []  # 收尾轮不再提供工具
            response = await self._chat_with_fallback(
                history, eff_system, chat_kwargs, tools=eff_tools)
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
                    history, eff_system, chat_kwargs, tools=eff_tools)

            if response.tool_calls and not under_pressure:
                # assistant 消息（含 tool_calls 字段）
                accumulated += response.content or ""
                history.append({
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
                })
                # 每个工具结果独立一条 role=tool 消息
                for tc in response.tool_calls:
                    logger.info(f"调用工具: {tc.name}  参数: {tc.arguments}")
                    sig_key = (tc.name, json.dumps(tc.arguments, sort_keys=True))
                    seen = tool_call_counts.get(sig_key, 0) + 1
                    tool_call_counts[sig_key] = seen
                    if seen >= 3:
                        # 熔断：不执行，错误串照常占一次工具结果回合
                        history.append({
                            "role": "tool", "tool_call_id": tc.id,
                            "content": (
                                f"tool_loop_guard: 同参数重复调用已熔断"
                                f"（{tc.name} 第 {seen} 次）"
                            ),
                        })
                        if self._interrupt_hit(session_key):
                            return accumulated + INTERRUPT_MARK
                        continue
                    result = await self.tools.execute(tc.name, tc.arguments)
                    history.append({"role": "tool", "tool_call_id": tc.id, "content": result})
                    if self._interrupt_hit(session_key):
                        return accumulated + INTERRUPT_MARK
                # 每步后压力估算（night25-context-pressure）：仅在本步
                # 工具执行完毕后判定；开态才估算（关态路径零新增调用）
                if self._pressure_enabled:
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
                # 本（空则占位）收尾
                # 空回复归一化：与发送前终闸互为冗余（追加点单点清洗 +
                # 出口终闸，冗余是确定性防线的一部分）
                content = (
                    response.content
                    if _nonempty_content(response.content)
                    else _EMPTY_REPLY_PLACEHOLDER
                )
                history.append({"role": "assistant", "content": content})
                return content

        if broke:
            return accumulated + INTERRUPT_MARK
        return "（已达到最大迭代次数）"
