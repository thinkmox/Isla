from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from typing import TYPE_CHECKING

from bus.events import InboundMessage
from bus.queue import MessageBus
from agent.consolidation import (
    CONSOLIDATION_SYSTEM_PROMPT,
    build_consolidation_prompt,
    parse_consolidation_draft,
)
from agent.interrupt import INTERRUPT_MARK
from agent.outbound import OutboundMessage
from agent.plugins.base import PluginContext, TurnHandle
from agent.plugins.loader import PluginRegistry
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

# embedding 故障熔断常量（opt9-embedder-breaker，修 night2 假设第 21 条）
_MEMORY_BREAKER_FAILURES = 3
_MEMORY_BREAKER_COOLDOWN_S = 300.0

# 空回复主动重试的修复 user 消息（night11 r11-empty-retry-fallback）：
# 响应无 tool_calls 且 content 非非空字符串时追加进 history 重试一次
_EMPTY_REPLY_REPAIR_PROMPT = "你刚才没有给出正式回复或工具调用。请继续：直接回复用户。"

# 空回复占位文本（96e12a0）：assistant 消息必须有 content 或 tool_calls，
# content=None 进历史会成为"毒消息"——该会话后续每轮请求都被 provider
# 以 400 拒绝（2026-09-19 服务器实测）
_EMPTY_REPLY_PLACEHOLDER = "（无响应）"

# 会话 LRU 上限（night11 r11-history-hygiene）：_history/_seqs/
# _turn_counts 三平行字典统一上限，访问移末尾、插入超限淘汰最旧。
# 不加 config 键的理由：纯资源上限非业务语义（被淘汰会话下次消息自然
# 走 _restore_history 从事件库重建，语义无损）。
_MAX_TRACKED_SESSIONS = 128

# 自报警常量（night11 r11-self-alarm）：连续失败达阈值且距上次告警
# ≥ 冷却期才发布（alarm_channel/alarm_chat_id 未配置=永不发布）
_ALARM_AFTER_CONSECUTIVE = 3
_ALARM_COOLDOWN_S = 1800.0


def _monotonic() -> float:
    """单调时钟（模块级函数：测试 monkeypatch 注入）。"""
    return time.monotonic()


def _nonempty_content(content) -> bool:
    """「非空白字符串」判定：空回复重试与归一化共用。"""
    return isinstance(content, str) and bool(content.strip())


def _sanitize_history(history: list[dict]) -> None:
    """发送前终闸（night11 r11-history-hygiene）：就地清洗历史，保证
    出口前必然合法——无论脏消息从哪条路径进来（追加遗漏、存储恢复、
    未来改动）。与追加点归一化（空回复重试耗尽后的占位）互为冗余，
    冗余是确定性防线的一部分。

    规则：assistant 且 content 非非空 str 且无 tool_calls →
    content 置占位文本；user/tool 的 content 非 str → 置空串。
    """
    for m in history:
        role = m.get("role")
        if role == "assistant":
            if not _nonempty_content(m.get("content")) and not m.get("tool_calls"):
                m["content"] = _EMPTY_REPLY_PLACEHOLDER
        elif role in ("user", "tool"):
            if not isinstance(m.get("content"), str):
                m["content"] = ""


class MemoryBreaker:
    """embedding 故障熔断器：连续失败达阈值 → 冷却期内跳过召回/commit，
    冷却过后放行试探（试探失败重新开门，成功清零回关闭态）。clock 可注入
    单调时钟，供离线测试逐值快进。
    """

    def __init__(
        self,
        failures: int = _MEMORY_BREAKER_FAILURES,
        cooldown_s: float = _MEMORY_BREAKER_COOLDOWN_S,
        clock=time.monotonic,
    ) -> None:
        self._threshold = failures
        self._cooldown_s = cooldown_s
        self._clock = clock
        self._failures = 0
        self._open_until = 0.0

    def record_success(self) -> None:
        self._failures = 0
        self._open_until = 0.0

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self._threshold:
            self._open_until = self._clock() + self._cooldown_s

    def allow(self) -> bool:
        """关闭态放行；开门后冷却期内拒绝；冷却已过放行试探。"""
        if self._open_until == 0.0:
            return True
        if self._clock() >= self._open_until:
            return True
        return False


def long_term_memory_text(store) -> str:
    """拼接 MEMORY/SELF 为注入文本（缺文件为空段；两者皆缺返回空串）。

    格式：首行 '# 长期档案' + MEMORY.md 正文；有 SELF.md 再接
    '# Isla 自我认知' 与其正文。
    """
    parts = []
    memory_text = (store.read_memory() or "").strip()
    if memory_text:
        parts.append("# 长期档案\n" + memory_text)
    self_text = (store.read_self() or "").strip()
    if self_text:
        parts.append("# Isla 自我认知\n" + self_text)
    return "\n\n".join(parts)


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
        self._consecutive_failures = 0
        self._last_alarm_at = 0.0
        self._memory_breaker = MemoryBreaker()  # embedding 熔断（opt9）
        self._running = False
        self._history: dict[str, list[dict]] = {}  # session_key → OpenAI messages
        # 与 _history 平行的事件 seq（None=非事件条目：摘要前置消息、工具消息）
        self._seqs: dict[str, list[int | None]] = {}
        # consolidation：渠道 → 已完成回合数 / 最近 K 轮 (user, assistant) 文本
        self._turn_counts: dict[str, int] = {}
        self._recent_turns: dict[str, deque] = {}
        # 插件注册表（night12 系统功能插件化）：内置四件由迁移步经 kwargs
        # 包装注册，外部插件经 register_plugin/load_external_plugins 注册
        # （不经构造器——本轮不新增构造器参数）。注册表空时全部分发点
        # no-op，行为与无插件逐字节一致。
        self._plugins = PluginRegistry()

    async def run(self) -> None:
        self._running = True
        self._ensure_plugins_initialized()
        logger.info("AgentLoop 启动")
        while self._running:
            try:
                msg = await asyncio.wait_for(self.bus.consume_inbound(), timeout=1.0)
                try:
                    response = await self.handle_message(msg)
                    await self.bus.publish_outbound(response)
                    self._consecutive_failures = 0  # 成功即清零（冷却照算）
                except Exception as e:
                    logger.error(f"处理消息出错: {e}", exc_info=True)
                    await self.bus.publish_outbound(OutboundMessage(
                        channel=msg.channel,
                        role="assistant",
                        text=f"出错：{e}",
                    ))
                    await self._maybe_alarm()
                    # 插件错误钩子（night12）：自报警旁的统一分发点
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

    def _ensure_plugins_initialized(self) -> None:
        """惰性初始化（首条消息处理前 / run() 启动前各守卫一次）：恰好
        一次执行 initialize 与工具/prompt 块贡献登记。"""
        if self._plugins.initialized:
            return
        self._plugins.initialize_all(PluginContext(
            bus=self.bus, provider=self.provider,
            model=self.model, max_tokens=self.max_tokens,
        ))
        for plugin in self._plugins.plugins:
            for tool in plugin.contribute_tools():
                self.tools.register(tool)
            for block in plugin.contribute_prompt_blocks():
                if self.prompts is not None:
                    self.prompts.add(block)

    async def _maybe_alarm(self) -> None:
        """连续失败自报警（night11 r11-self-alarm）：计数达阈值、距上次
        告警 ≥ 冷却期、且 alarm_channel/alarm_chat_id 均已配置才发布；
        发布失败只记 warning 不吞消息主流程。"""
        self._consecutive_failures += 1
        if not self._alarm_channel or not self._alarm_chat_id:
            return  # 未配置：永不发布
        if self._consecutive_failures < _ALARM_AFTER_CONSECUTIVE:
            return
        now = _monotonic()
        if now - self._last_alarm_at < _ALARM_COOLDOWN_S:
            return
        self._last_alarm_at = now
        n = self._consecutive_failures
        try:
            await self.bus.publish_outbound(OutboundMessage(
                channel=self._alarm_channel,
                role="assistant",
                chat_id=self._alarm_chat_id,
                text=(f"[Isla 自警] 连续 {n} 轮消息处理失败，"
                      f"请检查 journalctl -u isla-qqbot"),
            ))
        except Exception as e:
            logger.warning(f"自报警发布失败: {e}", exc_info=True)

    async def handle_message(self, msg: InboundMessage, on_delta=None) -> OutboundMessage:
        """处理一条入站消息，返回结构化 turn 输出（供 --once 模式复用）。

        on_delta 非 None 时直传（web 直推，不经 bus）；为 None 且
        provider 具备流式能力时经 bus delta 通道分发。
        """
        return await self._process(msg, on_delta=on_delta)

    # ── 私有方法 ──────────────────────────────────────────────────

    async def _process(self, msg: InboundMessage, on_delta=None) -> OutboundMessage:
        history = self._history.get(msg.session_key)
        if history is None:
            # 新会话：从事件存储恢复历史，重启后会话仍在
            history, seqs = self._restore_history(msg.channel)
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
        history.append({"role": "user", "content": msg.content})
        stored_user = self._log_event(msg.channel, "user", msg.content)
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

        # 压缩门：调用 LLM 前按水位压缩旧历史（compaction=None 不启用）。
        # 摘要或落盘失败不拖垮对话回合，本回合继续使用完整历史。
        if self.compaction is not None:
            try:
                old_len = len(history)
                compacted = await self.compaction.compact_if_needed(
                    channel=msg.channel,
                    history=history,
                    summarize=self._compaction_summarizer(),
                    seqs=self._seqs.get(msg.session_key),
                )
                if len(compacted) != old_len:
                    self._history[msg.session_key] = compacted
                    old_seqs = self._seqs.get(msg.session_key) or []
                    self._seqs[msg.session_key] = (
                        [None] + old_seqs[old_len - (len(compacted) - 1):]
                    )
                    history = compacted
            except Exception as e:
                logger.warning(f"compaction 失败（本回合继续完整历史）: {e}", exc_info=True)
        # 直连压缩门仍以新 list 对象替换 _history/_seqs（step4 迁入特权
        # 钩子后就地改写后删除）——同步回合柄引用，保持 after_turn 可见
        turn.history = history
        turn.seqs = self._seqs.get(msg.session_key, turn.seqs)

        # 读写闭环：LLM 调用前召回（pre-turn 查询），结果既注入 prompt
        # 也以内存传递供 commit 复用（RetrievalTicket 语义的简化）。
        # 召回失败不拖垮对话回合（容错同 commit/compaction）；熔断开门
        # 时直接跳过（opt9-embedder-breaker）。
        hits = None
        if self.memory is not None and self._memory_breaker.allow():
            try:
                hits = self.memory.recall(msg.content)
                ctx["memory_block"] = self.memory.context_block(hits)
                self._memory_breaker.record_success()
            except Exception as e:
                self._memory_breaker.record_failure()
                logger.warning(f"记忆召回失败（本轮不注入）: {e}", exc_info=True)
        elif self.memory is not None:
            logger.debug("记忆熔断冷却期内，本轮跳过召回")

        # 长期档案预取（consolidation 已装配时；缺文件为空，读取失败本轮不注入）
        if self.consolidation is not None:
            try:
                text = long_term_memory_text(self.consolidation)
                if text:
                    ctx["long_term_memory"] = text
            except Exception as e:
                logger.warning(f"长期档案读取失败（本轮不注入）: {e}", exc_info=True)

        # 流式分片路由：传入 on_delta 时只用传入者（web 直推，不走 bus）；
        # 否则 provider 具备流式能力时经 bus delta 通道分发（供
        # telegram/qqbot 订阅消费）。非流式 provider 一律不产生回调。
        if on_delta is None and getattr(self.provider, "streams_deltas", False):
            async def sink(delta: str) -> None:
                await self.bus.publish_delta(msg.channel, delta)
            on_delta = sink

        reply = await self._run_agent_loop(
            history, ctx=ctx, on_delta=on_delta, session_key=msg.session_key,
        )
        self._pad_seqs(msg.session_key, history)
        stored = self._log_event(msg.channel, "assistant", reply, delivery_status="delivered")
        if stored is not None:
            self._seqs[msg.session_key][-1] = stored.seq

        # 插件回合收尾分发（night12）：turn.reply 已填（commit/计数触发
        # 位置）。注册表空时 no-op。
        turn.reply = reply
        await self._plugins.dispatch_after_turn(turn)

        if self.memory is not None and self._memory_breaker.allow():
            try:
                self.memory.commit_turn(
                    channel=msg.channel,
                    user_text=msg.content,
                    assistant_text=reply,
                    evidence=(
                        {hit.node_id: hit.seed for hit in hits if hit.direct}
                        if hits
                        else None
                    ),
                )
                self._memory_breaker.record_success()
            except Exception as e:
                # 记忆故障不拖垮对话回合（参考事件解耦的容错语义）
                self._memory_breaker.record_failure()
                logger.error(f"记忆 commit 失败: {e}", exc_info=True)
        elif self.memory is not None:
            logger.debug("记忆熔断冷却期内，本轮跳过 commit")

        # Markdown 整理：每 K 个完成回合触发一次（consolidation=None 不启用）。
        # 整理失败只记 warning，本回合回复与后续流程不受影响（容错同记忆 commit）。
        # 整理状态（turn 计数与最近轮次）按 session_key 维护（night11 会话
        # LRU：与 _history/_seqs 同键，随会话淘汰一起清理）。
        if self.consolidation is not None:
            sk = msg.session_key
            self._turn_counts[sk] = self._turn_counts.get(sk, 0) + 1
            self._recent_turns.setdefault(
                sk, deque(maxlen=max(1, self.consolidation_every_turns)),
            ).append((msg.content, reply))
            if (
                self.consolidation_every_turns > 0
                and self._turn_counts[sk] % self.consolidation_every_turns == 0
            ):
                await self._run_consolidation(sk)

        return OutboundMessage(
            channel=msg.channel, role="assistant", text=reply,
            seq=stored.seq if stored is not None else None,
            delivery_status="delivered",
        )

    async def _run_consolidation(self, session_key: str) -> None:
        """读现有档案 + 最近 K 轮 → provider 生成整理稿 → 解析 → apply 落盘。

        任何一步失败（provider 异常、解析失败、校验拒绝）只记 warning，
        档案保持不变（apply_draft 本身保证不落半稿）。
        """
        store = self.consolidation
        assert store is not None
        try:
            recent = self._recent_turns.get(session_key) or deque()
            turns_text = "\n".join(
                f"user: {user}\nassistant: {assistant}" for user, assistant in recent
            )
            prompt = build_consolidation_prompt(
                store.read_memory(), store.read_self(), turns_text,
            )
            response = await self.provider.chat(
                messages=[{"role": "user", "content": prompt}],
                tools=[],
                model=self.model,
                max_tokens=4096,
                system=CONSOLIDATION_SYSTEM_PROMPT,
            )
            memory_text, self_text = parse_consolidation_draft(response.content or "")
            store.apply_draft(memory_text, self_text)
            logger.info(f"consolidation 完成: session={session_key}")
        except Exception as e:
            logger.warning(f"consolidation 失败（档案保持不变）: {e}", exc_info=True)

    def _lru_touch(self, session_key: str) -> None:
        """会话 LRU 访问续期：已存在的 key 移到末尾（三平行字典统一）。"""
        for d in (self._history, self._seqs, self._turn_counts):
            if session_key in d:
                d[session_key] = d.pop(session_key)

    async def _lru_enforce(self, session_key: str) -> None:
        """会话 LRU 插入超限淘汰：新会话插入后超过统一上限时，淘汰最旧
        session_key 在三个平行字典中的条目（连带 _recent_turns 的整理
        状态）。被淘汰会话下次消息自然走 _restore_history 从事件库重建，
        语义无损。淘汰时向插件分发 on_session_evicted（night12：插件
        per-session 状态联动清理；注册表空时 no-op）。"""
        while len(self._history) > _MAX_TRACKED_SESSIONS:
            oldest = next(iter(self._history))
            for d in (self._history, self._seqs, self._turn_counts,
                      self._recent_turns):
                d.pop(oldest, None)
            await self._plugins.dispatch_on_session_evicted(oldest)

    def _restore_history(self, channel: str) -> "tuple[list[dict], list[int | None]]":
        """恢复 (history, 平行 seqs)。compaction checkpoint 存在时：

        history = 摘要前置消息 + load_history(since_seq=source_from_seq)；
        摘要前置消息不落事件存储（seqs 中记 None）。
        """
        if self.session_store is None:
            return [], []
        checkpoint = (
            self.compaction.latest(channel)
            if self.compaction is not None
            else None
        )
        events = self.session_store.load_history(
            channel,
            since_seq=checkpoint.source_from_seq if checkpoint is not None else None,
        )
        kept = [e for e in events if e.role in ("user", "assistant")]
        history = [
            {"role": e.role, "content": e.text} for e in kept
        ]
        seqs: list[int | None] = [e.seq for e in kept]
        if checkpoint is not None:
            history.insert(0, self.compaction.summary_prefix_message(checkpoint.summary))
            seqs.insert(0, None)
        return history, seqs

    def _pad_seqs(self, session_key: str, history: list[dict]) -> None:
        """seqs 与 history 对齐：新增条目先记 None，事件 seq 由调用方回填。"""
        seqs = self._seqs.setdefault(session_key, [])
        while len(seqs) < len(history):
            seqs.append(None)

    def _compaction_summarizer(self):
        """把 provider 适配为 compaction 的 async summarize(prompt_text)。"""
        provider, model = self.provider, self.model
        max_tokens = (
            self.compaction.config.summary_max_tokens
            if self.compaction is not None else 8192
        )

        async def summarize(prompt_text: str):
            response = await provider.chat(
                messages=[{"role": "user", "content": prompt_text}],
                tools=[],
                model=model,
                max_tokens=max_tokens,
                system=None,
            )
            return response.content or ""

        return summarize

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

    async def _chat_with_fallback(self, history: list[dict], system, chat_kwargs: dict):
        """provider 调用 + fallback（night11 r11-empty-retry-fallback）。

        主模型调用失败（provider 瞬态重试耗尽后的异常）且配置了
        fallback_model 时，以 fallback 模型重调一次；再失败才上抛原始
        异常链（raise ... from）。未配置 fallback 时异常照旧上抛。
        """
        # 发送前终闸（night11 r11-history-hygiene）：每次 provider 调用
        # 前就地清洗历史——无论脏消息从哪条路径进来，出口前必然合法
        _sanitize_history(history)
        try:
            return await self.provider.chat(
                messages=history,
                tools=self.tools.get_schemas(),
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
                    messages=history,
                    tools=self.tools.get_schemas(),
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
    ) -> str:
        """迭代调用 LLM，直到无工具调用或达到上限。

        opt9-stop：interrupt 在场时，每轮 provider 调用前与每次工具执行
        后检查 consume(session_key)——命中则立即跳出，返回已累积正文
        （可为空）拼「（已中断）」；记忆 commit/落库由 _process 照常
        记录 partial。
        """
        ctx = ctx or {}
        # system prompt 由组装块按 priority 渲染；未装配块时退回 provider 默认
        system = self.prompts.render_system(ctx) if self.prompts is not None else None
        # 关键约束：仅当 provider 声明流式能力时才传 on_delta kwarg——
        # 非流式 provider（含既有全部 FakeProvider）不收到新参数，零改动
        chat_kwargs: dict = {}
        if on_delta is not None and getattr(self.provider, "streams_deltas", False):
            chat_kwargs["on_delta"] = on_delta
        accumulated = ""
        broke = False
        for _ in range(self.max_iterations):
            if self._interrupt_hit(session_key):
                broke = True
                break
            response = await self._chat_with_fallback(history, system, chat_kwargs)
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
                    history, system, chat_kwargs)

            if response.tool_calls:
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
                    result = await self.tools.execute(tc.name, tc.arguments)
                    history.append({"role": "tool", "tool_call_id": tc.id, "content": result})
                    if self._interrupt_hit(session_key):
                        return accumulated + INTERRUPT_MARK
            else:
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
