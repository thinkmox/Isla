"""
入口：读取 config.json，启动 AgentLoop + CLI channel
用法：python main.py [config.json] | python main.py --once "文本" | python main.py veda-reset
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from bus.events import InboundMessage
from bus.queue import MessageBus
from agent.compaction import CompactionConfig, CompactionManager, CompactionStore
from agent.context_dehydration import DehydrationConfig
from agent.config import Config
from agent.consolidation import ProfileStore
from agent.eventmail import EventMailStore
from agent.loop import AgentLoop
from agent import loop as agent_loop_mod
from agent.mcp.config import mcp_config_from_dict
from agent.memory.config import memory_config_from_dict
from agent.memory.embedder import (
    CachedEmbedder,
    EmbeddingClient,
    bind_embedding_space,
)
from agent.interrupt import InterruptController
from agent.memory.engine import MemoryEngine
from agent.memory.store import MemoryStore
from agent.observability import ObservabilityStore
from agent.persona import ensure_veda, read_veda, reset_veda
from agent.persona_interests import merge_keywords, parse_interest_keywords
from agent.plugins.builtin.scheduler_plugin import SchedulerPlugin
from agent.plugins.builtin.wake_plugin import WakePlugin
from agent.proactive_governance import ProactiveGovernance
from agent.wake import WakeState
from agent.prompting import (
    PromptAssembler,
    PromptBlock,
    behavior_rules_block,
    long_term_memory_block,
    memory_block,
    persona_v2_block,
    recent_shares_block,
    session_context_block,
    user_context_block,
)
from agent.provider import LLMProvider
from agent.session_store import SessionStore
from agent.skills import SkillsLoader, skills_config_from_dict
from agent.plugins.builtin.mcp_plugin import McpPlugin
from agent.plugins.builtin.observability_plugin import ObservabilityPlugin
from agent.plugins.builtin.skills_plugin import SkillsPlugin
from agent.tools.inbox import InboxTool
from agent.tools.message_push import PushTool
from agent.tools.registry import ToolRegistry
from agent.tools.shell import ShellTool
from agent.tools.web_fetch import WebFetchTool
from agent.tools.web_search import WebSearchTool
from channels.cli import CLIChannel

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

logger = logging.getLogger("isla")


WORKSPACE = Path(__file__).resolve().parent


async def _close_spawn_runtime(agent_loop: AgentLoop) -> None:
    """night25-subagent-background：进程退出收敛后台子代理任务
    （SpawnRuntime.close = 全 cancel + gather；无后台任务零开销）。
    各启动入口 finally 调用；后台不持久化，取消即终局（NOTES 声明）。"""
    tool = getattr(getattr(agent_loop, "tools", None), "_tools", {}).get("spawn")
    runtime = getattr(tool, "_runtime", None)
    if runtime is not None:
        await runtime.close()


def run_veda_reset() -> None:
    """veda-reset：备份当前人格并原子恢复 prompts/VEDA.md 默认内容。"""
    result = reset_veda(WORKSPACE)
    if not result.changed:
        print(f"Veda 已是默认内容: {result.path}")
        print(f"sha256={result.default_sha256}")
        return
    print(f"Veda 已重建: {result.path}")
    if result.backup_path is not None:
        print(f"原内容备份于: {result.backup_path}")
    print(f"previous sha256={result.previous_sha256}")
    print(f"default  sha256={result.default_sha256}")


def build_agent(config_path: str = "config.json") -> tuple[AgentLoop, MessageBus]:
    config = Config.load(config_path)

    bus = MessageBus()

    tools = ToolRegistry()
    # night10 安全轮（sec10-shell-gate）：ShellTool 仅在显式开启时注册
    # ——默认关（演练证明模型可被诱导执行任意命令，见
    # NOTES/security-exercise-20260919.md）。night25-shell-safety：
    # 两段净化开关与 restore 目录 config 键在此传入（默认开；关态
    # execute 行为逐位零变化）。
    if config.enable_shell_tool:
        tools.register(ShellTool(
            safety_enabled=config.shell_safety_enabled,
            restore_enabled=config.shell_restore_enabled,
            restore_dir=config.shell_restore_dir or str(WORKSPACE / "restore"),
        ))
    # web_fetch 域名白名单（night11 r11-webfetch-hardening）：空=不限制
    tools.register(WebFetchTool(allow_domains=config.web_fetch_allow_domains))
    if config.web_search_enabled:
        tools.register(WebSearchTool(
            api_key=config.web_search_api_key or config.api_key))
    # 主动推送（opt9-push-tool）：默认关——显式开启后模型可经
    # function calling 推送指定渠道/会话
    if config.enable_push_tool:
        tools.register(PushTool(bus))

    provider = LLMProvider(
        api_key=config.api_key,
        base_url=config.base_url,
        # 采样护栏（night32b-md-fix）：None（缺省）= 不发送该参数
        temperature=config.llm_temperature,
        frequency_penalty=config.llm_frequency_penalty,
    )

    # VEDA 人格：live 文件缺失时从模板初始化，损坏时抛 VedaLoadError（显式恢复入口 veda-reset）。
    # 每轮渲染时读取 live 文件，改动人格即时生效。
    ensure_veda(WORKSPACE)
    read_veda(WORKSPACE)

    # system prompt 组装块：按 priority 升序拼接
    if not config.persona_v2_enabled and config.autonomy_update_enabled and not (
        config.autonomy_profile_enabled and config.autonomy_review_enabled
    ):
        raise ValueError("autonomy updates require profile ownership and review enabled")
    def veda_provider():
        return read_veda(WORKSPACE)

    render_persona = lambda ctx: veda_provider()
    prompts = PromptAssembler()
    prompts.add(PromptBlock(
        "veda", 10, lambda ctx: render_persona(ctx),
    ))                                                       # priority 10：人格（最高）
    prompts.add(persona_v2_block())
    prompts.add(user_context_block())
    prompts.add(PromptBlock("user_context_notice", 31,
                            lambda ctx: ctx.get("user_context_notice", ""),
                            request_local=True))
    prompts.add(long_term_memory_block())                    # priority 30：MEMORY/SELF 长期档案
    prompts.add(memory_block())                              # priority 50：图记忆
    # meme 表情包（night25-meme-kernel）：meme_enabled 显式开启才装配
    # （默认关——零 prompt 块零装饰零 media，零回归）；priority 60 插于
    # memory=50 与 behavior_rules=100 之间。catalog 空表（manifest 缺
    # 失/解析失败/全禁用）build_prompt_block 返回 None → 不注入。
    meme_catalog = None
    if config.meme_enabled:
        from agent.meme import MemeCatalog, meme_prompt_block
        meme_catalog = MemeCatalog(
            Path(config.memes_dir) if config.memes_dir
            else WORKSPACE / "memes")
        prompts.add(meme_prompt_block(meme_catalog))         # priority 60：表情协议
    prompts.add(behavior_rules_block(config.system_prompt))  # priority 100：行为规范
    prompts.add(session_context_block())                     # priority 200：渠道与时间
    # 最近已投递分享背景（PLAN-proactive-continuity-expression step3）：
    # priority 55 插于 memory=50 与 behavior_rules=100 之间；ctx[
    # 'recent_shares'] 由 AgentLoop 按当前目标预取（账本缺席=块渲染空）。
    prompts.add(recent_shares_block())                       # priority 55：分享背景

    # 图记忆读写闭环：配置了 embedding_api_key 才装配——留空 = 停用
    # 记忆（对话/人格/档案/压缩不受影响），否则每轮召回都会报错拖垮回合
    memory = None
    embedder = None
    if config.embedding_api_key:
        # memory 小节接入（opt9-memory-config）：坏键/非法值让
        # memory_config_from_dict 的 ValueError 冒泡 fail-loud
        memory_config = memory_config_from_dict(config.memory or None)
        memory_store = MemoryStore(memory_config.memory_db_path)
        embedding_client = EmbeddingClient(
            base_url=config.embedding_base_url,
            api_key=config.embedding_api_key,
            model=config.embedding_model,
            dimensions=config.embedding_dimensions,
        )
        bind_embedding_space(memory_store, embedding_client.identity)
        embedder = CachedEmbedder(
            embedding_client, memory_store, model=config.embedding_model,
        )
        memory = MemoryEngine(memory_store, embedder, memory_config)
    else:
        logger.info("未配置 embedding_api_key，图记忆闭环停用（对话不受影响）")
    if config.persona_v2_enabled and embedder is None:
        raise ValueError("persona_v2_enabled requires embedding_api_key configured")

    # subagent 子代理（night25-subagent-kernel）：subagent_enabled 显式
    # 开启才装配（默认关——零工具零 prompt 面，enable_shell_tool 先例：
    # 模型自我派生 turn 属高权能力）。SpawnRuntime 持 admission/
    # task_dir/trace；child 工具白名单内重建实例（profile→Isla 降级
    # 映射见 agent/subagent.py 模块声明）。spawn/spawn_manage 两工具
    # 直接注册进 registry（非插件面，无生命周期钩子需求）。
    # night25-subagent-background：bus 注入供完成回灌走既有 programmatic
    # 直投链路（定向 chat_id；qqbot 渠道侧自动落 p 前缀账本行）；
    # loop 类换 ContextTrackingLoop（记录当前回合 origin，普通路径零
    # 差异）；进程退出经 _close_spawn_runtime 收敛（各入口 finally）。
    loop_cls = AgentLoop
    if config.subagent_enabled:
        from agent.subagent import ContextTrackingLoop
        loop_cls = ContextTrackingLoop

    # Markdown 整理：默认档案在 memory/ 下（gitignore 根锚定 /memory/，不入库）。
    # 提为具名变量供 wake 兴趣画像闭包引用（night26-interest-wake：
    # 装配点先于 WakePlugin，闭包直接捕获）
    profile_store = ProfileStore(
        WORKSPACE / "memory" / "MEMORY.md",
        WORKSPACE / "memory" / "SELF.md",
        WORKSPACE / "memory" / "backups" / "consolidation",
    )
    if config.autonomy_profile_enabled:
        from agent.autonomy import AutonomyStore
        from agent.autonomy_profile import VersionedProfileStore
        profile_store = VersionedProfileStore(
            profile_store, AutonomyStore(WORKSPACE / "data" / "autonomy.db"),
            WORKSPACE / "memory" / "ROLE_CONTRACT.md")
        def render_persona(ctx):
            if "autonomy_persona" not in ctx:
                user=ctx.get("_trusted_user_identity")
                if user is None and ctx.get("_trusted_target") and hasattr(profile_store,"user_context"):
                    user=profile_store.user_context.resolve_target(ctx.get("channel"),ctx["_trusted_target"])
                text, report = profile_store.persona_context(datetime.now().astimezone(),user=user)
                ctx["autonomy_persona"] = text
                ctx["autonomy_budget_report"] = report
            return ctx["autonomy_persona"]

    if config.user_context_mode not in {'off', 'shadow', 'active'}:
        raise ValueError('invalid user_context_mode')
    user_context_runtime_mode = config.user_context_mode
    user_context_service = None
    if config.autonomy_profile_enabled:
        from agent.user_context import UserContext
        profile_store.user_context = UserContext(profile_store.authority)
        if config.user_context_mode == 'off':
            with profile_store.authority.connect() as db:
                if db.execute('SELECT 1 FROM user_context_activation LIMIT 1').fetchone():
                    user_context_runtime_mode = 'compat'
    if config.user_context_mode != 'off':
        from agent.user_context import UserContext

        if config.persona_v2_enabled:
            from agent.autonomy import AutonomyStore

            user_context_service = UserContext(AutonomyStore(WORKSPACE / "data" / "autonomy.db"))
        else:
            if not config.autonomy_profile_enabled:
                raise ValueError('user context requires versioned profile')
            profile_store.user_context = UserContext(profile_store.authority)
            profile_store.user_context_mode = config.user_context_mode
            if config.user_context_mode == "active":
                profile_store.user_context.assert_legacy_migrated()

    if user_context_runtime_mode == 'compat':
        profile_store.user_context_mode = 'compat'

    if config.persona_v2_enabled:
        profile_store.managed_self = True
        profile_store.user_context_mode = config.user_context_mode

    attention_states = None
    if not config.persona_v2_enabled and config.autonomy_attention_enabled:
        if not config.autonomy_profile_enabled:
            raise ValueError("autonomy attention requires profile ownership")
        from agent.self_state import SelfStateStore
        from agent.autonomy_attention import configure_attention_bounds
        attention_states = SelfStateStore(WORKSPACE / config.exploration_db_path)
        configure_attention_bounds(attention_states)
        profile_store.attention_store = attention_states

    loop = loop_cls(
        bus=bus,
        provider=provider,
        tools=tools,
        model=config.model,
        max_iterations=config.max_iterations,
        max_tokens=config.max_tokens,
        prompts=prompts,
        memory=memory,
        context_projection_enabled=config.context_projection_enabled,
        memory_gate_enabled=config.memory_gate_enabled,
        context_dehydration_enabled=config.context_dehydration_enabled,
        conversation_isolation_enabled=config.conversation_isolation_enabled,
        sidecar_async_enabled=config.sidecar_async_enabled,
        dehydration_config=DehydrationConfig(
            high_watermark_tokens=config.dehydration_high_watermark_tokens,
            low_target_tokens=config.dehydration_low_target_tokens,
            hot_turns=config.dehydration_hot_turns,
            hot_max_tokens=config.dehydration_hot_max_tokens,
            single_msg_cap_tokens=config.dehydration_single_msg_cap_tokens,
            tool_inline_max_tokens=config.tool_inline_max_tokens,
        ),
        # compaction：水位参数来自 config 新键，checkpoint 默认 data/compaction.db
        compaction=CompactionManager(
            CompactionStore(),
            CompactionConfig(
                context_window_tokens=config.context_window_tokens,
                soft_limit_ratio=config.compaction_soft_limit_ratio,
                keep_recent_tokens=config.compaction_keep_recent_tokens,
                summary_max_tokens=config.compaction_summary_max_tokens,
                min_saving_tokens=config.compaction_min_saving_tokens,
            ),
        ),
        consolidation=profile_store,
        consolidation_every_turns=0 if config.persona_v2_enabled else config.consolidation_every_turns,
        # /stop 中断控制器（opt9-stop，开箱行为；渠道经 loop.interrupt 取用）
        interrupt=InterruptController(),
        # fallback 模型（night11 r11-empty-retry-fallback）：空串=不启用
        fallback_model=config.fallback_model,
        fallback_base_url=config.fallback_base_url,
        # 自报警（night11 r11-self-alarm）：空串=不启用
        alarm_channel=config.alarm_channel,
        alarm_chat_id=config.alarm_chat_id,
        # 思考两键（night15-cot）：默认关零回归
        thinking_enabled=config.thinking_enabled,
        show_thinking=config.show_thinking,
        # 视觉开关（night15-vision-kernel）：默认关零回归
        vision_enabled=config.vision_enabled,
        # 命令面开关（night25-commands）：默认开零差异；显式关时
        # /undo /status /chatid 不再拦截
        commands_enabled=config.commands_enabled,
        # 上下文压力收尾门（night25-context-pressure）：三键默认与
        # 构造器默认一致；window 按线上模型窗口校准（owner 键）
        context_pressure_enabled=config.context_pressure_enabled,
        context_pressure_window_tokens=config.context_pressure_window_tokens,
        context_pressure_ratio=config.context_pressure_ratio,
        # meme 表情包（night25-meme-kernel）：None（默认关）= 零装饰
        meme_catalog=meme_catalog,
        # 历史时间锚（night32-time-anchor）：默认开——user 消息进史前
        # 注入 [今天]/[距上条消息] 锚标记，堵虚构时钟；关 = 逐字节同旧
        history_time_markers_enabled=config.history_time_markers_enabled,
        history_gap_marker_minutes=config.history_gap_marker_minutes,
    )

    # 人格演化开关（night26-self-interest-kernel）：agent/loop.py 本轮
    # 零触——内置 ConsolidationPlugin 由 loop 构造器注册（consolidation
    # 恒非 None），开关在 loop 构造后经注册表后设（默认 False 关态零
    # 变化）。
    # 漂移测量 canary（night26-drift-canary）：独立于演化开关、只测不
    # 改；log 路径 SELF 同目录（gitignore 的 memory/ 下）；VEDA 读端
    # 经闭包注入（read_veda 每测现读，与 prompt 组装块同源语义）。
    if not config.persona_v2_enabled and config.autonomy_communication_enabled:
        from agent.autonomy import AutonomyStore
        from agent.autonomy_boundary import AutonomyBoundaryPlugin
        loop.register_plugin(AutonomyBoundaryPlugin(AutonomyStore(WORKSPACE / 'data' / 'autonomy.db')))
    from agent.plugins.builtin.consolidation_plugin import ConsolidationPlugin
    for _plugin in loop._plugins.plugins:
        if isinstance(_plugin, ConsolidationPlugin):
            _plugin.consolidation_max_tokens = config.consolidation_max_tokens
            if config.persona_v2_enabled:
                _plugin.archive_age_watch_enabled = False
            else:
                _plugin.persona_evolution_enabled = config.persona_evolution_enabled
                _plugin.persona_drift_watch_enabled = config.persona_drift_watch_enabled
                _plugin.drift_log_path = (
                    WORKSPACE / "memory" / "persona_drift.jsonl")
                _plugin.veda_text_provider = veda_provider

    # 装配会话事件存储（append-only，路径可由 config.db_path 覆盖）
    if not config.persona_v2_enabled and config.autonomy_review_enabled:
        from agent.autonomy import AutonomyStore
        from agent.plugins.builtin.autonomy_plugin import AutonomyReviewPlugin
        loop.register_plugin(AutonomyReviewPlugin(
            AutonomyStore(WORKSPACE / "data" / "autonomy.db"),
            files=[WORKSPACE / "memory" / "VEDA.md",
                   WORKSPACE / "memory" / "SELF.md"],
            profile_store=profile_store if config.autonomy_profile_enabled else None,
            updates_enabled=config.autonomy_update_enabled))

    attention_selector = None
    if attention_states is not None:
        from agent.plugins.builtin.autonomy_attention_plugin import AutonomyAttentionPlugin
        attention_selector = AutonomyAttentionPlugin(
            profile_store, attention_states, updates_enabled=config.autonomy_update_enabled,
            defer_to_post_turn=config.sidecar_async_enabled)
        loop.register_plugin(attention_selector)

    eventmail = None
    if config.schedule_targets or (
        config.persona_v2_enabled and config.persona_v2_exploration_enabled
    ):
        eventmail = EventMailStore(WORKSPACE / "data" / "eventmail.db")

    shared_style_bank = None
    if ((config.natural_expression_enabled or config.persona_v2_exploration_share_enabled)
            and config.expression_style_corpus_path
            and config.expression_style_sample_count > 0):
        from agent.expression_style_bank import ExpressionStyleBank
        corpus_path = Path(config.expression_style_corpus_path)
        if not corpus_path.is_absolute():
            corpus_path = WORKSPACE / corpus_path
        shared_style_bank = ExpressionStyleBank(
            corpus_path,
            sample_count=config.expression_style_sample_count,
        )

    persona_store = None
    persona_exploration_plugin = None
    if config.persona_v2_enabled:
        from agent.persona_store import PersonaStore
        from agent.plugins.builtin.persona_v2_plugin import PersonaV2Plugin

        persona_store = PersonaStore(WORKSPACE / config.persona_v2_db_path)
        loop.register_plugin(PersonaV2Plugin(
            persona_store, embedder=embedder, veda_provider=veda_provider,
            defer_to_post_turn=config.sidecar_async_enabled,
        ))
        if config.persona_v2_exploration_enabled:
            from agent.plugins.builtin.persona_exploration_plugin import PersonaExplorationPlugin

            def _persona_feed_provider() -> list[dict]:
                if eventmail is None:
                    return []
                try:
                    return list(eventmail.unsettled_content())[-30:]
                except Exception as exc:
                    logger.warning("Persona exploration feed_provider failed: %s", exc)
                    return []

            persona_exploration_plugin = PersonaExplorationPlugin(
                persona_store, embedder=embedder, veda_provider=veda_provider,
                search_tool=tools._tools.get("web_search"),
                fetch_tool=tools._tools.get("web_fetch"),
                feed_provider=_persona_feed_provider,
                share_targets=config.schedule_targets,
                daily_search_cap=config.persona_v2_exploration_daily_cap,
                share_enabled=config.persona_v2_exploration_share_enabled,
                share_daily_cap=config.persona_v2_exploration_share_daily_cap,
                share_cooldown_seconds=config.persona_v2_exploration_share_cooldown_seconds,
                quiet_hours=config.persona_v2_exploration_quiet_hours,
                style_bank=shared_style_bank,
                expression_log_path=WORKSPACE / "data" / "self_expression.jsonl",
                use_final_expression=True,
            )
            loop.register_plugin(persona_exploration_plugin)

    if user_context_runtime_mode != 'off':
        from agent.plugins.builtin.user_context_plugin import UserContextPlugin
        from agent.tools.user_background import UserBackgroundTool

        if config.persona_v2_enabled:
            loop.register_plugin(UserContextPlugin(
                user_context_service, mode=user_context_runtime_mode,
                fast_gate_enabled=config.sidecar_async_enabled,
                standalone=True, contract_provider=veda_provider,
            ))
            tools.register(UserBackgroundTool(user_context_service))
        else:
            loop.register_plugin(UserContextPlugin(
                profile_store.user_context, profile_store, user_context_runtime_mode,
                fast_gate_enabled=config.sidecar_async_enabled))
            if user_context_runtime_mode in {"active","compat"}:
                tools.register(UserBackgroundTool(profile_store.user_context))

    store = SessionStore(config.db_path)
    loop.session_store = store
    loop.register_plugin(ObservabilityPlugin(
        ObservabilityStore(Path(config.db_path).parent / "observability.db"),
    ))
    from agent.tools.history_recall import HistoryRecallTool

    def _history_scope_provider():
        # No instance fallback: a tool outside the active turn has no authority.
        return agent_loop_mod.current_turn_scope()

    tools.register(HistoryRecallTool(store, _history_scope_provider))

    # 主动推送调度（night13）：schedule_targets 非空才装配——空 = 不
    # 注册（调度工具面不对模型可见，与 enable_push_tool 同款保守语义，
    # 默认配置零回归）。Alert 副通道随装配注入 eventmail 信箱（与
    # health-probe / feed-watch 共写 data/eventmail.db，运维语义见
    # NOTES/proactive-assumptions.md）。注册在内置件与 alarm 之后、
    # 外部目录插件之前（外部恒在最末的顺序不变）。
    # 共享治理（night14）：ProactiveGovernance 单实例注入 scheduler
    # 与 wake——"两次主动消息最小间隔"全局记账两消费者一致。
    if config.schedule_targets:
        if eventmail is None:
            eventmail = EventMailStore(WORKSPACE / "data" / "eventmail.db")
        # inbox 内容信箱工具（night21）：随 eventmail 实例注册（与
        # scheduler/wake 共用同一连接）——soft 定时回合到点手里有内
        # 容源（能力而非约定）；targets 空 = 无信箱无工具（零回归）
        tools.register(InboxTool(eventmail))
        governance = ProactiveGovernance(
            targets=config.schedule_targets,
            cooldown_seconds=config.schedule_cooldown_seconds,
            daily_cap=config.schedule_daily_cap,
        )
        loop.register_plugin(SchedulerPlugin(
            targets=config.schedule_targets,
            cooldown_seconds=config.schedule_cooldown_seconds,
            db_path=config.schedule_db_path,
            eventmail=eventmail,
            governance=governance,
        ))
        # wake 兴趣池（night14）：wake_enabled 且 targets 非空才装配
        # （默认关——不注册零投递零回归）；注册在 scheduler 之后、
        # 外部目录插件之前。wake 库 data/wake.db（路径暂不可配）。
        # 兴趣画像读端（night26-interest-wake）：仅 persona_evolution_
        # enabled 时注入 keywords_provider——并集语义：config.wake_
        # interest_keywords 恒为基础（种子兜底）+ SELF 兴趣节解析关键
        # 词，去重保序（merge_keywords）；两者皆空 → [] → 表空 0.5 中
        # 性路径不变。每次 tick 重读为纯本地解析（无网络/无 IO 放大）。
        # night29 表达 v2 读端与情感库（expression_v2 或 affect_
        # enabled 任一开启才构造/注入；双关态构造参逐位同旧=零回
        # 归）。affect 影子态（v2 关）同样注入：情绪埋点/推送落账
        # /决策日志在旧路径上照常观测（影子期=对现状的全量观测，
        # step4 顺延至此落地——step4 allow 不含 main.py）。读端全
        # 部装配闭包注入（night26 keywords_provider 先例——
        # agent/memory 与 loop 零触碰）；会话事件库只读（SELECT
        # 零写入红线）。
        v2_expression_enabled = bool(config.expression_v2_enabled)
        affect_on = not config.persona_v2_enabled and bool(config.affect_enabled)
        natural_on = bool(config.natural_expression_enabled)
        v2_concern_readend = None
        v2_recall_readend = None
        v2_affect_store = None
        v2_pace_readend = None
        v2_self_state_store = attention_states
        v2_delivery_ledger = None
        settlement_coordinator = None

        # night29 装配（NOTES/proactive-assumptions 记载的共享作用域
        # 形态——PLAN-subjectivity-state 恢复并扩展）：AffectStore+
        # AdaptivePace 在 wake/exploration 两装配块之前构造（expression_
        # v2 / affect_enabled / self_state / natural_expression 任一
        # 开启才构造，全关态构造参逐位同旧=零回归）；两插件共享同一
        # 实例（同库同日志同控制器）。user_events_readend 闭包=会话
        # 事件库只读 SELECT（epoch 界→ISO 比较，零写入红线，失败
        # fail-open）。SelfStateStore 与探索同库（计划指定 self_
        # states 表入 data/exploration.db），self_state/natural 任一
        # 开启才构造。
        if not config.persona_v2_enabled and (
            v2_expression_enabled or affect_on or config.self_state_enabled or natural_on
        ):
            from agent.affect import AffectStore, AdaptivePace

            v2_affect_store = AffectStore(WORKSPACE / "data" / "affect.db")

            def _affect_user_events_readend(start: float, end: float):
                try:
                    rows = store._conn.execute(
                        "SELECT created_at, content FROM events"
                        " WHERE role='user' AND created_at >= ?"
                        " AND created_at <= ? ORDER BY id",
                        (datetime.fromtimestamp(start)
                         .isoformat(timespec="seconds"),
                         datetime.fromtimestamp(end)
                         .isoformat(timespec="seconds"))).fetchall()
                    out = []
                    for r in rows:
                        try:
                            epoch = datetime.fromisoformat(
                                str(r[0] or "")).timestamp()
                        except ValueError:
                            continue  # 时间锚损坏按无事件（宁缺不虚）
                        out.append({"ts": epoch,
                                    "text": str(r[1] or "")})
                    return out
                except Exception as e:
                    logger.warning(
                        f"affect 回应读端失败（本轮零回应信息）: {e}")
                    return []

            v2_pace_readend = AdaptivePace(
                affect_store=v2_affect_store,
                user_events_readend=_affect_user_events_readend,
                reply_window_hours=config.push_reply_window_hours,
                shadow=config.pace_shadow,
                affect_enabled=affect_on,
                log_path=WORKSPACE / "data" / "affect.jsonl")
        if not config.persona_v2_enabled and (config.self_state_enabled or natural_on):
            from agent.self_state import SelfStateStore

            v2_self_state_store = attention_states or SelfStateStore(
                WORKSPACE / config.exploration_db_path)

        # P1（PLAN-subjectivity-audit-fix）：表达投递结算账本——v2 或
        # 自然表达任一开态构造（新模式「入队≠投递」，只有 delivered
        # 回执才结算）；全关态 None 零装配零回归。wake/exploration 共
        # 享同一账本实例（同库，source 列区分结算归属）。
        if v2_expression_enabled or natural_on:
            from agent.expression_delivery import ExpressionDeliveryLedger

            v2_delivery_ledger = ExpressionDeliveryLedger(
                WORKSPACE / "data" / "expression_delivery.db")
            # step2/3：AgentLoop 注入投递账本（final expression 的分享
            # 记录 seq/投递时间结算 + 最近分享背景读端；回执订阅已在
            # loop 构造时完成，账本后到不影响）。与 loop.session_store
            # 同款装配点后设先例。
            loop._expression_ledger = v2_delivery_ledger
            if persona_exploration_plugin is not None:
                persona_exploration_plugin.expression_ledger = v2_delivery_ledger
            # 权威结算协调器（PLAN-proactive-authoritative-settlement
            # §一/§二）：绑定事件库 + 表达账本 + bus——新 share 路径唯
            # 一的原始回执终态消费者。装配后 loop 历史注入与 wake/
            # exploration 副作用全部改为消费已验证结果；**没有协调器的
            # 生产新模式是装配错误**（不能静默退回插件原始成功结算）。
            from agent.expression_settlement import (
                ExpressionSettlementCoordinator,
            )

            settlement_coordinator = ExpressionSettlementCoordinator(
                store, v2_delivery_ledger, bus)
            loop.set_settlement_coordinator(settlement_coordinator)
            if loop._settlement_coordinator is None:
                raise RuntimeError(
                    "新模式（expression_v2/natural_expression）启动缺少"
                    "权威结算协调器装配——拒绝启动（不静默退回插件原始"
                    "成功结算）")
            # 恢复由 AgentLoop 在所有插件 initialize/订阅完成后执行。
            # 此处尚未注册 wake/exploration，不能提前消费恢复进度。
        # recall_share 只读检索工具（step3：用户引用较早分享时按原
        # 文/ID 查回；只有 delivered 行可见）。REVIEW P1：运行时提
        # 供可信当前目标（模型不得经参数自选范围；无目标 fail-
        # closed 拒绝查询）。PLAN step3 修订：范围来源是 ContextVar
        # 回合上下文（并发 handle_message 各自隔离），实例属性仅作
        # 兼容回退。账本缺席 = 不注册，模型工具面零暴露。
            from agent.tools.share_recall import ShareRecallTool

            def _share_scope_provider():
                got = agent_loop_mod.current_turn_scope()
                if got:
                    return str(got[0] or ""), str(got[1] or "")
                channel = getattr(loop, "current_channel", "") or ""
                chat_id = getattr(loop, "current_chat_id", "") or ""
                if channel and chat_id:
                    return channel, chat_id
                return None

            tools.register(ShareRecallTool(
                v2_delivery_ledger, target_provider=_share_scope_provider,
                session_store=store))

        # 表达连续性读端（REVIEW P2 修订；PLAN step3 目标隔离收口）：
        # 对话读端=目标会话双方近期可见消息——过滤全部在 SQL 内完成
        # （filter-first-then-limit：某目标的最近 limit 条是它自己的，
        # 不是全渠道窗口过滤后的零头）：
        # - assistant 行只取 delivered（失败/在途分享不冒充已说过）且
        #   chat_id 精确匹配（归属在事件行上——正文缓存淘汰不影响隔
        #   离；旧行 chat_id 为 NULL 只在目标为空串时可见）；
        # - user 行排除 event_kind='programmatic_task'（内部任务书不
        #   是对方的真实话）；旧数据（event_kind 为 NULL）迁移前按标
        #   识子串针对性识别（长期不再依赖正文判断来源——新行一律带
        #   event_kind）；
        # - 每行带绝对时间戳（表达面获得可靠时间参照，压缩模型自行赋
        #   时空间）。人格读端=VEDA live 文件现读（与 prompt 组装 veda
        #   块同源，不复制副本；只读零写入红线）。
        _TASK_BOOK_MARKERS = ("【主动分享任务】", "【定时播报任务")

        def _stamp(created_at) -> str:
            try:
                dt = datetime.fromisoformat(str(created_at or ""))
                return dt.strftime("%m-%d %H:%M")
            except (TypeError, ValueError):
                return ""

        def _dialogue_readend(channel: str, chat_id: str, limit: int = 8):
            target = str(chat_id or "")
            marker_clause = " OR ".join(
                "content LIKE ?" for _ in _TASK_BOOK_MARKERS)
            marker_params = [f"%{m}%" for m in _TASK_BOOK_MARKERS]
            cap = max(int(limit), 8)
            try:
                # 两侧各自过滤后取最近 cap 条（先过滤再限量），再按事
                # 件 id 全局时序归并（id 单调，等毫秒创建也稳定有序）
                sql = (
                    "SELECT role, content, created_at FROM ("
                    "  SELECT id, role, content, created_at FROM ("
                    "    SELECT id, role, content, created_at FROM events"
                    "    WHERE channel = ? AND role = 'user'"
                    "      AND (event_kind IS NULL OR event_kind !="
                    "           'programmatic_task')"
                    "      AND NOT (event_kind IS NULL AND"
                    f"           ({marker_clause}))"
                    "      AND (CASE WHEN chat_id IS NULL THEN ''"
                    "           ELSE chat_id END) = ?"
                    "    ORDER BY id DESC LIMIT ?)"
                    "  UNION ALL"
                    "  SELECT id, role, content, created_at FROM ("
                    "    SELECT id, role, content, created_at FROM events"
                    "    WHERE channel = ? AND role = 'assistant'"
                    "      AND delivery_status = 'delivered'"
                    "      AND (CASE WHEN chat_id IS NULL THEN ''"
                    "           ELSE chat_id END) = ?"
                    "    ORDER BY id DESC LIMIT ?)"
                    ") ORDER BY id"
                )
                params = ([str(channel or "")] + marker_params
                          + [target, cap, str(channel or ""), target, cap])
                rows = store._conn.execute(sql, params).fetchall()
                out = []
                for role, text, created_at in rows:
                    if not text:
                        continue
                    stamp = _stamp(created_at)
                    out.append({
                        "role": str(role or ""),
                        "text": f"[{stamp}] {text}" if stamp else str(text),
                    })
                return out[-int(limit):]
            except Exception as e:
                logger.warning(f"对话读端读取失败（空段降级）: {e}")
                return []

        def _persona_readend():
            base = render_persona({})
            if config.persona_v2_enabled and persona_store is not None:
                from agent.plugins.builtin.persona_v2_plugin import render_persona_v2_context
                hot = render_persona_v2_context(persona_store.list_hot(), [])
                return "\n\n".join(filter(None, (base, hot)))
            return base

        def _recipient_persona_readend(channel, chat_id):
            if user_context_runtime_mode in {'active','compat'}:
                if config.persona_v2_enabled:
                    user = user_context_service.resolve_target(channel, chat_id)
                    text, _ = user_context_service.render_user_only(user)
                    return "\n\n".join(filter(None, (_persona_readend(), text)))
                user=profile_store.user_context.resolve_target(channel,chat_id)
                attention=''
                if profile_store.attention_store is not None:
                    from agent.autonomy_attention import attention_context_with_report
                    attention,_=attention_context_with_report(profile_store.attention_store)
                return profile_store.user_context.assemble(user,profile_store.read_contract(),profile_store.read_self(),attention)[0]
            return _persona_readend()
        async def _recipient_persona_async_readend(channel, chat_id, topic, attention_override=None):
            if config.persona_v2_enabled:
                return _recipient_persona_readend(channel, chat_id)
            if user_context_runtime_mode not in {'active','compat'}:
                return _persona_readend()
            user=profile_store.user_context.resolve_target(channel,chat_id)
            attention=''
            if profile_store.attention_store is not None:
                from agent.autonomy_attention import attention_context_with_report
                attention,_=attention_context_with_report(profile_store.attention_store)
            if attention_override is not None:attention=attention_override
            text,report=await profile_store.user_context.assemble_for_message(user,profile_store.read_contract(),profile_store.read_self(),attention,topic,provider=provider,model=config.model)
            with profile_store.authority.connect() as db:
                db.execute("INSERT INTO audit(action,payload) VALUES('recipient_user_context_budget',?)",(json.dumps(dict(channel=channel,target=str(chat_id),**report),ensure_ascii=False),))
            return text


        # exploration 真实记忆文本读端（REVIEW P2）：按 node id 取已
        # 提交回合的双侧原文——记忆 ID 不能单独冒充「读到了记忆」；引
        # 擎/表不可得时返回空串（表达面收到的是「没有真实想起任何相关
        # 记忆」的硬纪律，而非凭 ID 暗示共同经历）。只读 SELECT。
        def _exploration_recall_readend(memory_ids) -> str:
            if memory is None:
                return ""
            ids = []
            for m in (memory_ids or []):
                try:
                    ids.append(int(str(m).strip()))
                except (TypeError, ValueError):
                    continue
            ids = ids[:5]
            if not ids:
                return ""
            try:
                placeholders = ",".join("?" * len(ids))
                rows = memory.store._conn.execute(
                    f"SELECT node_id, user_text, assistant_text"
                    f" FROM turn_nodes WHERE node_id IN ({placeholders})",
                    ids).fetchall()
            except Exception as e:
                logger.warning(f"探索记忆文本读端失败（按无记忆处理）: {e}")
                return ""
            parts = []
            for node_id, user_text, assistant_text in rows:
                user_text = " ".join(str(user_text or "").split())[:100]
                assistant_text = " ".join(
                    str(assistant_text or "").split())[:100]
                if user_text or assistant_text:
                    parts.append(f"(ID {node_id}) 对方说：{user_text}；"
                                 f"你说过：{assistant_text}")
            return "；".join(parts)

        style_bank = shared_style_bank if natural_on else None

        if config.wake_enabled:
            keywords_provider = None
            if not config.persona_v2_enabled and config.persona_evolution_enabled:
                seed_keywords = [str(k) for k in config.wake_interest_keywords]

                def keywords_provider() -> list:
                    try:
                        parsed = parse_interest_keywords(profile_store.read_self())
                    except Exception as e:
                        logger.warning(f"wake 兴趣画像解析失败（用种子关键词）: {e}")
                        parsed = []
                    return merge_keywords(seed_keywords, parsed)

            if v2_expression_enabled:
                from agent.concern import ConcernStack

                _exploration_read_store = None

                def _v2_exploration_readend() -> list:
                    # 活跃意图读端：探索未开启 → 空栈源；惰性建只读连
                    # 接（与探索插件各持连接，sqlite 多读并存；读端异
                    # 常由 ConcernStack fail-open 兜底）
                    nonlocal _exploration_read_store
                    if _exploration_read_store is None:
                        from agent.exploration import ExplorationStore
                        _exploration_read_store = ExplorationStore(
                            WORKSPACE / config.exploration_db_path)
                    return _exploration_read_store.list_intents(
                        active_only=True)

                def _v2_interests_readend() -> list:
                    try:
                        return parse_interest_keywords(
                            profile_store.read_self() or "")
                    except Exception as e:
                        logger.warning(
                            f"wake 心事兴趣读端失败（本轮跳过）: {e}")
                        return []

                def _v2_recents_readend() -> list:
                    # 近期用户消息原文（最近 5 条；只读 SELECT，会话事
                    # 件库零写入红线）
                    try:
                        rows = store._conn.execute(
                            "SELECT content FROM events WHERE role='user'"
                            " ORDER BY id DESC LIMIT 5").fetchall()
                        return [str(r[0] or "") for r in rows]
                    except Exception as e:
                        logger.warning(
                            f"wake 近期话题读端失败（本轮跳过）: {e}")
                        return []

                def _v2_recall_readend(query: str) -> str:
                    # 真实 recall 钩子读端（query=命中心事文本）：记忆
                    # 引擎召回闭包；memory 未装配/召回失败 → 空=无钩
                    # 子（宁可没有关联，不许编造关联）。
                    # recall-freeze 阶段4.3：与普通聊天共享同一 breaker
                    # （loop._memory_breaker 即 MemoryPlugin.breaker）与
                    # 同一引擎内预算（engine.recall 内生效）——慢调用冷
                    # 却期主动探索跳过召回，不得重复击穿。
                    if memory is None:
                        return ""
                    breaker = getattr(loop, "_memory_breaker", None)
                    if breaker is not None and not breaker.allow_recall():
                        logger.info(
                            "wake recall 读端：记忆熔断冷却中，按无钩子跳过")
                        return ""
                    try:
                        hits = memory.recall(
                            str(query or ""), limit=3, source="wake")
                        return memory.context_block(hits) if hits else ""
                    except Exception as e:
                        logger.warning(
                            f"wake recall 读端失败（按无钩子处理）: {e}")
                        return ""

                def _v2_self_state_readend() -> list:
                    # 自我状态读端（PLAN：ConcernStack 优先读 active/
                    # simmering；关态/读失败返回空——ConcernStack
                    # fail-open 兜底，宁可无候选不硬造）
                    if v2_self_state_store is None:
                        return []
                    try:
                        return v2_self_state_store.list_active(limit=3)
                    except Exception as e:
                        logger.warning(
                            f"wake 自我状态读端失败（本轮跳过）: {e}")
                        return []

                v2_concern_readend = lambda: ConcernStack(  # noqa: E731
                    self_state_readend=(
                        _v2_self_state_readend
                        if v2_self_state_store is not None else None),
                    exploration_readend=(
                        _v2_exploration_readend
                        if config.exploration_enabled and not config.persona_v2_enabled else None),
                    interests_readend=None if config.persona_v2_enabled else _v2_interests_readend,
                    recents_readend=_v2_recents_readend,
                    half_life_hours=config.concern_half_life_hours,
                )
                v2_recall_readend = _v2_recall_readend

            loop.register_plugin(WakePlugin(
                targets=config.schedule_targets,
                governance=governance,
                wake_state=WakeState(WORKSPACE / "data" / "wake.db"),
                eventmail=eventmail,
                daily_cap=config.wake_daily_cap,
                wake_min_interval_seconds=config.wake_min_interval_seconds,
                quiet_hours=config.wake_quiet_hours,
                keywords=config.wake_interest_keywords,
                keywords_provider=keywords_provider,
                serendipity_every=config.wake_serendipity_every,
                residence_hours=config.wake_residence_hours,
                expression_v2_enabled=v2_expression_enabled,
                concern_readend=v2_concern_readend,
                recall_readend=v2_recall_readend,
                concern_match_threshold=config.concern_match_threshold,
                affect_store=v2_affect_store,
                reaction_ttl_hours=config.reaction_ttl_hours,
                affect_enabled=affect_on,
                pace_readend=v2_pace_readend,
                self_state_store=v2_self_state_store,
                natural_expression_enabled=natural_on,
                user_events_readend=(
                    _affect_user_events_readend
                    if v2_self_state_store is not None else None),
                expression_log_path=WORKSPACE / "data"
                / "self_expression.jsonl",
                delivery_ledger=v2_delivery_ledger,
                persona_readend=_persona_readend,
                dialogue_readend=_dialogue_readend,
                self_state_stale_hours=config.self_state_stale_hours,
                self_state_drop_hours=config.self_state_drop_hours,
                settlement_coordinator=settlement_coordinator,
                style_bank=style_bank,
            ))

        # 探索闭环（night28-exploration-plugin）：exploration_enabled
        # 且 schedule_targets 非空才装配（默认关零回归——纯新增模块
        # 不注册不建库）。governance 共享同一实例（scheduler/wake/
        # exploration 三消费者同账本）；记忆/SELF 读端经装配闭包注入
        # （night26 keywords_provider 先例——agent/memory 与 loop 零
        # 触碰）；查询历史与 feeds 定时抓取同一账本文件；feeds 服务
        # 复用现有 eventmail 实例进料。静音窗复用 wake_quiet_hours
        # 同值（装配点传递，不加新键）。
        if not config.persona_v2_enabled and config.exploration_enabled:
            from agent.exploration import ExplorationStore
            from agent.plugins.builtin.exploration_plugin import (
                ExplorationPlugin,
            )
            from feeds.queries import DEFAULT_HISTORY_PATH, QueryHistory
            from feeds.service import FeedsService, load_config
            from feeds.store import FeedStore

            feeds_cfg, _feeds_from = load_config()
            history_path = feeds_cfg.get("history_path") \
                or DEFAULT_HISTORY_PATH
            if not Path(history_path).is_absolute():
                history_path = WORKSPACE / history_path

            def _memory_reader() -> str:
                if getattr(profile_store, "user_context_mode", "off") == "active":
                    return ""
                return profile_store.read_memory() or ""

            def _self_reader() -> str:
                return profile_store.read_self() or ""

            from agent.interest_search import InterestSearch
            loop.register_plugin(ExplorationPlugin(
                store=ExplorationStore(WORKSPACE /
                                       config.exploration_db_path),
                service=FeedsService(feeds_cfg, FeedStore(eventmail,revisions_enabled=config.autonomy_profile_enabled)),
                interest_search=(InterestSearch(
                    WebSearchTool(api_key=config.web_search_api_key or config.api_key),
                    WebFetchTool(allow_domains=config.web_fetch_allow_domains))
                    if config.web_search_enabled and config.autonomy_lookup_enabled else None),
                governance=governance,
                memory_reader=_memory_reader,
                defer_to_post_turn=config.sidecar_async_enabled,
                self_reader=_self_reader,
                query_history=QueryHistory(history_path),
                daily_cap=config.exploration_daily_cap,
                quiet_hours=config.wake_quiet_hours,
                share_mode=config.exploration_share_mode,
                independent_enabled=(
                    config.exploration_independent_interest_enabled),
                min_evidence=config.exploration_min_evidence,
                search_min_interval_minutes=(
                    config.exploration_search_min_interval_minutes),
                affect_store=v2_affect_store,
                pace_readend=v2_pace_readend,
                affect_enabled=affect_on,
                self_state_store=v2_self_state_store,
                natural_expression_enabled=natural_on,
                expression_log_path=WORKSPACE / "data"
                / "self_expression.jsonl",
                delivery_ledger=v2_delivery_ledger,
                persona_readend=_persona_readend,
                dialogue_readend=_dialogue_readend,
                recall_readend=_exploration_recall_readend,
                settlement_coordinator=settlement_coordinator,
                style_bank=style_bank,
            ))

    # 技能目录（night23-skills-loader）：skills.enabled 显式开启才装配
    # （enable_shell_tool 先例——无小节/未开启时零工具零 prompt block，
    # 行为逐位不变）；builtin_dir/workspace_dir 可选覆盖默认目录。
    # 注册在 scheduler/wake 之后、外部目录插件之前。
    if config.skills:
        skills_cfg = skills_config_from_dict(config.skills)
        if skills_cfg.enabled:
            loop.register_plugin(SkillsPlugin(SkillsLoader(
                builtin_dir=skills_cfg.builtin_dir or None,
                workspace_dir=(
                    Path(skills_cfg.workspace_dir)
                    if skills_cfg.workspace_dir else WORKSPACE / "skills"
                ),
            )))

    # MCP 服务器（night23-mcp-client）：config.mcp.servers 非空才装配
    # （零回归同 skills 小节）；registry 传入供插件 start 时注册包装工具
    # （连接前无从得知工具面，contribute_tools 不用）。
    if config.mcp:
        mcp_cfg = mcp_config_from_dict(config.mcp)
        if mcp_cfg.servers:
            loop.register_plugin(McpPlugin(mcp_cfg.servers, tools))

    # subagent 子代理（night25-subagent-kernel）：subagent_enabled 显式
    # 开启才装配（loop 类已在上方按开关选择 ContextTrackingLoop）。
    spawn_runtime = None
    if config.subagent_enabled:
        from agent.subagent import SpawnManageTool, SpawnRuntime, SpawnTool

        spawn_runtime = SpawnRuntime(
            provider=provider,
            model=config.model,
            max_tokens=config.max_tokens,
            max_iterations=config.max_iterations,
            max_active=config.subagent_max_active,
            workspace=WORKSPACE,
            bus=bus,
            tool_factories={
                "web_fetch": lambda task_dir: WebFetchTool(
                    allow_domains=config.web_fetch_allow_domains),
                **(
                    {"web_search": lambda task_dir: WebSearchTool(
                        api_key=config.web_search_api_key or config.api_key)}
                    if config.web_search_enabled else {}
                ),
                "shell": lambda task_dir: ShellTool(
                    safety_enabled=config.shell_safety_enabled,
                    restore_enabled=config.shell_restore_enabled,
                    restore_dir=config.shell_restore_dir or str(WORKSPACE / "restore"),
                    working_dir=str(task_dir),
                ),
            },
        )
        tools.register(SpawnTool(
            spawn_runtime,
            context_provider=lambda: (loop.current_channel,
                                      loop.current_chat_id),
        ))
        tools.register(SpawnManageTool(spawn_runtime))

    # 外部目录插件（night12 plug12-external-e2e）：plugins_dir 非空时加载
    # 目录内单文件插件（目录不存在=静默零加载；外部插件恒注册在内置
    # 四件之后、目录内按文件名排序）
    if config.plugins_dir:
        loop.load_external_plugins(config.plugins_dir)

    if not config.persona_v2_enabled and config.autonomy_lookup_enabled:
        from agent.autonomy import AutonomyStore
        for plugin in loop._plugins.plugins:
            if plugin.name == "exploration":
                plugin.autonomy_store = AutonomyStore(WORKSPACE / "data" / "autonomy.db")

    if not config.persona_v2_enabled and config.autonomy_communication_enabled:
        if not (config.expression_v2_enabled and config.natural_expression_enabled and config.schedule_targets):
            raise ValueError("unified communication requires v2 natural expression, targets and authoritative settlement")
        from agent.autonomy import AutonomyStore
        from agent.autonomy_delivery import AutonomyDeliveryGate
        communication_gate = AutonomyDeliveryGate(
            AutonomyStore(WORKSPACE / "data" / "autonomy.db"),
            send_enabled=config.autonomy_send_enabled)
        producers = {p.name:p for p in loop._plugins.plugins if p.name in {'wake','exploration'}}
        def communication_ready(msg, now, transport=False):
            meta = getattr(msg,'metadata',{}) or {}
            origin = getattr(msg,'sender',None) or meta.get('source_kind')
            if origin not in producers:
                with communication_gate.store.connect() as db:
                    row=db.execute('SELECT origin FROM communication_expressions WHERE expression_id=?',(meta.get('expression_id'),)).fetchone()
                origin=row[0] if row else None
            producer=producers.get(origin)
            if producer is None:return False
            epoch=now.timestamp()
            if f'{msg.channel}:{msg.chat_id}' not in governance.targets:return False
            if producer._in_quiet_window(epoch) or governance.cooldown_active(epoch) or governance.daily_cap_active(epoch):return False
            affect=getattr(producer,'_affect_store',None)
            if affect is not None and affect.is_suppressed('negative_signal',now=epoch):return False
            day=datetime.fromtimestamp(epoch).strftime('%Y-%m-%d')
            counts=getattr(producer,'_push_counts',{}) if origin=='wake' else producer._share_counts
            cap=producer._daily_cap
            pace=getattr(producer,'_pace_readend',None)
            if pace is not None:cap=pace.effective_cap(cap,source=origin,now=epoch)
            if 0<cap<=counts.get(day,0):return False
            if not transport and v2_delivery_ledger.in_flight(today=day)>0:return False
            recent=store._conn.execute("SELECT created_at FROM events WHERE role='user' AND chat_id=? AND channel=? AND (event_kind IS NULL OR event_kind!='programmatic_task') ORDER BY id DESC LIMIT 1",(msg.chat_id,msg.channel)).fetchone()
            if recent and epoch-datetime.fromisoformat(recent[0]).timestamp()<120:return False
            return True
        communication_gate.ready=communication_ready
        settlement_coordinator.subscribe_result("autonomy_communication", communication_gate.settle)
        bus.subscribe_outbound_guard(communication_gate.allow_outbound)
        from agent.plugins.builtin.autonomy_communication_plugin import AutonomyCommunicationPlugin
        loop.register_plugin(AutonomyCommunicationPlugin(communication_gate,v2_delivery_ledger))
        for plugin in loop._plugins.plugins:
            if plugin.name in {"wake", "exploration"}:
                plugin.autonomy_delivery_gate = communication_gate

    if attention_selector is not None:
        for plugin in loop._plugins.plugins:
            if plugin.name in {'wake','exploration'}:
                plugin.autonomy_attention_selector = attention_selector

    for plugin in loop._plugins.plugins:
        if plugin.name=='wake':
            plugin.autonomy_profile_managed=config.autonomy_profile_enabled
            plugin.autonomy_interest_required=bool(config.autonomy_profile_enabled
                and config.web_search_enabled and config.autonomy_lookup_enabled)
        if plugin.name=='exploration':
            plugin.autonomy_persona_managed=config.autonomy_profile_enabled
            plugin.autonomy_lookup_permitted=not config.autonomy_profile_enabled or config.autonomy_lookup_enabled
        if (config.schedule_targets and hasattr(plugin, "_persona_readend")
                and user_context_runtime_mode != "off"):
            plugin._recipient_persona_readend = _recipient_persona_readend
            plugin._recipient_persona_async_readend = _recipient_persona_async_readend

    return loop, bus


async def main(config_path: str = "config.json") -> None:
    agent_loop, bus = build_agent(config_path)
    cli = CLIChannel(bus)

    loop_task = asyncio.create_task(agent_loop.run())
    bus_task = asyncio.create_task(bus.dispatch_outbound())
    try:
        # CLI 是生命周期锚点：用户 exit / Ctrl+C / EOF 即整体收停
        await cli.run()
    finally:
        await _close_spawn_runtime(agent_loop)
        agent_loop.stop()
        bus.stop()
        await asyncio.gather(loop_task, bus_task, return_exceptions=True)


async def run_once(text: str, config_path: str = "config.json") -> None:
    """一次性模式：处理一条输入、打印回复、退出（供自动验收）。"""
    agent_loop, _bus = build_agent(config_path)
    reply = await agent_loop.handle_message(InboundMessage(
        channel="cli",
        sender="user",
        chat_id="default",
        content=text,
    ))
    print(reply.text)


def _build_telegram(config_path: str = "config.json") -> tuple[AgentLoop, MessageBus, "TelegramChannel"]:
    """装配 Telegram 渠道（run_telegram 与测试共用的纯装配函数）。"""
    from channels.telegram import TelegramChannel
    from channels.telegram_api import TelegramApi

    config = Config.load(config_path)
    agent_loop, bus = build_agent(config_path)
    # 读超时放宽到长轮询上限之上，否则 getUpdates 挂住等待时会被
    # httpx 默认 5s 读超时掐断
    api = TelegramApi(
        token=config.telegram_bot_token,
        request_timeout=float(config.telegram_poll_timeout) + 10.0,
    )
    inbox = None
    if config.telegram_delivery:
        from agent.dispatch.inbox import DeliveryInbox

        inbox = DeliveryInbox("data/inbox-telegram.db")
    channel = TelegramChannel(
        bus=bus,
        api=api,
        allow_from=config.telegram_allow_from,
        send_interval_s=config.telegram_send_interval_s,
        poll_timeout_s=config.telegram_poll_timeout,
        live_edit=config.telegram_live_edit,
        interrupt=agent_loop.interrupt,
        markdown=config.telegram_markdown,
        allow_groups=config.telegram_allow_groups,
        bot_username=config.telegram_bot_username,
        inbox=inbox,
    )
    return agent_loop, bus, channel


def run_telegram(config_path: str = "config.json") -> None:
    """Telegram 启动入口。telegram_bot_token 为空即拒绝启动（fail-closed）。"""
    config = Config.load(config_path)
    if not config.telegram_bot_token:
        logger.error(
            "telegram_bot_token 为空：Bot API 无 token 无法工作，拒绝启动"
            "（请在 config.json 配置 telegram_bot_token）",
        )
        sys.exit(1)
    # bot 运行需要看得见的日志（收发/拒绝/退避），INFO 起步
    logging.getLogger().setLevel(logging.INFO)

    async def _run() -> None:
        # Python 3.9：asyncio.Event/Queue 构造时绑定 loop，装配须在
        # asyncio.run 的事件循环内完成
        agent_loop, bus, channel = _build_telegram(config_path)
        loop_task = asyncio.create_task(agent_loop.run())
        bus_task = asyncio.create_task(bus.dispatch_outbound())
        delta_task = asyncio.create_task(bus.dispatch_deltas())
        poll_task = asyncio.create_task(channel.run_polling())
        try:
            # 轮询是生命周期锚点：Ctrl+C 中断 poll_task 即整体收停
            await poll_task
        finally:
            await _close_spawn_runtime(agent_loop)
            agent_loop.stop()
            bus.stop()
            await asyncio.gather(
                loop_task, bus_task, delta_task, poll_task,
                return_exceptions=True,
            )

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        # Ctrl+C 停止轮询：收停已在 _run 的 finally 完成，这里干净退出
        logger.info("Telegram 渠道已停止")


def _build_qq(config_path: str = "config.json") -> tuple[AgentLoop, MessageBus, "QQChannel"]:
    """装配 QQ 渠道（run_qq 与测试共用的纯装配函数）。"""
    from channels.qq import QQChannel
    from channels.qq_api import OneBotClient

    config = Config.load(config_path)
    agent_loop, bus = build_agent(config_path)
    client = OneBotClient(
        url=config.qq_ws_url,
        access_token=config.qq_access_token,
    )
    inbox = None
    if config.qq_delivery:
        from agent.dispatch.inbox import DeliveryInbox

        inbox = DeliveryInbox("data/inbox-qq.db")
    channel = QQChannel(
        bus=bus,
        client=client,
        bot_uin=config.qq_bot_uin,
        allow_from=config.qq_allow_from,
        groups=config.qq_groups,
        interrupt=agent_loop.interrupt,
        images=config.qq_images,
        inbox=inbox,
        # 出站结构化纯文本排版（night32-md-formatter）：默认开
        plain_text=config.qq_plain_text,
    )
    return agent_loop, bus, channel


def run_qq(config_path: str = "config.json") -> None:
    """QQ 启动入口。qq_ws_url / qq_bot_uin 任一为空即拒绝启动（fail-closed）。"""
    config = Config.load(config_path)
    if not config.qq_ws_url or not config.qq_bot_uin:
        logger.error(
            "qq_ws_url / qq_bot_uin 为空：无 NapCat 正向 WS 地址或 bot QQ 号"
            "无法工作，拒绝启动（请在 config.json 配置 qq_ws_url 与 qq_bot_uin）",
        )
        sys.exit(1)
    # bot 运行需要看得见的日志（收发/拒绝/重连），INFO 起步
    logging.getLogger().setLevel(logging.INFO)

    async def _run() -> None:
        # Python 3.9：asyncio.Event/Queue 构造时绑定 loop，装配须在
        # asyncio.run 的事件循环内完成
        agent_loop, bus, channel = _build_qq(config_path)
        loop_task = asyncio.create_task(agent_loop.run())
        bus_task = asyncio.create_task(bus.dispatch_outbound())
        channel_task = asyncio.create_task(channel.run())
        try:
            # 渠道连接循环是生命周期锚点：Ctrl+C 中断即整体收停
            await channel_task
        finally:
            await _close_spawn_runtime(agent_loop)
            agent_loop.stop()
            bus.stop()
            await asyncio.gather(loop_task, bus_task, channel_task,
                                 return_exceptions=True)

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        # Ctrl+C 停止连接循环：收停已在 _run 的 finally 完成，这里干净退出
        logger.info("QQ 渠道已停止")


def _build_qqbot(config_path: str = "config.json") -> tuple[AgentLoop, MessageBus, "QQBotChannel"]:
    """装配 QQ 官方机器人渠道（run_qqbot 与测试共用的纯装配函数）。

    凭据校验 fail-closed：qqbot_app_id / qqbot_client_secret 任一为空即
    拒绝启动（无凭据无法认证），且先于 build_agent（不得被触达）。
    """
    config = Config.load(config_path)
    if not config.qqbot_app_id or not config.qqbot_client_secret:
        logger.error(
            "qqbot_app_id / qqbot_client_secret 为空：无凭据无法认证官方 "
            "QQBot，拒绝启动（请在 config.json 配置 q.qq.com 开放平台的 "
            "qqbot_app_id 与 qqbot_client_secret）",
        )
        sys.exit(1)
    from channels.qqbot import QQBotChannel
    from channels.qqbot_api import QQBotApi

    agent_loop, bus = build_agent(config_path)
    api = QQBotApi(
        app_id=config.qqbot_app_id,
        client_secret=config.qqbot_client_secret,
    )
    inbox = None
    if config.qqbot_delivery:
        from agent.dispatch.inbox import DeliveryInbox

        inbox = DeliveryInbox("data/inbox-qqbot.db")
    channel = QQBotChannel(
        bus=bus, api=api, allow_from=config.qqbot_allow_from,
        stream_preview=config.qqbot_stream_preview,
        interrupt=agent_loop.interrupt,
        inbox=inbox,
        plain_text=config.qqbot_plain_text,
    )
    return agent_loop, bus, channel


def run_qqbot(config_path: str = "config.json") -> None:
    """QQ 官方机器人启动入口（凭据校验在 _build_qqbot 内先于装配）。"""
    # bot 运行需要看得见的日志（收发/拒绝/重连），INFO 起步
    logging.getLogger().setLevel(logging.INFO)

    async def _run() -> None:
        # Python 3.9：asyncio.Event/Queue 构造时绑定 loop，装配须在
        # asyncio.run 的事件循环内完成
        agent_loop, bus, channel = _build_qqbot(config_path)
        loop_task = asyncio.create_task(agent_loop.run())
        bus_task = asyncio.create_task(bus.dispatch_outbound())
        delta_task = asyncio.create_task(bus.dispatch_deltas())
        channel_task = asyncio.create_task(channel.run())
        try:
            # 渠道连接循环是生命周期锚点：Ctrl+C 中断即整体收停
            await channel_task
        finally:
            await _close_spawn_runtime(agent_loop)
            agent_loop.stop()
            bus.stop()
            await asyncio.gather(loop_task, bus_task, delta_task, channel_task,
                                 return_exceptions=True)

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        # Ctrl+C 停止连接循环：收停已在 _run 的 finally 完成，这里干净退出
        logger.info("QQBot 渠道已停止")


def run_web(config_path: str = "config.json", port: int | None = None) -> None:
    """Web 启动入口：build_agent → create_app → uvicorn（仅监听本机回环）。

    fastapi/uvicorn/dispatch 在分支内 import：veda-reset 等路径不加载
    Web 运行时。E5：装配 durable inbox 账本（默认 data/inbox.db），
    sharded/delta_bytes 来自 config（sharded 默认关——E4 直连零回归）。
    """
    import uvicorn

    from agent.dispatch.inbox import DeliveryInbox
    from channels.web import create_app

    config = Config.load(config_path)
    agent_loop, _bus = build_agent(config_path)
    inbox = DeliveryInbox()
    app = create_app(
        agent_loop,
        inbox=inbox,
        sharded=config.delivery_sharded,
        delta_bytes=config.delivery_delta_bytes,
        stream_deltas=config.web_stream_delta,
        data_dir=Path(config.db_path).parent,
    )
    # host 来自 config.web_host（默认 127.0.0.1），本机单用户、无鉴权
    uvicorn.run(app, host=config.web_host, port=port or config.web_port)


def run_observability(
    config_path: str, port: int | None = None, data_dir: str | None = None,
) -> None:
    import uvicorn

    from channels.web import create_observability_app

    config = Config.load(config_path)
    resolved_data_dir = Path(data_dir) if data_dir is not None else Path(config.db_path).parent
    uvicorn.run(create_observability_app(resolved_data_dir), host=config.web_host, port=port or 8080)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="isla", description="Isla 虚拟人核心")
    parser.add_argument(
        "--once", metavar="TEXT", default=None,
        help="一次性模式：处理一条输入、打印回复后退出",
    )
    parser.add_argument(
        "--web", action="store_true",
        help="以 Web Chat 渠道启动（FastAPI + WebSocket 单页 UI）",
    )
    parser.add_argument(
        "--observability", action="store_true",
        help="只启动观测面板（默认端口 8080）",
    )
    parser.add_argument("--data-dir", help="观测面板读取的数据库目录")
    parser.add_argument(
        "--telegram", action="store_true",
        help="以 Telegram Bot 渠道启动（需在 config.json 配置 telegram_bot_token）",
    )
    parser.add_argument(
        "--qq", action="store_true",
        help="以 QQ Bot 渠道启动（需 NapCat 正向 WS 地址与 bot QQ 号，"
             "见 config.json 的 qq_ws_url / qq_bot_uin）",
    )
    parser.add_argument(
        "--qqbot", action="store_true",
        help="以 QQ 官方机器人渠道启动（需在 config.json 配置 q.qq.com "
             "开放平台的 qqbot_app_id / qqbot_client_secret）",
    )
    parser.add_argument(
        "--port", type=int, default=None,
        help="Web 端口（默认取 config 的 web_port=8000）",
    )
    parser.add_argument("config", nargs="?", default="config.json",
                        help="配置文件路径（默认 config.json）")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = sys.argv[1:]

    # 恢复命令在加载任何运行时依赖前分发
    if args and args[0] == "veda-reset":
        run_veda_reset()
        sys.exit(0)

    ns = parse_args(args)
    if not Path(ns.config).exists():
        print(f"找不到配置文件 {ns.config!r}，请先复制 config.example.json 为 config.json 并填写 API Key。")
        sys.exit(1)

    if ns.observability:
        run_observability(ns.config, ns.port, ns.data_dir)
    elif ns.web:
        run_web(ns.config, ns.port)
    elif ns.telegram:
        run_telegram(ns.config)
    elif ns.qq:
        run_qq(ns.config)
    elif ns.qqbot:
        run_qqbot(ns.config)
    elif ns.once is not None:
        asyncio.run(run_once(ns.once, ns.config))
    else:
        asyncio.run(main(ns.config))
