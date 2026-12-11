"""插件契约 v1.2：核心=指挥器、功能=插件。

契约即 ABI：钩子签名自内置四件消费者（compaction/memory/
consolidation/alarm）使用起冻结于 NOTES/plugin-assumptions.md，变更须新 night 立项
并升 API 版本记录。v1.1 新增异步生命周期钩子 start。v1.2 新增入站、
工具调用、出站与投递回执中间件。普通插件钩子对 history 只读；唯一特权钩子
transform_history 仅限声明 rewrites_history=True 的插件（内置件中仅
compaction）。任何插件不得绕过 night11 历史终闸——终闸
（_sanitize_history）在 _chat_with_fallback 入口，先于一切插件产物
生效，保持核心不动。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from inspect import Parameter, signature
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.provider import LLMProvider
    from bus.queue import MessageBus


def structured_chat_options(chat, **extra) -> dict:
    """Disable thinking and pass optional arguments accepted by this chat callable."""
    extra["thinking_enabled"] = False
    try:
        params = signature(chat).parameters
    except (TypeError, ValueError):
        return {}
    if any(param.kind == Parameter.VAR_KEYWORD for param in params.values()):
        return extra
    return {
        key: value for key, value in extra.items()
        if key in params and params[key].kind in (
            Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
    }


async def chat_structured(provider, *, messages: list, tools: list, model: str,
                          max_tokens: int, system: str | None = None, **extra):
    chat = provider.chat
    return await chat(messages=messages, tools=tools, model=model,
                      max_tokens=max_tokens, system=system,
                      **structured_chat_options(chat, **extra))


@dataclass(frozen=True)
class PluginContext:
    """插件生命周期上下文：loop 核心组件的只读引用（惰性初始化时构造）。"""

    bus: "MessageBus"
    provider: "LLMProvider"
    model: str
    max_tokens: int


class TurnHandle:
    """单回合插件交接柄：_process 在 user 消息追加与 seqs 对齐后构造。

    history/seqs 与 loop 内部平行字典同对象（transform_history 特权插件
    就地改写，不换对象）；isolated 回合使用本轮自己的平行列表。
    ctx 为本回合 prompt 注入 dict；reply 在
    after_turn 阶段已填；scratch 为按插件 name 命名空间的每回合暂存区
    （分发时替换为当前插件自己的 dict，插件间互不可见，回合结束即弃）。
    """

    def __init__(self, *, msg, session_key: str, channel: str,
                 history: list, seqs: list, ctx: dict, isolated: bool = False) -> None:
        self.msg = msg
        self.session_key = session_key
        self.channel = channel
        self.history = history
        self.seqs = seqs
        self.ctx = ctx
        self.isolated = isolated
        self.reply = None
        self._scratch_store: dict[str, dict] = {}
        self.scratch: dict = {}

    def scratch_for(self, plugin_name: str) -> dict:
        """取（或建）指定插件命名空间的暂存 dict（注册表分发时调用）。"""
        return self._scratch_store.setdefault(plugin_name, {})


@dataclass
class ToolCallContext:
    """Mutable tool arguments and result shared by the middleware chain."""

    name: str
    arguments: dict
    tool_call_id: str = ""
    session_key: str = ""
    channel: str = ""
    programmatic: bool = False
    turn: TurnHandle | None = None
    blocked_result: str | None = None
    result: str | None = None


class Plugin(ABC):
    """系统功能插件基类。

    钩子全空默认——插件只实现关心的钩子。普通插件钩子对 history 只读；
    transform_history 是唯一特权钩子，仅 rewrites_history=True 者被分发，
    可就地改写 history 与 seqs（失败同统一错误隔离政策：warning 后本
    回合继续使用完整历史）。
    """

    # 唯一抽象成员：插件唯一名（scratch 命名空间键、错误日志标识）
    @property
    @abstractmethod
    def name(self) -> str:
        """插件唯一名。"""

    # 特权声明：仅 True 的实例被分发 transform_history
    rewrites_history: bool = False

    # ── 生命周期（同步、幂等空默认） ──────────────────────────────

    def initialize(self, ctx: PluginContext) -> None:
        """惰性初始化（首条消息处理前 / run() 启动前恰好一次）。"""

    def terminate(self) -> None:
        """loop.stop() 逆序调用一次。"""

    async def start(self, ctx: PluginContext) -> None:
        """常驻任务启动钩子（v1.1，night13）：AgentLoop.run() 启动后
        按注册序恰一次调用——插件在此创建自己的常驻 asyncio 任务
        （如 scheduler 的 timer 循环）；任务取消由插件在 terminate()
        （同步、幂等）自行 task.cancel()。handle_message 直调路径
        不触发 start（无 bus 场景零改动）。"""

    # ── 回合钩子（async；history 只读，transform_history 见特权声明） ──

    async def before_turn(self, turn: TurnHandle) -> None:
        """user 消息入史后、provider 调用前（recall/档案预取注入 ctx）。"""

    async def transform_history(self, turn: TurnHandle) -> None:
        """特权改写钩子：仅 rewrites_history=True 者被分发（压缩门位置）。"""

    async def after_turn(self, turn: TurnHandle) -> None:
        """reply 产出与事件落库后（commit/计数触发的位置）；turn.reply 已填。"""

    async def post_turn(self, turn: TurnHandle) -> None:
        """用回合快照执行收尾工作，常驻循环在发布回复后分发。"""

    # ── Middleware (v1.2) ─────────────────────────────────────────

    async def on_inbound(self, msg) -> object | None:
        """Return an InboundMessage to rewrite input or an OutboundMessage to end the turn."""
        return None

    async def before_tool_call(self, call: ToolCallContext) -> None:
        """Inspect or rewrite arguments, or set blocked_result to skip execution."""

    async def after_tool_call(self, call: ToolCallContext) -> None:
        """Inspect or replace the result that will be appended to history."""

    async def before_outbound(self, response, msg) -> object | None:
        """Return an OutboundMessage to replace the response, or None to keep it."""
        return None

    async def on_delivery_receipt(self, expression_id: str, status: str) -> None:
        """Observe a delivery receipt broadcast by the message bus."""

    # ── 事件钩子（async） ─────────────────────────────────────────

    async def on_error(self, msg, exc: BaseException) -> None:
        """run() 单条消息处理失败时分发（自报警的位置）。"""

    async def on_restore(self, channel: str, history: list,
                         seqs: list, session_key: str = "") -> None:
        """事件库重建 history/seqs 后分发（checkpoint 前缀插入的位置）；
        可就地改写传入的两个列表。session_key=目标会话键（checkpoint
        按它精确匹配；空串=渠道级，旧渠道级摘要不应用到具体会话）。"""

    async def on_session_evicted(self, session_key: str) -> None:
        """会话 LRU 淘汰时分发（插件清理 per-session 状态的位置）。"""

    # ── 贡献钩子（同步；惰性初始化后一次性登记） ──────────────────

    def contribute_tools(self) -> list:
        """返回一次性注册进 ToolRegistry 的工具实例列表。"""
        return []

    def contribute_prompt_blocks(self) -> list:
        """返回一次性加进 PromptAssembler 的块（prompts 未装配时忽略）。"""
        return []
