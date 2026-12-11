"""插件注册表 + 外部目录加载（night12 plug12-contract）。

统一错误隔离政策（一处实现，替换现状四处手写容错）：单插件钩子异常
→ warning 带插件名 → 跳过该插件本钩子 → 其余插件与本回合照常。
分发顺序 = 注册顺序（确定性）：内置最终注册顺序 compaction → memory →
consolidation → alarm，外部目录插件恒在其后、目录内按文件名排序。
外部加载纯 stdlib importlib 单文件导入：无依赖解析、无 manifest、
无版本协商、无热插拔（重启即重载）。
"""
from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

from agent.outbound import OutboundMessage
from agent.plugins.base import Plugin, PluginContext, ToolCallContext, TurnHandle
from bus.events import InboundMessage

logger = logging.getLogger(__name__)


class PluginRegistry:
    """按注册序保存插件并分发钩子；错误隔离见模块 docstring。"""

    def __init__(self) -> None:
        self._plugins: list[Plugin] = []
        self._initialized = False
        self._started = False
        self._terminated = False

    @property
    def plugins(self) -> list:
        return list(self._plugins)

    @property
    def initialized(self) -> bool:
        return self._initialized

    def register(self, plugin: Plugin) -> None:
        self._plugins.append(plugin)

    # ── 生命周期 ──────────────────────────────────────────────────

    def initialize_all(self, ctx: PluginContext) -> None:
        """全部插件 initialize（同步）；初始化失败按统一错误隔离政策
        记 warning，不阻断其余插件与钩子分发。"""
        if self._initialized:
            return
        self._initialized = True
        for plugin in self._plugins:
            try:
                plugin.initialize(ctx)
            except Exception as e:
                logger.warning(
                    f"插件 {plugin.name} initialize 失败（跳过，钩子照常分发）: {e}",
                    exc_info=True)

    def terminate_all(self) -> None:
        """逆序 terminate；幂等（二次调用 no-op）。"""
        if self._terminated:
            return
        self._terminated = True
        for plugin in reversed(self._plugins):
            try:
                plugin.terminate()
            except Exception as e:
                logger.warning(
                    f"插件 {plugin.name} terminate 异常: {e}", exc_info=True)

    async def start_all(self, ctx: PluginContext) -> None:
        """全部插件 start（v1.1，night13）：run() 启动后按注册序恰一次
        调用——插件在此创建常驻 asyncio 任务。一次性幂等（重复调用
        no-op）；单插件异常按统一错误隔离政策：warning 带插件名、
        继续其余。handle_message 直调路径不经本方法。"""
        if self._started:
            return
        self._started = True
        for plugin in self._plugins:
            try:
                await plugin.start(ctx)
            except Exception as e:
                logger.warning(
                    f"插件 {plugin.name} start 失败（跳过，其余照常）: {e}",
                    exc_info=True)

    # ── 钩子分发（统一错误隔离） ──────────────────────────────────

    async def dispatch_before_turn(self, turn: TurnHandle) -> None:
        for plugin in self._plugins:
            try:
                turn.scratch = turn.scratch_for(plugin.name)
                await plugin.before_turn(turn)
            except Exception as e:
                logger.warning(
                    f"插件 {plugin.name} before_turn 异常（跳过本钩子）: {e}",
                    exc_info=True)

    async def dispatch_transform_history(self, turn: TurnHandle) -> None:
        # 特权钩子：仅声明 rewrites_history=True 的实例被分发
        for plugin in self._plugins:
            if not plugin.rewrites_history:
                continue
            try:
                turn.scratch = turn.scratch_for(plugin.name)
                await plugin.transform_history(turn)
            except Exception as e:
                logger.warning(
                    f"插件 {plugin.name} transform_history 异常（本回合继续"
                    f"完整历史）: {e}", exc_info=True)

    async def dispatch_after_turn(self, turn: TurnHandle) -> None:
        for plugin in self._plugins:
            try:
                turn.scratch = turn.scratch_for(plugin.name)
                await plugin.after_turn(turn)
            except Exception as e:
                logger.warning(
                    f"插件 {plugin.name} after_turn 异常（跳过本钩子）: {e}",
                    exc_info=True)

    async def dispatch_post_turn(self, turn: TurnHandle) -> None:
        for plugin in self._plugins:
            try:
                turn.scratch = turn.scratch_for(plugin.name)
                await plugin.post_turn(turn)
            except Exception as e:
                logger.warning("插件 %s post_turn 异常: %s", plugin.name, e,
                               exc_info=True)

    async def dispatch_on_inbound(self, msg: InboundMessage) -> InboundMessage | OutboundMessage:
        for plugin in self._plugins:
            try:
                replacement = await plugin.on_inbound(msg)
            except Exception as e:
                logger.warning("插件 %s on_inbound 异常: %s", plugin.name, e, exc_info=True)
                continue
            if isinstance(replacement, OutboundMessage):
                return replacement
            if isinstance(replacement, InboundMessage):
                msg = replacement
        return msg

    async def dispatch_before_tool_call(self, call: ToolCallContext) -> None:
        for plugin in self._plugins:
            if call.blocked_result is not None:
                break
            try:
                if call.turn is not None:
                    call.turn.scratch = call.turn.scratch_for(plugin.name)
                await plugin.before_tool_call(call)
            except Exception as e:
                logger.warning("插件 %s before_tool_call 异常: %s", plugin.name, e, exc_info=True)

    async def dispatch_after_tool_call(self, call: ToolCallContext) -> None:
        for plugin in self._plugins:
            try:
                if call.turn is not None:
                    call.turn.scratch = call.turn.scratch_for(plugin.name)
                await plugin.after_tool_call(call)
            except Exception as e:
                logger.warning("插件 %s after_tool_call 异常: %s", plugin.name, e, exc_info=True)

    async def dispatch_before_outbound(self, response: OutboundMessage,
                                       msg: InboundMessage) -> OutboundMessage:
        for plugin in self._plugins:
            try:
                replacement = await plugin.before_outbound(response, msg)
            except Exception as e:
                logger.warning("插件 %s before_outbound 异常: %s", plugin.name, e, exc_info=True)
                continue
            if isinstance(replacement, OutboundMessage):
                response = replacement
        return response

    async def dispatch_on_delivery_receipt(self, expression_id: str, status: str) -> None:
        for plugin in self._plugins:
            try:
                await plugin.on_delivery_receipt(expression_id, status)
            except Exception as e:
                logger.warning("插件 %s on_delivery_receipt 异常: %s", plugin.name, e, exc_info=True)

    async def dispatch_on_error(self, msg, exc: BaseException) -> None:
        for plugin in self._plugins:
            try:
                await plugin.on_error(msg, exc)
            except Exception as e:
                logger.warning(
                    f"插件 {plugin.name} on_error 异常（跳过本钩子）: {e}",
                    exc_info=True)

    async def dispatch_on_restore(self, channel: str, history: list,
                                  seqs: list,
                                  session_key: str = "") -> None:
        for plugin in self._plugins:
            try:
                await plugin.on_restore(channel, history, seqs,
                                        session_key=session_key)
            except TypeError:
                # 外部插件旧签名 on_restore(channel, history, seqs)：
                # 降级按渠道级调用（checkpoint 目标绑定是内置件语义）
                try:
                    await plugin.on_restore(channel, history, seqs)
                except Exception as e:
                    logger.warning(
                        f"插件 {plugin.name} on_restore 异常（跳过本钩子）: {e}",
                        exc_info=True)
            except Exception as e:
                logger.warning(
                    f"插件 {plugin.name} on_restore 异常（跳过本钩子）: {e}",
                    exc_info=True)

    async def dispatch_on_session_evicted(self, session_key: str) -> None:
        for plugin in self._plugins:
            try:
                await plugin.on_session_evicted(session_key)
            except Exception as e:
                logger.warning(
                    f"插件 {plugin.name} on_session_evicted 异常（跳过本钩子）: {e}",
                    exc_info=True)

    # ── 外部目录加载（importlib 单文件，纯 stdlib） ───────────────

    def load_external_plugins(self, path) -> int:
        """加载目录内单文件插件：目录不存在/非目录=静默零加载；目录内
        按文件名排序逐个导入，找本文件定义的 Plugin 子类实例化并
        register；单文件失败 warning+skip 不炸。返回注册的插件数。"""
        directory = Path(path)
        if not directory.is_dir():
            return 0
        count = 0
        for file in sorted(directory.glob("*.py")):
            try:
                count += self._load_plugin_file(file)
            except Exception as e:
                logger.warning(
                    f"外部插件文件加载失败（跳过）: {file.name}: {e}",
                    exc_info=True)
        return count

    def _load_plugin_file(self, file: Path) -> int:
        spec = importlib.util.spec_from_file_location(
            f"_isla_external_plugin_{file.stem}", file)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        count = 0
        for obj in vars(module).values():
            if (isinstance(obj, type) and issubclass(obj, Plugin)
                    and obj.__module__ == module.__name__):
                self.register(obj())
                count += 1
        return count
