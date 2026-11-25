"""compaction 插件（night12 plug12-compaction 自 agent/loop.py 迁入）。

transform_history 可按请求投影后的大小判断水位，并同步替换 history/seqs
的摘要前缀。on_restore 从目标会话的 checkpoint 恢复摘要及其后的事件。

恢复截断等价性：现行恢复 = load_history(since_seq=S, limit=100)（尾部
窗口内过滤）；插件改为 load 全量尾部窗口后在头部就地截去 seq ≤ S 的
事件——「先过滤后取尾」与「先取尾后截头」在 seq 升序事件上逐条一致
（窗口内 seq≤S 的头部事件即被摘要覆盖部分）。
"""
from __future__ import annotations

import inspect
import logging

from agent.context_dehydration import estimate_rich_messages_tokens
from agent.plugins.base import Plugin, PluginContext, TurnHandle

logger = logging.getLogger(__name__)


class CompactionPlugin(Plugin):
    """长对话压缩插件：特权改写 history/seqs（唯一 rewrites_history 者）。"""

    name = "compaction"
    rewrites_history = True  # 特权声明：唯一被分发 transform_history 的内置件

    def __init__(self, manager, share_identity_of=None, project_history=None) -> None:
        self._manager = manager
        # (channel, seq) → 分享表达 ID 的可信映射（设计二：覆盖身份精
        # 确集合的来源；None = 该代 coverage_version=0 旧语义）。
        # AgentLoop 构造时以事件库读端闭包注入（session_store 后设亦
        # 生效——闭包按调用时读取）。
        self._share_identity_of = share_identity_of
        self._project_history = project_history
        self._ctx: PluginContext | None = None

    def initialize(self, ctx: PluginContext) -> None:
        self._ctx = ctx

    async def transform_history(self, turn: TurnHandle) -> None:
        # 压缩门：调用 LLM 前按水位压缩旧历史。摘要或落盘失败不拖垮
        # 对话回合，本回合继续使用完整历史（语义逐字符等价）。
        if turn.isolated:
            return
        try:
            old_len = len(turn.history)
            options = {}
            if self._project_history is not None:
                active_start = old_len - 1
                options = {
                    "projected_history": self._project_history(turn, active_start, persist=False),
                    "estimate": estimate_rich_messages_tokens,
                    "active_start": active_start,
                }
            compacted = await self._manager.compact_if_needed(
                channel=turn.channel,
                history=turn.history,
                summarize=self._summarizer(),
                seqs=turn.seqs,
                session_key=turn.session_key,
                share_identity_of=self._share_identity_of,
                **options,
            )
            if compacted is not turn.history and compacted != turn.history:
                # The manager replaces exactly one prefix with one summary.
                summarized_count = old_len - len(compacted) + 1
                if turn.seqs is not None:
                    turn.seqs[:] = [None] + turn.seqs[summarized_count:]
                turn.history[:] = compacted
        except Exception as e:
            logger.warning(f"compaction 失败（本回合继续完整历史）: {e}", exc_info=True)

    async def on_restore(self, channel: str, history: list,
                         seqs: list, session_key: str = "") -> None:
        """checkpoint 恢复：就地截断已摘要事件 + 前插摘要前置消息
        （不落事件存储，seqs 前插 None）；无 checkpoint 时不改写。
        checkpoint 按目标会话键精确匹配（session_key）——渠道级旧摘要
        （session_key 为空的旧代行）不应用到任何具体会话。"""
        checkpoint = self._manager.latest(channel, session_key=session_key)
        if checkpoint is None:
            return
        cutoff = 0
        for s in seqs:
            if s is None or s > checkpoint.source_from_seq:
                break
            cutoff += 1
        del history[:cutoff]
        del seqs[:cutoff]
        history.insert(0, self._manager.summary_prefix_message(checkpoint.summary))
        seqs.insert(0, None)

    async def on_session_evicted(self, session_key: str) -> None:
        self._manager.on_evict(session_key)

    def _summarizer(self):
        """把 ctx.provider 适配为 compaction 的 async summarize(prompt_text)。"""
        provider, model = self._ctx.provider, self._ctx.model
        max_tokens = self._manager.config.summary_max_tokens

        async def summarize(prompt_text: str):
            try:
                parameters = inspect.signature(provider.chat).parameters.values()
            except (TypeError, ValueError):
                parameters = ()
            supports_thinking = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                or (p.name == "thinking_enabled" and p.kind in {
                    inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD})
                for p in parameters
            )
            options = {"thinking_enabled": False} if supports_thinking else {}
            response = await provider.chat(
                messages=[{"role": "user", "content": prompt_text}],
                tools=[],
                model=model,
                max_tokens=max_tokens,
                system=None,
                **options,
            )
            if (self._manager.config.reject_truncated
                    and getattr(response, "finish_reason", None) == "length"):
                return ""
            return response.content or ""

        return summarize
