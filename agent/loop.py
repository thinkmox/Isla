from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING

from bus.events import InboundMessage
from bus.queue import MessageBus
from agent.outbound import OutboundMessage
from agent.prompting import PromptAssembler
from agent.provider import LLMProvider
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from agent.memory.engine import MemoryEngine

logger = logging.getLogger(__name__)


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
        self._running = False
        self._history: dict[str, list[dict]] = {}  # session_key → OpenAI messages

    async def run(self) -> None:
        self._running = True
        logger.info("AgentLoop 启动")
        while self._running:
            try:
                msg = await asyncio.wait_for(self.bus.consume_inbound(), timeout=1.0)
                try:
                    response = await self.handle_message(msg)
                    await self.bus.publish_outbound(response)
                except Exception as e:
                    logger.error(f"处理消息出错: {e}", exc_info=True)
                    await self.bus.publish_outbound(OutboundMessage(
                        channel=msg.channel,
                        role="assistant",
                        text=f"出错：{e}",
                    ))
            except asyncio.TimeoutError:
                continue

    def stop(self) -> None:
        self._running = False
        logger.info("AgentLoop 停止")

    async def handle_message(self, msg: InboundMessage) -> OutboundMessage:
        """处理一条入站消息，返回结构化 turn 输出（供 --once 模式复用）。"""
        return await self._process(msg)

    # ── 私有方法 ──────────────────────────────────────────────────

    async def _process(self, msg: InboundMessage) -> OutboundMessage:
        history = self._history.get(msg.session_key)
        if history is None:
            # 新会话：从事件存储恢复历史，重启后会话仍在
            history = self._restore_history(msg.channel)
            self._history[msg.session_key] = history
        history.append({"role": "user", "content": msg.content})
        self._log_event(msg.channel, "user", msg.content)

        # 读写闭环：LLM 调用前召回（pre-turn 查询），结果既注入 prompt
        # 也以内存传递供 commit 复用（RetrievalTicket 语义的简化）。
        ctx = {"channel": msg.channel}
        hits = None
        if self.memory is not None:
            hits = self.memory.recall(msg.content)
            ctx["memory_block"] = self.memory.context_block(hits)

        reply = await self._run_agent_loop(history, ctx=ctx)
        stored = self._log_event(msg.channel, "assistant", reply, delivery_status="delivered")

        if self.memory is not None:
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
            except Exception as e:
                # 记忆故障不拖垮对话回合（参考事件解耦的容错语义）
                logger.error(f"记忆 commit 失败: {e}", exc_info=True)

        return OutboundMessage(
            channel=msg.channel, role="assistant", text=reply,
            seq=stored.seq if stored is not None else None,
            delivery_status="delivered",
        )

    def _restore_history(self, channel: str) -> list[dict]:
        if self.session_store is None:
            return []
        return [
            {"role": e.role, "content": e.text}
            for e in self.session_store.load_history(channel)
            if e.role in ("user", "assistant")
        ]

    def _log_event(self, channel: str, role: str, text: str,
                   delivery_status: str = "received") -> OutboundMessage | None:
        if self.session_store is None:
            return None
        return self.session_store.append_event(OutboundMessage(
            channel=channel, role=role, text=text, delivery_status=delivery_status,
        ))

    async def _run_agent_loop(self, history: list[dict], ctx: dict | None = None) -> str:
        """迭代调用 LLM，直到无工具调用或达到上限"""
        ctx = ctx or {}
        # system prompt 由组装块按 priority 渲染；未装配块时退回 provider 默认
        system = self.prompts.render_system(ctx) if self.prompts is not None else None
        for _ in range(self.max_iterations):
            response = await self.provider.chat(
                messages=history,
                tools=self.tools.get_schemas(),
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
            )

            if response.tool_calls:
                # assistant 消息（含 tool_calls 字段）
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
            else:
                history.append({"role": "assistant", "content": response.content})
                return response.content or "（无响应）"

        return "（已达到最大迭代次数）"
