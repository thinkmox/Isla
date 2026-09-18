"""
LLM Provider — OpenAI 兼容格式（流式）
支持所有兼容 OpenAI Chat Completions API 的服务：DeepSeek、Qwen、OpenAI 等。
api_key / base_url 由 main.py 从 agent/config.py 读取后注入；
工具以原生 function calling 的 tools 参数传递。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMProvider:

    #: 能力开关：chat 支持 keyword-only on_delta 流式回调（loop 以
    #: getattr(provider, "streams_deltas", False) 判定后传参）
    streams_deltas = True

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        system_prompt: str = "",
    ) -> None:
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._system = system_prompt

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict],
        model: str,
        max_tokens: int,
        system: str | None = None,
        *,
        on_delta=None,
    ) -> LLMResponse:
        # system prompt：优先用调用方按组装块渲染的文本，否则退回构造时的固定提示
        sys_text = self._system if system is None else system
        full_messages = (
            [{"role": "system", "content": sys_text}, *messages]
            if sys_text else messages
        )
        kwargs: dict = dict(model=model, max_tokens=max_tokens, messages=full_messages)
        if tools:
            kwargs["tools"] = tools  # 已是 OpenAI function calling 格式，直接传

        # 流式响应：逐 chunk 累积文本与工具调用，结束后组装完整 LLMResponse
        stream = await self._client.chat.completions.create(**kwargs, stream=True)
        content_parts: list[str] = []
        pending: dict[int, dict] = {}  # tool_call index → {id, name, arguments}

        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta is None:
                continue
            if delta.content:
                content_parts.append(delta.content)
                # 仅正文分片走 on_delta（tool_calls 增量不发）
                if on_delta is not None:
                    await on_delta(delta.content)
            for tc in delta.tool_calls or []:
                slot = pending.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                if tc.id:
                    slot["id"] = tc.id
                if tc.function is not None:
                    if tc.function.name:
                        slot["name"] += tc.function.name
                    if tc.function.arguments:
                        slot["arguments"] += tc.function.arguments

        tool_calls: list[ToolCall] = []
        for index in sorted(pending):
            slot = pending[index]
            # 模型侧错误或截断会产生非法 JSON：记录后抛出，由上层统一报错
            arguments = json.loads(slot["arguments"] or "{}")
            tool_calls.append(ToolCall(id=slot["id"], name=slot["name"], arguments=arguments))

        return LLMResponse(content="".join(content_parts) or None, tool_calls=tool_calls)
