"""
LLM Provider — OpenAI 兼容格式（流式）
支持所有兼容 OpenAI Chat Completions API 的服务：DeepSeek、Qwen、OpenAI 等。
api_key / base_url 由 main.py 从 agent/config.py 读取后注入；
工具以原生 function calling 的 tools 参数传递。
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field

import openai
from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

# DeepSeek 等模型在工具 schema 缺失/协议错配时可能将内部工具调用标记作为纯文本吐出
_DSML_LEAK_RE = re.compile(
    r"</?(?:[｜|]{1,2})\s*DSML\s*(?:[｜|]{1,2})\s*(?:function_calls|calls|invoke|parameter)\b",
    re.IGNORECASE,
)


def has_protocol_tool_leak(text: str | None) -> bool:
    """检测回复文本中是否泄漏了原始工具调用协议标记（如 DeepSeek DSML）。"""
    if not isinstance(text, str) or "DSML" not in text.upper():
        return False
    return bool(_DSML_LEAK_RE.search(text))

# night11 r11-provider-retry：请求建立阶段瞬态错误重试（无开关内建韧性，
# 修复性质——429/5xx/网络抖动此前一律整轮报错）。退避为指数：第 n 次
# 重试前 sleep base*2**(n-1)，即 1s/2s；至多 _RETRY_MAX_ATTEMPTS 次调用
# （含首次），耗尽后上抛最后一次异常。可重试集合仅限瞬态类：限流、
# 服务端内部错误、连接失败、超时；400 invalid_request、401 鉴权等
# 请求本身有错的异常立即上抛不重试。
_RETRY_MAX_ATTEMPTS = 3
_RETRY_BASE_BACKOFF_S = 1.0
_RETRYABLE_EXCEPTIONS: tuple = (
    openai.RateLimitError,
    openai.InternalServerError,
    openai.APIConnectionError,
    openai.APITimeoutError,
)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    # 思考全文（night15-cot）：流式 delta.reasoning_content 累积，可
    # None；只观测不沉淀（不进 SessionStore/记忆/consolidation）
    thinking: str | None = None
    # night16-usage：结束原因（choices[0].finish_reason，最后非空者
    # 胜，截断=length）与 token 用量三键 dict（prompt_tokens/
    # completion_tokens/total_tokens，include_usage 终帧）；假流无
    # usage 属性时两者保持 None（零回归）
    finish_reason: str | None = None
    usage: dict | None = None


class LLMProvider:

    #: 能力开关：chat 支持 keyword-only on_delta 流式回调（loop 以
    #: getattr(provider, "streams_deltas", False) 判定后传参）
    streams_deltas = True
    #: 能力开关：chat 支持 keyword-only tool_choice 参数（用于压力收尾轮
    #: 保留 tools schema 同时传 tool_choice="none"，避免协议退化吐 DSML）
    supports_tool_choice = True

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        system_prompt: str = "",
        *,
        client=None,
        temperature: float | None = None,
        frequency_penalty: float | None = None,
    ) -> None:
        # client 注入点（night11 r11-provider-retry）：离线测试用假 client
        # 驱动重试路径；缺省仍构造真实 AsyncOpenAI（既有位置调用零改动）
        self._client = (
            client if client is not None
            else AsyncOpenAI(api_key=api_key, base_url=base_url)
        )
        self._system = system_prompt
        # 采样护栏（night32b-md-fix）：None = 不发送该参数（服务端默认
        # 语义零变化）；显式配置才透传——生产实证的重复退化（逐字加粗
        # 循环 8192 token 撞满）需要频率惩罚类刹车，但默认零回归
        self._temperature = temperature
        self._frequency_penalty = frequency_penalty

    async def review_proactive_expression(self, *, content: str, material: str,
                                          model: str, system: str) -> LLMResponse:
        return await self.chat(
            messages=[{"role": "user", "content": json.dumps(
                {"generation_material": material, "candidate": content}, ensure_ascii=False)}],
            tools=[], model=model, max_tokens=8192, system=system)

    async def review_recipient_context(self, *, content: str, model: str, system: str) -> LLMResponse:
        # Deliberately no source, internal reaction, recall or earlier sent-message text.
        return await self.chat(messages=[{"role":"user","content":json.dumps({"candidate":content},ensure_ascii=False)}],
                               tools=[],model=model,max_tokens=4096,system=system)

    async def review_persona(self, **kwargs) -> LLMResponse:
        """The daily review reservation authorizes one API attempt, without retries."""
        kwargs['max_attempts']=1
        return await self.chat(**kwargs)

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict],
        model: str,
        max_tokens: int,
        system: str | None = None,
        *,
        on_delta=None,
        on_thinking=None,
        thinking_enabled: bool | None = None,
        tool_choice: str | dict | None = None,
        sleep=asyncio.sleep,
        max_attempts=_RETRY_MAX_ATTEMPTS,
    ) -> LLMResponse:
        # system prompt：优先用调用方按组装块渲染的文本，否则退回构造时的固定提示
        sys_text = self._system if system is None else system
        full_messages = (
            [{"role": "system", "content": sys_text}, *messages]
            if sys_text else messages
        )
        kwargs: dict = dict(model=model, max_tokens=max_tokens, messages=full_messages)
        if self._temperature is not None:
            kwargs["temperature"] = self._temperature
        if self._frequency_penalty is not None:
            kwargs["frequency_penalty"] = self._frequency_penalty
        if tools:
            kwargs["tools"] = tools  # 已是 OpenAI function calling 格式，直接传
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
        # night16-usage：usage 恒请求（标准 OpenAI stream_options 参数，
        # 流末回一个 choices 为空的 usage 分片）。恒附加而非可选项：
        # 成本与异常可见属常驻可观测面，不留 config 开关。
        extra_body: dict = {"stream_options": {"include_usage": True}}
        if thinking_enabled:
            # 请求侧思考开关透传（night15-cot）：qwen3 类需要显式开
            # 启；deepseek-reasoner 恒思考，多传无害。必须经 extra_body：
            # openai SDK 的 create() 签名不接受未知 kwarg，直接传
            # enable_thinking 会在客户端 TypeError（2026-09-21 服务器
            # 实测）；extra_body 是 SDK 官方的非标参数通道，服务端
            # JSON 语义不变
            extra_body["enable_thinking"] = True
        elif thinking_enabled is False:
            extra_body["thinking"] = {"type": "disabled"}
        kwargs["extra_body"] = extra_body

        # 请求建立阶段的瞬态重试（night11 r11-provider-retry）：重试边界
        # 止于请求建立——拿到流对象后消费中途的异常不在重试范围（流已在
        # 消费中，整段重来会产生重复消费面）。退避 sleep 经 keyword-only
        # 参数注入，缺省 asyncio.sleep；离线测试注入记录器不真睡。
        attempt = 0
        request_client=self._client
        if int(max_attempts)==1 and callable(getattr(request_client,'with_options',None)):
            request_client=request_client.with_options(max_retries=0)
        while True:
            try:
                stream = await request_client.chat.completions.create(
                    **kwargs, stream=True,
                )
                break
            except _RETRYABLE_EXCEPTIONS as e:
                attempt += 1
                if attempt >= max(1,int(max_attempts)):
                    raise  # 重试耗尽：上抛最后一次异常
                await sleep(_RETRY_BASE_BACKOFF_S * 2 ** (attempt - 1))

        # 流式响应：逐 chunk 累积文本与工具调用，结束后组装完整 LLMResponse
        content_parts: list[str] = []
        thinking_parts: list[str] = []  # reasoning_content 累积（night15-cot）
        pending: dict[int, dict] = {}  # tool_call index → {id, name, arguments}
        usage: dict | None = None  # night16-usage：include_usage 终帧
        finish_reason: str | None = None

        async for chunk in stream:
            # night16-usage：usage 分片的 chunk.choices 为空——必须在
            # `if not chunk.choices: continue` 之前取 chunk.usage（最后
            # 一份非 None 者胜）；getattr 容错（假流 chunk 无该属性）。
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                if isinstance(chunk_usage, dict):
                    usage = {
                        "prompt_tokens": chunk_usage.get("prompt_tokens"),
                        "completion_tokens": chunk_usage.get("completion_tokens"),
                        "total_tokens": chunk_usage.get("total_tokens"),
                    }
                else:
                    usage = {
                        "prompt_tokens": getattr(chunk_usage, "prompt_tokens", None),
                        "completion_tokens": getattr(chunk_usage, "completion_tokens", None),
                        "total_tokens": getattr(chunk_usage, "total_tokens", None),
                    }
            if chunk.choices:
                # finish_reason：最后非空者胜（正常=stop，截断=length）
                fr = getattr(chunk.choices[0], "finish_reason", None)
                if fr:
                    finish_reason = fr
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta is None:
                continue
            if delta.content:
                content_parts.append(delta.content)
                # 仅正文分片走 on_delta（tool_calls 增量与协议泄漏标记不发）
                if on_delta is not None and not has_protocol_tool_leak("".join(content_parts)):
                    await on_delta(delta.content)
            # 思考分片（night15-cot，语义锚点=常规设计 driver 的
            # reasoning_content/reasoning 双字段回退）：逐片回调 + 累积，
            # 逐片 debug——思考只观测不沉淀
            reasoning = (
                getattr(delta, "reasoning_content", None)
                or getattr(delta, "reasoning", None)
            )
            if reasoning:
                thinking_parts.append(reasoning)
                logger.debug("thinking delta: %s", reasoning)
                if on_thinking is not None:
                    await on_thinking(reasoning)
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

        # night16-usage：usage 采集覆盖全部调用方（主对话/compaction/
        # consolidation 都经 provider.chat）——一行 INFO 即统一可观测面
        if usage is not None:
            logger.info(
                "llm usage: model=%s finish=%s prompt=%s completion=%s total=%s",
                model, finish_reason,
                usage.get("prompt_tokens"), usage.get("completion_tokens"),
                usage.get("total_tokens"),
            )

        return LLMResponse(
            content="".join(content_parts) or None,
            tool_calls=tool_calls,
            thinking="".join(thinking_parts) or None,
            finish_reason=finish_reason,
            usage=usage,
        )
