"""e3-consolidation-loop 离线测试：每 K 轮整理触发 + 失败容错。

FakeProvider 按独立 system 提示词区分整理调用与对话调用；
全部工件 tmp 注入，不写仓库 memory/ 目录。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agent.consolidation import (
    CONSOLIDATION_SYSTEM_PROMPT,
    ProfileStore,
)
from agent.config import Config
from agent.loop import AgentLoop
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

SEED_MEMORY = "\n".join([
    "# 用户长期记忆",
    "## 用户事实",
    "- 种子事实：用户喜欢天文",
    "## 用户偏好",
    "- 种子偏好：深夜聊天",
    "## 用户明确要求长期记住的关键内容",
    "- 种子要求：记住观星之约",
])
SEED_SELF = "\n".join([
    "# Isla 的自我认知",
    "## 人格与形象",
    "- 沉稳好奇的观星者",
    "## 我对当前用户的理解",
    "- 用户是天文爱好者",
    "## 我们关系的定义",
    "- 一起看星星的伙伴",
])


def _memory_with(keyword: str) -> str:
    """保留全部种子条目并新增含关键词条目的合法 MEMORY 稿。"""
    return "\n".join([
        "# 用户长期记忆",
        "## 用户事实",
        "- 种子事实：用户喜欢天文",
        f"- 整理新增：{keyword}",
        "## 用户偏好",
        "- 种子偏好：深夜聊天",
        "## 用户明确要求长期记住的关键内容",
        "- 种子要求：记住观星之约",
    ])


def _memory_missing_seed() -> str:
    """删掉了种子事实条目的稿（应被 preserved-bullets 拒绝）。"""
    return "\n".join([
        "# 用户长期记忆",
        "## 用户事实",
        "- 无关新条目",
        "## 用户偏好",
        "- 种子偏好：深夜聊天",
        "## 用户明确要求长期记住的关键内容",
        "- 种子要求：记住观星之约",
    ])


def _draft(memory: str) -> str:
    return f"<MEMORY>\n{memory}\n</MEMORY>\n<SELF>\n{SEED_SELF}\n</SELF>"


class FakeProvider:
    """记录对话与整理调用；整理调用按独立 system 提示词识别并依次取预置稿。"""

    def __init__(self, reply: str = "好的。", consolidation_replies=None) -> None:
        self.reply = reply
        self.consolidation_replies = list(consolidation_replies or [])
        self.conversations: list[list[dict]] = []
        self.consolidation_prompts: list[str] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        if system == CONSOLIDATION_SYSTEM_PROMPT:
            self.consolidation_prompts.append(messages[0]["content"])
            content = (
                self.consolidation_replies.pop(0)
                if self.consolidation_replies else ""
            )
            return SimpleNamespace(tool_calls=None, content=content)
        self.conversations.append([dict(m) for m in messages])
        return SimpleNamespace(tool_calls=None, content=self.reply)


def _build(provider, tmp_path, *, consolidation=True, every=2):
    from conftest import ensure_event_loop
    ensure_event_loop()
    store = None
    if consolidation:
        store = ProfileStore(
            tmp_path / "MEMORY.md", tmp_path / "SELF.md",
            tmp_path / "backups" / "consolidation",
        )
        store.apply_draft(SEED_MEMORY, SEED_SELF)
    loop = AgentLoop(
        bus=MessageBus(),
        provider=provider,
        tools=ToolRegistry(),
        model="fake-model",
        max_iterations=2,
        session_store=SessionStore(tmp_path / "isla.db"),
        consolidation=store,
        consolidation_every_turns=every,
    )
    return loop, store


async def _turn(loop: AgentLoop, text: str) -> str:
    outbound = await loop.handle_message(InboundMessage(
        channel="cli", sender="user", chat_id="default", content=text,
    ))
    return outbound.text


class TestConsolidationTrigger:
    def test_two_rounds_trigger_and_keyword_settled(self, tmp_path):
        provider = FakeProvider(consolidation_replies=[_draft(_memory_with("量子玫瑰"))])
        loop, store = _build(provider, tmp_path)

        asyncio.run(_turn(loop, "第一轮：量子玫瑰是什么"))
        assert len(provider.consolidation_prompts) == 0  # 只聊 1 轮不触发

        asyncio.run(_turn(loop, "第二轮：量子玫瑰在哪里"))
        assert len(provider.consolidation_prompts) == 1  # 第 2 轮触发

        # 整理 prompt 含这两轮文本与既有档案
        prompt = provider.consolidation_prompts[0]
        assert "user: 第一轮：量子玫瑰是什么" in prompt
        assert "assistant: 好的。" in prompt
        assert "user: 第二轮：量子玫瑰在哪里" in prompt
        assert "种子事实：用户喜欢天文" in prompt
        assert "一起看星星的伙伴" in prompt

        # 合法稿落盘且含轮次独特关键词
        assert "整理新增：量子玫瑰" in store.read_memory()
        assert "种子事实：用户喜欢天文" in store.read_memory()

    def test_reply_text_unaffected_by_consolidation(self, tmp_path):
        provider = FakeProvider(consolidation_replies=[_draft(_memory_with("甲"))])
        loop, _store = _build(provider, tmp_path)
        reply = asyncio.run(_turn(loop, "第一轮"))
        assert reply == "好的。"


class TestConsolidationTolerance:
    def test_bullet_deleting_draft_keeps_disk_and_loop_alive(self, tmp_path):
        provider = FakeProvider(consolidation_replies=[_draft(_memory_missing_seed())])
        loop, store = _build(provider, tmp_path)
        before = store.read_memory()

        asyncio.run(_turn(loop, "第一轮"))
        asyncio.run(_turn(loop, "第二轮"))  # 触发整理：稿子删了种子条目

        # loop 不抛错、回复正常；盘上内容保持不变
        assert store.read_memory() == before
        assert len(provider.conversations) == 2

    def test_garbage_reply_tolerated(self, tmp_path):
        provider = FakeProvider(consolidation_replies=["不是整理稿的普通回复"])
        loop, store = _build(provider, tmp_path)
        before = store.read_memory()

        reply = asyncio.run(_turn(loop, "第一轮"))
        asyncio.run(_turn(loop, "第二轮"))

        assert reply == "好的。"
        assert store.read_memory() == before

    def test_provider_exception_tolerated(self, tmp_path):
        class ExplodingProvider(FakeProvider):
            async def chat(self, *, messages, tools, model, max_tokens, system):
                if system == CONSOLIDATION_SYSTEM_PROMPT:
                    raise RuntimeError("整理服务不可达")
                return await super().chat(
                    messages=messages, tools=tools, model=model,
                    max_tokens=max_tokens, system=system,
                )

        provider = ExplodingProvider()
        loop, store = _build(provider, tmp_path)
        before = store.read_memory()

        reply = asyncio.run(_turn(loop, "第一轮"))
        asyncio.run(_turn(loop, "第二轮"))

        assert reply == "好的。"
        assert store.read_memory() == before


class TestDisabledOrPartial:
    def test_single_round_no_trigger(self, tmp_path):
        provider = FakeProvider(consolidation_replies=[_draft(_memory_with("乙"))])
        loop, store = _build(provider, tmp_path)
        asyncio.run(_turn(loop, "只聊一轮"))
        assert provider.consolidation_prompts == []
        # 整理未触发，档案保持种子稿
        assert "整理新增" not in store.read_memory()

    def test_consolidation_none_unchanged(self, tmp_path):
        provider = FakeProvider()
        loop, store = _build(provider, tmp_path, consolidation=False)
        for text in ("一", "二", "三"):
            asyncio.run(_turn(loop, text))
        assert provider.consolidation_prompts == []
        assert store is None
        assert not (tmp_path / "MEMORY.md").exists()

    def test_config_default_every_turns(self):
        config = Config(provider="qwen", model="m", api_key="k", system_prompt="s")
        assert config.consolidation_every_turns == 10
