"""e3-profile-recall 离线测试：MEMORY/SELF 长期档案 prompt block 注入。"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agent.consolidation import ProfileStore
from agent.loop import AgentLoop, long_term_memory_text
from agent.prompting import (
    PromptAssembler,
    PromptBlock,
    behavior_rules_block,
    long_term_memory_block,
    memory_block,
    veda_slot_block,
)
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

MEMORY_BODY = "\n".join([
    "# 用户长期记忆",
    "## 用户事实",
    "- 档案独特事实：用户在灯塔镇看星星",
    "## 用户偏好",
    "- 档案独特偏好：喜欢手写笔记",
    "## 用户明确要求长期记住的关键内容",
    "- 档案独特要求：每年第一场流星雨要提醒",
])
SELF_BODY = "\n".join([
    "# Isla 的自我认知",
    "## 人格与形象",
    "- 自我独特形象：沉稳的守塔人",
    "## 我对当前用户的理解",
    "- 自我独特理解：用户重视仪式感",
    "## 我们关系的定义",
    "- 自我独特关系：灯塔与常来的旅人",
])


class SystemCaptureProvider:
    """记录每次 system prompt 与 messages，返回固定回复。"""

    def __init__(self) -> None:
        self.systems: list[str] = []
        self.received: list[list[dict]] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.systems.append(system or "")
        self.received.append([dict(m) for m in messages])
        return SimpleNamespace(tool_calls=None, content="好的。")


def _seed_store(tmp_path, memory: str, self_text: str) -> ProfileStore:
    store = ProfileStore(
        tmp_path / "MEMORY.md", tmp_path / "SELF.md", tmp_path / "backups",
    )
    if memory is not None:
        (tmp_path / "MEMORY.md").write_text(memory, encoding="utf-8")
    if self_text is not None:
        (tmp_path / "SELF.md").write_text(self_text, encoding="utf-8")
    return store


class TestBlockRender:
    def test_render_with_archives(self):
        ctx = {"long_term_memory": f"# 长期档案\n{MEMORY_BODY}\n\n# Isla 自我认知\n{SELF_BODY}"}
        assembler = PromptAssembler()
        assembler.add(long_term_memory_block())
        rendered = assembler.render_system(ctx)
        assert "# 长期档案" in rendered
        assert "档案独特事实：用户在灯塔镇看星星" in rendered
        assert "# Isla 自我认知" in rendered
        assert "自我独特关系：灯塔与常来的旅人" in rendered

    def test_render_empty_when_missing(self):
        assembler = PromptAssembler()
        assembler.add(long_term_memory_block())
        assert assembler.render_system({}) == ""
        assert assembler.render_system({"long_term_memory": ""}) == ""


class TestHelperText:
    def test_long_term_memory_text_assembly(self, tmp_path):
        store = _seed_store(tmp_path, MEMORY_BODY, SELF_BODY)
        text = long_term_memory_text(store)
        assert text.startswith("# 长期档案\n")
        assert "# 用户长期记忆" in text
        assert "# Isla 自我认知\n" in text
        assert SELF_BODY.strip() in text

    def test_missing_files_render_empty(self, tmp_path):
        store = _seed_store(tmp_path, None, None)
        assert long_term_memory_text(store) == ""

    def test_self_only(self, tmp_path):
        store = _seed_store(tmp_path, None, SELF_BODY)
        text = long_term_memory_text(store)
        assert not text.startswith("# 长期档案")
        assert text.startswith("# Isla 自我认知\n")


class TestPriorityOrder:
    def test_ltm_between_veda_and_memory(self):
        assembler = PromptAssembler()
        # 用带文本的 veda 块替代空位，验证四段相对顺序
        assembler.add(PromptBlock("veda", 10, lambda ctx: "人格文本独特标记"))
        assembler.add(long_term_memory_block(30))
        assembler.add(memory_block(50))
        assembler.add(behavior_rules_block("行为规范独特标记", 100))
        ctx = {
            "long_term_memory": "长期档案独特标记",
            "memory_block": "图记忆独特标记",
        }
        rendered = assembler.render_system(ctx)
        assert rendered.find("人格文本独特标记") < rendered.find("长期档案独特标记")
        assert rendered.find("长期档案独特标记") < rendered.find("图记忆独特标记")
        assert rendered.find("图记忆独特标记") < rendered.find("行为规范独特标记")


class TestLoopInjection:
    def test_loop_one_turn_injects_archive(self, tmp_path):
        from conftest import ensure_event_loop
        ensure_event_loop()
        store = _seed_store(tmp_path, MEMORY_BODY, SELF_BODY)
        provider = SystemCaptureProvider()
        prompts = PromptAssembler()
        prompts.add(veda_slot_block(10))
        prompts.add(long_term_memory_block(30))
        prompts.add(memory_block(50))
        prompts.add(behavior_rules_block("规范", 100))
        loop = AgentLoop(
            bus=MessageBus(),
            provider=provider,
            tools=ToolRegistry(),
            model="fake-model",
            max_iterations=2,
            prompts=prompts,
            session_store=SessionStore(tmp_path / "isla.db"),
            consolidation=store,
        )
        asyncio.run(loop.handle_message(InboundMessage(
            channel="cli", sender="user", chat_id="default", content="你好",
        )))
        system = provider.systems[-1]
        assert "# 长期档案" in system
        assert "档案独特事实：用户在灯塔镇看星星" in system
        assert "# Isla 自我认知" in system
        # MEMORY.md 内容出现在 system（排在行为规范之前）
        assert system.find("# 长期档案") < system.find("规范")
