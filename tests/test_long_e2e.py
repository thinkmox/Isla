"""e3-e2e-long：长对话端到端验收（PLAN.md E3）。

FakeProvider/FakeEmbedder 全链路离线：小水位 compaction（tmp 注入 db）+
每 3 轮 consolidation（tmp 注入 MEMORY/SELF）+ 档案 prompt 注入 +
跨重启恢复。全部工件走 tmp，不写仓库 data/ 与 memory/ 目录。
"""
from __future__ import annotations

import asyncio
import inspect
import json
from types import SimpleNamespace

import main as main_module
from agent.compaction import CompactionConfig, CompactionManager, CompactionStore
from agent.consolidation import CONSOLIDATION_SYSTEM_PROMPT, ProfileStore
from agent.loop import AgentLoop
from agent.memory.engine import MemoryEngine
from agent.memory.model import MemoryConfig
from agent.memory.store import MemoryStore
from agent.prompting import (
    PromptAssembler,
    PromptBlock,
    behavior_rules_block,
    long_term_memory_block,
    memory_block,
)
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

KEY = "星空灯塔"

# 摘要请求的 Fake 回复：固定四节，保留早期关键词（真实摘要器应做到的最低纪律）
SUMMARY_REPLY = "\n".join([
    "## 用户画像",
    "- 用户喜欢夜间长聊",
    "## 关键事实",
    "- 早期对话多次提到星空灯塔",
    "## 进行中的话题",
    "- 灯塔的光与海风",
    "## 待办与未决",
    "- 无",
])


class FakeEmbedder:
    """关键词 → 固定基向量（KEY 与其他各自正交）。"""

    DIM = 4

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        def one(t: str) -> tuple[float, ...]:
            if KEY in t:
                return (0.0, 1.0, 0.0, 0.0)
            return (0.0, 0.0, 1.0, 0.0)

        return [one(t) for t in texts]


def _draft_memory(current_memory: str, new_fact: str) -> str:
    """在既有全部条目之上追加一条新事实的合法 MEMORY 稿。"""
    bullets = [
        line.strip()
        for line in (current_memory or "").splitlines()
        if line.lstrip().startswith("- ")
    ]
    lines = [
        "# 用户长期记忆",
        "## 用户事实",
        *bullets,
        f"- 新事实：{new_fact}",
        "## 用户偏好",
        "## 用户明确要求长期记住的关键内容",
    ]
    return "\n".join(lines)


SELF_REPLY = "\n".join([
    "# Isla 的自我认知",
    "## 人格与形象",
    "- 沉稳好奇的守塔人",
    "## 我对当前用户的理解",
    "- 用户喜欢夜间长聊",
    "## 我们关系的定义",
    "- 灯塔与常来的旅人",
])


def _draft_reply(current_memory: str, new_fact: str) -> str:
    """带 <MEMORY>/<SELF> 标签的完整整理稿。"""
    return (
        f"<MEMORY>\n{_draft_memory(current_memory, new_fact)}\n</MEMORY>\n"
        f"<SELF>\n{SELF_REPLY}\n</SELF>"
    )


class FakeProvider:
    """三分发：整理调用（独立 system）/ 压缩摘要请求（单条固定开头）/ 对话。"""

    def __init__(self, store: ProfileStore) -> None:
        self.store = store
        self.systems: list[str] = []
        self.conversations: list[list[dict]] = []
        self.summary_calls = 0
        self.consolidation_calls = 0

    async def chat(self, *, messages, tools, model, max_tokens, system):
        content = messages[0].get("content") or ""
        if system == CONSOLIDATION_SYSTEM_PROMPT:
            self.consolidation_calls += 1
            draft = _draft_reply(
                self.store.read_memory(),
                f"{KEY}出现在早期对话（第{self.consolidation_calls}次整理）",
            )
            return SimpleNamespace(tool_calls=None, content=draft)
        if len(messages) == 1 and content.startswith("压缩长对话历史"):
            self.summary_calls += 1
            return SimpleNamespace(tool_calls=None, content=SUMMARY_REPLY)
        self.conversations.append([dict(m) for m in messages])
        self.systems.append(system or "")
        return SimpleNamespace(tool_calls=None, content="好的，记住了。")


def _user_text(n: int) -> str:
    return f"第{n}轮：海风很大，{KEY}的光很亮，我想慢慢聊今晚的心情。"


async def _turn(loop: AgentLoop, text: str) -> str:
    outbound = await loop.handle_message(InboundMessage(
        channel="cli", sender="user", chat_id="default", content=text,
    ))
    return outbound.text


def _build(tmp_path, provider=None):
    """与 main.build_agent 同构的离线装配（compaction + consolidation + 记忆）。"""
    from conftest import ensure_event_loop
    ensure_event_loop()
    session_store = SessionStore(tmp_path / "isla.db")
    compaction_store = CompactionStore(tmp_path / "compaction.db")
    compaction = CompactionManager(compaction_store, CompactionConfig(
        context_window_tokens=300, keep_recent_tokens=120,
    ))
    profile = ProfileStore(
        tmp_path / "MEMORY.md", tmp_path / "SELF.md",
        tmp_path / "backups" / "consolidation",
    )
    memory_store = MemoryStore(tmp_path / "memory.db")
    # 离线 e2e 测速手法：tmp 库关 fsync/回滚日志。40 轮的边更新是 O(n²)，
    # night2 store 每条 update_edge 逐次 commit，不关会被 sqlite 落盘拖到分钟级。
    # （仅测试私有连接，不涉及任何仓库代码改动）
    memory_store._conn.execute("PRAGMA synchronous=OFF")
    memory_store._conn.execute("PRAGMA journal_mode=MEMORY")
    memory = MemoryEngine(
        memory_store,
        FakeEmbedder(),
        # 长对话 e2e 专用的扩散收敛参数（配置旋钮，非代码改动）：
        # restart 调高让召回质量留在种子节点，避免 40 轮图上 residual_push
        # 烧满默认收敛路径导致测试数分钟级。
        MemoryConfig(restart=0.99, tolerance=1e-4),
    )
    prompts = PromptAssembler()
    prompts.add(PromptBlock("veda", 10, lambda ctx: "你是守塔人 Isla。"))
    prompts.add(long_term_memory_block())
    prompts.add(memory_block())
    prompts.add(behavior_rules_block("简短回应，不编造。", 100))
    if provider is None:
        provider = FakeProvider(profile)
    loop = AgentLoop(
        bus=MessageBus(),
        provider=provider,
        tools=ToolRegistry(),
        model="fake-model",
        max_iterations=2,
        prompts=prompts,
        session_store=session_store,
        memory=memory,
        compaction=compaction,
        consolidation=profile,
        consolidation_every_turns=3,
    )
    return loop, provider, compaction, profile


def _profile_section(system: str) -> str:
    """取 system 中 '# 长期档案' 段（到记忆块之前），排除记忆召回干扰。"""
    if "# 长期档案" not in system:
        return ""
    return system.split("# 长期档案", 1)[1].split("# Memory", 1)[0]


def test_long_conversation_end_to_end(tmp_path):
    """40 轮长对话不崩 → 压缩/沉淀发生 → 重启后摘要恢复 + 档案召回。"""
    loop1, provider1, compaction1, profile = _build(tmp_path)

    for n in range(1, 36):  # 前 35 轮在 loop1
        asyncio.run(_turn(loop1, _user_text(n)))

    # 全程不崩（能走到这里）；压缩触发过：checkpoint generation >= 1
    checkpoint = compaction1.latest("cli")
    assert checkpoint is not None and checkpoint.generation >= 1
    assert provider1.summary_calls >= 1
    # 整理沉淀过：MEMORY.md（tmp 注入路径）存在且含早期关键词
    memory_on_disk = profile.read_memory()
    assert memory_on_disk
    assert KEY in memory_on_disk

    # 模拟重启：同 db / 同 store（compaction db 路径）/ 同 ProfileStore 全新装配
    provider2 = FakeProvider(profile)
    loop2, _p2, compaction2, _profile2 = _build(tmp_path, provider=provider2)
    loop2.consolidation = profile
    for n in range(36, 41):  # 第三十五轮之后继续对话
        asyncio.run(_turn(loop2, _user_text(n)))

    # 恢复的历史含 [对话摘要] 前缀
    conversation = provider2.conversations[-1]
    assert conversation[0]["content"].startswith("[对话摘要]\n")
    # 摘要保留早期关键词：恢复后的上下文仍能"看到"它
    assert KEY in conversation[0]["content"]
    # 不重复旧事件：被摘要覆盖的早期轮次（如第 1 轮）不作为原始事件出现
    assert not any("第1轮：" in (m.get("content") or "") for m in conversation)
    # 恢复后压缩依旧工作（水位又触发过而不崩）
    assert compaction2.latest("cli").generation >= checkpoint.generation

    # E3 验收：FakeProvider 收到的 system prompt 含 MEMORY.md 沉淀的关键词
    system = provider2.systems[-1]
    assert "# 长期档案" in system
    assert KEY in _profile_section(system)


def test_first_turns_still_work_before_any_compaction(tmp_path):
    """前几轮（未压缩未整理）行为正常：早期关键词先出现在原始上下文里。"""
    loop, provider, compaction, _profile = _build(tmp_path)
    asyncio.run(_turn(loop, _user_text(1)))
    # 第一轮：无 checkpoint，provider 收到的是原始单条用户消息
    assert compaction.latest("cli") is None
    assert len(provider.conversations[-1]) == 1
    assert KEY in provider.conversations[-1][0]["content"]


def test_once_and_interactive_share_build_agent(tmp_path, monkeypatch):
    """--once 与交互路径共用 main.build_agent；装配含 compaction/consolidation。"""
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "provider": "qwen",
        "model": "qwen-max",
        "api_key": "k",
        "db_path": str(tmp_path / "isla.db"),
    }), encoding="utf-8")
    # VEDA live 文件指到 tmp，避免测试写仓库 memory/
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    from conftest import ensure_event_loop
    ensure_event_loop()

    loop, bus = main_module.build_agent(str(config_path))
    assert isinstance(loop, AgentLoop)
    assert loop.compaction is not None          # CompactionManager 已装配
    assert loop.consolidation is not None       # ProfileStore 已装配
    assert loop.consolidation_every_turns == 10
    # 默认 checkpoint 库指向 data/compaction.db
    assert loop.compaction.store.db_path.name == "compaction.db"
    bus.stop()

    # --once 与交互路径共用 build_agent 装配
    assert "build_agent" in inspect.getsource(main_module.run_once)
    assert "build_agent" in inspect.getsource(main_module.main)
