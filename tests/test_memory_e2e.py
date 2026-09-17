"""e2-e2e-recall：跨重启召回端到端验收（PLAN.md E2 验收）+ 装配冒烟。

全链路离线：FakeEmbedder + FakeProvider，tmp_path 注入 store/engine。
"""
from __future__ import annotations

import asyncio
import inspect
import json
from types import SimpleNamespace

import main as main_module
from agent.loop import AgentLoop
from agent.memory.config import memory_config_from_dict
from agent.memory.engine import MemoryEngine
from agent.memory.model import MemoryConfig
from agent.memory.store import MemoryStore
from agent.prompting import (
    PromptAssembler,
    PromptBlock,
    behavior_rules_block,
    memory_block,
    session_context_block,
)
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

KEY1 = "量子玫瑰"
KEY2 = "星空灯塔"


class KeywordEmbedder:
    """关键词 → 单位基向量；KEY1/KEY2/其他 各自正交。"""

    DIM = 4

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        def one(t: str) -> tuple[float, ...]:
            if KEY1 in t:
                base = (1.0, 0.0, 0.0, 0.0)
            elif KEY2 in t:
                base = (0.0, 1.0, 0.0, 0.0)
            else:
                base = (0.0, 0.0, 1.0, 0.0)
            return base

        return [one(t) for t in texts]


class FakeProvider:
    """记录每次 system prompt，返回固定回复。"""

    def __init__(self) -> None:
        self.systems: list[str] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.systems.append(system or "")
        return SimpleNamespace(tool_calls=None, content="好的。")


def _ensure_event_loop() -> None:
    """Python 3.9：asyncio.run 结束会置空当前 loop，而 asyncio.Queue
    （MessageBus 构造）需要 loop；缺失时补一个新的。"""

    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())


def _build_loop(db_path) -> tuple[AgentLoop, FakeProvider, MemoryStore]:
    """与 main.build_agent 相同的装配方式，但注入离线替身。"""

    _ensure_event_loop()
    store = MemoryStore(db_path)
    engine = MemoryEngine(store, KeywordEmbedder(), MemoryConfig())
    prompts = PromptAssembler()
    prompts.add(PromptBlock("veda", 10, lambda ctx: "人格"))
    prompts.add(memory_block())
    prompts.add(behavior_rules_block("规范"))
    prompts.add(session_context_block())
    provider = FakeProvider()
    loop = AgentLoop(
        bus=MessageBus(),
        provider=provider,
        tools=ToolRegistry(),
        prompts=prompts,
        memory=engine,
    )
    return loop, provider, store


def _msg(text: str) -> InboundMessage:
    return InboundMessage(
        channel="cli", sender="user", chat_id="default", content=text,
    )


def test_recall_survives_restart(tmp_path):
    """聊两轮 → 同库新建 AgentLoop 模拟重启 → 第三轮 pre-turn 注入含第一轮关键词。"""

    db = tmp_path / "memory.db"
    loop1, _provider1, store1 = _build_loop(db)

    asyncio.run(loop1.handle_message(_msg(f"{KEY1}是什么颜色")))
    asyncio.run(loop1.handle_message(_msg(f"{KEY2}在哪里")))
    assert store1.turn_count() == 2

    # 模拟重启：同一 db 全新装配
    loop2, provider2, store2 = _build_loop(db)
    assert store2.turn_count() == 2

    asyncio.run(loop2.handle_message(_msg(f"再说说{KEY1}")))
    assert store2.turn_count() == 3
    system3 = provider2.systems[-1]
    assert "Memory now=" in system3
    # 召回注入文本必须包含第一轮关键词所在内容
    assert f"{KEY1}是什么颜色" in system3
    # 记忆块在 veda 与 behavior_rules 之间由 priority 保证；两段式文案存在
    assert "## 左脑记忆：精确回忆" in system3 or (
        "## 右脑联想：潜意识第一反应" in system3
    )


def test_restart_recall_ranking_across_channels(tmp_path):
    """重启后召回与线索明确的旧轮次一致，而非最近一轮。"""

    db = tmp_path / "memory.db"
    loop1, _p, _s = _build_loop(db)
    asyncio.run(loop1.handle_message(_msg(f"{KEY2}的坐标")))
    asyncio.run(loop1.handle_message(_msg("随便聊聊天气")))

    loop2, provider2, _s2 = _build_loop(db)
    asyncio.run(loop2.handle_message(_msg(f"还记得{KEY2}吗")))
    assert f"{KEY2}的坐标" in provider2.systems[-1]


def test_build_agent_constructs_without_embedding_key(tmp_path, monkeypatch):
    """main.build_agent：未配置 embedding_api_key 时仍可构造，调用才报错。

    --once 与交互路径共用同一装配（run_once/main 都经由 build_agent）。
    """

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({
            "provider": "qwen",
            "model": "qwen-max",
            "api_key": "k",
            "db_path": str(tmp_path / "isla.db"),
        }),
        encoding="utf-8",
    )
    # VEDA live 文件指到 tmp，避免测试写仓库 memory/
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    _ensure_event_loop()

    loop, bus = main_module.build_agent(str(config_path))
    assert isinstance(loop, AgentLoop)
    assert loop.memory is not None  # 记忆引擎已装配
    # embedding key 为空：客户端可构造，真正调用才报错
    client = loop.memory.embedder._inner
    assert client._api_key == ""
    assert client.identity == "text-embedding-v4:1024"
    with __import__("pytest").raises(RuntimeError, match="embedding_api_key"):
        client.embed("你好")
    bus.stop()

    # --once 与交互路径共用 build_agent 装配
    assert "build_agent" in inspect.getsource(main_module.run_once)
    assert "build_agent" in inspect.getsource(main_module.main)


def test_memory_config_default_path_is_data_memory_db():
    """单库默认路径与动力学默认值（照搬域模型）。"""

    config = memory_config_from_dict(None)
    assert config.memory_db_path == "data/memory.db"
    assert config.restart == 0.25 and config.tolerance == 1e-7
