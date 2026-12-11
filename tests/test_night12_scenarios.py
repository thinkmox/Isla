"""night12 收尾场景（plug12-e2e-docs）：全离线。

(a) 零回归硬门——Config.plugins_dir 默认 ""；kwargs 直连路径经插件管线
    装配等价（consolidation= / memory= / compaction= 各一）；night9~11
    键默认值抽样保持；
(b) 全链路——一条多轮离线对话同时经过 compaction 插件改写 + memory
    插件召回注入 + consolidation 插件整理触发，三者互不干扰、回复正常、
    历史无 None；
(c) 外部插件全链路（复用第 6 步演示插件模式，经 build_agent + tmp
    config 走真实装配）；
(d) 契约冻结断言——inspect Plugin 公开钩子方法集与
    NOTES/plugin-assumptions.md 第 1 节清单逐项一致（测试内硬编码期望
    集合做逐项比对，文档漂移即红灯）；rewrites_history 特权声明存在；
(e) LRU 淘汰 → on_session_evicted → consolidation 插件状态清理联动。
"""
from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import main as main_module
from agent.compaction import CompactionConfig, CompactionManager, CompactionStore
from agent.config import Config
from agent.consolidation import CONSOLIDATION_SYSTEM_PROMPT, ProfileStore
from agent.loop import AgentLoop
from agent.memory.engine import MemoryEngine
from agent.memory.model import MemoryConfig
from agent.memory.store import MemoryStore
from agent.plugins import Plugin
from agent.plugins.builtin.alarm_plugin import AlarmPlugin
from agent.plugins.builtin.compaction_plugin import CompactionPlugin
from agent.plugins.builtin.consolidation_plugin import ConsolidationPlugin
from agent.plugins.builtin.memory_plugin import MemoryPlugin
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus
from conftest import ensure_event_loop

REPO = Path(__file__).resolve().parents[1]


# ── 共用假件 ──────────────────────────────────────────────────────

class KeywordEmbedder:
    """KEY → 固定基向量（与其余正交），全离线。"""

    DIM = 4

    def embed(self, text: str):
        return self.embed_batch([text])[0]

    def embed_batch(self, texts):
        return [
            (0.0, 1.0, 0.0, 0.0) if KEY in t else (0.0, 0.0, 1.0, 0.0)
            for t in texts
        ]


KEY = "星空灯塔"

SELF_REPLY = "\n".join([
    "# Isla 的自我认知",
    "## 人格与形象",
    "- 沉稳好奇的守塔人",
    "## 我对当前用户的理解",
    "- 用户喜欢夜间长聊",
    "## 我们关系的定义",
    "- 灯塔与常来的旅人",
])


def _draft_memory(current_memory: str, new_fact: str) -> str:
    """保留既有全部条目并追加一条新事实的合法 MEMORY 稿。"""
    bullets = [
        line.strip()
        for line in (current_memory or "").splitlines()
        if line.lstrip().startswith("- ")
    ]
    return "\n".join([
        "# 用户长期记忆",
        "## 用户事实",
        *bullets,
        f"- 整理沉淀：{new_fact}",
        "## 用户偏好",
        "## 用户明确要求长期记住的关键内容",
    ])


class PipelineFakeProvider:
    """三分发：整理调用（独立 system）/ 压缩摘要请求（单条固定开头）/
    对话；记录对话 messages 与 system。"""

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
            draft = _draft_memory(
                self.store.read_memory(),
                f"{KEY}出现在早期对话（第{self.consolidation_calls}次整理）",
            )
            return SimpleNamespace(tool_calls=None,
                                   content=f"<MEMORY>\n{draft}\n</MEMORY>\n"
                                           f"<SELF>\n{SELF_REPLY}\n</SELF>")
        if len(messages) == 1 and content.startswith("压缩长对话历史"):
            self.summary_calls += 1
            return SimpleNamespace(tool_calls=None, content=(
                "## 用户画像\n- 用户喜欢夜间长聊\n## 关键事实\n"
                f"- 早期对话多次提到{KEY}\n## 进行中的话题\n- 灯塔的光\n"
                "## 待办与未决\n- 无"))
        self.conversations.append([dict(m) for m in messages])
        self.systems.append(system or "")
        return SimpleNamespace(tool_calls=None, content="好的，记住了。")


def _user_text(n: int) -> str:
    # 尾部 200 星垫高每条消息 token（对齐 test_compaction_loop 水位算术）
    return f"第{n}轮：海风很大，{KEY}的光很亮，我想慢慢聊今晚的心情。" + "星" * 200


async def _turn(loop: AgentLoop, text: str, channel: str = "cli") -> str:
    outbound = await loop.handle_message(InboundMessage(
        channel=channel, sender="user", chat_id="default", content=text))
    return outbound.text


# ── (a) 零回归硬门 ────────────────────────────────────────────────

def test_night12_config_defaults():
    defaults = {f.name: getattr(Config("qwen", "m", "k", ""), f.name)
                for f in fields(Config)}
    assert defaults["plugins_dir"] == ""  # 默认空=不加载外部插件
    # night9~night11 键默认值抽样保持
    assert defaults["enable_shell_tool"] is False
    assert defaults["web_stream_delta"] is True
    assert defaults["alarm_channel"] == "" and defaults["alarm_chat_id"] == ""
    assert defaults["fallback_model"] == ""


def test_kwargs_consolidation_assembles_plugin_and_triggers(tmp_path):
    """consolidation= 直连 → 包装插件注册 → 每 K 轮触发整理落盘。"""

    class ConsolidationOnlyProvider:
        def __init__(self) -> None:
            self.consolidation_calls = 0

        async def chat(self, *, messages, tools, model, max_tokens, system):
            if system == CONSOLIDATION_SYSTEM_PROMPT:
                self.consolidation_calls += 1
                draft = _draft_memory(None, "直连快路径整理")
                return SimpleNamespace(
                    tool_calls=None,
                    content=f"<MEMORY>\n{draft}\n</MEMORY>\n"
                            f"<SELF>\n{SELF_REPLY}\n</SELF>")
            return SimpleNamespace(tool_calls=None, content="好的")

    async def flow():
        ensure_event_loop()
        provider = ConsolidationOnlyProvider()
        store = ProfileStore(
            tmp_path / "MEMORY.md", tmp_path / "SELF.md", tmp_path / "backups")
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         session_store=SessionStore(tmp_path / "isla.db"),
                         consolidation=store, consolidation_every_turns=2)
        assert any(isinstance(p, ConsolidationPlugin)
                   for p in loop._plugins.plugins)  # 传入即包装注册
        for text in ("一", "二"):
            await _turn(loop, text)
        loop.stop()
        bus.stop()
        return provider, store

    provider, store = asyncio.run(flow())
    assert provider.consolidation_calls == 1          # 每 K=2 轮触发
    assert "整理沉淀：直连快路径整理" in store.read_memory()  # 落盘


def test_kwargs_memory_assembles_plugin_and_injects(tmp_path):
    """memory= 直连 → 包装插件注册 → 召回注入 ctx（system 含记忆块）。"""

    class FakeEngine:
        def __init__(self) -> None:
            self.commits: list[dict] = []

        def recall(self, text):
            # night19：hit 需带 score（reserve 接线读取注入窗口分数）
            return [SimpleNamespace(node_id=1, seed=0.9, score=0.9, direct=True)]

        def context_block(self, hits):
            return "MEMBLOCK 直连快路径场景"

        def commit_turn(self, **kwargs):
            self.commits.append(kwargs)

    async def flow():
        ensure_event_loop()
        engine = FakeEngine()
        provider = PipelineFakeProvider(ProfileStore(
            tmp_path / "M.md", tmp_path / "S.md", tmp_path / "b"))
        from agent.prompting import PromptAssembler, memory_block
        prompts = PromptAssembler()
        prompts.add(memory_block())  # 让 ctx 注入可渲染进 system
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         prompts=prompts, memory=engine)
        assert any(isinstance(p, MemoryPlugin)
                   for p in loop._plugins.plugins)
        await _turn(loop, "第一轮")   # commit 节点
        await _turn(loop, "第二轮")   # pre-turn 召回注入
        loop.stop()
        bus.stop()
        return provider, engine

    provider, engine = asyncio.run(flow())
    system = provider.systems[-1]
    assert "MEMBLOCK 直连快路径场景" in system    # 召回注入 ctx
    assert engine.commits[-1]["evidence"] == {1: 0.9}  # evidence 经 scratch 交接


def test_kwargs_compaction_assembles_plugin_and_rewrites(tmp_path):
    """compaction= 直连 → 包装特权插件注册 → 超水位改写历史。"""
    provider = PipelineFakeProvider(ProfileStore(
        tmp_path / "M.md", tmp_path / "S.md", tmp_path / "b"))

    async def flow():
        ensure_event_loop()
        store = CompactionStore(tmp_path / "compaction.db")
        compaction = CompactionManager(store, CompactionConfig(
            context_window_tokens=550, keep_recent_tokens=200))
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         session_store=SessionStore(tmp_path / "isla.db"),
                         compaction=compaction)
        plugins = loop._plugins.plugins
        assert isinstance(plugins[0], CompactionPlugin)  # 内置注册序第 1 位
        await _turn(loop, _user_text(1))
        await _turn(loop, _user_text(2))   # 水位 407：第二轮触发
        loop.stop()
        bus.stop()
        return store, provider

    store, provider = asyncio.run(flow())
    checkpoint = store.latest("cli")
    assert checkpoint is not None and checkpoint.generation == 1
    # 特权改写生效：provider 收到摘要前置消息 + 尾部完整消息
    conversation = provider.conversations[-1]
    assert conversation[0]["content"].startswith("[对话摘要]\n")
    assert "第2轮" in conversation[-1]["content"]


# ── (b) 全链路：compaction + memory + consolidation 互不干扰 ─────────

def test_full_pipeline_compaction_memory_consolidation(tmp_path):
    provider = PipelineFakeProvider(ProfileStore(
        tmp_path / "MEMORY.md", tmp_path / "SELF.md", tmp_path / "backups"))

    async def flow():
        ensure_event_loop()
        profile = ProfileStore(
            tmp_path / "MEMORY.md", tmp_path / "SELF.md", tmp_path / "backups")
        memory_store = MemoryStore(tmp_path / "memory.db")
        memory_store._conn.execute("PRAGMA synchronous=OFF")
        memory_store._conn.execute("PRAGMA journal_mode=MEMORY")
        memory = MemoryEngine(memory_store, KeywordEmbedder(),
                              MemoryConfig(restart=0.99, tolerance=1e-4))
        from agent.prompting import PromptAssembler, memory_block
        prompts = PromptAssembler()
        prompts.add(memory_block())  # 召回注入可渲染进 system
        compaction = CompactionManager(
            CompactionStore(tmp_path / "compaction.db"),
            CompactionConfig(context_window_tokens=300, keep_recent_tokens=120))
        bus = MessageBus()
        loop = AgentLoop(
            bus=bus, provider=provider, tools=ToolRegistry(),
            prompts=prompts,
            session_store=SessionStore(tmp_path / "isla.db"),
            memory=memory, compaction=compaction, consolidation=profile,
            consolidation_every_turns=3,
        )
        names = [type(p).__name__ for p in loop._plugins.plugins]
        assert names == ["CompactionPlugin", "MemoryPlugin",
                         "ConsolidationPlugin"]  # 内置注册顺序
        for n in range(1, 7):  # 6 轮：压缩/整理均触发
            await _turn(loop, _user_text(n))
        loop.stop()
        bus.stop()
        return compaction, provider, loop

    compaction, provider, loop = asyncio.run(flow())
    # compaction 插件改写过（超水位触发，checkpoint 落盘）
    assert compaction.store.latest("cli") is not None
    assert provider.summary_calls >= 1
    # consolidation 插件整理触发过，KEY 沉淀进档案
    assert provider.consolidation_calls == 2   # 每 3 轮：第 3、6 轮
    assert KEY in (Path(tmp_path / "MEMORY.md").read_text(encoding="utf-8"))
    # memory 插件召回注入：最后一次对话 system 含记忆块
    assert "Memory now=" in provider.systems[-1]
    # 回复正常、历史无 None（None 毒消息不出现）
    history = loop._history["cli:default"]
    assert all(isinstance(m.get("content"), str) for m in history)
    assert history[-1] == {"role": "assistant", "content": "好的，记住了。"}


# ── (c) 外部插件全链路（build_agent 真实装配） ─────────────────────

DEMO_PLUGIN = '''
from agent.plugins import Plugin
from agent.prompting import PromptBlock
from agent.tools.base import Tool


class EchoTool(Tool):
    def __init__(self):
        self.executed = 0

    @property
    def name(self):
        return "night12_echo"

    @property
    def description(self):
        return "回显输入（night12 收尾演示）"

    @property
    def parameters(self):
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs):
        self.executed += 1
        return "echo"


class Night12ExternalPlugin(Plugin):
    name = "night12_external"

    def __init__(self):
        self.turns_done = 0
        self.tool = EchoTool()

    def contribute_tools(self):
        return [self.tool]

    def contribute_prompt_blocks(self):
        return [PromptBlock("night12_external", 60, self._render_marker)]

    def _render_marker(self, ctx):
        marker = ctx.get("external_marker", "")
        return f"[night12:{marker}]" if marker else ""

    async def before_turn(self, turn):
        turn.ctx["external_marker"] = "on"

    async def after_turn(self, turn):
        self.turns_done += 1
'''


class ScriptedProvider:
    """可编程回复（工具调用 → 正文）；记录 system/messages/tools。"""

    streams_deltas = False

    def __init__(self, script=None) -> None:
        self.calls: list[dict] = []
        self.script = list(script or [])

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls.append({
            "messages": [dict(m) for m in messages],
            "system": system,
            "tools": [dict(t) for t in tools],
        })
        item = self.script.pop(0) if self.script else SimpleNamespace(
            tool_calls=None, content="收到")
        return item


def test_external_plugin_full_chain_via_build_agent(tmp_path, monkeypatch):
    plugins = tmp_path / "external"
    plugins.mkdir()
    (plugins / "night12_plugin.py").write_text(DEMO_PLUGIN, encoding="utf-8")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "provider": "qwen",
        "model": "qwen-max",
        "api_key": "k",
        "db_path": str(tmp_path / "isla.db"),
        "plugins_dir": str(plugins),
    }), encoding="utf-8")
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()

    loop, bus = main_module.build_agent(str(config_path))
    provider = ScriptedProvider(script=[
        SimpleNamespace(tool_calls=[SimpleNamespace(
            id="t1", name="night12_echo", arguments={})], content=None),
        SimpleNamespace(tool_calls=None, content="工具调用完成"),
    ])
    loop.provider = provider  # 首条消息前换装（插件惰性初始化在首条消息）

    reply = asyncio.run(loop.handle_message(InboundMessage(
        channel="cli", sender="u", chat_id="c", content="你好")))
    loop.stop()
    bus.stop()

    assert reply.text == "工具调用完成"
    system = provider.calls[0]["system"] or ""
    assert "[night12:on]" in system                     # ctx 注入链路通
    tool_names = [t["function"]["name"] for t in provider.calls[0]["tools"]]
    assert "night12_echo" in tool_names                 # 工具 schema 对模型可见
    demo = next(p for p in loop._plugins.plugins if p.name == "night12_external")
    assert demo.tool.executed == 1                      # function calling 执行
    assert demo.turns_done == 1                         # after_turn 计数


# ── (d) 契约冻结断言 ──────────────────────────────────────────────

# 期望集合硬编码（NOTES/plugin-assumptions.md 第 1 节清单）——代码漂移
# 或文档漂移任一发生即红灯。本集合随契约版本演进（当前 v1.2），
# 逐项精确的断言语义保持不变（多一个少一个都红灯）。
_FROZEN_HOOKS = {
    "initialize", "start", "terminate",
    "before_turn", "transform_history", "after_turn", "post_turn",
    "on_inbound", "before_tool_call", "after_tool_call",
    "before_outbound", "on_delivery_receipt",
    "on_error", "on_restore", "on_session_evicted",
    "contribute_tools", "contribute_prompt_blocks",
}


def test_plugin_contract_v1_frozen():
    public = {
        name for name, value in inspect.getmembers(Plugin, inspect.isfunction)
        if not name.startswith("_")
    }
    assert public == _FROZEN_HOOKS  # 钩子集合逐项一致（多一个少一个都红灯）

    # 契约文档第 1 节包含全部钩子名（文档漂移即红灯）
    section1 = (REPO / "NOTES" / "plugin-assumptions.md").read_text(
        encoding="utf-8").split("## 2.")[0]
    for hook in sorted(_FROZEN_HOOKS):
        assert hook in section1, hook

    # rewrites_history 特权声明存在：基类默认 False，唯一特权者是
    # compaction
    assert Plugin.rewrites_history is False
    assert CompactionPlugin.rewrites_history is True
    for other in (MemoryPlugin, ConsolidationPlugin, AlarmPlugin):
        assert other.rewrites_history is False


# ── (e) LRU 淘汰 → 插件状态清理联动 ────────────────────────────────

def test_lru_eviction_clears_consolidation_plugin_state(tmp_path):
    from agent.loop import _MAX_TRACKED_SESSIONS

    class PlainProvider:
        streams_deltas = False

        async def chat(self, *, messages, tools, model, max_tokens, system):
            return SimpleNamespace(tool_calls=None, content="好的")

    async def flow():
        ensure_event_loop()
        store = ProfileStore(
            tmp_path / "MEMORY.md", tmp_path / "SELF.md", tmp_path / "backups")
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=PlainProvider(),
                         tools=ToolRegistry(), consolidation=store,
                         consolidation_every_turns=0)  # 只计数不触发
        plugin = next(p for p in loop._plugins.plugins
                      if isinstance(p, ConsolidationPlugin))
        for i in range(_MAX_TRACKED_SESSIONS + 1):
            await _turn(loop, f"m{i}", channel=f"ch{i}")
        loop.stop()
        bus.stop()
        return plugin

    plugin = asyncio.run(flow())
    # 最旧会话被淘汰且插件 per-session 状态同步清除；最新会话仍在册
    assert "ch0:default" not in plugin._turn_counts
    assert "ch0:default" not in plugin._recent_turns
    assert plugin._turn_counts[f"ch{_MAX_TRACKED_SESSIONS}:default"] == 1
