"""night12 plug12-contract：插件契约 + 加载器 + loop 分发点离线测试。

全部离线假插件/假 provider/tmp 目录注入：
- 生命周期顺序（initialize 先于首条消息、stop 后 terminate 逆序且幂等）；
- 错误隔离（before_turn 抛异常不拖垮回合、其余插件钩子照常分发）；
- scratch 按插件 name 命名空间互不可见；
- transform_history 非 rewrites_history 者不被调 / 声明者可就地改写
  history 与 seqs；
- on_restore / on_session_evicted / on_error 分发到达且参数正确；
- load_external_plugins 对 tmp 目录正常加载与坏 .py skip 不抛；
- 注册表空时各分发点 no-op（既有行为不变）。
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

from agent.loop import AgentLoop
from agent.plugins import Plugin, PluginContext, PluginRegistry, TurnHandle
from agent.plugins.base import Plugin as PluginBase
from agent.session_store import SessionStore
from agent.tools.base import Tool
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus


class ScriptedProvider:
    """恒返回「好的」；记录每轮收到的 messages 与 system。"""

    streams_deltas = False

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []
        self.systems: list = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls.append([dict(m) for m in messages])
        self.systems.append(system)
        return SimpleNamespace(tool_calls=None, content="好的")


class RecorderPlugin(Plugin):
    """全钩子记录器：按序记录事件，可选在钩子中抛异常。"""

    def __init__(self, name: str, log: list, explode: str | None = None) -> None:
        self._name = name
        self.log = log
        self.explode = explode
        self.seen: dict[str, list] = {}

    @property
    def name(self) -> str:
        return self._name

    def initialize(self, ctx: PluginContext) -> None:
        self.log.append((self._name, "init"))
        self.ctx = ctx

    async def before_turn(self, turn: TurnHandle) -> None:
        if self.explode == "before_turn":
            raise RuntimeError(f"{self._name} 爆炸")
        self.log.append((self._name, "before_turn"))

    async def after_turn(self, turn: TurnHandle) -> None:
        self.log.append((self._name, "after_turn"))

    async def on_error(self, msg, exc) -> None:
        self.log.append((self._name, "on_error", str(exc)))

    async def on_restore(self, channel, history, seqs) -> None:
        self.log.append((self._name, "on_restore", channel, len(history)))

    async def on_session_evicted(self, session_key: str) -> None:
        self.log.append((self._name, "evicted", session_key))

    def terminate(self) -> None:
        self.log.append((self._name, "term"))


def _inbound(content: str, channel: str = "cli") -> InboundMessage:
    return InboundMessage(channel=channel, sender="u", chat_id="c",
                          content=content)


async def _turn(loop: AgentLoop, text: str, channel: str = "cli") -> str:
    outbound = await loop.handle_message(_inbound(text, channel))
    return outbound.text


# ── 生命周期顺序 ──────────────────────────────────────────────────

def test_initialize_before_first_message_and_terminate_reverse_idempotent():
    async def flow():
        log: list = []
        bus = MessageBus()
        provider = ScriptedProvider()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        pa, pb = RecorderPlugin("a", log), RecorderPlugin("b", log)
        loop.register_plugin(pa)
        loop.register_plugin(pb)

        loop._ensure_plugins_initialized()
        assert ("a", "init") in log and ("b", "init") in log
        assert log.index(("a", "init")) < log.index(("b", "init"))
        log.clear()

        reply = await _turn(loop, "第一条")
        assert reply == "好的"
        # 初始化不再重复；钩子按注册序分发
        assert log == [
            ("a", "before_turn"), ("b", "before_turn"),
            ("a", "after_turn"), ("b", "after_turn"),
        ]
        log.clear()

        loop.stop()
        loop.stop()  # 幂等
        bus.stop()
        return log

    log = asyncio.run(flow())
    assert log == [("b", "term"), ("a", "term")]  # 逆序，且二次 stop 不重复


# ── 错误隔离 ──────────────────────────────────────────────────────

def test_before_turn_exception_isolated_turn_survives():
    async def flow():
        log: list = []
        bus = MessageBus()
        provider = ScriptedProvider()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        loop.register_plugin(RecorderPlugin("boom", log, explode="before_turn"))
        loop.register_plugin(RecorderPlugin("next", log))
        reply = await _turn(loop, "第一条")
        loop.stop()
        bus.stop()
        return reply, log

    reply, log = asyncio.run(flow())
    assert reply == "好的"  # 回合不被拖垮
    # boom 的 before_turn 被跳过，next 照常收到分发（含 after_turn）
    assert ("next", "before_turn") in log
    assert ("next", "after_turn") in log
    assert all(name != "boom" or kind != "before_turn"
               for name, kind, *_ in log)


# ── scratch 命名空间 ──────────────────────────────────────────────

def test_scratch_namespaced_by_plugin_name():
    seen: dict[str, dict] = {}

    class ScratchPlugin(Plugin):
        def __init__(self, name: str) -> None:
            self._name = name

        @property
        def name(self) -> str:
            return self._name

        async def before_turn(self, turn: TurnHandle) -> None:
            seen[self._name] = dict(turn.scratch)  # 进入钩子时的快照
            turn.scratch["marker"] = self._name

    async def flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=ScriptedProvider(),
                         tools=ToolRegistry())
        loop.register_plugin(ScratchPlugin("p1"))
        loop.register_plugin(ScratchPlugin("p2"))
        await _turn(loop, "第一条")
        loop.stop()
        bus.stop()

    asyncio.run(flow())
    # 各插件只看到自己的命名空间：p1 写入的 marker 对 p2 不可见
    assert seen["p1"] == {}
    assert seen["p2"] == {}


# ── scratch 跨钩子交接（plug12-memory：before_turn 暂存 → after_turn 消费） ──

def test_scratch_cross_hook_handoff_staged_then_consumed():
    seen_after: dict[str, object] = {}

    class HandoffPlugin(Plugin):
        name = "handoff"

        async def before_turn(self, turn: TurnHandle) -> None:
            # 暂存（模拟 MemoryPlugin 召回 hits 暂存）
            turn.scratch["recall_hits"] = ["hit-1", "hit-2"]

        async def after_turn(self, turn: TurnHandle) -> None:
            # 消费后即清（不跨回合泄漏）
            seen_after["hits"] = turn.scratch.pop("recall_hits", None)
            seen_after["cleared"] = "recall_hits" not in turn.scratch

    async def flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=ScriptedProvider(),
                         tools=ToolRegistry())
        loop.register_plugin(HandoffPlugin())
        await _turn(loop, "第一条")
        loop.stop()
        bus.stop()

    asyncio.run(flow())
    assert seen_after["hits"] == ["hit-1", "hit-2"]  # before_turn 暂存可见
    assert seen_after["cleared"] is True             # 消费后即清除


# ── transform_history 特权分发 ────────────────────────────────────

def test_transform_history_only_for_declared_and_rewrites_in_place():
    calls: list[str] = []

    class NotDeclared(Plugin):
        @property
        def name(self) -> str:
            return "not_declared"

        async def transform_history(self, turn: TurnHandle) -> None:
            calls.append(self._name)

    class Declared(Plugin):
        name = "declared"
        rewrites_history = True

        async def transform_history(self, turn: TurnHandle) -> None:
            calls.append(self.name)
            # 就地改写：history 头插一条，seqs 对齐前插 None
            turn.history.insert(0, {"role": "user", "content": "[前缀]"})
            turn.seqs.insert(0, None)

    async def flow():
        bus = MessageBus()
        provider = ScriptedProvider()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        loop.register_plugin(NotDeclared())
        loop.register_plugin(Declared())
        await _turn(loop, "第一条")
        loop.stop()
        bus.stop()
        return provider, loop

    provider, loop = asyncio.run(flow())
    assert calls == ["declared"]  # 非声明者不被分发
    msgs = provider.calls[0]
    assert msgs[0]["content"] == "[前缀]" and msgs[1]["content"] == "第一条"
    # loop 内部历史同步改写且 seqs 对齐（与 loop 平行字典同对象）
    assert loop._history["cli:c"][0]["content"] == "[前缀]"
    assert loop._seqs["cli:c"] == [None, None, None]


# ── on_restore / on_session_evicted / on_error 分发 ──────────────

def test_on_restore_dispatched_after_rebuild(tmp_path):
    async def flow():
        log: list = []
        store = SessionStore(tmp_path / "isla.db")
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=ScriptedProvider(),
                         tools=ToolRegistry(), session_store=store)
        loop.register_plugin(RecorderPlugin("r", log))
        await _turn(loop, "第一条")
        loop.stop()
        bus.stop()
        store.close()
        return log

    log = asyncio.run(flow())
    restores = [e for e in log if e[0] == "r" and e[1] == "on_restore"]
    assert restores == [("r", "on_restore", "cli", 0)]  # 首轮事件库为空


def test_on_session_evicted_dispatched_on_lru_eviction():
    from agent.loop import _MAX_TRACKED_SESSIONS

    async def flow():
        log: list = []
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=ScriptedProvider(),
                         tools=ToolRegistry())
        loop.register_plugin(RecorderPlugin("e", log))
        for i in range(_MAX_TRACKED_SESSIONS + 1):
            await _turn(loop, f"m{i}", channel=f"ch{i}")
        loop.stop()
        bus.stop()
        return log

    log = asyncio.run(flow())
    evicted = [e[2] for e in log if e[0] == "e" and e[1] == "evicted"]
    assert evicted == ["ch0:c"]  # 最旧会话被淘汰且分发到达


def test_on_error_dispatched_on_run_error_path():
    class ExplodingProvider:
        streams_deltas = False

        async def chat(self, **kwargs):
            raise RuntimeError("主模型故障")

    async def flow():
        log: list = []
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=ExplodingProvider(),
                         tools=ToolRegistry())
        loop.register_plugin(RecorderPlugin("x", log))
        await bus.publish_inbound(_inbound("第一条"))
        runner = asyncio.create_task(loop.run())
        pump = asyncio.create_task(bus.dispatch_outbound())
        for _ in range(100):
            await asyncio.sleep(0.02)
            if any(e[1] == "on_error" for e in log):
                break
        loop.stop()
        bus.stop()
        await asyncio.gather(runner, pump, return_exceptions=True)
        return log

    log = asyncio.run(flow())
    errors = [e for e in log if e[1] == "on_error"]
    assert len(errors) == 1
    assert errors[0][2] == "主模型故障"


# ── on_error 隔离（plug12-self-alarm：一个插件 on_error 抛异常不影响另一插件） ──

def test_on_error_exception_isolated_other_plugin_still_dispatched():
    log: list = []

    class ExplodingOnError(Plugin):
        name = "exploding_on_error"

        async def on_error(self, msg, exc) -> None:
            log.append((self.name, str(exc)))
            raise RuntimeError("on_error 自身爆炸")

    class Observer(Plugin):
        name = "observer"

        async def on_error(self, msg, exc) -> None:
            log.append((self.name, str(exc)))

    async def flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=ScriptedProvider(),
                         tools=ToolRegistry())
        loop.register_plugin(ExplodingOnError())
        loop.register_plugin(Observer())
        # 经真实分发路径触发错误钩子（与 run() 错误路径同一分发器）
        await loop._plugins.dispatch_on_error(_inbound("m"), RuntimeError("主模型故障"))
        loop.stop()
        bus.stop()

    asyncio.run(flow())
    assert log == [
        ("exploding_on_error", "主模型故障"),
        ("observer", "主模型故障"),  # 前者抛异常不挡后者分发
    ]


# ── 贡献钩子 ──────────────────────────────────────────────────────

class EchoTool(Tool):
    def __init__(self) -> None:
        self.executed: list[dict] = []

    @property
    def name(self) -> str:
        return "plugin_echo"

    @property
    def description(self) -> str:
        return "回显输入"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs) -> str:
        self.executed.append(kwargs)
        return "echo"


def test_contributions_registered_once_at_init():
    class ContributingPlugin(Plugin):
        name = "contrib"

        def __init__(self) -> None:
            self.tool = EchoTool()

        def contribute_tools(self) -> list:
            return [self.tool]

        def contribute_prompt_blocks(self) -> list:
            return []

    async def flow():
        from agent.prompting import PromptAssembler
        bus = MessageBus()
        prompts = PromptAssembler()
        loop = AgentLoop(bus=bus, provider=ScriptedProvider(),
                         tools=ToolRegistry(), prompts=prompts)
        plugin = ContributingPlugin()
        loop.register_plugin(plugin)
        await _turn(loop, "第一条")
        await _turn(loop, "第二条")
        loop.stop()
        bus.stop()
        return loop, plugin

    loop, plugin = asyncio.run(flow())
    assert loop.tools._tools.get("plugin_echo") is plugin.tool  # 一次性注册
    result = asyncio.run(loop.tools.execute("plugin_echo", {}))
    assert result == "echo"


# ── LRU 淘汰 → 插件 per-session 状态联动清理（plug12-consolidation） ──

def test_on_session_evicted_clears_plugin_per_session_state(tmp_path):
    """淘汰会话后插件内计数与 deque 同步清除，再访问该会话计数从 0
    重新开始（经真实分发路径复验）。"""
    from agent.consolidation import ProfileStore
    from agent.plugins.builtin.consolidation_plugin import ConsolidationPlugin

    class CountingProvider:
        streams_deltas = False

        def __init__(self) -> None:
            self.consolidation_calls = 0

        async def chat(self, *, messages, tools, model, max_tokens, system):
            from agent.consolidation import CONSOLIDATION_SYSTEM_PROMPT
            if system == CONSOLIDATION_SYSTEM_PROMPT:
                self.consolidation_calls += 1
                return SimpleNamespace(tool_calls=None, content="不是整理稿")
            return SimpleNamespace(tool_calls=None, content="好的")

    async def flow():
        provider = CountingProvider()
        store = ProfileStore(
            tmp_path / "MEMORY.md", tmp_path / "SELF.md",
            tmp_path / "backups",
        )
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         consolidation=store, consolidation_every_turns=2)
        plugin = loop._plugins.plugins[0]
        assert isinstance(plugin, ConsolidationPlugin)

        await _turn(loop, "一")   # 计数 1
        await _turn(loop, "二")   # 计数 2 → 触发整理
        assert provider.consolidation_calls == 1
        assert plugin._turn_counts["cli:c"] == 2

        # 经 loop 分发路径淘汰该会话：插件状态同步清除
        await loop._plugins.dispatch_on_session_evicted("cli:c")
        assert "cli:c" not in plugin._turn_counts
        assert "cli:c" not in plugin._recent_turns

        await _turn(loop, "三")   # 计数从 0 重新开始
        await _turn(loop, "四")   # 再次计数 2 → 再次触发整理
        assert provider.consolidation_calls == 2
        loop.stop()
        bus.stop()
        return provider

    asyncio.run(flow())


# ── 外部目录加载 ──────────────────────────────────────────────────

GOOD_PLUGIN = '''
from agent.plugins import Plugin


class TmpExternalPlugin(Plugin):
    name = "tmp_external"

    async def before_turn(self, turn):
        turn.ctx["external_marker"] = "loaded"
'''

BAD_PLUGIN = "def broken(:\n"


def test_load_external_plugins_from_tmp_dir(tmp_path):
    (tmp_path / "good_plugin.py").write_text(GOOD_PLUGIN, encoding="utf-8")
    (tmp_path / "broken_plugin.py").write_text(BAD_PLUGIN, encoding="utf-8")

    async def flow():
        bus = MessageBus()
        provider = ScriptedProvider()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        count = loop.load_external_plugins(tmp_path)
        reply = await _turn(loop, "第一条")
        loop.stop()
        bus.stop()
        return count, reply, provider

    count, reply, provider = asyncio.run(flow())
    assert count == 1  # 坏文件 skip，好文件照常加载
    assert reply == "好的"  # 坏文件不炸启动
    assert provider.calls  # 回合正常走完


def test_load_external_plugins_missing_dir_silent():
    registry = PluginRegistry()
    assert registry.load_external_plugins("Z:/不存在/目录") == 0
    assert registry.plugins == []


# ── 注册表空时全 no-op ────────────────────────────────────────────

def test_empty_registry_all_dispatch_points_noop():
    async def flow():
        bus = MessageBus()
        provider = ScriptedProvider()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        reply = await _turn(loop, "第一条")
        loop.stop()
        bus.stop()
        return reply, provider

    reply, provider = asyncio.run(flow())
    assert reply == "好的"
    assert provider.calls == [[{"role": "user", "content": "第一条"}]]


# ── 契约底座自身 ──────────────────────────────────────────────────

def test_plugin_abc_name_is_only_abstract_member():
    class Minimal(Plugin):
        name = "minimal"

    plugin = Minimal()  # name 已实现即可实例化
    assert plugin.name == "minimal"
    assert plugin.rewrites_history is False
    # 钩子全空默认：可调用且不抛
    assert plugin.contribute_tools() == []
    assert plugin.contribute_prompt_blocks() == []


def test_plugin_context_frozen():
    ctx = PluginContext(bus=object(), provider=object(), model="m",
                        max_tokens=1)
    try:
        ctx.model = "x"  # type: ignore[misc]
        raised = False
    except Exception:
        raised = True
    assert raised  # 只读引用
    assert isinstance(PluginBase, type)


# ── 契约 v1.1（night13 sched13-contract）：异步生命周期钩子 start ──

class StartPlugin(Plugin):
    """start 记录器：可选在 start 中抛异常。"""

    def __init__(self, name: str, log: list, explode: bool = False) -> None:
        self._name = name
        self.log = log
        self._explode = explode
        self.start_count = 0

    @property
    def name(self) -> str:
        return self._name

    async def start(self, ctx: PluginContext) -> None:
        self.start_count += 1
        self.log.append(("start", self._name))
        if self._explode:
            raise RuntimeError(f"{self._name} start 爆炸")

    async def after_turn(self, turn: TurnHandle) -> None:
        self.log.append(("after_turn", self._name))


def test_start_called_once_in_registration_order():
    async def flow():
        log: list = []
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=ScriptedProvider(),
                         tools=ToolRegistry())
        pa, pb = StartPlugin("a", log), StartPlugin("b", log)
        loop.register_plugin(pa)
        loop.register_plugin(pb)
        loop._ensure_plugins_initialized()
        # 恰好一次：重复调用 start_all no-op；按注册序
        await loop._plugins.start_all(loop._plugin_ctx)
        await loop._plugins.start_all(loop._plugin_ctx)
        loop.stop()
        bus.stop()
        return log, pa, pb

    log, pa, pb = asyncio.run(flow())
    assert log == [("start", "a"), ("start", "b")]
    assert pa.start_count == 1 and pb.start_count == 1


def test_start_exception_isolated_others_still_start():
    async def flow():
        log: list = []
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=ScriptedProvider(),
                         tools=ToolRegistry())
        boom = StartPlugin("boom", log, explode=True)
        nxt = StartPlugin("next", log)
        loop.register_plugin(boom)
        loop.register_plugin(nxt)
        loop._ensure_plugins_initialized()
        # start 抛异常不阻断其余插件 start（统一错误隔离政策）
        await loop._plugins.start_all(loop._plugin_ctx)
        loop.stop()
        bus.stop()
        return log, boom, nxt

    log, boom, nxt = asyncio.run(flow())
    assert ("start", "next") in log
    assert nxt.start_count == 1
    assert boom.start_count == 1


def test_run_triggers_start_once_direct_path_does_not():
    """run() 启动后按注册序恰一次 start；handle_message 直调路径不经
    start（无 bus 场景行为与 v1 逐字节一致）。"""
    async def flow():
        log: list = []
        bus = MessageBus()
        provider = ScriptedProvider()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        plugin = StartPlugin("s", log)
        loop.register_plugin(plugin)

        # 直调路径：不触发 start，回合行为与 v1 一致
        reply = await loop.handle_message(_inbound("第一条"))
        assert reply.text == "好的"
        assert ("start", "s") not in log  # start 未被调用（after_turn 正常分发）
        assert provider.calls == [[{"role": "user", "content": "第一条"}]]

        # run() 路径：start 恰好一次（此前直调未计数）
        await bus.publish_inbound(_inbound("第二条"))
        runner = asyncio.create_task(loop.run())
        pump = asyncio.create_task(bus.dispatch_outbound())
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            await asyncio.sleep(0.02)
            if log.count(("start", "s")) >= 1 and ("after_turn", "s") in log:
                break
        loop.stop()
        bus.stop()
        await asyncio.gather(runner, pump, return_exceptions=True)
        return log, plugin

    log, plugin = asyncio.run(flow())
    assert log.count(("start", "s")) == 1  # 整个生命周期恰一次
    assert ("after_turn", "s") in log  # run() 消费照常


def test_start_default_noop_v1_plugins_untouched():
    """既有插件（不实现 start）经 start_all 零异常零行为变化；
    start 为普通异步方法、不在抽象集合——name 已实现即可实例化。"""

    class V1Plugin(Plugin):
        name = "v1_only"

    async def flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=ScriptedProvider(),
                         tools=ToolRegistry())
        loop.register_plugin(V1Plugin())
        loop._ensure_plugins_initialized()
        await loop._plugins.start_all(loop._plugin_ctx)  # 空默认不抛
        reply = await loop.handle_message(_inbound("第一条"))
        loop.stop()
        bus.stop()
        return reply

    reply = asyncio.run(flow())
    assert reply.text == "好的"
    import inspect
    assert not inspect.iscoroutinefunction(Plugin.terminate)  # terminate 仍同步
    assert inspect.iscoroutinefunction(Plugin.start)  # start 为 async
