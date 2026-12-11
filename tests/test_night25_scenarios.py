"""night25 组合场景套件（收尾硬门）。

a) shell_safety 拦截→shell_restore 改写→restore 目录落点全链
b) /undo 全链（成功回滚 + checkpoint 越界拒绝 + 回执落库）
c) /status /chatid 输出形状
d) spawn sync 全链（FakeProvider 子 turn 工具调用 → 结果包络 → 主回合引用）
e) spawn 后台完成回灌全链
f) context_pressure 收尾全链
g) meme 开态全链（catalog → 装饰 → 净文本落库 → 渠道假 api 收 media）
   + 六开关关态逐位零变化抽样
h) 契约 inspect（night21 先例：契约 v1.1 面不回归 + 新能力均走工具/
   prompt 面，非插件钩子）+ config.example.json 全键终检

全部离线（FakeProvider / transport / _run 注入），工件 tmp 注入。
"""
from __future__ import annotations

import asyncio
import inspect
import json
import re
from pathlib import Path
from types import SimpleNamespace

from agent.compaction import CompactionCheckpoint, CompactionManager, CompactionStore
from agent.loop import AgentLoop
from agent.meme import MemeCatalog, meme_prompt_block
from agent.outbound import OutboundMessage
from agent.plugins.base import Plugin
from agent.prompting import PromptAssembler
from agent.session_store import SessionStore
from agent.subagent import SpawnManageTool, SpawnRuntime, SpawnTool
from agent.tools.base import Tool
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus
from channels.cli import CLIChannel
from channels.telegram import TelegramChannel
from channels.telegram_utils import TelegramRateLimiter
from conftest import ensure_event_loop


# ── 通用 fakes ────────────────────────────────────────────────────

class ScriptProvider:
    """脚本化 provider：str=final 文本；SimpleNamespace(tool_calls=...)=工具轮。"""

    def __init__(self, script) -> None:
        self._script = list(script)
        self.calls: list[dict] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        import copy
        self.calls.append({
            "tools": copy.deepcopy(tools), "system": system,
            "history": [dict(m) for m in messages],
        })
        action = self._script.pop(0) if self._script else "好的。"
        if isinstance(action, str):
            return SimpleNamespace(tool_calls=None, content=action)
        return SimpleNamespace(tool_calls=[action], content="")


def _tool_call(name: str, arguments: dict, cid: str = "tc1"):
    return SimpleNamespace(id=cid, name=name, arguments=arguments)


class EchoTool(Tool):
    name = "echo"
    description = "echo"
    parameters = {"type": "object", "properties": {}}

    def __init__(self, payload: str) -> None:
        self._payload = payload

    async def execute(self, **kwargs) -> str:
        return self._payload


class FakeFetch(Tool):
    name = "web_fetch"
    description = "fake fetch"
    parameters = {"type": "object", "properties": {}}

    async def execute(self, **kwargs) -> str:
        return "子代理抓取结果"


def _turn(loop: AgentLoop, content: str, channel: str = "cli",
          chat_id: str = "default", **meta) -> OutboundMessage:
    return asyncio.run(loop.handle_message(InboundMessage(
        channel=channel, sender="user", chat_id=chat_id, content=content,
        metadata=meta or None,
    )))


async def _aturn(loop: AgentLoop, content: str, channel: str = "cli",
                 chat_id: str = "default", **meta) -> OutboundMessage:
    return await loop.handle_message(InboundMessage(
        channel=channel, sender="user", chat_id=chat_id, content=content,
        metadata=meta or None,
    ))


# ── (a) shell_safety → shell_restore 全链 ────────────────────────

def test_scenario_a_shell_safety_and_restore_chain(tmp_path, monkeypatch):
    import main as main_module
    from agent.tools.shell import ShellTool
    from agent.tools import shell as shell_module

    class FakeRun:
        def __init__(self):
            self.commands = []

        async def __call__(self, command, timeout, working_dir=""):
            self.commands.append(command)
            return ("", "", 0, False)

    fake = FakeRun()
    monkeypatch.setattr(shell_module, "_run", fake)
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()
    agent_loop, bus = main_module.build_agent(str(_config(
        tmp_path, enable_shell_tool=True,
        shell_restore_dir=str(tmp_path / "restore"))))
    bus.stop()
    tool = agent_loop.tools._tools["shell"]
    assert isinstance(tool, ShellTool)

    # 拦截段：交互命令命中 → 拦截文案，不执行
    out1 = asyncio.run(tool.execute(command="vim /etc/hosts"))
    assert out1 == "shell_safety 拦截：vim 会打开交互式界面，请改用非交互命令。"
    assert fake.commands == []
    # 改写段：rm → mv 软删，restore 目录落点 = config 键
    out2 = asyncio.run(tool.execute(command="rm -rf a.txt"))
    import shlex as _shlex
    assert fake.commands == [_shlex.join(
        ["mv", "--", "a.txt", str(tmp_path / "restore")])]
    assert (tmp_path / "restore").is_dir()
    assert json.loads(out2)["exit_code"] == 0
    bus.stop()


# ── (b) /undo 全链 ───────────────────────────────────────────────

def test_scenario_b_undo_full_chain(tmp_path):
    # 拒绝路径（独立会话）：checkpoint 越过末轮区间 → fail-loud
    provider = ScriptProvider(["第一轮回复"])
    store = SessionStore(tmp_path / "rej.db")
    compaction = CompactionManager(CompactionStore(tmp_path / "c1.db"))
    loop = _loop(provider, session_store=store, compaction=compaction)
    _turn(loop, "第一轮")
    compaction.store.save(CompactionCheckpoint(
        channel="cli", summary="摘要", source_from_seq=10,
        session_key="cli:default"))
    rejected = _turn(loop, "/undo")
    assert "无法撤销" in rejected.text
    assert [e.text for e in store.load_history("cli")] == [
        "第一轮", "第一轮回复", rejected.text]  # 只增回执
    store.close()

    # 成功路径（独立会话）：删末轮 + 回执落库 + 记忆未回滚声明
    ensure_event_loop()  # asyncio.run 清空 loop 后 MessageBus 构造需要
    provider2 = ScriptProvider(["第一轮回复", "第二轮回复"])
    store2 = SessionStore(tmp_path / "ok.db")
    loop2 = _loop(provider2, session_store=store2)
    _turn(loop2, "第一轮")
    _turn(loop2, "第二轮")
    receipt = _turn(loop2, "/undo")
    assert "已撤销上一轮对话" in receipt.text and "记忆未回滚" in receipt.text
    texts = [e.text for e in store2.load_history("cli")]
    assert "第二轮" not in texts and receipt.text in texts
    # 空历史（新渠道）
    out = _turn(loop2, "/undo") if False else asyncio.run(
        loop2.handle_message(InboundMessage(
            channel="fresh", sender="u", chat_id="d", content="/undo")))
    assert out.text == "没有可撤销的上一轮对话。"
    store2.close()


# ── (c) /status /chatid 输出形状 ─────────────────────────────────

def test_scenario_c_status_and_chatid(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "VERSION").write_text("abc123\n", encoding="utf-8")
    loop = _loop(ScriptProvider([]))
    status = _turn(loop, "/status").text
    assert status.startswith("当前运行状态：\n版本：abc123\n")
    assert "模型：fake-model" in status
    assert "调度任务（启用）：n/a" in status and "wake 候选池：n/a" in status
    chatid = _turn(loop, "/chatid", channel="qqbot", chat_id="c2c:XYZ").text
    assert "qqbot:c2c:XYZ" in chatid and "schedule_targets" in chatid


# ── (d) spawn sync 全链 ──────────────────────────────────────────

def _spawn_runtime(provider, tmp_path, bus=None):
    return SpawnRuntime(
        provider=provider, model="fake-model", workspace=tmp_path,
        bus=bus,
        tool_factories={"web_fetch": lambda td: FakeFetch()},
    )


def test_scenario_d_spawn_sync_chain(tmp_path):
    child_provider = ScriptProvider([
        _tool_call("web_fetch", {"url": "https://x"}, "c1"),
        "子代理结论：完成",
    ])
    runtime = _spawn_runtime(child_provider, tmp_path)
    tools = ToolRegistry()
    tools.register(EchoTool("echo"))
    tools.register(SpawnTool(runtime))

    parent = ScriptProvider([
        _tool_call("spawn", {"task": "调研主题X", "label": "调研",
                             "profile": "research"}),
        "主回复：已引用子任务结果。",
    ])
    loop = _loop(parent, tools=tools)
    reply = _turn(loop, "帮我调研")
    assert reply.text == "主回复：已引用子任务结果。"
    # 主回合引用子任务结果：第二次父调用历史含结果包络
    tool_msgs = [m for m in parent.calls[1]["history"]
                 if m.get("role") == "tool"]
    assert any("[子任务「调研」结果]" in (m.get("content") or "")
               and "退出原因: completed" in (m.get("content") or "")
               and "子代理结论：完成" in (m.get("content") or "")
               for m in tool_msgs)
    # child 真的跑了一轮工具调用
    assert len(child_provider.calls) == 2
    # trace + task_dir 落盘
    lines = (tmp_path / "memory" / "spawn_trace.jsonl").read_text(
        encoding="utf-8").strip().splitlines()
    assert [json.loads(l)["phase"] for l in lines] == ["started", "completed"]


# ── (e) spawn 后台完成回灌全链 ───────────────────────────────────

def test_scenario_e_spawn_background_chain(tmp_path):
    async def scenario():
        bus = MessageBus()
        child_provider = ScriptProvider(["后台任务完成内容"])
        runtime = _spawn_runtime(child_provider, tmp_path, bus=bus)
        tools = ToolRegistry()
        tools.register(SpawnTool(runtime,
                                 context_provider=lambda: ("cli", "default")))
        parent = ScriptProvider([
            _tool_call("spawn", {"task": "后台长任务", "label": "长任务",
                                 "run_in_background": True}),
            "已告知用户后台处理中。",
        ])
        loop = _loop(parent, tools=tools, bus=bus)
        receipt = await _aturn(loop, "开始后台任务")
        assert receipt.text == "已告知用户后台处理中。"
        # 工具结果（后台回执）在主回合历史里
        tool_msgs = [m for m in parent.calls[1]["history"]
                     if m.get("role") == "tool"]
        assert any("已创建后台任务「长任务」（job_id=" in (m.get("content") or "")
                   for m in tool_msgs)
        # 等 worker 完成 → 回灌进父 bus（origin=cli:default）
        job_id = re.search(r"job_id=([0-9a-f]+)",
                           tool_msgs[0]["content"]).group(1)
        await runtime._background[job_id].task
        (msg,) = _drain(bus)
        assert (msg.channel, msg.role, msg.chat_id) == ("cli", "assistant", "default")
        assert msg.text.startswith("[后台任务回传]")
        assert "退出原因: 正常完成" in msg.text
        assert "后台任务完成内容" in msg.text
        await runtime.close()

    asyncio.run(scenario())


def _drain(bus: MessageBus):
    msgs = []
    while not bus._outbound.empty():
        msgs.append(bus._outbound.get_nowait())
    return msgs


# ── (f) context_pressure 收尾全链 ────────────────────────────────

def test_scenario_f_pressure_wrapup_chain():
    provider = ScriptProvider([
        _tool_call("echo", {}),
        "收尾答复",
    ])
    tools = ToolRegistry()
    tools.register(EchoTool("字" * 30))
    loop = AgentLoop(
        bus=MessageBus(), provider=provider, tools=tools,
        model="fake-model", max_iterations=5,
        context_pressure_enabled=True,
        context_pressure_window_tokens=100, context_pressure_ratio=0.8,
    )
    reply = _turn(loop, "字" * 50)
    assert reply.text == "收尾答复"
    assert len(provider.calls) == 2
    assert provider.calls[1]["tools"] == []           # 收尾轮无工具
    assert "上下文压力较高" in (provider.calls[1]["system"] or "")


# ── (g) meme 开态全链 + 六开关关态抽样 ───────────────────────────

def test_scenario_g_meme_full_chain_and_channel(tmp_path):
    memes = tmp_path / "memes"
    (memes / "shy").mkdir(parents=True)
    (memes / "manifest.json").write_text(
        '{"categories": {"shy": {"desc": "害羞"}}}', encoding="utf-8")
    (memes / "shy" / "a.png").write_bytes(b"png")
    catalog = MemeCatalog(memes)

    prompts = PromptAssembler()
    prompts.add(meme_prompt_block(catalog))
    store = SessionStore(tmp_path / "isla.db")
    loop = AgentLoop(
        bus=MessageBus(), provider=ScriptProvider(["好的。<meme:shy>"]),
        tools=ToolRegistry(), model="fake-model", prompts=prompts,
        session_store=store, meme_catalog=catalog,
    )
    out = _turn(loop, "你好")
    assert out.text == "好的。" and out.media == [str(memes / "shy" / "a.png")]
    assert store.load_history("cli")[-1].text == "好的。"  # 净文本落库

    # 渠道假 api 收 media（telegram 先图后文）
    class _Api:
        def __init__(self):
            self.photos, self.sent = [], []

        async def send_message(self, chat_id, text, parse_mode=None):
            self.sent.append(text)
            return {"message_id": 1}

        async def send_photo(self, chat_id, photo_path):
            self.photos.append(photo_path)
            return {"message_id": 2}

    ensure_event_loop()  # asyncio.run 清空 loop 后 MessageBus 构造需要
    api = _Api()
    channel = TelegramChannel(bus=MessageBus(), api=api)
    channel._limiter = TelegramRateLimiter(
        send_interval_s=0.001, global_interval_s=0.0)
    channel._reply_chat_id = "1001"
    # 渠道按 channel 标签消费：loop 产出为 cli 渠道，投递前改贴 telegram
    tg_out = OutboundMessage(channel="telegram", role="assistant",
                             text=out.text, media=out.media)
    asyncio.run(channel._on_response(tg_out))
    assert api.photos == [str(memes / "shy" / "a.png")]
    assert api.sent[-1] == "好的。"
    store.close()


def test_scenario_g_six_switches_off_sampling(tmp_path, monkeypatch):
    """六开关关态零变化抽样：默认配置下 subagent/meme 不装配、shell 不
    注册；显式关（commands/pressure/safety/restore）时行为与基线一致。"""
    import main as main_module

    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()
    agent_loop, bus = main_module.build_agent(str(_config(tmp_path)))
    bus.stop()
    # 默认关面：shell/subagent 工具不存在、meme catalog/prompt 块不在
    assert "shell" not in agent_loop.tools._tools
    assert "spawn" not in agent_loop.tools._tools
    assert agent_loop._meme_catalog is None
    assert all(b.label != "memes" for b in agent_loop.prompts._blocks)

    # 显式关面：commands_enabled=False → /undo 原样走普通回合
    provider = ScriptProvider(["普通回复"])
    plain_loop = AgentLoop(
        bus=MessageBus(), provider=provider, tools=ToolRegistry(),
        model="fake-model", session_store=SessionStore(tmp_path / "x.db"),
        commands_enabled=False, context_pressure_enabled=False,
    )
    out = _turn(plain_loop, "/undo")
    assert out.text == "普通回复"
    assert "/undo" in [str(m.get("content"))
                       for m in provider.calls[0]["history"]]


# ── (h) 契约 inspect + config.example 全键终检 ───────────────────

_FROZEN_HOOKS = {
    "initialize", "start", "terminate",
    "before_turn", "transform_history", "after_turn", "post_turn",
    "on_inbound", "before_tool_call", "after_tool_call",
    "before_outbound", "on_delivery_receipt",
    "on_error", "on_restore", "on_session_evicted",
    "contribute_tools", "contribute_prompt_blocks",
}


def test_scenario_h_contract_v1_1_unchanged():
    public = {
        name for name, value in inspect.getmembers(Plugin, inspect.isfunction)
        if not name.startswith("_")
    }
    assert public == _FROZEN_HOOKS          # 契约 v1.2 钩子集合逐项一致
    assert Plugin.rewrites_history is False
    # night25 新能力均走工具/prompt/构造器面，非插件钩子
    assert issubclass(SpawnTool, Tool) and not issubclass(SpawnTool, Plugin)
    assert issubclass(SpawnManageTool, Tool) and not issubclass(
        SpawnManageTool, Plugin)
    assert not hasattr(SpawnTool, "contribute_tools")
    # cli 渠道出站降级面在位（media → 提示行）
    assert hasattr(CLIChannel, "_on_response")
    # NOTES night25 锚点在位
    core = Path("NOTES/agent-core-assumptions.md").read_text(encoding="utf-8")
    assert "## night25 小节" in core
    tooling = Path("NOTES/tooling-assumptions.md").read_text(encoding="utf-8")
    assert "night25 小节" in tooling


def test_scenario_h_config_example_all_night25_keys():
    with open("config.example.json", encoding="utf-8") as f:
        data = json.load(f)
    expected = {
        "shell_safety_enabled": True,
        "shell_restore_enabled": True,
        "shell_restore_dir": "",
        "commands_enabled": True,
        "subagent_enabled": False,
        "subagent_max_active": 2,
        "context_pressure_enabled": True,
        "context_pressure_window_tokens": 65536,
        "context_pressure_ratio": 0.8,
        "meme_enabled": False,
        "memes_dir": "",
    }
    for key, value in expected.items():
        assert key in data and data[key] == value, key


# ── helpers ──────────────────────────────────────────────────────

def _loop(provider, session_store=None, compaction=None, tools=None,
          bus=None, **kw) -> AgentLoop:
    return AgentLoop(
        bus=bus or MessageBus(), provider=provider,
        tools=tools or ToolRegistry(), model="fake-model",
        session_store=session_store, compaction=compaction, **kw)


def _config(tmp_path, **extra):
    config_path = tmp_path / "config.json"
    data = {"provider": "qwen", "model": "m", "api_key": "k",
            "db_path": str(tmp_path / "isla.db")}
    data.update(extra)
    config_path.write_text(json.dumps(data), encoding="utf-8")
    return config_path
