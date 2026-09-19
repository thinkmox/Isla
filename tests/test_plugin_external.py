"""night12 plug12-external-e2e：外部目录插件经 build_agent 全链路离线验证。

tmp 目录写演示插件（echo 工具 + before_turn ctx 标记 + after_turn 计数），
tmp config（provider/model/api_key 最小集 + plugins_dir）+ monkeypatch
WORKSPACE + 可换装假 provider（build_agent 后、首条消息前替换——插件
惰性初始化在首条消息，装配时换 provider 不影响 ctx 链路）：
- 外部插件工具 schema 进注册表且经 function calling 可被调用执行；
- system prompt 含 before_turn 注入标记（经 contribute_prompt_blocks
  渲染 ctx——证明注入链路通）；
- after_turn 计数正确；
- 目录中语法坏 .py → 仅 warning skip，正常插件照常加载、启动不炸；
- 外部插件钩子抛异常 → 错误隔离不拖垮回合；
- plugins_dir=""（默认）→ 零加载。全部离线。
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import main as main_module
from bus.events import InboundMessage
from conftest import ensure_event_loop

DEMO_PLUGIN = '''
from agent.plugins import Plugin
from agent.prompting import PromptBlock
from agent.tools.base import Tool


class EchoTool(Tool):
    def __init__(self):
        self.executed = 0

    @property
    def name(self):
        return "plugin_echo"

    @property
    def description(self):
        return "回显输入（外部插件演示工具）"

    @property
    def parameters(self):
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs):
        self.executed += 1
        return "echo"


class DemoExternalPlugin(Plugin):
    name = "demo_external"

    def __init__(self):
        self.turns_done = 0
        self.tool = EchoTool()

    def contribute_tools(self):
        return [self.tool]

    def contribute_prompt_blocks(self):
        return [PromptBlock("demo_external", 60, self._render_marker)]

    def _render_marker(self, ctx):
        marker = ctx.get("external_marker", "")
        return f"[external:{marker}]" if marker else ""

    async def before_turn(self, turn):
        turn.ctx["external_marker"] = "on"

    async def after_turn(self, turn):
        self.turns_done += 1
'''

RAISING_PLUGIN = '''
from agent.plugins import Plugin


class RaisingExternalPlugin(Plugin):
    name = "raising_external"

    async def before_turn(self, turn):
        raise RuntimeError("外部插件钩子爆炸")
'''

BROKEN_PLUGIN = "def broken(:\n"


class CapturingProvider:
    """记录收到的 system/messages/tools；按脚本弹出回复。"""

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
        if isinstance(item, Exception):
            raise item
        return item


def _tool_call(name: str) -> SimpleNamespace:
    return SimpleNamespace(
        tool_calls=[SimpleNamespace(id="t1", name=name, arguments={})],
        content=None,
    )


def _write_config(tmp_path, plugins_dir) -> str:
    config_path = tmp_path / "config.json"
    data = {
        "provider": "qwen",
        "model": "qwen-max",
        "api_key": "k",
        "db_path": str(tmp_path / "isla.db"),
    }
    if plugins_dir is not None:
        data["plugins_dir"] = str(plugins_dir)
    config_path.write_text(json.dumps(data), encoding="utf-8")
    return str(config_path)


def _build(tmp_path, monkeypatch, plugins_dir):
    ensure_event_loop()
    config_path = _write_config(tmp_path, plugins_dir)
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)  # VEDA live 指 tmp
    loop, bus = main_module.build_agent(config_path)
    provider = CapturingProvider()
    loop.provider = provider  # 首条消息前换装：插件 ctx 尚未冻结
    return loop, bus, provider


def _plugin_by_name(loop, name):
    return next(p for p in loop._plugins.plugins if p.name == name)


def test_external_plugin_tool_prompt_and_count(tmp_path, monkeypatch):
    plugins = tmp_path / "external"
    plugins.mkdir()
    (plugins / "demo_plugin.py").write_text(DEMO_PLUGIN, encoding="utf-8")

    loop, bus, provider = _build(tmp_path, monkeypatch, plugins)
    demo = _plugin_by_name(loop, "demo_external")
    assert demo not in loop._plugins.plugins[:2]  # 恒注册在内置件之后

    reply = asyncio.run(loop.handle_message(InboundMessage(
        channel="cli", sender="u", chat_id="c", content="你好")))
    loop.stop()
    bus.stop()

    assert reply.text == "收到"
    # before_turn 注入标记经 contribute_prompt_blocks 进入 system prompt
    system = provider.calls[0]["system"] or ""
    assert "[external:on]" in system
    # 工具 schema 进注册表且对 provider 可见（function calling 面）
    assert loop.tools._tools.get("plugin_echo") is demo.tool
    tool_names = [t["function"]["name"] for t in provider.calls[0]["tools"]]
    assert "plugin_echo" in tool_names
    # after_turn 计数正确
    assert demo.turns_done == 1


def test_external_plugin_tool_callable_via_function_calling(tmp_path, monkeypatch):
    plugins = tmp_path / "external"
    plugins.mkdir()
    (plugins / "demo_plugin.py").write_text(DEMO_PLUGIN, encoding="utf-8")

    ensure_event_loop()
    config_path = _write_config(tmp_path, plugins)
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    loop, bus = main_module.build_agent(config_path)
    provider = CapturingProvider(script=[
        _tool_call("plugin_echo"),
        SimpleNamespace(tool_calls=None, content="工具调用完成"),
    ])
    loop.provider = provider

    reply = asyncio.run(loop.handle_message(InboundMessage(
        channel="cli", sender="u", chat_id="c", content="调用工具")))
    loop.stop()
    bus.stop()

    assert reply.text == "工具调用完成"
    demo = _plugin_by_name(loop, "demo_external")
    assert demo.tool.executed == 1  # 模型发起的调用被执行


def test_broken_plugin_file_skipped_startup_survives(tmp_path, monkeypatch):
    plugins = tmp_path / "external"
    plugins.mkdir()
    (plugins / "demo_plugin.py").write_text(DEMO_PLUGIN, encoding="utf-8")
    (plugins / "broken_plugin.py").write_text(BROKEN_PLUGIN, encoding="utf-8")

    loop, bus, provider = _build(tmp_path, monkeypatch, plugins)
    reply = asyncio.run(loop.handle_message(InboundMessage(
        channel="cli", sender="u", chat_id="c", content="你好")))
    loop.stop()
    bus.stop()

    assert reply.text == "收到"  # 坏文件不炸启动
    assert _plugin_by_name(loop, "demo_external").turns_done == 1  # 好文件照常


def test_external_plugin_hook_exception_isolated(tmp_path, monkeypatch):
    plugins = tmp_path / "external"
    plugins.mkdir()
    (plugins / "raising_plugin.py").write_text(RAISING_PLUGIN, encoding="utf-8")

    loop, bus, provider = _build(tmp_path, monkeypatch, plugins)
    reply = asyncio.run(loop.handle_message(InboundMessage(
        channel="cli", sender="u", chat_id="c", content="你好")))
    loop.stop()
    bus.stop()

    assert reply.text == "收到"  # 错误隔离：回合照常
    assert provider.calls[0]["messages"][0]["content"] == "你好"


def test_plugins_dir_empty_zero_load(tmp_path, monkeypatch):
    loop, bus, provider = _build(tmp_path, monkeypatch, None)
    names = [p.name for p in loop._plugins.plugins]
    loop.stop()
    bus.stop()
    assert "demo_external" not in names
    # 内置件照常（compaction/consolidation 经 build_agent 恒装配）
    assert "compaction" in names and "consolidation" in names
