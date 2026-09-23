"""night23-mcp-client：MCP 客户端/包装/插件离线测试。

用 tests/fake_mcp_server.py（stdlib 假 stdio server，子进程启动）覆盖：
握手、tools/list、tools/call 回显、isError 分支、调用超时、崩溃惰性
重连、allowed_tools 白名单、mcp_{server}__ 命名隔离、同名冲突跳过、
config strict 校验、build_agent 装配门（servers 空/缺省零装配零回归）。
全离线（假 server 在本机子进程，不触外网）。
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from agent.mcp.client import McpClient
from agent.mcp.config import McpConfig, mcp_config_from_dict
from agent.mcp.tool import McpToolWrapper
from agent.plugins.builtin.mcp_plugin import McpPlugin
from agent.tools.registry import ToolRegistry

FAKE_SERVER = str(Path(__file__).resolve().parent / "fake_mcp_server.py")

# Windows：子进程退出后管道状态稳定需要一点点时间（避免竞态）
SETTLE = 0.15


def _server_cmd(*extra: str) -> list[str]:
    return [sys.executable, FAKE_SERVER, *extra]


def _start_registry() -> ToolRegistry:
    return ToolRegistry()


async def _connect_default(*extra: str, timeout: float = 30.0) -> McpClient:
    client = McpClient("fake", _server_cmd(*extra), timeout=timeout)
    await client.connect()
    return client


async def _stop(client: McpClient) -> None:
    client.mark_stopping()
    await client.disconnect()


async def _plugin_start(servers, registry) -> McpPlugin:
    plugin = McpPlugin(servers, registry)
    await plugin.start(_fake_ctx())
    return plugin


def _fake_ctx():
    from agent.plugins.base import PluginContext

    class _Bus:
        pass

    class _Provider:
        pass

    return PluginContext(bus=_Bus(), provider=_Provider(),
                         model="m", max_tokens=100)


def _run(coro):
    return asyncio.run(coro)


# ── 客户端：握手 / 列表 / 调用 ───────────────────────────────────

def test_handshake_list_and_call():
    async def main():
        client = await _connect_default()
        try:
            assert client.connected
            assert client.protocol_version == "2025-06-18"
            names = [i.name for i in client.tool_infos]
            assert names == ["echo", "ping"]
            out = await client.call("echo", {"text": "hello"})
            assert out == "echo:hello"
            out2 = await client.call("ping", {})
            assert out2 == "pong"
        finally:
            await _stop(client)
    _run(main())


def test_unknown_tool_jsonrpc_error_returns_string():
    async def main():
        client = await _connect_default()
        try:
            out = await client.call("nope", {})
            assert "错误" in out and "nope" in out
            assert client.connected  # JSON-RPC error 不拆连接
        finally:
            await _stop(client)
    _run(main())


# ── isError / 调用超时 / 崩溃惰性重连 ────────────────────────────

def test_is_error_branch_returns_error_string():
    async def main():
        client = await _connect_default("--is-error")
        try:
            out = await client.call("echo", {"text": "x"})
            assert "错误" in out and "boom" in out
            assert client.connected  # 远端已执行报失败：连接保留
        finally:
            await _stop(client)
    _run(main())


def test_call_timeout_returns_error_and_marks_down():
    async def main():
        client = await _connect_default("--slow", "5", timeout=0.5)
        try:
            out = await client.call("echo", {"text": "x"})
            assert "错误" in out and "超时" in out
            assert not client.connected  # 超时拆线标记 down
        finally:
            await _stop(client)
    _run(main())


def test_crash_then_lazy_reconnect_succeeds():
    async def main():
        # crash-after 1：答完第 1 次调用即退出；第 2 次调用应触发惰性
        # 重连（新进程计数重置）并成功
        client = await _connect_default("--crash-after", "1")
        try:
            first = await client.call("echo", {"text": "one"})
            assert first == "echo:one"
            await asyncio.sleep(SETTLE)  # 等子进程退出被观察到
            assert not client.connected
            second = await client.call("echo", {"text": "two"})
            assert second == "echo:two"
            assert client.connected
        finally:
            await _stop(client)
    _run(main())


def test_stopping_client_reports_unavailable():
    async def main():
        client = await _connect_default()
        client.mark_stopping()
        try:
            await client.disconnect()
            out = await client.call("echo", {"text": "x"})
            assert "错误" in out  # 停止态不再重连，错误串返回
        finally:
            pass
    _run(main())


# ── McpToolWrapper ───────────────────────────────────────────────

def test_wrapper_naming_schema_and_execute():
    async def main():
        client = await _connect_default()
        try:
            info = client.tool_infos[0]
            w = McpToolWrapper(client, info)
            assert w.name == "mcp_fake__echo"
            assert w.description.startswith("[MCP:fake] ")
            assert w.parameters == info.input_schema
            schema = w.to_schema()
            assert schema["function"]["name"] == "mcp_fake__echo"
            assert await w.execute(text="via-wrapper") == "echo:via-wrapper"
        finally:
            await _stop(client)
    _run(main())


# ── McpPlugin：注册/白名单/冲突/收尾 ─────────────────────────────

def test_plugin_registers_wrappers_and_terminate_kills():
    async def main():
        registry = _start_registry()
        servers = mcp_config_from_dict({
            "servers": [{"name": "fake", "command": _server_cmd()}],
        }).servers
        plugin = await _plugin_start(servers, registry)
        assert "mcp_fake__echo" in registry._tools
        assert "mcp_fake__ping" in registry._tools
        assert registry._tools["mcp_fake__echo"].server_name == "fake"
        # terminate：同步收尾（running loop 里排 disconnect 任务）
        plugin.terminate()
        await asyncio.sleep(0.5)
        for client in plugin.clients.values():
            assert not client.connected
    _run(main())


def test_plugin_allowed_tools_filter():
    async def main():
        registry = _start_registry()
        servers = mcp_config_from_dict({
            "servers": [{"name": "fake", "command": _server_cmd(),
                         "allowed_tools": ["ping"]}],
        }).servers
        await _plugin_start(servers, registry)
        assert "mcp_fake__ping" in registry._tools
        assert "mcp_fake__echo" not in registry._tools
    _run(main())


def test_plugin_name_conflict_skips_existing():
    async def main():
        registry = _start_registry()

        class Sentinel:
            pass

        registry._tools["mcp_fake__echo"] = Sentinel()  # 占位同名工具
        servers = mcp_config_from_dict({
            "servers": [{"name": "fake", "command": _server_cmd()}],
        }).servers
        await _plugin_start(servers, registry)
        assert isinstance(registry._tools["mcp_fake__echo"], Sentinel)
        assert "mcp_fake__ping" in registry._tools  # 无冲突的正常注册
    _run(main())


def test_plugin_start_failure_keeps_lazy_client_no_tools():
    async def main():
        registry = _start_registry()
        servers = mcp_config_from_dict({
            "servers": [{"name": "bad",
                         "command": [sys.executable, "-c",
                                     "import sys; sys.exit(3)"]}],
        }).servers
        plugin = await _plugin_start(servers, registry)  # 不抛穿启动
        assert "bad" in plugin.clients
        assert not registry._tools
    _run(main())


# ── config.mcp strict 校验 ───────────────────────────────────────

def test_mcp_config_defaults_and_strict():
    assert mcp_config_from_dict(None) == McpConfig()
    assert mcp_config_from_dict({}).servers == ()
    with pytest.raises(ValueError):
        mcp_config_from_dict({"nope": 1})
    with pytest.raises(ValueError):
        mcp_config_from_dict({"servers": [{"name": "x"}]})  # 缺 command
    with pytest.raises(ValueError):
        mcp_config_from_dict({"servers": [{"command": ["python"]}]})  # 缺 name
    with pytest.raises(ValueError):
        mcp_config_from_dict({"servers": [{"name": "x", "command": []}]})
    with pytest.raises(ValueError):
        mcp_config_from_dict({"servers": [
            {"name": "x", "command": ["p"], "timeout": -1}]})
    with pytest.raises(ValueError):
        mcp_config_from_dict({"servers": [
            {"name": "x", "command": ["p"], "env": {"K": 1}}]})
    with pytest.raises(ValueError):
        mcp_config_from_dict({"servers": [
            {"name": "x", "command": ["p"], "allowed_tools": [""]}]})

    cfg = mcp_config_from_dict({"servers": [
        {"name": " qq ", "command": ["python", "s.py"],
         "env": {"A": "B"}, "timeout": 10, "allowed_tools": ["t"]}]})
    s = cfg.servers[0]
    assert s.name == "qq" and s.timeout == 10.0 and s.env == {"A": "B"}


def test_config_validate_mcp_section_type():
    from agent.config import _validate
    with pytest.raises(ValueError) as ei:
        _validate({"mcp": []})
    assert "config.mcp" in str(ei.value)


# ── build_agent 装配门：空/缺省零装配，配置了才装配 ───────────────

def _write_cfg(tmp_path, extra: dict):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(dict(
        {"provider": "qwen", "model": "qwen-max", "api_key": "k",
         "db_path": str(tmp_path / "isla.db")}, **extra)),
        encoding="utf-8")
    return cfg


def test_build_agent_without_mcp_zero_assembly(tmp_path, monkeypatch):
    import main as main_mod
    monkeypatch.setattr(main_mod, "WORKSPACE", tmp_path)
    loop, bus = main_mod.build_agent(str(_write_cfg(tmp_path, {})))
    try:
        assert all(p.name != "mcp" for p in loop._plugins.plugins)
        assert not [n for n in loop.tools._tools if n.startswith("mcp_")]
    finally:
        loop.stop()
        bus.stop()


def test_build_agent_with_mcp_registers_plugin(tmp_path, monkeypatch):
    import main as main_mod
    monkeypatch.setattr(main_mod, "WORKSPACE", tmp_path)
    cfg = _write_cfg(tmp_path, {"mcp": {"servers": [
        {"name": "fake", "command": _server_cmd()}]}})
    loop, bus = main_mod.build_agent(str(cfg))
    try:
        names = [p.name for p in loop._plugins.plugins]
        assert "mcp" in names
        # 贡献面语义：contribute_tools 为空（工具在 start 时注册）
        plugin = next(p for p in loop._plugins.plugins if p.name == "mcp")
        assert plugin.contribute_tools() == []
    finally:
        loop.stop()
        bus.stop()
