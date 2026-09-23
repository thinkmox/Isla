"""night23-mcp-qqmusic：自建 QQ音乐热歌 MCP server 测试（全离线）。

覆盖：榜单解析（排名/歌手合并/裸列表/裁剪/空榜 fail）、fixture 模式
经真实子进程 server + step2 客户端全帧、isError 错误分支、McpPlugin
注册 e2e（mcp_qqmusic__hot_songs 进 ToolRegistry）、假 provider 全链
（模型调 mcp_qqmusic__hot_songs → 结果进回复）。
真实接口的受控实跑不进测试（触网只归受控验证，样本落
NOTES/tooling-assumptions.md）。
"""
from __future__ import annotations

import asyncio
import json
import sys
from types import SimpleNamespace

import pytest

from agent.mcp.client import McpClient
from agent.mcp.config import mcp_config_from_dict
from agent.plugins.builtin.mcp_plugin import McpPlugin
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

SERVER = "mcp_servers/qqmusic_server.py"

RAW_RESPONSE = {
    "code": 0,
    "req_1": {
        "code": 0,
        "data": {
            "topId": 4,
            "songInfoList": [
                {"title": "歌A", "singer": [{"name": "歌手X"}, {"name": "歌手Y"}]},
                {"title": "歌B", "singer": [{"name": "歌手Z"}]},
                {"title": "歌C", "singer": []},
                {"title": "歌D", "singer": [{"name": "歌手W"}]},
                {"title": "歌E", "singer": [{"name": "歌手V"}]},
            ],
        },
    },
}


def _run(coro):
    return asyncio.run(coro)


def _server_cmd(*extra: str) -> list[str]:
    return [sys.executable, SERVER, *extra]


# ── 解析单元 ─────────────────────────────────────────────────────

def test_parse_ranking_singers_and_clipping():
    from mcp_servers.qqmusic_server import parse_toplist
    text = parse_toplist(RAW_RESPONSE, 3)
    lines = text.splitlines()
    assert lines[0] == "1. 歌A - 歌手X、歌手Y"
    assert lines[1] == "2. 歌B - 歌手Z"
    assert lines[2] == "3. 歌C"  # 无歌手不挂尾横线
    assert len(lines) == 3
    all_text = parse_toplist(RAW_RESPONSE, 999)
    assert len(all_text.splitlines()) == 5


def test_parse_bare_list_fixture_and_bad_structures():
    from mcp_servers.qqmusic_server import parse_toplist
    text = parse_toplist([{"title": "单曲", "singer": "字符串歌手"}], 10)
    assert text == "1. 单曲 - 字符串歌手"
    with pytest.raises(RuntimeError):
        parse_toplist({"nope": 1}, 10)
    with pytest.raises(RuntimeError):
        parse_toplist({"req_1": {"data": {"songInfoList": []}}}, 10)
    with pytest.raises(RuntimeError):
        parse_toplist("bad", 10)


# ── 子进程 server + step2 客户端全帧（fixture 模式，离线） ─────────

def _fixture_env(tmp_path) -> dict:
    f = tmp_path / "qq_fixture.json"
    f.write_text(json.dumps(RAW_RESPONSE, ensure_ascii=False),
                 encoding="utf-8")
    return {"ISLA_QQMUSIC_FIXTURE": str(f)}


def test_client_full_frame_against_qqmusic_server(tmp_path):
    async def main():
        client = McpClient("qqmusic", _server_cmd(),
                           env=_fixture_env(tmp_path), timeout=10)
        try:
            infos = await client.connect()
            assert [i.name for i in infos] == ["hot_songs"]
            out = await client.call("hot_songs", {"top_n": 2})
            assert out == "1. 歌A - 歌手X、歌手Y\n2. 歌B - 歌手Z"
            out_all = await client.call("hot_songs", {})
            assert len(out_all.splitlines()) == 5  # 默认 top_n=10（fixture 共 5 首）
        finally:
            client.mark_stopping()
            await client.disconnect()
    _run(main())


def test_server_error_branch_is_error_result(tmp_path):
    async def main():
        bad = tmp_path / "bad_fixture.json"
        bad.write_text(json.dumps({"req_1": {"data": {}}}), encoding="utf-8")
        client = McpClient("qqmusic", _server_cmd(),
                           env={"ISLA_QQMUSIC_FIXTURE": str(bad)},
                           timeout=10)
        try:
            await client.connect()
            out = await client.call("hot_songs", {"top_n": 3})
            assert "错误" in out and "获取榜单失败" in out
            assert client.connected  # isError 结果不拆连接
        finally:
            client.mark_stopping()
            await client.disconnect()
    _run(main())


# ── McpPlugin 注册 e2e ───────────────────────────────────────────

def _fake_ctx():
    from agent.plugins.base import PluginContext

    class _P:
        pass

    return PluginContext(bus=_P(), provider=_P(), model="m", max_tokens=100)


def test_plugin_registers_hot_songs_and_registry_execute(tmp_path):
    async def main():
        registry = ToolRegistry()
        servers = mcp_config_from_dict({"servers": [{
            "name": "qqmusic", "command": _server_cmd(),
            "env": _fixture_env(tmp_path), "timeout": 10,
        }]}).servers
        plugin = McpPlugin(servers, registry)
        try:
            await plugin.start(_fake_ctx())
            assert "mcp_qqmusic__hot_songs" in registry._tools
            out = await registry.execute("mcp_qqmusic__hot_songs",
                                         {"top_n": 2})
            assert out.startswith("1. 歌A")
        finally:
            plugin.terminate()
            await asyncio.sleep(0.3)
    _run(main())


# ── 假 provider 全链：模型调 hot_songs → 结果进回复 ────────────────

class _ToolThenReplyProvider:
    """第 1 次调用发起 hot_songs 工具调用；第 2 次读取 tool 消息成文回复。"""

    def __init__(self) -> None:
        self.calls = 0

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls += 1
        if self.calls == 1:
            return SimpleNamespace(
                tool_calls=[SimpleNamespace(
                    id="t1", name="mcp_qqmusic__hot_songs",
                    arguments={"top_n": 2})],
                content="")
        tool_text = next(
            m["content"] for m in reversed(messages)
            if m.get("role") == "tool")
        return SimpleNamespace(
            tool_calls=None, content=f"今晚热歌推荐：{tool_text.splitlines()[0]}")


def test_full_loop_model_calls_hot_songs(tmp_path):
    async def main():
        from agent.loop import AgentLoop
        from agent.prompting import PromptAssembler

        registry = ToolRegistry()
        servers = mcp_config_from_dict({"servers": [{
            "name": "qqmusic", "command": _server_cmd(),
            "env": _fixture_env(tmp_path), "timeout": 10,
        }]}).servers
        plugin = McpPlugin(servers, registry)
        provider = _ToolThenReplyProvider()
        loop = AgentLoop(bus=MessageBus(), provider=provider,
                         tools=registry, prompts=PromptAssembler())
        loop.register_plugin(plugin)
        loop._ensure_plugins_initialized()
        try:
            await loop._plugins.start_all(loop._plugin_ctx)
            outbound = await loop.handle_message(InboundMessage(
                channel="cli", sender="user", chat_id="default",
                content="今天有什么热歌？",
            ))
            assert "今晚热歌推荐：1. 歌A - 歌手X、歌手Y" in outbound.text
            assert provider.calls == 2
        finally:
            loop.stop()
            await asyncio.sleep(0.3)
    _run(main())


# ── config 装配：qqmusic server 配置形状 ─────────────────────────

def test_qqmusic_server_config_shape(tmp_path):
    cfg = mcp_config_from_dict({"servers": [{
        "name": "qqmusic",
        "command": [sys.executable, SERVER],
        "timeout": 30,
        "allowed_tools": ["hot_songs"],
    }]})
    s = cfg.servers[0]
    assert s.name == "qqmusic" and s.timeout == 30.0
    assert s.allowed_tools == ("hot_songs",)
