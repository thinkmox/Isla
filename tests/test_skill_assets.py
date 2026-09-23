"""night23-skill-assets：首批内置技能资产 + workspace 热加全链测试。

覆盖：仓内 skills/ 目录扫描两技能可见、weather 原版格式解析与 requires
能力检查（monkeypatch which 保确定性）、全链场景（目录 block 含两技能
→ 假 provider 先 load_skill(song-share) → 再调 mcp_qqmusic__hot_songs
→ 回复含榜单信息）、workspace 热加（新技能可见 + 同名覆盖 builtin）。
全离线（qqmusic server 走 fixture）。
"""
from __future__ import annotations

import asyncio
import os
import sys
from types import SimpleNamespace

import agent.skills as skills_mod
from agent.plugins.builtin.mcp_plugin import McpPlugin
from agent.plugins.builtin.skills_plugin import SkillsPlugin
from agent.mcp.config import mcp_config_from_dict
from agent.skills import SkillsLoader
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

REPO_SKILLS = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "skills")
QQ_SERVER = "mcp_servers/qqmusic_server.py"

RAW_RESPONSE = {
    "req_1": {"data": {"songInfoList": [
        {"title": "歌A", "singer": [{"name": "歌手X"}]},
        {"title": "歌B", "singer": [{"name": "歌手Y"}]},
    ]}},
}


def _run(coro):
    return asyncio.run(coro)


# ── 目录扫描：两技能可见，weather 能力检查行为正确 ────────────────

def test_repo_scan_finds_both_skills():
    loader = SkillsLoader(builtin_dir=REPO_SKILLS)
    records = {r.name: r for r in
               loader.list_skill_records(filter_unavailable=False)}
    assert {"weather", "song-share"} <= set(records)
    assert records["weather"].source == "builtin"
    # 原版格式兼容性主张：weather 的 metadata JSON（isla 包装 + emoji）
    assert records["weather"].requires_bins == ("curl",)
    assert records["song-share"].when_to_use != ""


def test_weather_capability_check(monkeypatch):
    monkeypatch.setattr(skills_mod.shutil, "which",
                        lambda name, path=None: "C:/bin/curl.exe")
    rec = SkillsLoader(builtin_dir=REPO_SKILLS).load_skill_record("weather")
    assert rec is not None and rec.available
    # 能力检查结果随扫描缓存（同 loader 文件未变不重扫）；环境变化由
    # 新一次扫描（新进程/新 loader）拾取
    monkeypatch.setattr(skills_mod.shutil, "which",
                        lambda name, path=None: None)
    loader = SkillsLoader(builtin_dir=REPO_SKILLS)
    rec = loader.load_skill_record("weather")
    assert not rec.available and "CLI: curl" in rec.missing
    # 未安装依赖的技能不出现在过滤后的目录里
    assert all(r.name != "weather"
               for r in loader.list_skill_records(filter_unavailable=True))


# ── workspace 热加 + 同名覆盖 ────────────────────────────────────

def _write_skill(root, name, content):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(content, encoding="utf-8")


def test_workspace_hot_add_and_override(tmp_path):
    ws = tmp_path / "ws_skills"
    ws.mkdir()
    loader = SkillsLoader(builtin_dir=REPO_SKILLS, workspace_dir=ws)
    assert "weather" in {r.name for r in loader.list_skill_records(False)}

    # 热加：workspace 放新技能 → mtime 刷新后可见
    _write_skill(ws, "extra", "---\ndescription: 热加技能\n---\n\nX\n")
    os.utime(ws, ns=((1 << 60), (1 << 60)))
    names = {r.name for r in loader.list_skill_records(False)}
    assert "extra" in names

    # 同名覆盖：workspace 版 weather 胜 builtin
    _write_skill(ws, "weather",
                 "---\ndescription: workspace 版 weather\n---\n\nW\n")
    os.utime(ws, ns=((1 << 60) + 5, (1 << 60) + 5))
    rec = loader.load_skill_record("weather")
    assert rec.source == "workspace"
    assert rec.description == "workspace 版 weather"


# ── 全链场景：目录 block → load_skill → hot_songs → 回复 ──────────

class _ScriptedProvider:
    """三步剧本：load_skill(song-share) → mcp_qqmusic__hot_songs → 终答。"""

    def __init__(self) -> None:
        self.calls = 0
        self.systems: list[str] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls += 1
        self.systems.append(system or "")
        if self.calls == 1:
            return SimpleNamespace(tool_calls=[SimpleNamespace(
                id="t1", name="load_skill",
                arguments={"skill": "song-share"})], content="")
        if self.calls == 2:
            tool_text = next(m["content"] for m in reversed(messages)
                             if m.get("role") == "tool")
            assert "mcp_qqmusic__hot_songs" in tool_text  # 技能正文已加载
            return SimpleNamespace(tool_calls=[SimpleNamespace(
                id="t2", name="mcp_qqmusic__hot_songs",
                arguments={"top_n": 2})], content="")
        tool_text = next(m["content"] for m in reversed(messages)
                         if m.get("role") == "tool")
        return SimpleNamespace(
            tool_calls=None, content=f"推荐：{tool_text.splitlines()[0]}")


def _fixture_env(tmp_path) -> dict:
    import json
    f = tmp_path / "qq_fixture.json"
    f.write_text(json.dumps(RAW_RESPONSE, ensure_ascii=False),
                 encoding="utf-8")
    return {"ISLA_QQMUSIC_FIXTURE": str(f)}


def _fake_ctx():
    from agent.plugins.base import PluginContext

    class _P:
        pass

    return PluginContext(bus=_P(), provider=_P(), model="m", max_tokens=100)


def test_full_scenario_skills_x_mcp(tmp_path):
    async def main():
        from agent.loop import AgentLoop
        from agent.prompting import PromptAssembler

        registry = ToolRegistry()
        prompts = PromptAssembler()
        loader = SkillsLoader(builtin_dir=REPO_SKILLS)
        provider = _ScriptedProvider()
        loop = AgentLoop(bus=MessageBus(), provider=provider,
                         tools=registry, prompts=prompts)
        loop.register_plugin(SkillsPlugin(loader))
        loop.register_plugin(McpPlugin(
            mcp_config_from_dict({"servers": [{
                "name": "qqmusic", "command": [sys.executable, QQ_SERVER],
                "env": _fixture_env(tmp_path), "timeout": 10,
            }]}).servers, registry))
        loop._ensure_plugins_initialized()
        try:
            await loop._plugins.start_all(loop._plugin_ctx)
            outbound = await loop.handle_message(InboundMessage(
                channel="cli", sender="user", chat_id="default",
                content="给我推荐一首歌",
            ))
            assert "推荐：1. 歌A - 歌手X" in outbound.text
            assert provider.calls == 3
            # 目录 block：system prompt 含两技能（技能×MCP×记忆协同示范）
            system = provider.systems[-1]
            assert '<skill name="song-share"' in system
            assert '<skill name="weather"' in system
        finally:
            loop.stop()
            await asyncio.sleep(0.3)
    _run(main())
