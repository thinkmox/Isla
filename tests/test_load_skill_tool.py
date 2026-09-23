"""night23-skills-loader：LoadSkillTool 三分支 + SkillsPlugin 贡献面 +
build_agent 装配门（默认零回归）。

全离线：tmp 技能目录 + asyncio.run 直调工具，无网络无真 provider。
"""
from __future__ import annotations

import asyncio
import json

import pytest

import agent.skills as skills_mod
from agent.plugins.builtin.skills_plugin import (
    LoadSkillTool,
    SkillsPlugin,
)
from agent.skills import SkillsLoader

WEATHER_LIKE = """---
name: weather
description: Get current weather and forecasts (no API key required).
metadata: {"isla":{"requires":{"bins":["curl"]}}}
---

# Weather

curl -s "wttr.in/London?format=3"
"""

NO_DEPS = "---\ndescription: 无依赖技能\n---\n\n正文X\n"


def _run(tool, **kwargs):
    return asyncio.run(tool.execute(**kwargs))


def _loader(tmp_path):
    return SkillsLoader(builtin_dir=tmp_path)


# ── 分支一：找到 → Base directory + 正文 ─────────────────────────

def test_load_found_returns_body_with_base_dir(tmp_path):
    _mk = tmp_path / "weather"
    _mk.mkdir()
    (_mk / "SKILL.md").write_text(WEATHER_LIKE, encoding="utf-8")
    out = _run(LoadSkillTool(_loader(tmp_path)), skill="weather")
    assert out.startswith("# Skill: weather\n\nSource: builtin\n")
    assert f"Base directory: {_mk.resolve()}" in out
    assert "curl -s" in out
    assert "name: weather" not in out  # 正文不含 frontmatter 键值


# ── 分支二：未找到 → 列已发现；零技能时专用文案 ──────────────────

def test_load_not_found_lists_available(tmp_path):
    _mk = tmp_path / "weather"
    _mk.mkdir()
    (_mk / "SKILL.md").write_text(NO_DEPS, encoding="utf-8")
    out = _run(LoadSkillTool(_loader(tmp_path)), skill="nope")
    assert "错误：未找到 skill：nope" in out
    assert "已发现 skill：weather" in out


def test_load_not_found_with_zero_skills(tmp_path):
    out = _run(LoadSkillTool(_loader(tmp_path)), skill="nope")
    assert "当前没有可用的 skill" in out


def test_load_missing_name_hint(tmp_path):
    out = _run(LoadSkillTool(_loader(tmp_path)), skill="  ")
    assert "缺少 skill 名称" in out


# ── 分支三：不可用 → 缺失依赖报告 ────────────────────────────────

def test_load_unavailable_reports_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(skills_mod.shutil, "which", lambda name, path=None: None)
    _mk = tmp_path / "weather"
    _mk.mkdir()
    (_mk / "SKILL.md").write_text(WEATHER_LIKE, encoding="utf-8")
    out = _run(LoadSkillTool(_loader(tmp_path)), skill="weather")
    assert "错误：skill 不可用：weather" in out
    assert "缺失依赖：CLI: curl" in out


def test_load_empty_body(tmp_path):
    _mk = tmp_path / "empty"
    _mk.mkdir()
    (_mk / "SKILL.md").write_text(
        "---\ndescription: 只有 frontmatter\n---\n\n", encoding="utf-8")
    out = _run(LoadSkillTool(_loader(tmp_path)), skill="empty")
    assert "内容为空" in out


# ── schema 与贡献面 ──────────────────────────────────────────────

def test_tool_schema_shape(tmp_path):
    tool = LoadSkillTool(_loader(tmp_path))
    assert tool.name == "load_skill"
    schema = tool.to_schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "load_skill"
    assert schema["function"]["parameters"]["required"] == ["skill"]
    assert tool.validate_params({"skill": "weather"}) == []
    assert tool.validate_params({})


def test_plugin_contributes_tool_and_two_blocks(tmp_path):
    plugin = SkillsPlugin(_loader(tmp_path))
    assert plugin.name == "skills"
    tools = plugin.contribute_tools()
    assert len(tools) == 1 and tools[0].name == "load_skill"
    blocks = plugin.contribute_prompt_blocks()
    assert [b.label for b in blocks] == ["skills_catalog", "active_skills"]
    # 空集：目录块渲染空串（不进 prompt），always 块同样缺席
    assert all(b.render_block({}) == "" for b in blocks)


def test_plugin_catalog_and_active_render(tmp_path):
    _mk = tmp_path / "weather"
    _mk.mkdir()
    (_mk / "SKILL.md").write_text(WEATHER_LIKE, encoding="utf-8")
    plugin = SkillsPlugin(_loader(tmp_path))
    catalog, active = plugin.contribute_prompt_blocks()
    cat = catalog.render_block({})
    assert "<skills>" in cat and "触发规则" in cat
    assert 'name="weather"' in cat
    assert active.render_block({}) == ""  # 非 always → active 缺席


# ── build_agent 装配门：默认零回归 / enabled 才装配 ──────────────

def _write_cfg(tmp_path, extra: dict):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(dict(
        {"provider": "qwen", "model": "qwen-max", "api_key": "k",
         "db_path": str(tmp_path / "isla.db")}, **extra)),
        encoding="utf-8")
    return cfg


def test_build_agent_without_skills_section_zero_assembly(tmp_path, monkeypatch):
    import main as main_mod
    monkeypatch.setattr(main_mod, "WORKSPACE", tmp_path)
    cfg = _write_cfg(tmp_path, {})
    loop, bus = main_mod.build_agent(str(cfg))
    try:
        loop._ensure_plugins_initialized()
        assert "load_skill" not in loop.tools._tools
        assert all(p.name != "skills" for p in loop._plugins.plugins)
        assert "skills_catalog" not in {b.label for b in loop.prompts._blocks}
        assert "<skills>" not in loop.prompts.render_system({})
    finally:
        loop.stop()
        bus.stop()


def test_build_agent_disabled_section_zero_assembly(tmp_path, monkeypatch):
    import main as main_mod
    monkeypatch.setattr(main_mod, "WORKSPACE", tmp_path)
    cfg = _write_cfg(tmp_path, {"skills": {"enabled": False}})
    loop, bus = main_mod.build_agent(str(cfg))
    try:
        loop._ensure_plugins_initialized()
        assert "load_skill" not in loop.tools._tools
    finally:
        loop.stop()
        bus.stop()


def test_build_agent_enabled_registers_tool_and_blocks(tmp_path, monkeypatch):
    import main as main_mod
    monkeypatch.setattr(main_mod, "WORKSPACE", tmp_path)
    sk = tmp_path / "sk"
    sk.mkdir()
    (sk / "weather").mkdir()
    (sk / "weather" / "SKILL.md").write_text(NO_DEPS, encoding="utf-8")
    cfg = _write_cfg(tmp_path, {
        "skills": {"enabled": True, "builtin_dir": str(sk)},
    })
    loop, bus = main_mod.build_agent(str(cfg))
    try:
        loop._ensure_plugins_initialized()
        assert "load_skill" in loop.tools._tools
        labels = {b.label for b in loop.prompts._blocks}
        assert {"skills_catalog", "active_skills"} <= labels
        system = loop.prompts.render_system({})
        assert "<skills>" in system and "无依赖技能" in system
    finally:
        loop.stop()
        bus.stop()


def test_build_agent_bad_skills_section_fails_loud(tmp_path, monkeypatch):
    import main as main_mod
    monkeypatch.setattr(main_mod, "WORKSPACE", tmp_path)
    cfg = _write_cfg(tmp_path, {"skills": {"enabled": True, "nope": 1}})
    with pytest.raises(ValueError):
        main_mod.build_agent(str(cfg))
