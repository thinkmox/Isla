"""night23-skills-loader：SKILL 加载器单元测试（全离线）。

覆盖：原版格式 frontmatter 解析（兼容性主张）、双源同名 workspace 胜、
能力检查（CLI/ENV 缺失报告）、metadata 坏 JSON fail-loud、mtime 热加/
编辑、空集零 prompt 影响、always 技能、skills_config_from_dict strict、
config.skills 小节类型校验。
"""
from __future__ import annotations

import json
import os

import pytest

import agent.skills as skills_mod
from agent.config import _validate
from agent.skills import SkillsLoader, skills_config_from_dict

# 与常规设计 skills/weather/SKILL.md 同格式的样例（含 emoji/JSON 一行式
# metadata/isla 包装/URL 冒号值）——解析器兼容性主张的测试锚
WEATHER_LIKE = """---
name: weather
description: Get current weather and forecasts (no API key required).
homepage: https://wttr.in/:help
metadata: {"isla":{"emoji":"🌤️","requires":{"bins":["curl"]}}}
---

# Weather

Quick one-liner:
```bash
curl -s "wttr.in/London?format=3"
```
"""


def _mk_skill(root, name: str, content: str):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(content, encoding="utf-8")
    return d


def _records(loader, *names):
    by_name = {r.name: r for r in loader.list_skill_records(filter_unavailable=False)}
    return [by_name.get(n) for n in names]


# ── frontmatter 解析（原版格式兼容子集） ─────────────────────────

def test_original_weather_format_parses(tmp_path):
    _mk_skill(tmp_path, "weather", WEATHER_LIKE)
    rec = SkillsLoader(builtin_dir=tmp_path).load_skill_record("weather")
    assert rec is not None
    assert rec.name == "weather"
    assert rec.description == \
        "Get current weather and forecasts (no API key required)."
    assert rec.requires_bins == ("curl",)
    assert rec.always is False
    # 正文剥掉 frontmatter，全文保留
    body = SkillsLoader(builtin_dir=tmp_path).load_skill_body("weather")
    assert body is not None
    assert body.startswith("# Weather")
    assert "---" not in body
    assert rec.content.startswith("---\nname: weather")
    assert "curl -s" in body


def test_frontmatter_missing_and_unclosed(tmp_path):
    _mk_skill(tmp_path, "plain", "# 无 frontmatter\n\n正文")
    _mk_skill(tmp_path, "unclosed", "---\nname: x\n\n正文但围栏未闭合")
    loader = SkillsLoader(builtin_dir=tmp_path)
    assert loader.load_skill_body("plain") == "# 无 frontmatter\n\n正文"
    # 未闭合围栏 → 整体视为正文（保守不误吞）
    assert "正文但围栏未闭合" in loader.load_skill_body("unclosed")


def test_metadata_invalid_json_fails_loud(tmp_path):
    _mk_skill(tmp_path, "bad", "---\nname: bad\nmetadata: {not json}\n---\n\nx\n")
    loader = SkillsLoader(builtin_dir=tmp_path)
    with pytest.raises(ValueError) as ei:
        loader.load_skill_record("bad")
    assert "不是有效 JSON" in str(ei.value)


# ── 双源扫描：同名 workspace 胜 ──────────────────────────────────

def test_workspace_wins_over_builtin(tmp_path):
    builtin = tmp_path / "b"
    workspace = tmp_path / "w"
    _mk_skill(builtin, "alpha", "---\ndescription: builtin 版\n---\n\nA\n")
    _mk_skill(builtin, "beta", "---\ndescription: 仅 builtin\n---\n\nB\n")
    _mk_skill(workspace, "alpha", "---\ndescription: workspace 版\n---\n\nW\n")
    loader = SkillsLoader(builtin_dir=builtin, workspace_dir=workspace)
    alpha, beta = _records(loader, "alpha", "beta")
    assert alpha.source == "workspace"
    assert alpha.description == "workspace 版"
    assert "W" in loader.load_skill_body("alpha")
    assert beta.source == "builtin" and beta.description == "仅 builtin"


def test_missing_source_dirs_are_empty_sets(tmp_path):
    loader = SkillsLoader(
        builtin_dir=tmp_path / "nope", workspace_dir=tmp_path / "nada")
    assert loader.list_skill_records() == []
    assert loader.build_skills_summary() == ""
    assert loader.get_always_skills() == []


# ── 能力检查 ─────────────────────────────────────────────────────

def test_capability_check_reports_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(
        skills_mod.shutil, "which",
        lambda name, path=None: None if name == "nope_cli" else "C:/fake/bin")
    monkeypatch.delenv("ISLA_TEST_NOPE_VAR", raising=False)
    content = (
        "---\nname: needs\ndescription: d\n"
        "metadata: {\"requires\": {\"bins\": [\"have_cli\", \"nope_cli\"],"
        " \"env\": [\"ISLA_TEST_NOPE_VAR\"]}}\n"
        "---\n\nbody\n")
    _mk_skill(tmp_path, "needs", content)
    rec = SkillsLoader(builtin_dir=tmp_path).load_skill_record("needs")
    assert rec.available is False
    assert "CLI: nope_cli" in rec.missing
    assert "ENV: ISLA_TEST_NOPE_VAR" in rec.missing
    assert "CLI: have_cli" not in rec.missing
    assert rec.requires_bins == ("have_cli", "nope_cli")


def test_capability_satisfied_marks_available(monkeypatch, tmp_path):
    monkeypatch.setattr(
        skills_mod.shutil, "which", lambda name, path=None: "C:/fake/bin")
    monkeypatch.setenv("ISLA_TEST_OK_VAR", "1")
    _mk_skill(tmp_path, "ok", (
        "---\nmetadata: {\"requires\": {\"bins\": [\"curl\"],"
        " \"env\": [\"ISLA_TEST_OK_VAR\"]}}\n---\n\nbody\n"))
    rec = SkillsLoader(builtin_dir=tmp_path).load_skill_record("ok")
    assert rec.available is True and rec.missing == ""


# ── always 技能 ──────────────────────────────────────────────────

def test_always_skills_listed_only_when_available(monkeypatch, tmp_path):
    monkeypatch.setattr(skills_mod.shutil, "which", lambda name, path=None: None)
    _mk_skill(tmp_path, "auto_ok", (
        "---\nmetadata: {\"isla\": {\"always\": true}}\n---\n\n内容A\n"))
    _mk_skill(tmp_path, "auto_missing", (
        "---\nmetadata: {\"isla\": {\"always\": true,"
        " \"requires\": {\"bins\": [\"nope\"]}}}\n---\n\n内容B\n"))
    assert SkillsLoader(builtin_dir=tmp_path).get_always_skills() == ["auto_ok"]


# ── 目录摘要（空集零 prompt 影响） ────────────────────────────────

def test_summary_xml_shape_and_escape(tmp_path):
    _mk_skill(tmp_path, "esc", (
        "---\ndescription: a<b>&c\nwhen_to_use: 用户问到 x<y 时\n"
        "metadata: {\"requires\": {\"bins\": [\"nope_xyz\"]}}\n---\n\nb\n"))
    summary = SkillsLoader(builtin_dir=tmp_path).build_skills_summary()
    assert summary.startswith("<skills>")
    assert '<skill name="esc" available="false" source="builtin">' in summary
    assert "a&lt;b&gt;&amp;c" in summary
    assert "<when_to_use>用户问到 x&lt;y 时</when_to_use>" in summary
    assert "<requires>CLI: nope_xyz</requires>" in summary


def test_empty_catalog_renders_empty(tmp_path):
    loader = SkillsLoader(builtin_dir=tmp_path / "none")
    assert loader.build_skills_summary() == ""


# ── mtime 缓存：热加与就地编辑 ───────────────────────────────────

def test_hot_add_and_inplace_edit(tmp_path):
    src = tmp_path / "skills"
    src.mkdir()
    loader = SkillsLoader(builtin_dir=src)
    assert loader.build_skills_summary() == ""

    # 热加：新技能目录出现后可见
    _mk_skill(src, "late", "---\ndescription: 迟到技能\n---\n\nL\n")
    os.utime(src, ns=((1 << 60), (1 << 60)))  # 强制目录 mtime 变化（防时间粒度）
    assert "迟到技能" in loader.build_skills_summary()

    # 就地编辑：SKILL.md 内容变化（改描述 + 正文）后下次读取即新值
    _mk_skill(src, "late", "---\ndescription: 改过技能\n---\n\nL2\n")
    f = src / "late" / "SKILL.md"
    os.utime(f, ns=((1 << 60) + 1, (1 << 60) + 1))
    assert "改过技能" in loader.build_skills_summary()
    assert "L2" in loader.load_skill_body("late")


def test_refresh_forces_rescan(tmp_path):
    src = tmp_path / "skills"
    _mk_skill(src, "a", "---\ndescription: A\n---\n\nA\n")
    loader = SkillsLoader(builtin_dir=src)
    loader.refresh()
    _mk_skill(src, "b", "---\ndescription: B\n---\n\nB\n")
    loader.refresh()
    names = {r.name for r in loader.list_skill_records(filter_unavailable=False)}
    assert names == {"a", "b"}


# ── config.skills 小节 ───────────────────────────────────────────

def test_skills_config_defaults_and_strict():
    cfg = skills_config_from_dict(None)
    assert cfg == skills_config_from_dict({})
    assert cfg.enabled is False and cfg.builtin_dir == "" and cfg.workspace_dir == ""
    with pytest.raises(ValueError) as ei:
        skills_config_from_dict({"enabled": True, "nope": 1})
    assert "未知字段" in str(ei.value)
    with pytest.raises(ValueError) as ei:
        skills_config_from_dict({"enabled": "yes"})
    assert "skills.enabled" in str(ei.value)
    with pytest.raises(ValueError) as ei:
        skills_config_from_dict({"builtin_dir": 3})
    assert "skills.builtin_dir" in str(ei.value)


def test_config_validate_skills_section_type():
    with pytest.raises(ValueError) as ei:
        _validate({"skills": []})
    assert "config.skills" in str(ei.value)
    _validate({"skills": {"enabled": True}})  # 合法不抛


def test_config_roundtrip_via_json(tmp_path):
    from agent.config import Config
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({
        "provider": "qwen", "model": "m",
        "skills": {"enabled": True, "builtin_dir": str(tmp_path)},
    }), encoding="utf-8")
    cfg = Config.load(cfg_path)
    assert cfg.skills["enabled"] is True
