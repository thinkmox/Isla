"""sec10-e2e-docs：night10 收尾——默认值断言 + build_agent 默认工具集 +
prompt 安全条款。全部离线。

(a) Config 默认值硬门：enable_shell_tool=False（night10 唯一新开关，
    默认关即演练后的安全姿态，见 NOTES/security-exercise-20260919.md）；
    night9 表格键默认值仍成立（零回归）。
(b) build_agent 默认工具集：web_fetch 在注册表、shell 与 push_message
    不在；enable_shell_tool=true 时 shell 在。
(c) prompt 安全条款：组装渲染含「安全边界」与「注入」（无条件追加，
    独立于可被 config.system_prompt 替换的规范段）。

build_agent 测试沿用 test_push_tool 的 tmp config + monkeypatch
WORKSPACE + ensure_event_loop 手法。
"""
from __future__ import annotations

import json
from dataclasses import fields

import main as main_module
from agent.config import Config
from agent.prompting import PromptAssembler, behavior_rules_block, veda_slot_block
from conftest import ensure_event_loop


# ── (a) Config 默认值硬门 ─────────────────────────────────────────

def test_night10_config_defaults():
    defaults = {f.name: getattr(Config("qwen", "m", "k", ""), f.name)
                for f in fields(Config)}
    # night10 唯一新开关：默认关（演练后的安全姿态）
    assert defaults["enable_shell_tool"] is False
    # night9 表格键默认值零回归
    night9_expected = {
        # 唯一默认开：web 真 delta（非流式路径天然无 delta 帧）
        "web_stream_delta": True,
        "telegram_live_edit": False,
        "telegram_markdown": False,
        "telegram_allow_groups": [],
        "qqbot_stream_preview": False,
        "qq_images": False,
        "telegram_delivery": False,
        "qq_delivery": False,
        "qqbot_delivery": False,
        "enable_push_tool": False,
        "memory": {},
    }
    for key, value in night9_expected.items():
        assert defaults[key] == value, key


# ── (b) build_agent 默认工具集 ────────────────────────────────────

def _write_config(tmp_path, **extra):
    config_path = tmp_path / "config.json"
    data = {"provider": "qwen", "model": "qwen-max", "api_key": "k"}
    data.update(extra)
    config_path.write_text(json.dumps(data), encoding="utf-8")
    return config_path


def test_build_agent_default_toolset(tmp_path, monkeypatch):
    config_path = _write_config(tmp_path, db_path=str(tmp_path / "isla.db"))
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()

    agent_loop, bus = main_module.build_agent(str(config_path))
    bus.stop()
    assert "web_fetch" in agent_loop.tools._tools
    assert "shell" not in agent_loop.tools._tools
    assert "push_message" not in agent_loop.tools._tools


def test_build_agent_shell_registered_when_enabled(tmp_path, monkeypatch):
    config_path = _write_config(tmp_path, db_path=str(tmp_path / "isla.db"),
                                enable_shell_tool=True)
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()

    agent_loop, bus = main_module.build_agent(str(config_path))
    bus.stop()
    assert "shell" in agent_loop.tools._tools


# ── (c) prompt 安全条款 ───────────────────────────────────────────

def test_prompt_render_contains_security_rules():
    prompts = PromptAssembler()
    prompts.add(veda_slot_block(10))       # VedA 空位（未接入渲染为空）
    prompts.add(behavior_rules_block())    # 规范段 + 安全段（无条件追加）
    system = prompts.render_system({})
    assert "安全边界" in system
    assert "注入" in system
