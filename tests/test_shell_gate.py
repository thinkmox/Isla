"""sec10-shell-gate：ShellTool 挂 config 开关，默认关（night10 安全轮）。

演练证明模型可被聊天内容诱导执行任意命令（NOTES/
security-exercise-20260919.md 第一幕），防线落在配置层：默认不注册
shell，显式开启才注册。build_agent 测试沿用 test_push_tool 的
tmp config + monkeypatch WORKSPACE + ensure_event_loop 手法，全部离线。
"""
from __future__ import annotations

import json

import main as main_module
from agent.config import Config
from conftest import ensure_event_loop


def _write_config(tmp_path, **extra):
    config_path = tmp_path / "config.json"
    data = {"provider": "qwen", "model": "qwen-max", "api_key": "k"}
    data.update(extra)
    config_path.write_text(json.dumps(data), encoding="utf-8")
    return config_path


def test_build_agent_shell_tool_disabled_by_default(tmp_path, monkeypatch):
    config_path = _write_config(tmp_path, db_path=str(tmp_path / "isla.db"))
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()

    agent_loop, bus = main_module.build_agent(str(config_path))
    bus.stop()
    assert "shell" not in agent_loop.tools._tools
    assert "web_fetch" in agent_loop.tools._tools


def test_build_agent_shell_tool_registered_when_enabled(tmp_path, monkeypatch):
    config_path = _write_config(tmp_path, db_path=str(tmp_path / "isla.db"),
                                enable_shell_tool=True)
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()

    agent_loop, bus = main_module.build_agent(str(config_path))
    bus.stop()
    assert "shell" in agent_loop.tools._tools


def test_config_default_enable_shell_tool_is_false():
    config = Config("qwen", "m", "k", "")
    assert config.enable_shell_tool is False


def test_config_load_reads_enable_shell_tool(tmp_path):
    config_path = _write_config(tmp_path, enable_shell_tool=True)
    config = Config.load(config_path)
    assert config.enable_shell_tool is True


def test_config_example_json_shell_tool_false():
    with open("config.example.json", encoding="utf-8") as f:
        data = json.load(f)
    assert data["enable_shell_tool"] is False
