"""e6-tg-entry：Telegram 启动入口离线测试。

parse_args + Config 四键默认值/覆盖 + _build_telegram 装配冒烟
（tmp config.json + monkeypatch WORKSPACE 手法沿用 tests/test_web_entry.py，
不触任何网络路径）+ run_telegram 空 token fail-closed。
"""
from __future__ import annotations

import json
import sys

import pytest

import main as main_module
from agent.config import Config


def _write_config(tmp_path, **extra):
    config_path = tmp_path / "config.json"
    data = {"provider": "qwen", "model": "qwen-max", "api_key": "k"}
    data.update(extra)
    config_path.write_text(json.dumps(data), encoding="utf-8")
    return config_path


def test_config_telegram_defaults(tmp_path):
    config = Config.load(_write_config(tmp_path))
    assert config.telegram_bot_token == ""
    assert config.telegram_allow_from == []
    assert config.telegram_poll_timeout == 50
    assert config.telegram_send_interval_s == 2.0


def test_config_telegram_override(tmp_path):
    config = Config.load(_write_config(
        tmp_path,
        telegram_bot_token="123:ABC",
        telegram_allow_from=["42", "alice"],
        telegram_poll_timeout=10,
        telegram_send_interval_s=0.5,
    ))
    assert config.telegram_bot_token == "123:ABC"
    assert config.telegram_allow_from == ["42", "alice"]
    assert config.telegram_poll_timeout == 10
    assert config.telegram_send_interval_s == 0.5


def test_parse_args_telegram():
    ns = main_module.parse_args(["--telegram"])
    assert ns.telegram is True
    assert ns.web is False
    assert ns.once is None

    ns2 = main_module.parse_args([])
    assert ns2.telegram is False


def test_dispatch_order_web_before_telegram_before_once():
    """判断顺序维持：--web → --telegram → --once → 默认 CLI。"""
    import inspect

    source = inspect.getsource(main_module)
    web_pos = source.index("if ns.web:")
    telegram_pos = source.index("elif ns.telegram:")
    once_pos = source.index("elif ns.once is not None:")
    assert web_pos < telegram_pos < once_pos


def test_build_telegram_smoke(tmp_path, monkeypatch):
    config_path = _write_config(
        tmp_path,
        db_path=str(tmp_path / "isla.db"),
        telegram_bot_token="123:ABC",
        telegram_allow_from=["42", "alice"],
        telegram_send_interval_s=0.5,
    )
    # VEDA live 文件指到 tmp，避免测试写仓库 memory/
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    from conftest import ensure_event_loop
    ensure_event_loop()

    agent_loop, bus, channel = main_module._build_telegram(str(config_path))

    # 接线断言：token/allow_from 透传、出站已订阅、长轮询参数接线
    assert channel.api.token == "123:ABC"
    assert channel._allow_from == {"42", "alice"}
    assert channel._on_response in bus._subscribers["telegram"]
    assert bus._subscribers["telegram"]
    assert channel._poll_timeout_s == 50               # telegram_poll_timeout 接线
    assert channel.api._request_timeout == 60.0        # 读超时 = 长轮询 + 10s
    assert agent_loop.memory is None  # 未配 embedding_api_key → 记忆停用不报错
    bus.stop()


def test_run_telegram_empty_token_exits_1(tmp_path, monkeypatch):
    config_path = _write_config(tmp_path)  # 无 telegram_bot_token → 默认空串

    touched = {"build_agent": False}

    def _boom(config_path="config.json"):
        touched["build_agent"] = True
        raise AssertionError("token 校验前不得触达 build_agent")

    def _fake_exit(code=0):
        raise SystemExit(code)

    monkeypatch.setattr(main_module, "build_agent", _boom)
    monkeypatch.setattr(sys, "exit", _fake_exit)

    with pytest.raises(SystemExit) as excinfo:
        main_module.run_telegram(str(config_path))
    assert excinfo.value.code == 1
    assert touched["build_agent"] is False
