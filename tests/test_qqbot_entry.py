"""e8-qqbot-entry：QQ 官方机器人启动入口离线测试。

Config 三键默认值/覆盖 + parse_args --qqbot + 判断顺序源码检查 +
_build_qqbot 装配冒烟（tmp config.json + monkeypatch WORKSPACE，手法
沿用 test_qq_entry/test_tg_entry）+ run_qqbot 凭据空 fail-closed。
不触任何网络路径。
"""
from __future__ import annotations

import inspect
import json
import sys

import pytest

import main as main_module
from agent.config import Config
from conftest import ensure_event_loop


def _write_config(tmp_path, **extra):
    config_path = tmp_path / "config.json"
    data = {"provider": "qwen", "model": "qwen-max", "api_key": "k"}
    data.update(extra)
    config_path.write_text(json.dumps(data), encoding="utf-8")
    return config_path


# ── Config 三键 ──────────────────────────────────────────────────

def test_config_qqbot_defaults(tmp_path):
    config = Config.load(_write_config(tmp_path))
    assert config.qqbot_app_id == ""
    assert config.qqbot_client_secret == ""
    assert config.qqbot_allow_from == []


def test_config_qqbot_override_roundtrip(tmp_path):
    config = Config.load(_write_config(
        tmp_path,
        qqbot_app_id="1111222233",
        qqbot_client_secret="sec-abc",
        qqbot_allow_from=["OPENID_A", "OPENID_B"],
    ))
    assert config.qqbot_app_id == "1111222233"
    assert config.qqbot_client_secret == "sec-abc"
    assert config.qqbot_allow_from == ["OPENID_A", "OPENID_B"]


# ── parse_args 与判断顺序 ────────────────────────────────────────

def test_parse_args_qqbot():
    ns = main_module.parse_args(["--qqbot"])
    assert ns.qqbot is True
    assert ns.web is False
    assert ns.telegram is False
    assert ns.qq is False
    assert ns.once is None

    ns2 = main_module.parse_args([])
    assert ns2.qqbot is False


def test_dispatch_order_web_telegram_qq_qqbot_once():
    """判断顺序维持并插入 --qqbot：web → telegram → qq → qqbot → once。"""
    source = inspect.getsource(main_module)
    web_pos = source.index("if ns.web:")
    telegram_pos = source.index("elif ns.telegram:")
    qq_pos = source.index("elif ns.qq:")
    qqbot_pos = source.index("elif ns.qqbot:")
    once_pos = source.index("elif ns.once is not None:")
    assert web_pos < telegram_pos < qq_pos < qqbot_pos < once_pos


# ── _build_qqbot 装配冒烟 ────────────────────────────────────────

def test_build_qqbot_smoke(tmp_path, monkeypatch):
    config_path = _write_config(
        tmp_path,
        db_path=str(tmp_path / "isla.db"),
        qqbot_app_id="1111222233",
        qqbot_client_secret="sec-abc",
        qqbot_allow_from=["OPENID_A", "OPENID_B"],
    )
    # VEDA live 文件与档案路径指到 tmp，避免测试写仓库 memory/
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()

    agent_loop, bus, channel = main_module._build_qqbot(str(config_path))

    # 接线断言：凭据透传给 api、白名单透传给渠道、出站已订阅、
    # 未配 embedding_api_key → 记忆停用不报错
    assert channel.api.app_id == "1111222233"
    assert channel.api.client_secret == "sec-abc"
    assert channel._allow_from == {"OPENID_A", "OPENID_B"}
    assert channel._on_response in bus._subscribers["qqbot"]
    assert bus._subscribers["qqbot"]
    assert agent_loop.memory is None
    bus.stop()


def test_build_qqbot_memory_assembled_with_embedding_key(tmp_path, monkeypatch):
    config_path = _write_config(
        tmp_path,
        db_path=str(tmp_path / "isla.db"),
        embedding_api_key="ek",
        qqbot_app_id="1111222233",
        qqbot_client_secret="sec-abc",
    )
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    # MemoryConfig 默认 data/memory.db 相对 CWD：chdir 到 tmp，不写仓库 data/
    monkeypatch.chdir(tmp_path)
    ensure_event_loop()

    agent_loop, bus, channel = main_module._build_qqbot(str(config_path))

    assert agent_loop.memory is not None       # 配了 key → 记忆闭环装配
    assert channel.api.app_id == "1111222233"
    bus.stop()
    agent_loop.memory.store.close()


# ── run_qqbot fail-closed（app_id / secret 空 → 码 1 退出） ──────

@pytest.mark.parametrize("missing", ["app_id", "client_secret"])
def test_run_qqbot_empty_credential_exits_1(tmp_path, monkeypatch, missing):
    extra = {}
    if missing != "app_id":
        extra["qqbot_app_id"] = "1111222233"
    if missing != "client_secret":
        extra["qqbot_client_secret"] = "sec-abc"
    config_path = _write_config(tmp_path, **extra)

    touched = {"build_agent": False}

    def _boom(config_path="config.json"):
        touched["build_agent"] = True
        raise AssertionError("校验前不得触达 build_agent")

    def _fake_exit(code=0):
        raise SystemExit(code)

    monkeypatch.setattr(main_module, "build_agent", _boom)
    monkeypatch.setattr(sys, "exit", _fake_exit)

    with pytest.raises(SystemExit) as excinfo:
        main_module.run_qqbot(str(config_path))
    assert excinfo.value.code == 1
    assert touched["build_agent"] is False
