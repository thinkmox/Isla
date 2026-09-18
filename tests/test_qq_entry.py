"""e7-qq-entry：QQ 启动入口离线测试。

Config 五键默认值/覆盖（含 qq_groups 嵌套 dict 往返）+ parse_args
--qq + _build_qq 装配冒烟（tmp config.json + monkeypatch WORKSPACE
手法沿用 test_tg_entry；装配变体用 monkeypatch.chdir 让 data/memory.db
落 tmp，不写仓库 data/ 与 memory/）+ run_qq 双键空 fail-closed。
不触任何网络路径。
"""
from __future__ import annotations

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


# ── Config 五键 ──────────────────────────────────────────────────

def test_config_qq_defaults(tmp_path):
    config = Config.load(_write_config(tmp_path))
    assert config.qq_ws_url == ""
    assert config.qq_access_token == ""
    assert config.qq_bot_uin == ""
    assert config.qq_allow_from == []
    assert config.qq_groups == []


def test_config_qq_override_with_nested_groups(tmp_path):
    groups = [
        {"group_id": "111222333", "allow_from": ["42"], "require_at": False},
        {"group_id": "999888777"},  # 缺省字段 → 渠道侧用默认值
    ]
    config = Config.load(_write_config(
        tmp_path,
        qq_ws_url="ws://127.0.0.1:3001",
        qq_access_token="tok",
        qq_bot_uin="10000",
        qq_allow_from=["42", "43"],
        qq_groups=groups,
    ))
    assert config.qq_ws_url == "ws://127.0.0.1:3001"
    assert config.qq_access_token == "tok"
    assert config.qq_bot_uin == "10000"
    assert config.qq_allow_from == ["42", "43"]
    assert config.qq_groups == groups          # json 原样存取（嵌套 dict 往返）
    assert config.qq_groups[1]["group_id"] == "999888777"


# ── parse_args ───────────────────────────────────────────────────

def test_parse_args_qq():
    ns = main_module.parse_args(["--qq"])
    assert ns.qq is True
    assert ns.web is False
    assert ns.telegram is False
    assert ns.once is None

    ns2 = main_module.parse_args([])
    assert ns2.qq is False


def test_dispatch_order_web_telegram_qq_once():
    """判断顺序维持：--web → --telegram → --qq → --once → 默认 CLI。"""
    import inspect

    source = inspect.getsource(main_module)
    web_pos = source.index("if ns.web:")
    telegram_pos = source.index("elif ns.telegram:")
    qq_pos = source.index("elif ns.qq:")
    once_pos = source.index("elif ns.once is not None:")
    assert web_pos < telegram_pos < qq_pos < once_pos


# ── _build_qq 装配冒烟 ───────────────────────────────────────────

def test_build_qq_smoke(tmp_path, monkeypatch):
    config_path = _write_config(
        tmp_path,
        db_path=str(tmp_path / "isla.db"),
        qq_ws_url="ws://127.0.0.1:3001/ws",
        qq_access_token="tok123",
        qq_bot_uin="10000",
        qq_allow_from=["42", "43"],
        qq_groups=[{"group_id": "111222333", "allow_from": ["42"],
                    "require_at": False}],
    )
    # VEDA live 文件指到 tmp，避免测试写仓库 memory/
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()

    agent_loop, bus, channel = main_module._build_qq(str(config_path))

    # 接线断言：url/access_token（token 拼进 url query）、bot_uin、
    # 白名单、群配置解析为 group_id 索引 dict、出站已订阅
    assert channel.client.url == "ws://127.0.0.1:3001/ws?access_token=tok123"
    assert channel.bot_uin == "10000"
    assert channel._allow_from == {"42", "43"}
    assert set(channel._groups) == {"111222333"}
    assert channel._groups["111222333"].allow_from == ["42"]
    assert channel._groups["111222333"].require_at is False
    assert channel._on_response in bus._subscribers["qq"]
    assert bus._subscribers["qq"]
    assert agent_loop.memory is None  # 未配 embedding_api_key → 记忆停用不报错
    bus.stop()


def test_build_qq_memory_assembled_with_embedding_key(tmp_path, monkeypatch):
    config_path = _write_config(
        tmp_path,
        db_path=str(tmp_path / "isla.db"),
        embedding_api_key="ek",
        qq_ws_url="ws://x",
        qq_bot_uin="10000",
    )
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    # MemoryConfig 默认 data/memory.db 相对 CWD：chdir 到 tmp，不写仓库 data/
    monkeypatch.chdir(tmp_path)
    ensure_event_loop()

    agent_loop, bus, channel = main_module._build_qq(str(config_path))

    assert agent_loop.memory is not None       # 配了 key → 记忆闭环装配
    assert channel.client.url == "ws://x"      # 无 token → url 原样
    assert channel.bot_uin == "10000"
    bus.stop()
    agent_loop.memory.store.close()


# ── run_qq fail-closed ───────────────────────────────────────────

@pytest.mark.parametrize("missing", ["ws_url", "bot_uin"])
def test_run_qq_empty_required_key_exits_1(tmp_path, monkeypatch, missing):
    extra = {}
    if missing != "ws_url":
        extra["qq_ws_url"] = "ws://127.0.0.1:3001"
    if missing != "bot_uin":
        extra["qq_bot_uin"] = "10000"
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
        main_module.run_qq(str(config_path))
    assert excinfo.value.code == 1
    assert touched["build_agent"] is False
