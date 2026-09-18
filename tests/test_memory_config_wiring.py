"""opt9-memory-config：memory 配置小节接入 build_agent（修 night2 备注
第 4 条「config.json 的 memory 小节从未接入主装配」）。

tmp config.json + monkeypatch WORKSPACE 手法沿用 test_qq_entry；
配 embedding_api_key 变体 chdir(tmp_path) 并关闭记忆库句柄。
全离线不触网。
"""
from __future__ import annotations

import json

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


def test_config_memory_section_roundtrip(tmp_path):
    """Config.load 对 memory 小节 json 原样存取（嵌套往返）。"""
    memory = {"memory_db_path": str(tmp_path / "m.db"), "restart": 0.3}
    config = Config.load(_write_config(tmp_path, memory=memory))
    assert config.memory == memory
    assert config.memory["restart"] == 0.3


def test_config_memory_section_missing_defaults(tmp_path):
    """memory 小节缺失 → 空 dict（现状回归）。"""
    config = Config.load(_write_config(tmp_path))
    assert config.memory == {}


def test_build_agent_memory_wiring_applied(tmp_path, monkeypatch):
    """memory 小节接入装配：memory_db_path 覆盖生效。"""
    db_path = tmp_path / "wired" / "m.db"
    config_path = _write_config(
        tmp_path,
        db_path=str(tmp_path / "isla.db"),
        embedding_api_key="ek",
        memory={"memory_db_path": str(db_path)},
    )
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    monkeypatch.chdir(tmp_path)
    ensure_event_loop()

    agent_loop, bus = main_module.build_agent(str(config_path))
    try:
        assert agent_loop.memory is not None
        # db_path 未落盘前不建文件：store 只持有路径，断言配置已生效
        assert str(agent_loop.memory.store.db_path) == str(db_path)
    finally:
        bus.stop()
        agent_loop.memory.store.close()


def test_build_agent_memory_unknown_key_raises(tmp_path, monkeypatch):
    """memory 小节未知键 → build_agent 抛 ValueError（fail-loud）。"""
    config_path = _write_config(
        tmp_path,
        db_path=str(tmp_path / "isla.db"),
        embedding_api_key="ek",
        memory={"no_such_key": 1},
    )
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    monkeypatch.chdir(tmp_path)
    ensure_event_loop()

    with pytest.raises(ValueError):
        main_module.build_agent(str(config_path))


def test_build_agent_memory_section_missing_default_assembly(tmp_path, monkeypatch):
    """memory 小节缺失 → 默认装配（现状回归：按 embedding_api_key 开关）。"""
    config_path = _write_config(
        tmp_path,
        db_path=str(tmp_path / "isla.db"),
        embedding_api_key="ek",
    )
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    # MemoryConfig 默认 data/memory.db 相对 CWD：chdir 到 tmp，不写仓库 data/
    monkeypatch.chdir(tmp_path)
    ensure_event_loop()

    agent_loop, bus = main_module.build_agent(str(config_path))
    try:
        assert agent_loop.memory is not None
        assert agent_loop.memory.store.db_path.name == "memory.db"
    finally:
        bus.stop()
        agent_loop.memory.store.close()


def test_build_agent_memory_disabled_without_key(tmp_path, monkeypatch):
    """未配 embedding_api_key：记忆停用（memory 小节在场也不装配）。"""
    config_path = _write_config(
        tmp_path,
        db_path=str(tmp_path / "isla.db"),
        memory={"restart": 0.4},
    )
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()

    agent_loop, bus = main_module.build_agent(str(config_path))
    bus.stop()
    assert agent_loop.memory is None
