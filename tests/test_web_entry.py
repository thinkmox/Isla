"""e4-web-entry：Web 启动入口离线测试。

parse_args 断言 + Config 新键默认值/覆盖 + build_agent→create_app→
TestClient 仅做 GET / HTTP 冒烟（tmp config.json + monkeypatch WORKSPACE
手法同 night2/night3；不做 ws roundtrip——build_agent 是真实 Provider，
不触任何网络路径）。
"""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

import main as main_module
from agent.config import Config
from channels.web import create_app


def test_parse_args_defaults():
    ns = main_module.parse_args([])
    assert ns.web is False
    assert ns.port is None
    assert ns.once is None
    assert ns.config == "config.json"


def test_parse_args_web_and_port_override():
    ns = main_module.parse_args(["--web", "--port", "9000", "my.json"])
    assert ns.web is True
    assert ns.port == 9000
    assert ns.config == "my.json"


def test_veda_reset_still_dispatched_before_args():
    """分发顺序维持现状：veda-reset 在 parse_args 之前处理。"""
    import inspect

    source = inspect.getsource(main_module)
    reset_pos = source.index('args[0] == "veda-reset"')
    web_pos = source.index("if ns.web:")
    assert reset_pos < web_pos


def test_config_web_defaults(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "provider": "qwen", "model": "qwen-max", "api_key": "k",
    }), encoding="utf-8")
    config = Config.load(config_path)
    assert config.web_host == "127.0.0.1"
    assert config.web_port == 8000


def test_config_web_override(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "provider": "qwen", "model": "qwen-max", "api_key": "k",
        "web_host": "127.0.0.1", "web_port": 8123,
    }), encoding="utf-8")
    config = Config.load(config_path)
    assert config.web_host == "127.0.0.1"
    assert config.web_port == 8123


def test_build_agent_then_create_app_http_smoke(tmp_path, monkeypatch):
    """build_agent → create_app → GET / 冒烟；不触任何网络路径。"""
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "provider": "qwen",
        "model": "qwen-max",
        "api_key": "k",
        "db_path": str(tmp_path / "isla.db"),
    }), encoding="utf-8")
    # VEDA live 文件指到 tmp，避免测试写仓库 memory/
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    from conftest import ensure_event_loop
    ensure_event_loop()

    loop, bus = main_module.build_agent(str(config_path))
    app = create_app(loop)
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    bus.stop()
