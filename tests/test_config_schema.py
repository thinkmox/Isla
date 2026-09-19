"""night11 r11-config-schema：Config.load 全键类型/范围校验。

坏值表逐例断言 ValueError 且消息含 config.<键名>；错误聚合一次抛出；
合法配置与 config.example.json 通过。全部离线纯字典断言（Config.load
级用例用 tmp 配置文件）。
"""
from __future__ import annotations

import json

import pytest

from agent.config import Config, _validate


def _base() -> dict:
    return {"provider": "qwen", "model": "test-model"}


def test_bad_values_raise_with_key_names():
    cases = [
        ({"enable_push_tool": "yes"}, "config.enable_push_tool"),
        ({"max_tokens": "8k"}, "config.max_tokens"),
        ({"max_tokens": True}, "config.max_tokens"),  # bool 不是合法 int 值
        ({"compaction_soft_limit_ratio": 1.5}, "config.compaction_soft_limit_ratio"),
        ({"telegram_allow_from": "777"}, "config.telegram_allow_from"),
        ({"memory": []}, "config.memory"),
        ({"web_port": -1}, "config.web_port"),
        ({"web_stream_delta": 1}, "config.web_stream_delta"),
        ({"qq_groups": {}}, "config.qq_groups"),
        ({"db_path": 123}, "config.db_path"),
        ({"telegram_send_interval_s": "2s"}, "config.telegram_send_interval_s"),
        ({"fallback_model": []}, "config.fallback_model"),
        ({"alarm_channel": 0}, "config.alarm_channel"),
    ]
    for bad, key in cases:
        data = _base() | bad
        with pytest.raises(ValueError) as ei:
            _validate(data)
        assert key in str(ei.value), f"{bad} 未报出 {key}：{ei.value}"


def test_errors_aggregated_in_one_raise():
    data = _base() | {"max_tokens": "8k", "web_port": -1,
                      "enable_push_tool": "yes"}
    with pytest.raises(ValueError) as ei:
        _validate(data)
    msg = str(ei.value)
    assert "config.max_tokens" in msg
    assert "config.web_port" in msg
    assert "config.enable_push_tool" in msg


def test_valid_full_config_passes():
    data = {
        "provider": "qwen",
        "model": "test-model",
        "api_key": "sk-x",
        "system_prompt": "You are a helpful assistant.",
        "max_tokens": 8192,
        "max_iterations": 10,
        "base_url": None,
        "fallback_model": "",
        "fallback_base_url": "",
        "db_path": "./data/isla.db",
        "embedding_model": "text-embedding-v4",
        "embedding_dimensions": 1024,
        "embedding_base_url": "https://example/v1",
        "embedding_api_key": "",
        "memory": {},
        "enable_shell_tool": False,
        "enable_push_tool": False,
        "context_window_tokens": 32768,
        "compaction_soft_limit_ratio": 0.74,
        "compaction_keep_recent_tokens": 20000,
        "compaction_summary_max_tokens": 8192,
        "consolidation_every_turns": 10,
        "web_host": "127.0.0.1",
        "web_port": 8000,
        "web_stream_delta": True,
        "delivery_sharded": False,
        "delivery_delta_bytes": 4096,
        "telegram_bot_token": "",
        "telegram_allow_from": [],
        "telegram_poll_timeout": 50,
        "telegram_send_interval_s": 2.0,
        "telegram_live_edit": False,
        "telegram_markdown": False,
        "telegram_allow_groups": [],
        "telegram_bot_username": "",
        "telegram_delivery": False,
        "qq_ws_url": "",
        "qq_access_token": "",
        "qq_bot_uin": "",
        "qq_allow_from": [],
        "qq_groups": [],
        "qq_images": False,
        "qq_delivery": False,
        "qqbot_app_id": "",
        "qqbot_client_secret": "",
        "qqbot_allow_from": [],
        "qqbot_stream_preview": False,
        "qqbot_delivery": False,
        "web_fetch_allow_domains": [],
        "alarm_channel": "",
        "alarm_chat_id": "",
        "unknown_future_key": {"x": 1},  # 未知键忽略（向前兼容）
    }
    _validate(data)  # 不抛


def test_consolidation_zero_allowed():
    _validate(_base() | {"consolidation_every_turns": 0})
    _validate(_base() | {"consolidation_every_turns": -1})


def test_config_load_runs_validation(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(_base() | {"web_port": "8000"}),
                   encoding="utf-8")
    with pytest.raises(ValueError) as ei:
        Config.load(cfg)
    assert "config.web_port" in str(ei.value)


def test_config_example_json_passes_validation():
    with open("config.example.json", encoding="utf-8") as f:
        data = json.load(f)
    _validate(data)  # 不抛
