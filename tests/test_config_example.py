"""opt9-config-example：config.example.json 模板补齐。

main.py 的找不到配置提示让用户『复制 config.example.json』，但仓库
此前没有该文件。模板必须：json 可解析、Config.load 能加载、安全键
默认值与 Config 类默认一致、凭据键全为空串/占位（不得带真实凭据）、
不被 .gitignore 误伤。
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import fields
from pathlib import Path

from agent.config import Config

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = REPO_ROOT / "config.example.json"

# 凭据键：模板里必须是空串（真实凭据不进仓库）
_CREDENTIAL_KEYS = (
    "api_key_placeholder",  # api_key 单独断言占位符
    "embedding_api_key",
    "telegram_bot_token",
    "qq_access_token",
    "qqbot_app_id",
    "qqbot_client_secret",
)

# night9 优化轮计划内的开关键（PLAN-night9 第 1 节表格；步骤落地前后
# 模板值都必须与计划默认一致）
_NIGHT9_SWITCHES = {
    "web_stream_delta": True,
    "telegram_live_edit": False,
    "telegram_markdown": False,
    "telegram_allow_groups": [],
    "telegram_bot_username": "",
    "telegram_delivery": False,
    "qq_images": False,
    "qq_delivery": False,
    "qqbot_stream_preview": False,
    "qqbot_delivery": False,
    "enable_push_tool": False,
}


def _example_data() -> dict:
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def test_example_json_parses():
    data = _example_data()
    assert isinstance(data, dict) and data


def test_config_loads_example_and_safe_keys_match_defaults():
    """Config.load(模板) 能加载；模板中与 Config 字段同名的键，值与
    Config.load 后实例上的值一致。base_url 例外：模板 null = 走 provider
    预设，加载后应为 qwen 预设地址。"""
    data = _example_data()
    config = Config.load(EXAMPLE)
    for field in fields(Config):
        if field.name not in data or field.name == "base_url":
            continue
        expected = getattr(config, field.name)
        assert data[field.name] == expected, field.name
    assert data["base_url"] is None
    assert config.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"


def test_credential_keys_are_empty_placeholders():
    data = _example_data()
    for key in _CREDENTIAL_KEYS[1:]:
        assert data[key] == "", key
    # api_key 为占位符，不含真实 Key
    assert data["api_key"] == "sk-填入你的Key"


def test_night9_switch_keys_present_with_planned_defaults():
    data = _example_data()
    for key, expected in _NIGHT9_SWITCHES.items():
        assert key in data, key
        assert data[key] == expected, key


def test_required_keys_present():
    data = _example_data()
    for key in ("provider", "model", "api_key", "system_prompt", "base_url",
                "db_path", "embedding_model", "embedding_dimensions",
                "embedding_base_url", "context_window_tokens",
                "compaction_soft_limit_ratio", "compaction_keep_recent_tokens",
                "compaction_summary_max_tokens", "consolidation_every_turns",
                "web_host", "web_port", "delivery_sharded",
                "delivery_delta_bytes", "telegram_allow_from",
                "telegram_poll_timeout", "telegram_send_interval_s",
                "qq_ws_url", "qq_bot_uin", "qq_allow_from", "qq_groups",
                "qqbot_allow_from", "memory"):
        assert key in data, key


def test_example_not_gitignored():
    """config.example.json 不得被 config.json 等忽略规则命中。"""
    r = subprocess.run(
        ["git", "check-ignore", "-q", "config.example.json"],
        cwd=REPO_ROOT,
    )
    assert r.returncode != 0
