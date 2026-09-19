"""sec10-allowlist-warning：三渠道空白名单启动显眼告警（night10 安全轮）。

空白名单=放行所有的语义照常规设计保留不变（只加可见性不加鉴权）：
allow_from 为空构造渠道时各产生一条 WARNING（含渠道名与 config 键名），
非空不告警。caplog 注入全离线，构造即触发、无需网络与事件循环驱动。
"""
from __future__ import annotations

import logging

from bus.queue import MessageBus
from channels.qq import QQChannel
from channels.qqbot import QQBotChannel
from channels.telegram import TelegramChannel

_CASES = [
    (TelegramChannel, "channels.telegram", "telegram_allow_from", "第 7 条"),
    (QQChannel, "channels.qq", "qq_allow_from", "第 9 条"),
    (QQBotChannel, "channels.qqbot", "qqbot_allow_from", "第 6 条"),
]


def _build(cls, allow_from):
    """三渠道的最小离线构造（api/client 传 None，构造期不触网）。"""
    if cls is TelegramChannel:
        return cls(bus=MessageBus(), api=None, allow_from=allow_from)
    if cls is QQChannel:
        return cls(bus=MessageBus(), client=None, bot_uin="1",
                   allow_from=allow_from)
    return cls(bus=MessageBus(), api=None, allow_from=allow_from)


def test_empty_allowlist_warns_with_config_key(caplog):
    for cls, logger_name, key, clause in _CASES:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=logger_name):
            _build(cls, None)
        warnings = [r for r in caplog.records
                    if r.levelno == logging.WARNING and key in r.message]
        assert len(warnings) == 1, (cls.__name__, caplog.records)
        assert "放行所有" in warnings[0].message
        assert clause in warnings[0].message


def test_empty_list_allowlist_warns_same_as_none(caplog):
    """空集合与 None 同样触发告警（allow_from=[] 是 config 默认形态）。"""
    for cls, logger_name, key, _clause in _CASES:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=logger_name):
            _build(cls, [])
        assert any(r.levelno == logging.WARNING and key in r.message
                   for r in caplog.records), cls.__name__


def test_nonempty_allowlist_does_not_warn(caplog):
    for cls, logger_name, key, _clause in _CASES:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=logger_name):
            channel = _build(cls, ["777"])
        assert not any(key in r.message for r in caplog.records), cls.__name__
        # 鉴权语义不变：白名单命中照常放行
        assert channel.is_allowed("777") if cls is not TelegramChannel \
            else channel.is_allowed({"id": 777})
