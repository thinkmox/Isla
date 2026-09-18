"""e4-ws-protocol：WS 事件帧协议离线测试。

字段保真 roundtrip / history 帧类型 / 入站解析（JSON 对象、裸文本、
JSON 数组按裸文本）/ 空白文本拒绝。纯 stdlib，不 import fastapi。
"""
from __future__ import annotations

import json

import pytest

from agent.outbound import OutboundMessage
from channels.web import CHAT_ID, CHANNEL, parse_inbound, to_frame, to_history_frame


def _msg(**overrides) -> OutboundMessage:
    fields = dict(
        channel="web", role="assistant", text="你好",
        seq=3, delivery_status="delivered",
    )
    fields.update(overrides)
    return OutboundMessage(**fields)


def test_frame_field_fidelity():
    frame = to_frame(_msg())
    assert frame == {
        "type": "chat",
        "channel": "web",
        "role": "assistant",
        "text": "你好",
        "seq": 3,
        "delivery_status": "delivered",
    }


def test_frame_seq_none_preserved_as_null():
    frame = to_frame(_msg(seq=None))
    assert frame["seq"] is None
    # 可 JSON 序列化且反序列化后仍为 null
    assert json.loads(json.dumps(frame))["seq"] is None


def test_history_frame_type():
    frame = to_history_frame(_msg(seq=7))
    assert frame["type"] == "history"
    assert frame["seq"] == 7
    assert frame["channel"] == "web"
    assert frame["role"] == "assistant"


def test_parse_inbound_json_object():
    msg = parse_inbound(json.dumps({"text": "早上好", "junk": "extra"}))
    assert msg.channel == CHANNEL
    assert msg.chat_id == CHAT_ID
    assert msg.sender == "user"
    assert msg.content == "早上好"


def test_parse_inbound_raw_text():
    msg = parse_inbound("这不是 JSON")
    assert msg.channel == CHANNEL
    assert msg.content == "这不是 JSON"


def test_parse_inbound_json_scalar_treated_as_raw_text():
    # 合法 JSON 但非 dict（字符串/数字）→ 按裸文本处理
    assert parse_inbound('"带引号的文本"').content == '"带引号的文本"'
    assert parse_inbound("42").content == "42"


def test_parse_inbound_json_array_treated_as_raw_text():
    msg = parse_inbound('["text", "数组"]')
    assert msg.content == '["text", "数组"]'


def test_parse_inbound_rejects_non_string_text():
    with pytest.raises(ValueError):
        parse_inbound('{"text": 123}')


def test_parse_inbound_rejects_blank_text():
    with pytest.raises(ValueError):
        parse_inbound("   ")
    with pytest.raises(ValueError):
        parse_inbound('{"text": "  "}')
