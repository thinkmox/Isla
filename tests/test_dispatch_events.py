"""e5-events-typed：分发事件模型离线测试。"""
from __future__ import annotations

import dataclasses

import pytest

from agent.dispatch import (
    RECEIPT_FAILED,
    RECEIPT_PARTIAL,
    RECEIPT_SUCCESS,
    FinalEvent,
    Receipt,
    TextDelta,
)


def test_constants_are_exposed():
    assert RECEIPT_SUCCESS == "success"
    assert RECEIPT_PARTIAL == "partial"
    assert RECEIPT_FAILED == "failed"


def test_text_delta_fields():
    d = TextDelta(delivery_id="web:7", ordinal=0, text="你好")
    assert d.delivery_id == "web:7"
    assert d.ordinal == 0
    assert d.text == "你好"


def test_text_delta_rejects_blank_text():
    with pytest.raises(ValueError):
        TextDelta(delivery_id="d", ordinal=0, text="")
    with pytest.raises(ValueError):
        TextDelta(delivery_id="d", ordinal=0, text="   \n\t ")
    # 非空白正文合法（哪怕只有一个字符）
    assert TextDelta(delivery_id="d", ordinal=1, text="a").text == "a"


def test_final_event_defaults():
    f = FinalEvent(delivery_id="web:7")
    assert f.delivery_id == "web:7"
    assert f.text == ""           # 默认空正文（紧凑终态）
    assert f.seq is None
    assert f.status == "delivered"

    f2 = FinalEvent(delivery_id="d", text="纠正", seq=3, status="failed")
    assert (f2.text, f2.seq, f2.status) == ("纠正", 3, "failed")


def test_receipt_fields_and_equality():
    r = Receipt(delivery_id="web:7", status=RECEIPT_SUCCESS, detail="")
    assert r.delivery_id == "web:7"
    assert r.status == "success"
    assert r.detail == ""
    assert r == Receipt(delivery_id="web:7", status="success")

    r2 = Receipt(delivery_id="d", status=RECEIPT_FAILED, detail="boom")
    assert r2.detail == "boom"
    assert r != r2


def test_receipt_rejects_unknown_status():
    for bad in ("ok", "", "SUCCESS", "delivered", "Success"):
        with pytest.raises(ValueError):
            Receipt(delivery_id="d", status=bad)


def test_dataclass_equality_for_all_models():
    assert TextDelta("d", 0, "x") == TextDelta("d", 0, "x")
    assert TextDelta("d", 0, "x") != TextDelta("d", 1, "x")
    assert FinalEvent("d") == FinalEvent("d")
    assert FinalEvent("d", seq=1) != FinalEvent("d", seq=2)
    assert Receipt("d", "partial") == Receipt("d", "partial")
    # 确为 dataclass（字段模型，非普通类）
    assert dataclasses.is_dataclass(TextDelta)
    assert dataclasses.is_dataclass(FinalEvent)
    assert dataclasses.is_dataclass(Receipt)
