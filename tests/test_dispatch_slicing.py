"""e5-slicing-core：切片内核 + Reassembler 离线测试。

字节断言一律 encode('utf-8') 后逐字节比对，不用 len() 数字符。
"""
from __future__ import annotations

import pytest

from agent.dispatch import FinalEvent, TextDelta
from agent.dispatch.slicing import (
    DELTA_BYTES,
    Reassembler,
    plan_delivery,
    slice_text,
)


def _make_long_text(min_bytes: int) -> str:
    """构造含 ASCII/CJK/emoji 的多字节混合正文，encode 后 ≥ min_bytes。"""
    unit = "a你🦊好"  # 1 + 3 + 4 + 3 = 11 字节
    repeats = min_bytes // len(unit.encode("utf-8")) + 1
    return unit * repeats


def test_delta_bytes_default():
    assert DELTA_BYTES == 4096


def test_slice_empty_text():
    assert slice_text("") == []


def test_slice_respects_byte_budget_and_roundtrips():
    text = _make_long_text(1024 * 1024)  # ≥1MiB
    raw = text.encode("utf-8")
    assert len(raw) >= 1024 * 1024

    slices = slice_text(text, DELTA_BYTES)
    assert len(slices) > 1
    total = 0
    for s in slices:
        b = s.encode("utf-8")
        assert 0 < len(b) <= DELTA_BYTES  # 逐片不超预算且非空
        total += len(b)
    assert total == len(raw)
    # 逐字节精确还原（含 emoji/CJK 多字节不劈开）
    assert b"".join(s.encode("utf-8") for s in slices) == raw
    assert "".join(slices) == text


def test_slice_never_splits_multibyte_char():
    # "你"=3 字节，budget=2 放不下 → fail-loud
    with pytest.raises(ValueError):
        slice_text("a你", 2)
    # budget=3 时按字符边界切
    assert slice_text("a你b", 3) == ["a", "你", "b"]
    assert [len(s.encode("utf-8")) for s in slice_text("a你b", 3)] == [1, 3, 1]


def test_slice_short_text_single_piece():
    text = "hello 你好 🦊"
    assert slice_text(text) == [text]


def test_plan_delivery_prefix_suffix_only():
    full = _make_long_text(20_000)
    sent = full[:100]  # 前 100 字（字符）
    assert full.startswith(sent)

    deltas, final = plan_delivery("web:1", sent, full)
    assert [d.ordinal for d in deltas] == list(range(len(deltas)))
    assert all(d.delivery_id == "web:1" for d in deltas)
    # delta 只含缺失后缀，final 正文为空（紧凑终态）
    assert "".join(d.text for d in deltas).encode("utf-8") == full[100:].encode("utf-8")
    for d in deltas:
        assert len(d.text.encode("utf-8")) <= DELTA_BYTES
    assert final.text == ""
    assert final.delivery_id == "web:1"


def test_plan_delivery_exact_same_text_no_delta():
    deltas, final = plan_delivery("d", "已发送", "已发送")
    assert deltas == []
    assert final.text == ""


def test_plan_delivery_divergence_explicit_correction():
    full = "完全不同的终稿正文"
    sent = "毫不相关的开头"
    deltas, final = plan_delivery("d", sent, full)
    assert deltas == []            # 分歧不生成 delta
    assert final.text == full      # final 承载完整正文作为显式纠正


def test_plan_delivery_divergence_over_budget_fails_loud():
    big = _make_long_text(DELTA_BYTES + 1)  # encode 后 > 预算
    assert len(big.encode("utf-8")) > DELTA_BYTES
    with pytest.raises(ValueError):
        plan_delivery("d", "不同的开头", big)
    # 同样正文若为前缀补齐路径则允许（逐片有界）
    deltas, final = plan_delivery("d", "", big)
    assert len(deltas) >= 2 and final.text == ""


def test_reassembler_out_of_order_and_duplicate():
    text = _make_long_text(10_000)
    deltas, final = plan_delivery("d", "", text)
    r = Reassembler()

    # 乱序注入 + 同 ordinal 重复注入
    shuffled = list(reversed(deltas))
    accepted = [r.add(d) for d in shuffled]
    assert all(accepted)
    assert all(not r.add(d) for d in deltas)  # 同 ordinal 重复帧全部丢弃

    # finish 空正文分支：取已收 delta 按序拼接（finish 不消费缓冲）
    assert r.finish(final).encode("utf-8") == text.encode("utf-8")

    # 连续段一次性产出（全部 ordinal 已到齐）
    ready = r.pop_ready()
    assert b"".join(s.encode("utf-8") for s in ready) == text.encode("utf-8")
    assert r.pop_ready() == []  # 断点之后无新片


def test_reassembler_partial_ready_in_order():
    r = Reassembler()
    r.add(TextDelta("d", 1, "乙"))
    assert r.pop_ready() == []      # ordinal 0 未到，连续段为空
    r.add(TextDelta("d", 0, "甲"))
    assert r.pop_ready() == ["甲", "乙"]
    r.add(TextDelta("d", 3, "丁"))
    assert r.pop_ready() == []      # ordinal 2 缺口
    r.add(TextDelta("d", 2, "丙"))
    assert r.pop_ready() == ["丙", "丁"]


def test_reassembler_finish_correction_replaces():
    r = Reassembler()
    r.add(TextDelta("d", 0, "旧的开头"))
    # 显式纠正分支：整体替换，不与已收 delta 拼接
    corrected = FinalEvent(delivery_id="d", text="权威终稿")
    assert r.finish(corrected) == "权威终稿"
