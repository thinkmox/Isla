"""e6-tg-split：出站文本切分离线测试。

断言一律逐字符/utf16_len 精确比对，不用估算。切分按 UTF-16 码元
（Telegram 上限口径），与 E5 的 UTF-8 字节切片是两套语义，互不复用。
"""
from __future__ import annotations

import pytest

from channels.telegram_utils import TELEGRAM_MSG_LIMIT, split_text, utf16_len


def test_limit_constant():
    assert TELEGRAM_MSG_LIMIT == 4096


def test_utf16_len_counts_code_units():
    assert utf16_len("") == 0
    assert utf16_len("a") == 1
    assert utf16_len("你") == 1          # BMP 内 CJK：1 码元
    assert utf16_len("🦊") == 2          # 增补平面：2 码元
    assert utf16_len("a你🦊") == 4


def test_short_text_single_segment():
    assert split_text("你好") == ["你好"]


def test_empty_text_returns_empty_list():
    assert split_text("") == []


def test_invalid_limit_raises():
    with pytest.raises(ValueError):
        split_text("abc", limit=0)
    with pytest.raises(ValueError):
        split_text("abc", limit=-1)


def test_lines_packed_up_to_limit():
    """整行放得下就拼进当前段：两行恰 10 码元合为一段。"""
    assert split_text("abcd\nefgh\n", limit=10) == ["abcd\nefgh\n"]


def test_line_overflow_flushes_at_line_boundary():
    """第三行放不下时先落盘前两行（换行归属前段），再处理该行。"""
    text = "1234\n5678\n9012345678\nab\n"
    chunks = split_text(text, limit=10)
    assert chunks == ["1234\n5678\n", "9012345678", "\nab\n"]
    assert "".join(chunks) == text
    for c in chunks:
        assert utf16_len(c) <= 10


def test_exactly_limit_single_chunk():
    assert split_text("a" * 4096) == ["a" * 4096]
    assert split_text("你" * 4096) == ["你" * 4096]


def test_limit_plus_one_splits_into_two():
    chunks = split_text("a" * 4097)
    assert chunks == ["a" * 4096, "a"]
    chunks = split_text("你" * 4097)
    assert chunks == ["你" * 4096, "你"]


def test_emoji_at_boundary_goes_to_next_chunk():
    """4095 码元后跟一个 emoji（2 码元）放不下：emoji 整体挪到下一段。"""
    chunks = split_text("a" * 4095 + "🦊")
    assert chunks == ["a" * 4095, "🦊"]
    assert utf16_len(chunks[0]) == 4095
    assert utf16_len(chunks[1]) == 2


def test_emoji_run_never_split():
    """emoji 连排被截断时按整字符切（每段码元数不超限且 emoji 完整）。"""
    text = "🦊" * 10
    chunks = split_text(text, limit=7)
    assert "".join(chunks) == text
    assert all(utf16_len(c) <= 7 for c in chunks)
    # 每个 chunk 都是完整的 emoji 个数（偶数码元即未劈开）
    assert all(utf16_len(c) % 2 == 0 for c in chunks)
    assert [utf16_len(c) for c in chunks] == [6, 6, 6, 2]


def test_single_char_exceeds_limit_fails_loud():
    with pytest.raises(ValueError):
        split_text("🦊", limit=1)
    with pytest.raises(ValueError):
        split_text("你🦊你", limit=1)


def test_long_mixed_text_roundtrip_char_by_char():
    """超长中英混合正文切多段：逐字符还原 == 原文（含换行符）。"""
    unit = "a你🦊好\n"
    text = unit * 500
    limit = 100
    chunks = split_text(text, limit)
    assert len(chunks) >= 2
    assert "".join(chunks) == text
    for c in chunks:
        assert utf16_len(c) <= limit


def test_crlf_roundtrip():
    text = "ab\r\ncd\r\nef"
    chunks = split_text(text, limit=5)
    assert "".join(chunks) == text
    assert all(utf16_len(c) <= 5 for c in chunks)
