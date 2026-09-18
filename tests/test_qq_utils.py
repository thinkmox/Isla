"""e7-qq-utils：CQ 码处理 + gqq: 前缀 + 群过滤语义离线测试。"""
from __future__ import annotations

from channels.qq_utils import (
    GROUP_PREFIX,
    QQGroupCfg,
    extract_text,
    group_chat_id,
    group_should_process,
    is_at_bot,
    parse_group_chat_id,
    parse_groups,
    strip_at_segments,
)

BOT = "10000"


# ── AT 码识别（含非 bot 号不误判） ───────────────────────────────

def test_is_at_bot_matches_bot_uin():
    assert is_at_bot("[CQ:at,qq=10000] 你好", BOT) is True
    assert is_at_bot("前缀 [CQ:at,qq=10000] ", BOT) is True
    assert is_at_bot("[CQ:at,qq=10000, text=@某人] 在吗", BOT) is True


def test_is_at_bot_rejects_other_uin_and_plain_text():
    assert is_at_bot("[CQ:at,qq=99999] @别人", BOT) is False   # 非 bot 号不误判
    assert is_at_bot("普通文本没有 AT", BOT) is False
    assert is_at_bot("[CQ:at,qq=1000] 少一位", BOT) is False   # 前缀数字不误判


# ── strip_at_segments / 图片码剥离 / 混合纯文本化 ────────────────

def test_strip_at_segments_removes_all_at_codes():
    assert strip_at_segments("[CQ:at,qq=10000] 在吗") == "在吗"
    assert strip_at_segments("[CQ:at,qq=10000] [CQ:at,qq=99999] 两人都在") == "两人都在"
    assert strip_at_segments("没有 AT") == "没有 AT"


def test_extract_text_strips_image_codes():
    assert extract_text(
        "[CQ:image,file=abc.jpg,url=http://example.com/abc.jpg] 看图"
    ) == "看图"


def test_extract_text_mixed_cq_codes_to_plain_text():
    raw = "[CQ:at,qq=10000] [CQ:image,file=a.png,url=https://x/a.png] 帮我看看这张图 "
    assert extract_text(raw) == "帮我看看这张图"


def test_extract_text_whitespace_only_is_empty():
    assert extract_text("[CQ:at,qq=10000] [CQ:image,file=a.png]   ") == ""


# ── gqq: 前缀组装/解析往返 ───────────────────────────────────────

def test_group_chat_id_roundtrip():
    assert GROUP_PREFIX == "gqq:"
    assert group_chat_id("111222333") == "gqq:111222333"
    assert parse_group_chat_id("gqq:111222333") == "111222333"
    assert parse_group_chat_id(group_chat_id("42")) == "42"


def test_parse_group_chat_id_non_group_returns_none():
    assert parse_group_chat_id("987654321") is None      # 私聊 user_id
    assert parse_group_chat_id("") is None


# ── group_should_process 四分支 ──────────────────────────────────

def _cfg(allow_from=None, require_at=True) -> QQGroupCfg:
    return QQGroupCfg(group_id="9", allow_from=list(allow_from or []),
                      require_at=require_at)


def test_group_filter_whitelist_hit_and_at_passes():
    assert group_should_process(
        _cfg(allow_from=["42"]), 42, "[CQ:at,qq=10000] 在吗", BOT) is True


def test_group_filter_whitelist_miss_rejected():
    assert group_should_process(
        _cfg(allow_from=["42"]), 999, "[CQ:at,qq=10000] 闯入", BOT) is False


def test_group_filter_require_at_blocks_without_at():
    assert group_should_process(
        _cfg(allow_from=[]), 42, "没人 @ 我", BOT) is False


def test_group_filter_require_at_off_passes_without_at():
    assert group_should_process(
        _cfg(allow_from=[], require_at=False), 42, "不用 @ 也能说", BOT) is True


def test_group_filter_empty_whitelist_allows_all():
    assert group_should_process(
        _cfg(allow_from=[]), 777, "[CQ:at,qq=10000] 陌生人", BOT) is True


# ── parse_groups 完整与缺省字段合并 ──────────────────────────────

def test_parse_groups_full_and_defaults_merged():
    raw = [
        {"group_id": "111", "allow_from": ["42", 43], "require_at": False},
        {"group_id": "222"},                                  # 全缺省
        {"group_id": "333", "allow_from": ["7"]},             # require_at 缺省
    ]
    groups = parse_groups(raw)
    assert set(groups) == {"111", "222", "333"}
    assert groups["111"].allow_from == ["42", "43"]           # 元素 str() 化
    assert groups["111"].require_at is False
    assert groups["222"].allow_from == []
    assert groups["222"].require_at is True                   # 默认值照原 QQGroupConfig
    assert groups["333"].require_at is True


def test_parse_groups_none_and_empty():
    assert parse_groups(None) == {}
    assert parse_groups([]) == {}
