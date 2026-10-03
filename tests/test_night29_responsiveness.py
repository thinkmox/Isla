"""night29-responsiveness：回应归因 + Beta 平滑 + 负信号硬闸套件。

全离线（推送账本直构 + user_events_readend 假闭包）。覆盖：归因 ε
排除（自身与其它推送注入）/窗口边界（恰在窗内算回应、恰超窗不算）/
平滑数学（Beta(2,2) 后验均值精确断言）/滑窗 N=10/负信号命中即压/
48h 到期解除/无推送期中性 0.5/读端失败 fail-open/config
push_reply_window_hours 全矩阵。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from agent.affect import (
    BETA_PRIOR_ALPHA,
    BETA_PRIOR_BETA,
    NEGATIVE_SIGNAL_WORDS,
    PUSH_WINDOW_SIZE,
    REPLY_WINDOW_EPSILON_SECONDS,
    SUPPRESSION_HOURS,
    AffectStore,
    attribute_push_replies,
    hits_negative_signal,
    raw_reply_rate,
    smoothed_responsiveness,
)
from agent.config import Config, _validate

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE = time.mktime(time.strptime("2026-09-30 12:00:00", "%Y-%m-%d %H:%M:%S"))
HOUR = 3600.0
MIN = 60.0


def _store(tmp_path) -> AffectStore:
    return AffectStore(tmp_path / "affect.db")


# ── 归因（纯函数） ───────────────────────────────────────────────

class TestAttribution:
    def test_reply_in_window_counts(self):
        pushes = [{"pushed_at": BASE}]
        events = [{"ts": BASE + 2 * HOUR, "text": "这条有意思"}]
        result = attribute_push_replies(pushes, events, now=BASE + 3 * HOUR,
                                        window_hours=24)
        assert result == [{"replied": True, "negative": False}]

    def test_window_boundary_inclusive(self):
        pushes = [{"pushed_at": BASE}]
        events = [{"ts": BASE + 24 * HOUR, "text": "恰好踩线"}]  # 恰在窗界
        result = attribute_push_replies(pushes, events, now=BASE + 25 * HOUR,
                                        window_hours=24)
        assert result[0]["replied"] is True
        events2 = [{"ts": BASE + 24 * HOUR + MIN, "text": "超窗一分钟"}]
        result2 = attribute_push_replies(pushes, events2,
                                         now=BASE + 25 * HOUR,
                                         window_hours=24)
        assert result2[0]["replied"] is False

    def test_epsilon_excludes_own_injection(self):
        pushes = [{"pushed_at": BASE}]
        events = [{"ts": BASE + 30, "text": "（这是推送注入自身的回声）"}]
        result = attribute_push_replies(pushes, events, now=BASE + HOUR,
                                        window_hours=24)
        assert result[0]["replied"] is False  # ε=60s 内排除

    def test_epsilon_excludes_other_push_injection(self):
        pushes = [{"pushed_at": BASE}, {"pushed_at": BASE + 2 * HOUR}]
        events = [{"ts": BASE + 2 * HOUR + 30, "text": "另一条推送的注入"}]
        result = attribute_push_replies(pushes, events,
                                        now=BASE + 3 * HOUR,
                                        window_hours=24)
        assert result[0]["replied"] is False  # 落在第二条推送 ±ε → 非回应
        assert result[1]["replied"] is False

    def test_event_before_push_not_reply(self):
        pushes = [{"pushed_at": BASE}]
        events = [{"ts": BASE - 5 * MIN, "text": "推送前的用户消息"}]
        result = attribute_push_replies(pushes, events, now=BASE + HOUR,
                                        window_hours=24)
        assert result[0]["replied"] is False

    def test_multiple_messages_one_reply_and_negative(self):
        pushes = [{"pushed_at": BASE}]
        events = [
            {"ts": BASE + HOUR, "text": "嗯嗯"},
            {"ts": BASE + 2 * HOUR, "text": "别推了，烦"},
        ]
        result = attribute_push_replies(pushes, events, now=BASE + 3 * HOUR,
                                        window_hours=24)
        assert result[0] == {"replied": True, "negative": True}

    def test_events_outside_readend_range_irrelevant(self):
        pushes = [{"pushed_at": BASE}]
        result = attribute_push_replies(pushes, [], now=BASE + HOUR,
                                        window_hours=24)
        assert result[0]["replied"] is False


# ── 平滑度量（纯函数） ───────────────────────────────────────────

class TestSmoothing:
    def test_beta_posterior_mean_exact(self):
        flags = [True, True, False, False, True, False, False, False]
        # Beta(2,2)：(2+3)/(4+8)
        assert smoothed_responsiveness(flags) == pytest.approx(5 / 12)
        assert BETA_PRIOR_ALPHA == 2.0 and BETA_PRIOR_BETA == 2.0

    def test_no_pushes_neutral_half(self):
        assert smoothed_responsiveness([]) == 0.5
        assert raw_reply_rate([]) == 0.5

    def test_all_replied_pushes_prior_upward(self):
        assert smoothed_responsiveness([True] * 10) == \
            pytest.approx(12 / 14)  # (2+10)/(4+10)
        assert raw_reply_rate([True] * 10) == 1.0

    def test_sliding_window_size_ten(self):
        old = [False] * 8  # 窗外的旧史
        recent = [True] * 10
        flags = old + recent
        assert PUSH_WINDOW_SIZE == 10
        assert smoothed_responsiveness(flags) == \
            smoothed_responsiveness(recent)  # 只看最近 10 次

    def test_negative_word_table(self):
        for word in ("别推", "别发", "别吵", "闭嘴", "不要再发"):
            assert word in NEGATIVE_SIGNAL_WORDS
        assert hits_negative_signal("你别再推了") is False  # 「再推」不在表
        assert hits_negative_signal("别推送了") is True  # 「别推」子串
        assert hits_negative_signal("please STOP it") is True  # casefold
        assert hits_negative_signal("") is False


# ── 硬闸（压制存取） ─────────────────────────────────────────────

class TestSuppression:
    def test_suppress_and_active(self, tmp_path):
        store = _store(tmp_path)
        assert store.is_suppressed("negative_signal", now=BASE) is False
        until = store.suppress("negative_signal", now=BASE)
        assert until  # ISO 串
        assert store.is_suppressed("negative_signal", now=BASE + MIN)
        assert store.suppression_until("negative_signal") == \
            pytest.approx(BASE + SUPPRESSION_HOURS * HOUR)

    def test_expiry_releases(self, tmp_path):
        store = _store(tmp_path)
        store.suppress("negative_signal", now=BASE)  # 48h
        assert store.is_suppressed("negative_signal",
                                   now=BASE + 48 * HOUR - MIN) is True
        assert store.is_suppressed("negative_signal",
                                   now=BASE + 48 * HOUR + MIN) is False

    def test_re_suppress_extends(self, tmp_path):
        store = _store(tmp_path)
        store.suppress("negative_signal", now=BASE)
        store.suppress("negative_signal", now=BASE + HOUR)  # 最新为准
        assert store.suppression_until("negative_signal") == \
            pytest.approx(BASE + HOUR + 48 * HOUR)


# ── 度量编排（store + 闭包注入） ─────────────────────────────────

class TestMeasureResponsiveness:
    def test_no_pushes_neutral(self, tmp_path):
        store = _store(tmp_path)
        result = store.measure_responsiveness(
            lambda s, e: [], now=BASE, window_hours=24)
        assert result["smoothed"] == 0.5
        assert result["total_pushes"] == 0
        assert result["suppressed"] is False

    def test_attribution_flow_and_rate(self, tmp_path):
        store = _store(tmp_path)
        store.record_push(source="wake", now=BASE)
        store.record_push(source="wake", now=BASE + 3 * HOUR)
        # 推1 在窗内有一条用户回应（距两推送均超 ε）；推2 无回应
        events = lambda s, e: [{"ts": BASE + 10 * MIN,
                                "text": "哈哈这个有意思"}]
        result = store.measure_responsiveness(events, now=BASE + 4 * HOUR,
                                              window_hours=24)
        assert result["total_pushes"] == 2
        assert result["replied_pushes"] == 1
        assert result["rate"] == pytest.approx(0.5)
        assert result["smoothed"] == pytest.approx((2 + 1) / (4 + 2))

    def test_reply_within_overlapping_windows_counts_for_both(self, tmp_path):
        """计划语义（逐推送独立后窗）：一条用户回应落在两推送窗口内
        时各自计一次回应（ε 排除只滤注入回声，不滤真实消息）。"""
        store = _store(tmp_path)
        store.record_push(source="wake", now=BASE)
        store.record_push(source="wake", now=BASE + HOUR)
        events = lambda s, e: [{"ts": BASE + HOUR + 10 * MIN,
                                "text": "这个有意思"}]
        result = store.measure_responsiveness(events, now=BASE + 2 * HOUR,
                                              window_hours=24)
        assert result["replied_pushes"] == 2  # 两推送各自后窗都含该消息
        assert result["rate"] == pytest.approx(1.0)

    def test_readend_receives_window_bounds(self, tmp_path):
        store = _store(tmp_path)
        store.record_push(source="wake", now=BASE)
        seen = {}

        def readend(start, end):
            seen["range"] = (start, end)
            return []
        store.measure_responsiveness(readend, now=BASE + HOUR,
                                     window_hours=24)
        start, end = seen["range"]
        assert start == pytest.approx(BASE - REPLY_WINDOW_EPSILON_SECONDS)
        assert end == pytest.approx(BASE + HOUR)

    def test_negative_reply_triggers_suppression(self, tmp_path):
        store = _store(tmp_path)
        store.record_push(source="wake", now=BASE)
        events = lambda s, e: [{"ts": BASE + 5 * MIN + REPLY_WINDOW_EPSILON_SECONDS * 2,
                                "text": "别发了行不行"}]
        result = store.measure_responsiveness(events, now=BASE + HOUR,
                                              window_hours=24)
        assert result["negative_hit"] is True
        assert result["suppressed"] is True
        # 压制起点=评估时刻（now），非推送时刻
        assert result["suppressed_until"] == pytest.approx(
            BASE + HOUR + 48 * HOUR)
        assert store.is_suppressed("negative_signal", now=BASE + HOUR)

    def test_suppress_can_be_disabled_for_shadow(self, tmp_path):
        store = _store(tmp_path)
        store.record_push(source="wake", now=BASE)
        events = lambda s, e: [{"ts": BASE + 10 * MIN, "text": "闭嘴"}]
        result = store.measure_responsiveness(events, now=BASE + HOUR,
                                              window_hours=24,
                                              suppress_on_negative=False)
        assert result["negative_hit"] is True
        assert result["suppressed"] is False  # 只报不压（观测面）

    def test_readend_failure_fail_open(self, tmp_path):
        store = _store(tmp_path)
        store.record_push(source="wake", now=BASE)

        def _boom(start, end):
            raise RuntimeError("session store locked")
        result = store.measure_responsiveness(_boom, now=BASE + HOUR,
                                              window_hours=24)
        assert result["replied_pushes"] == 0  # 零回应信息不炸评估
        assert result["smoothed"] == pytest.approx(2 / 5)


# ── config push_reply_window_hours ───────────────────────────────

class TestConfigKey:
    def test_default(self):
        fields = Config.__dataclass_fields__
        assert fields["push_reply_window_hours"].default == 24

    def test_load_maps_key(self, tmp_path):
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({
            "provider": "qwen", "model": "m",
            "push_reply_window_hours": 12,
        }), encoding="utf-8")
        assert Config.load(cfg).push_reply_window_hours == 12

    def test_validation_fail_loud(self):
        for bad in (0, -1, "24", True, 2.5):
            with pytest.raises(ValueError) as ei:
                _validate({"push_reply_window_hours": bad})
            assert "config.push_reply_window_hours" in str(ei.value)

    def test_example_synced(self):
        example = json.loads(
            (REPO_ROOT / "config.example.json").read_text(encoding="utf-8"))
        assert example["push_reply_window_hours"] == 24
