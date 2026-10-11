"""回应窗口归因套件（PLAN-subjectivity-final-loop P1；全离线时钟注入）。

必须覆盖场景落位：
- ⑧表达后窗口内暂时无回复不会结算未回应（不写 responded=false、不
  写 response_recorded_at、能量不减）；
- ⑨窗口内延迟回复仍能重新激活状态（10 小时后的真实回复照常归因，
  expressed→active）；
- ⑩窗口结束无回复才结算 unresponded（能量减半 + response_status=
  unresponded）；
- ⑪负反馈立即抑制（明确拒绝不等完整窗口，dropped）；
- ⑫programmatic 注入不被当作用户回复（推送时刻 ±ε 内的行排除）；
- 重复 wake 不会重复处理（幂等锚 response_recorded_at）；
- 重表达清空上一轮回应判定锚（response_status/observed 同清）。

回归锚：旧逻辑在表达后第一次检查就写 response_recorded_at，窗口内
迟到的真实回复被吞——本套件以「+5min 沉默零写入 → +10h 迟到回复
照常归因」钉住修复语义。三字段 metadata 契约：
response_observed_at（用户回复事件时刻）/ response_recorded_at（判
定写入时刻，幂等锚）/ response_status=responded|unresponded|negative
（pending 态三者皆无）。
"""
from __future__ import annotations

import time
from datetime import datetime

import pytest

from agent.affect import AffectStore
from agent.self_state import (
    SelfStateStore,
    attribute_state_response,
    record_pending_responses,
)

BASE = time.mktime(time.strptime("2026-10-11 12:00:00",
                                 "%Y-%m-%d %H:%M:%S"))
HOUR = 3600.0
MIN = 60.0


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).isoformat(timespec="seconds")


def _expressed_store(tmp_path) -> tuple:
    """active 念头表达于 BASE 的库（回应窗 [BASE, BASE+24h]）。"""
    store = SelfStateStore(tmp_path / "exploration.db")
    state = store.create_state(content="念头", origin="feed", now=BASE)
    store.update_state(state["state_id"], status="simmering", now=BASE)
    store.update_state(state["state_id"], status="active", now=BASE)
    store.mark_expressed(state["state_id"], now=BASE)
    return store, state["state_id"]


# ── 窗口语义（必须⑧⑨⑩） ─────────────────────────────────────────

class TestResponseWindowSemantics:
    def test_silence_inside_window_writes_nothing(self, tmp_path):
        """必须⑧：表达后 5 分钟无回复 → pending 零写入（旧逻辑此处
        误写未回应）。"""
        store, sid = _expressed_store(tmp_path)
        n = record_pending_responses(
            store, lambda s, e: [], now=BASE + 5 * MIN, window_hours=24)
        assert n == 0
        row = store.get_state(sid)
        assert row["status"] == "expressed"  # 未结算
        assert "response_recorded_at" not in row["metadata"]
        assert "response_status" not in row["metadata"]
        assert row["energy"] == 0.0  # 能量未减半

    def test_delayed_reply_inside_window_still_recorded(self, tmp_path):
        """必须⑨：窗口内沉默多拍后，10 小时迟到的真实回复照常归因
        （expressed→active 重激活 + response_observed_at=回复时刻）。"""
        store, sid = _expressed_store(tmp_path)
        # 第一拍（+5min）：沉默=pending
        assert record_pending_responses(
            store, lambda s, e: [], now=BASE + 5 * MIN, window_hours=24) \
            == 0
        # 第二拍（+10h+5min）：回复在 +10h 出现
        events = [{"ts": BASE + 10 * HOUR, "text": "这个有意思"}]
        assert record_pending_responses(
            store, lambda s, e: events, now=BASE + 10 * HOUR + 5 * MIN,
            window_hours=24) == 1
        row = store.get_state(sid)
        assert row["status"] == "active"  # 重新激活
        assert row["metadata"]["response_status"] == "responded"
        assert row["metadata"]["response_recorded_at"] == \
            _iso(BASE + 10 * HOUR + 5 * MIN)
        assert row["metadata"]["response_observed_at"] == \
            _iso(BASE + 10 * HOUR)
        assert row["energy"] > 0  # 回应加成

    def test_unresponded_only_after_window_end(self, tmp_path):
        """必须⑩：窗口结束（24h）仍无回复才结算 unresponded。"""
        store, sid = _expressed_store(tmp_path)
        # 窗口内（+23h）：仍 pending
        assert record_pending_responses(
            store, lambda s, e: [], now=BASE + 23 * HOUR,
            window_hours=24) == 0
        assert store.get_state(sid)["status"] == "expressed"
        # 窗口结束（+25h）：结算 unresponded
        assert record_pending_responses(
            store, lambda s, e: [], now=BASE + 25 * HOUR,
            window_hours=24) == 1
        row = store.get_state(sid)
        assert row["metadata"]["response_status"] == "unresponded"
        assert row["metadata"]["response_recorded_at"] == \
            _iso(BASE + 25 * HOUR)
        assert row["energy"] == 0.0  # 能量减半（表达冷却落地）
        assert row["status"] == "expressed"  # 未回应≠拒绝不减状态

    def test_reply_at_window_boundary_counts(self, tmp_path):
        """窗界语义：恰在 window_end 的回复算回应（≤ 上界）；恰在
        anchor+ε 的注入不算（> 下界才开窗）。"""
        store, sid = _expressed_store(tmp_path)
        events = [{"ts": BASE + 24 * HOUR, "text": "窗界回复"}]
        assert record_pending_responses(
            store, lambda s, e: events, now=BASE + 24 * HOUR + MIN,
            window_hours=24) == 1
        assert store.get_state(sid)["metadata"]["response_status"] == \
            "responded"

    def test_reexpression_clears_response_anchors(self, tmp_path):
        """重表达开启新回应窗：上一轮 responded 锚全清（recorded/
        status/observed 三字段同清）。"""
        store, sid = _expressed_store(tmp_path)
        events = [{"ts": BASE + 5 * MIN, "text": "来了"}]
        record_pending_responses(
            store, lambda s, e: events, now=BASE + 6 * MIN,
            window_hours=24)
        # expressed→active 后重走表达
        store.mark_expressed(sid, now=BASE + HOUR)
        row = store.get_state(sid)
        assert row["status"] == "expressed"
        for key in ("response_recorded_at", "response_status",
                    "response_observed_at"):
            assert key not in row["metadata"]  # 新窗口 pending 态
        # 新窗口内旧回复不再被归因（锚已重置；旧事件在新窗下界 ε 内
        # 被排除——新窗从 BASE+HOUR 起算）
        assert record_pending_responses(
            store, lambda s, e: events, now=BASE + HOUR + 5 * MIN,
            window_hours=24) == 0


# ── 负反馈立即抑制（必须⑪） ──────────────────────────────────────

class TestNegativeImmediate:
    def test_negative_reply_drops_without_waiting_window(self, tmp_path):
        """必须⑪：明确拒绝在 +5min 出现 → 立即 dropped（不等 24h 窗
        口结束）；response_status=negative。"""
        store, sid = _expressed_store(tmp_path)
        events = [{"ts": BASE + 5 * MIN, "text": "别推了，烦"}]
        assert record_pending_responses(
            store, lambda s, e: events, now=BASE + 10 * MIN,
            window_hours=24) == 1
        row = store.get_state(sid)
        assert row["status"] == "dropped"
        assert row["metadata"]["response_status"] == "negative"
        assert row["metadata"]["rejected_at"]


# ── programmatic 注入排除（必须⑫） ───────────────────────────────

class TestProgrammaticExclusion:
    def test_push_echo_not_counted_as_reply(self, tmp_path):
        """必须⑫：恰在推送时刻 ±ε 内的用户行=programmatic 注入本身
        （affect 推送账本排除），不算回应；推送外的真实回复照常归因。"""
        store, sid = _expressed_store(tmp_path)
        affect = AffectStore(tmp_path / "affect.db")
        affect.record_push(source="wake", now=BASE + 30)  # 推送锚
        events = [{"ts": BASE + 30, "text": "（注入回声）"},
                  {"ts": BASE + 10 * MIN, "text": "我说的是真的"}]
        assert record_pending_responses(
            store, lambda s, e: events, now=BASE + 15 * MIN,
            window_hours=24, affect_store=affect) == 1
        row = store.get_state(sid)
        assert row["metadata"]["response_status"] == "responded"
        assert row["metadata"]["response_observed_at"] == \
            _iso(BASE + 10 * MIN)  # 归因到真实回复而非注入

    def test_all_events_near_pushes_stays_pending(self, tmp_path):
        """只有注入回声（全在 ±ε 内）→ pending 零写入。"""
        store, sid = _expressed_store(tmp_path)
        affect = AffectStore(tmp_path / "affect.db")
        affect.record_push(source="wake", now=BASE + 60)
        events = [{"ts": BASE + 60, "text": "回声"}]
        assert record_pending_responses(
            store, lambda s, e: events, now=BASE + 5 * MIN,
            window_hours=24, affect_store=affect) == 0
        assert "response_recorded_at" not in \
            store.get_state(sid)["metadata"]


# ── 幂等与旧回复不重复归因 ───────────────────────────────────────

class TestIdempotency:
    def test_repeated_ticks_process_once(self, tmp_path):
        """重复 wake 不重复处理：结算后同一状态从 pending 清单消失。"""
        store, sid = _expressed_store(tmp_path)
        events = [{"ts": BASE + 5 * MIN, "text": "好"}]
        assert record_pending_responses(
            store, lambda s, e: events, now=BASE + 10 * MIN,
            window_hours=24) == 1
        assert record_pending_responses(
            store, lambda s, e: events, now=BASE + 20 * MIN,
            window_hours=24) == 0
        # 回应加成只发生一次（0.0 起点 + RESPONSE_ENERGY_BOOST 0.2）
        row = store.get_state(sid)
        assert row["energy"] == pytest.approx(0.2)

    def test_pending_rows_listed_regardless_of_age(self, tmp_path):
        """list_expressed_unresponded 返回全部未判定行（含超窗旧
        行——漏检会永远挂起），窗口判定归 record_pending_responses。"""
        store, sid = _expressed_store(tmp_path)
        pending = store.list_expressed_unresponded()
        assert [s["state_id"] for s in pending] == [sid]
        assert record_pending_responses(
            store, lambda s, e: [], now=BASE + 25 * HOUR,
            window_hours=24) == 1
        assert store.list_expressed_unresponded() == []  # 判定后消失


# ── 归因纯函数窗口边界（attribute_state_response 契约） ──────────

class TestAttributePureFunction:
    def test_reply_before_epsilon_excluded_after_included(self):
        verdict = attribute_state_response(
            [{"ts": BASE + 30, "text": "ε 内"},
             {"ts": BASE + 61, "text": "真实回复"}], BASE,
            window_hours=24)
        assert verdict["responded"] is True
        assert verdict["reply_text"] == "真实回复"
        assert verdict["reply_ts"] == BASE + 61

    def test_reply_after_window_ignored(self):
        verdict = attribute_state_response(
            [{"ts": BASE + 25 * HOUR, "text": "太晚了"}], BASE,
            window_hours=24)
        assert verdict["responded"] is False
        assert verdict["reply_ts"] is None

    def test_bad_anchor_conservative(self):
        verdict = attribute_state_response(
            [{"ts": BASE, "text": "x"}], None, window_hours=24)
        assert verdict["responded"] is False
