"""night14 wake14-kernel：兴趣池内核测试。

全离线：时钟经参数注入（now 显式传参，不真 sleep）、tmp sqlite、
无 bus/provider。覆盖：measure_pool 阈值/地板/无新增不开口/driver、
半衰期数值（36h 恰好半分）、来源多样性页序（只影响页序不动质量）、
initial_score 转换与置信度、时间回退链、seen 去重、打分持久化、
attempt begin/finish/close_interrupted 崩溃恢复、损坏文件 fail-loud。
"""
from __future__ import annotations

import math
import sqlite3
from datetime import datetime, timedelta

import pytest

from agent.wake import (
    CONTENT_MIN_RESIDENCE_HOURS,
    EVALUATE_INTERVAL_MINUTES,
    MISSING_PUBLICATION_CONFIDENCE,
    WAKE_ADMISSION_FLOOR,
    WAKE_POOL_THRESHOLD,
    ContentScore,
    WakeState,
    build_initial_score,
    measure_pool,
    rank_events,
)

NOW = datetime(2026, 9, 21, 12, 0, 0)  # naive；全文件统一 naive 时钟


def _evt(item_id, initial=1.0, source="s1", age_hours=0.0, published=True):
    return {
        "id": item_id,
        "source_id": source,
        "published_at": (NOW - timedelta(hours=age_hours)).isoformat()
                        if published else None,
        "_wake_initial_score": initial,
    }


# ── 常量逐字对照（PLAN-night14 第 0.1 条） ────────────────────────

def test_constants_verbatim():
    assert WAKE_ADMISSION_FLOOR == 0.02
    assert WAKE_POOL_THRESHOLD == 1.0
    assert MISSING_PUBLICATION_CONFIDENCE == 0.03
    assert CONTENT_MIN_RESIDENCE_HOURS == 24.0
    assert EVALUATE_INTERVAL_MINUTES == 5


# ── measure_pool：阈值 / 新增判定 / 地板 / driver ─────────────────

def test_measure_pool_wakes_on_threshold_with_new():
    events = [_evt("a", 1.2), _evt("b", 0.5), _evt("c", 0.4)]
    result = measure_pool(events, NOW, {"b"})
    assert result.should_wake is True
    assert result.pool_mass == pytest.approx(2.1)
    assert result.new_mass == pytest.approx(0.5)
    assert result.threshold == WAKE_POOL_THRESHOLD
    assert result.below_floor == 0
    assert result.driver_item_id == "a"  # 质量最高者驱动


def test_measure_pool_no_new_no_wake():
    events = [_evt("a", 1.2), _evt("b", 0.5)]
    result = measure_pool(events, NOW, set())
    assert result.should_wake is False  # 池再厚，无新增不开口
    assert result.pool_mass == pytest.approx(1.7)


def test_measure_pool_below_threshold_no_wake():
    events = [_evt("a", 0.5), _evt("b", 0.4)]
    result = measure_pool(events, NOW, {"a"})
    assert result.should_wake is False
    assert result.pool_mass == pytest.approx(0.9)


def test_measure_pool_floor_contributes_zero():
    # b 衰减到地板之下：mass < 0.02 → 贡献记零且计入 below_floor
    old_mass = math.exp(-math.log(2.0) * 500 / 36)
    assert old_mass < WAKE_ADMISSION_FLOOR
    events = [_evt("a", 1.5), _evt("b", 1.0, age_hours=500)]
    result = measure_pool(events, NOW, {"a"})
    assert result.below_floor == 1
    assert result.pool_mass == pytest.approx(1.5)
    assert result.should_wake is True


def test_measure_pool_empty_pool():
    result = measure_pool([], NOW, {"x"})
    assert result.should_wake is False
    assert result.driver_item_id == ""
    assert result.pool_mass == 0.0


# ── rank_events：半衰期数值 / 来源多样性页序 / 时间回退链 ─────────

def test_half_life_decay_values():
    events = [_evt("h36", 1.0, age_hours=36.0),
              _evt("h72", 1.0, age_hours=72.0),
              _evt("h0", 1.0, age_hours=0.0)]
    ranked = {e["id"]: e for e in rank_events(events, now=NOW)}
    assert ranked["h36"]["_wake_rank_features"]["admission_mass"] == \
        pytest.approx(0.5)  # 36h 恰好半分
    assert ranked["h72"]["_wake_rank_features"]["admission_mass"] == \
        pytest.approx(0.25)
    assert ranked["h0"]["_wake_rank_features"]["admission_mass"] == \
        pytest.approx(1.0)


def test_source_diversity_only_page_order():
    events = [_evt("a1", 1.0, source="s1"),
              _evt("a2", 1.0, source="s1"),
              _evt("b1", 0.6, source="s2")]
    ranked = rank_events(events, now=NOW)
    # 原始分序 a1(1.0) ≥ a2(1.0) ≥ b1(0.6)；多样性后 a2×0.5=0.5 < 0.6
    # → b1 插到 a2 前（页序），但 a2 的 admission_mass 特征不动
    assert [e["id"] for e in ranked] == ["a1", "b1", "a2"]
    by_id = {e["id"]: e for e in ranked}
    assert by_id["a2"]["_wake_rank_features"]["source_diversity"] == 0.5
    assert by_id["a2"]["_wake_rank_features"]["admission_mass"] == \
        pytest.approx(1.0)
    assert by_id["a1"]["_wake_rank_features"]["source_diversity"] == 1.0


def test_time_fallback_chain_first_seen_then_now():
    # 无 published_at → 回退 first_seen_at
    ev = {"id": "f1", "source_id": "s",
          "first_seen_at": (NOW - timedelta(hours=36)).isoformat(),
          "_wake_initial_score": 1.0}
    ranked = rank_events([ev], now=NOW)
    assert ranked[0]["_wake_rank_features"]["admission_mass"] == \
        pytest.approx(0.5)
    # 两者皆无 → reference=now → age 0 → 无衰减
    ev2 = {"id": "f2", "source_id": "s", "_wake_initial_score": 1.0}
    ranked2 = rank_events([ev2], now=NOW)
    assert ranked2[0]["_wake_rank_features"]["age_hours"] == 0.0
    assert ranked2[0]["_wake_rank_features"]["freshness"] == 1.0


# ── build_initial_score：转换与置信度 ─────────────────────────────

def test_initial_score_conversion():
    assert build_initial_score(
        0.5, has_published_at=True, wake_eligible=True) == \
        pytest.approx(-math.log1p(-0.5))
    # 缺发表时间 → 置信 0.03
    assert build_initial_score(
        0.5, has_published_at=False, wake_eligible=True) == \
        pytest.approx(-math.log1p(-0.5) * MISSING_PUBLICATION_CONFIDENCE)
    # 不合格 → 再 ×0.01
    assert build_initial_score(
        0.5, has_published_at=False, wake_eligible=False) == \
        pytest.approx(-math.log1p(-0.5) * MISSING_PUBLICATION_CONFIDENCE
                      * 0.01)
    # interest 夹紧 [0, 0.999]：负值 → 0 分；超大 → 上限 -log1p(-0.999)
    assert build_initial_score(
        -3.0, has_published_at=True, wake_eligible=True) == 0.0
    assert build_initial_score(
        5.0, has_published_at=True, wake_eligible=True) == \
        pytest.approx(-math.log1p(-0.999))


def test_rank_events_computes_initial_from_interest():
    ev = {"id": "i1", "source_id": "s", "published_at": NOW.isoformat(),
          "_wake_interest_score": 0.5}
    ranked = rank_events([ev], now=NOW)
    features = ranked[0]["_wake_rank_features"]
    assert features["initial_score"] == pytest.approx(-math.log1p(-0.5))
    assert features["admission_mass"] == pytest.approx(
        -math.log1p(-0.5))  # age 0 → 无衰减


# ── WakeState：seen 去重 / 打分持久化 / 评估节拍 ──────────────────

def test_seen_dedup_persists(tmp_path):
    state = WakeState(tmp_path / "wake.sqlite3")
    assert state.is_seen("x") is False
    state.mark_seen("x")
    assert state.is_seen("x") is True
    assert state.is_seen("y") is False
    state.mark_seen("x")  # 重复标记幂等
    # 重开同库：去重状态持久
    reopened = WakeState(tmp_path / "wake.sqlite3")
    assert reopened.is_seen("x") is True


def test_record_scores_persists_and_clamps(tmp_path):
    path = tmp_path / "wake.sqlite3"
    state = WakeState(path)
    state.record_scores([
        ContentScore("s1", "i1", "1", initial_score=0.7,
                     semantic_interest=0.0, scored_at="2026-09-21T12:00:00"),
        ContentScore("s1", "i2", "1", initial_score=99.0, scored_at="t2"),
    ])
    con = sqlite3.connect(str(path))
    rows = con.execute(
        "SELECT source_id, item_id, revision, initial_score,"
        " semantic_interest FROM content_scores"
        " ORDER BY item_id").fetchall()
    con.close()
    assert rows[0] == ("s1", "i1", "1", pytest.approx(0.7), 0.0)
    assert rows[1][3] == pytest.approx(7.0)  # 夹紧到 0..7
    assert rows[1][4] == 0.0  # 挂账列默认 0


def test_wake_state_row_evaluation_watermark(tmp_path):
    state = WakeState(tmp_path / "wake.sqlite3")
    assert state.evaluation() == {"last_evaluate_at": None,
                                  "content_high_watermark": 0}
    state.note_evaluation(1_700_000_000.0, content_high_watermark=5)
    ev = state.evaluation()
    assert ev["content_high_watermark"] == 5
    assert ev["last_evaluate_at"] is not None


# ── attempt 单行状态机：begin/finish/崩溃恢复 ─────────────────────

def test_attempt_begin_finish_roundtrip(tmp_path):
    state = WakeState(tmp_path / "wake.sqlite3")
    assert state.last_attempt() is None
    state.begin_attempt("att-1", 100.0)
    att = state.last_attempt()
    assert att["attempt_id"] == "att-1"
    assert att["status"] == "checking"
    assert att["outcome"] == "checking"
    assert att["finished_at"] is None
    state.finish_attempt("shared", 200.0)
    att = state.last_attempt()
    assert att["status"] == "finished"
    assert att["outcome"] == "shared"
    assert att["finished_at"] is not None
    with pytest.raises(RuntimeError):
        state.finish_attempt("shared", 300.0)  # 无进行中 attempt


def test_attempt_close_interrupted_crash_recovery(tmp_path):
    state = WakeState(tmp_path / "wake.sqlite3")
    assert state.close_interrupted(100.0) is False  # 无遗留幂等
    state.begin_attempt("att-2", 100.0)
    assert state.close_interrupted(150.0) is True
    att = state.last_attempt()
    assert att["status"] == "finished"
    assert att["outcome"] == "failed"  # 崩溃恢复：遗留 checking 置 failed
    assert state.close_interrupted(160.0) is False  # 已恢复不再重复


def test_attempt_rebegin_replaces_single_row(tmp_path):
    state = WakeState(tmp_path / "wake.sqlite3")
    state.begin_attempt("att-1", 100.0)
    state.finish_attempt("no_due", 110.0)
    state.begin_attempt("att-2", 200.0)  # 单行：新 attempt 覆盖旧行
    att = state.last_attempt()
    assert att["attempt_id"] == "att-2"
    assert att["status"] == "checking"


# ── 损坏/异版库 fail-loud ─────────────────────────────────────────

def test_corrupt_file_fails_loud(tmp_path):
    path = tmp_path / "corrupt.sqlite3"
    path.write_bytes(b"this is definitely not a sqlite database" * 10)
    with pytest.raises(sqlite3.DatabaseError):
        WakeState(path)


def test_wrong_schema_version_fails_loud(tmp_path):
    path = tmp_path / "old.sqlite3"
    con = sqlite3.connect(str(path))
    con.execute("CREATE TABLE seen_content(item_identity TEXT PRIMARY KEY)")
    con.execute("PRAGMA user_version = 99")
    con.commit()
    con.close()
    with pytest.raises(RuntimeError):
        WakeState(path)
