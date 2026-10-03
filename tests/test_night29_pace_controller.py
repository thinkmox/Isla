"""night29-pace-controller：自适应控制器套件（全离线，时钟注入）。

覆盖：档位映射精确（三档+硬压）/滞回升 2 降 1/乘数边界（有界
0.2~3.0）/effective_cap（shadow 恒 base 逐位零变化对照、active
ceil 生效）/负信号压制期恒 0.2 且凌驾滞回/scheduler 豁免（乘数不
作用全局冷却与全局上限）/决策日志行完整可推演/坏行 fail-open/
affect 关态零日志零计算/config pace_shadow。
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import pytest

from agent.affect import (
    PACE_MAX,
    PACE_MIN,
    AdaptivePace,
    AffectStore,
)
from agent.config import Config, _validate
from agent.proactive_governance import ProactiveGovernance

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE = time.mktime(time.strptime("2026-09-30 12:00:00", "%Y-%m-%d %H:%M:%S"))
HOUR = 3600.0
MIN = 60.0


def _pace(tmp_path, *, shadow=True, affect_enabled=True, store=None,
          readend=None, log_path=None):
    return AdaptivePace(
        affect_store=store if store is not None else AffectStore(
            tmp_path / "affect.db"),
        user_events_readend=readend or (lambda s, e: []),
        reply_window_hours=24, shadow=shadow,
        affect_enabled=affect_enabled,
        log_path=log_path if log_path is not None
        else tmp_path / "affect.jsonl",
        clock=lambda: BASE)


# ── 档位映射（精确） ─────────────────────────────────────────────

class TestTierMapping:
    def test_three_tiers_exact(self):
        assert AdaptivePace.target_tier(0.6, False) == "high"   # ≥0.6
        assert AdaptivePace.target_tier(0.85, False) == "high"
        assert AdaptivePace.target_tier(0.59, False) == "neutral"
        assert AdaptivePace.target_tier(0.3, False) == "neutral"  # 边界含
        assert AdaptivePace.target_tier(0.29, False) == "low"
        assert AdaptivePace.TIER_MULTIPLIERS == {
            "hard": 0.2, "low": 0.5, "neutral": 1.0, "high": 3.0}
        assert PACE_MIN == 0.2 and PACE_MAX == 3.0

    def test_suppression_overrides_everything(self):
        assert AdaptivePace.target_tier(0.9, True) == "hard"  # 凌驾档位
        assert AdaptivePace.target_tier(0.1, True) == "hard"


# ── 滞回（升 2 降 1） ────────────────────────────────────────────

class TestHysteresis:
    def test_downgrade_single_point(self, tmp_path):
        pace = _pace(tmp_path)
        assert pace._apply_hysteresis("neutral") == "neutral"
        assert pace._apply_hysteresis("low") == "low"  # 降档单点即降
        assert pace._apply_hysteresis("hard") == "hard"

    def test_upgrade_needs_two_consecutive(self, tmp_path):
        pace = _pace(tmp_path)  # 起始 neutral
        assert pace._apply_hysteresis("high") == "neutral"  # 第 1 点不切
        assert pace._apply_hysteresis("low") == "low"       # 降档单点即降
        assert pace._pending_tier is None                   # 候补清空
        assert pace._apply_hysteresis("high") == "low"      # 升档仅 1 点
        assert pace._apply_hysteresis("high") == "high"     # 连续 2 点切
        assert pace._apply_hysteresis("high") == "high"     # 稳定

    def test_upgrade_streak_reset_on_direction_change(self, tmp_path):
        pace = _pace(tmp_path)  # neutral → high 需连续 2
        pace._apply_hysteresis("high")
        pace._apply_hysteresis("neutral")  # 目标=当前：清候补
        assert pace._apply_hysteresis("high") == "neutral"  # 重计
        assert pace._apply_hysteresis("high") == "high"

    def test_evaluate_full_path_with_hysteresis(self, tmp_path):
        store = AffectStore(tmp_path / "affect.db")
        for _ in range(6):
            store.record_push(source="wake", now=BASE - HOUR)
        # 6/6 全回应：smoothed=(2+6)/(4+6)=0.8 → 目标 high；首评不切
        pace = _pace(tmp_path, store=store,
                     readend=lambda s, e: [{"ts": BASE - 30 * MIN,
                                            "text": "有意思"}] * 0 +
                    [{"ts": BASE - 30 * MIN, "text": f"回应{i}"}
                     for i in range(6)])
        result = pace.evaluate(now=BASE)
        assert result["target_tier"] == "high"
        assert result["tier"] == "neutral"  # 滞回：首点不切
        second = pace.evaluate(now=BASE + MIN)
        assert second["tier"] == "high"     # 连续 2 点切换
        assert second["multiplier"] == 3.0


# ── effective_cap（shadow/active 两态） ──────────────────────────

class TestEffectiveCap:
    def test_shadow_never_changes_behavior(self, tmp_path):
        pace = _pace(tmp_path, shadow=True)
        for base in (0, 1, 4, 30):
            assert pace.effective_cap(base, source="wake", now=BASE) == base
        # 影子模式行为逐位零变化（对照断言）：即便度量到 high 档
        store = AffectStore(tmp_path / "b.db")
        for _ in range(10):
            store.record_push(source="wake", now=BASE - HOUR)
        readend = lambda s, e: [{"ts": BASE - 30 * MIN, "text": "好"}] * 10
        shadowed = _pace(tmp_path / "b", shadow=True, store=store,
                         readend=readend)
        shadowed.evaluate(now=BASE)
        assert shadowed.current["tier"] == "neutral"  # 滞回首点未切
        shadowed.evaluate(now=BASE + MIN)
        assert shadowed.current["tier"] == "high"     # 全量计算照跑
        assert shadowed.effective_cap(30, source="wake",
                                      now=BASE + 2 * MIN) == 30  # 行为不变

    def test_active_applies_multiplier(self, tmp_path):
        store = AffectStore(tmp_path / "affect.db")
        for _ in range(10):
            store.record_push(source="wake", now=BASE - HOUR)
        readend = lambda s, e: [{"ts": BASE - 30 * MIN, "text": "好"}] * 10
        pace = _pace(tmp_path / "c", shadow=False, store=store,
                     readend=readend)
        pace.evaluate(now=BASE)          # 点 1
        assert pace.effective_cap(30, source="wake",
                                  now=BASE + MIN) == 90  # ceil(30×3.0)
        assert pace.effective_cap(4, source="wake",
                                  now=BASE + 2 * MIN) == 12

    def test_active_hard_suppressed_constant(self, tmp_path):
        store = AffectStore(tmp_path / "affect.db")
        store.record_push(source="wake", now=BASE - HOUR)
        readend = lambda s, e: [{"ts": BASE - 30 * MIN, "text": "别推了"}]
        pace = _pace(tmp_path / "d", shadow=False, store=store,
                     readend=readend)
        first = pace.evaluate(now=BASE)
        assert first["tier"] == "hard"  # 硬压单点即达（降档语义）
        assert pace.effective_cap(30, source="wake",
                                  now=BASE) == 6  # ceil(30×0.2)

    def test_affect_off_neutral(self, tmp_path):
        pace = _pace(tmp_path, affect_enabled=False)
        result = pace.evaluate(now=BASE)
        assert result["tier"] == "neutral"
        assert result["multiplier"] == 1.0
        assert pace.effective_cap(7, source="wake", now=BASE) == 7

    def test_zero_base_stays_zero(self, tmp_path):
        pace = _pace(tmp_path, shadow=False)
        assert pace.effective_cap(0, source="wake", now=BASE) == 0  # 不设上限语义不被乘数篡改


# ── 豁免面（乘数只作用插件日上限） ────────────────────────────────

class TestExemption:
    def test_global_governance_untouched(self, tmp_path):
        """乘数不进 governance：全局冷却/全局上限记账原样（豁免铁律
        ——scheduler/Alert/静音窗/全局冷却/全局上限零触）。"""
        gov = ProactiveGovernance(targets=["qqbot:c2c:o"],
                                  cooldown_seconds=3600,
                                  daily_cap=5, clock=lambda: BASE)
        store = AffectStore(tmp_path / "affect.db")
        for _ in range(10):
            store.record_push(source="wake", now=BASE - HOUR)
        readend = lambda s, e: [{"ts": BASE - 30 * MIN, "text": "好"}] * 10
        pace = _pace(tmp_path, shadow=False, store=store, readend=readend)
        pace.evaluate(now=BASE)
        pace.evaluate(now=BASE + MIN)  # high 档 multiplier=3.0
        assert pace.current["multiplier"] == 3.0
        # governance 对象无任何乘数入口：属性逐位原值
        assert gov.daily_cap == 5 and gov.cooldown_seconds == 3600
        gov.mark_pushed(BASE)
        assert gov.pushes_today(BASE) == 1  # 记账语义原样
        assert gov.cooldown_active(BASE + 60) is True

    def test_multiplier_bounded(self, tmp_path):
        store = AffectStore(tmp_path / "e.db")
        for _ in range(10):
            store.record_push(source="wake", now=BASE - HOUR)
        readend = lambda s, e: [{"ts": BASE - 30 * MIN, "text": "好"}] * 10
        pace = _pace(tmp_path / "f", shadow=False, store=store,
                     readend=readend)
        pace.evaluate(now=BASE)
        pace.evaluate(now=BASE + MIN)
        assert PACE_MIN <= pace.current["multiplier"] <= PACE_MAX


# ── 统一决策日志 ─────────────────────────────────────────────────

class TestDecisionLog:
    def test_row_complete_and_replayable(self, tmp_path):
        log = tmp_path / "affect.jsonl"
        pace = _pace(tmp_path, log_path=log)
        pace.evaluate(now=BASE)
        pace.log_decision(source="wake", gates={
            "quiet": False, "throttle": None, "pool": "insufficient",
            "concern": "miss", "reaction": None, "emotion_urge": 0.8,
            "pace_tier": pace.current["tier"],
            "multiplier": pace.current["multiplier"],
        }, outcome="pool_insufficient", now=BASE)
        rows = [json.loads(line) for line in
                log.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1
        row = rows[0]
        assert row["source"] == "wake"
        assert row["outcome"] == "pool_insufficient"
        gates = row["gates"]
        assert set(gates) == {"quiet", "throttle", "pool", "concern",
                              "reaction", "emotion_urge", "pace_tier",
                              "multiplier"}  # 全闸位在行=可推演
        assert gates["pool"] == "insufficient" and gates["concern"] == "miss"

    def test_bad_write_fail_open(self, tmp_path):
        pace = _pace(tmp_path, log_path=tmp_path / "no-such-dir"
                     / "sub" / "affect.jsonl")
        pace.evaluate(now=BASE)
        pace.log_decision(source="wake", gates={}, outcome="x",
                          now=BASE)  # 不可写路径（fail-open 不炸）
        # 目录会自动创建成功——再断言一个真坏行：log_path 是目录
        import os
        d = tmp_path / "dir-as-log"
        d.mkdir()
        pace2 = _pace(tmp_path / "g", log_path=d)
        pace2.log_decision(source="wake", gates={}, outcome="y",
                           now=BASE)  # 路径是目录 → 写失败仅 warning

    def test_affect_off_no_log(self, tmp_path):
        log = tmp_path / "affect.jsonl"
        pace = _pace(tmp_path, affect_enabled=False, log_path=log)
        pace.evaluate(now=BASE)
        pace.log_decision(source="wake", gates={"quiet": True},
                          outcome="quiet", now=BASE)
        assert not log.exists()  # 关态零日志零计算

    def test_shadow_logs_same_weight(self, tmp_path):
        log = tmp_path / "affect.jsonl"
        pace = _pace(tmp_path, shadow=True, log_path=log)
        pace.evaluate(now=BASE)
        pace.log_decision(source="exploration", gates={"quiet": False},
                          outcome="no_due", now=BASE)
        assert log.exists()  # 影子同权重落日志
        rows = [json.loads(line) for line in
                log.read_text(encoding="utf-8").splitlines()]
        assert rows[0]["source"] == "exploration"


# ── config pace_shadow ───────────────────────────────────────────

class TestConfigKey:
    def test_default(self):
        fields = Config.__dataclass_fields__
        assert fields["pace_shadow"].default is True

    def test_load_maps_key(self, tmp_path):
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({
            "provider": "qwen", "model": "m", "pace_shadow": False,
        }), encoding="utf-8")
        assert Config.load(cfg).pace_shadow is False

    def test_type_fail_loud(self):
        for bad in ("no", 1, None):
            with pytest.raises(ValueError) as ei:
                _validate({"pace_shadow": bad})
            assert "config.pace_shadow" in str(ei.value)

    def test_example_synced(self):
        example = json.loads(
            (REPO_ROOT / "config.example.json").read_text(encoding="utf-8"))
        assert example["pace_shadow"] is True
