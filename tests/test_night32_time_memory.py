"""night32-time-memory：memory 注入时间升级（绝对+相对）+ compaction 日期纪律。

context_block 头部 now= 升级 %Y-%m-%d %H:%M；hit/事件卡 t= 三档
（<48h 带时刻+小时前 / <60 天 带天数 / 更老典型跨年带完整年）；span
行 min/max 各自格式化。全部离线（引擎外壳免 __init__，只测渲染面）。
"""
from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

from agent.compaction import _SUMMARY_PROMPT, build_summary_prompt
from agent.memory.engine import MemoryEngine, _format_event_time
from agent.memory.model import RecallHit


def _now() -> datetime:
    return datetime(2026, 10, 12, 15, 0, 0).astimezone()


# ── 三档格式化 ─────────────────────────────────────────────────────


def test_tier1_hours_with_time_of_day():
    ts = _now() - timedelta(hours=3)
    assert _format_event_time(ts, _now()) == "10-12 12:00（3小时前）"


def test_tier1_boundary_48h():
    inside = _now() - timedelta(hours=47, minutes=59)
    assert _format_event_time(inside, _now()).endswith("（47小时前）")
    boundary = _now() - timedelta(hours=48)  # 恰 48h → 第二档（无时刻）
    assert _format_event_time(boundary, _now()) == "10-10（2天前）"


def test_tier2_days_same_year():
    ts = _now() - timedelta(days=5)
    assert _format_event_time(ts, _now()) == "10-07（5天前）"


def test_tier2_boundary_60d_and_tier3_older():
    inside = _now() - timedelta(days=59, hours=23)
    assert _format_event_time(inside, _now()).endswith("（59天前）")
    older = _now() - timedelta(days=60)
    assert _format_event_time(older, _now()) == "2026-08-13（60天前）"
    oldest = _now() - timedelta(days=400)
    assert _format_event_time(oldest, _now()) == "2025-09-07（400天前）"


def test_cross_year_samples():
    # 60 天内跨年（12-20 → 01-05，16 天）：属「近」段按第二档（顺序判定）
    now = datetime(2026, 1, 5, 12, 0, 0).astimezone()
    ts = datetime(2025, 12, 20, 8, 0, 0).astimezone()
    assert _format_event_time(ts, now) == "12-20（16天前）"
    # 跨年且更老：完整年份
    ts_old = datetime(2025, 1, 5, 8, 0, 0).astimezone()
    assert _format_event_time(ts_old, now) == "2025-01-05（365天前）"


def test_naive_timestamp_and_future_clamp():
    now = _now()
    naive = datetime(2026, 10, 12, 9, 0, 0)  # 无时区（存量库样态）
    assert _format_event_time(naive, now) == "10-12 09:00（6小时前）"
    future = now + timedelta(hours=1)  # 时钟偏差：按 0 计不出现负数
    assert _format_event_time(future, now) == "10-12 16:00（0小时前）"


# ── context_block / hit 行 / 事件卡渲染面 ──────────────────────────


def _shell(event_card_enabled: bool = False) -> MemoryEngine:
    """免 __init__ 渲染外壳：context_block 渲染面只触 config 与格式化。"""
    engine = MemoryEngine.__new__(MemoryEngine)
    engine.config = SimpleNamespace(event_card_enabled=event_card_enabled)
    return engine


def _hit(node_id: int, started_at: str, direct: bool = True) -> RecallHit:
    return RecallHit(
        node_id=node_id, turn_id=f"t{node_id}",
        user_text="之前聊的事", assistant_text="好的",
        started_at=started_at, score=0.5, seed=0.5, direct=direct,
    )


def test_context_block_header_absolute_datetime():
    now = _now()
    block = MemoryEngine.context_block(
        _shell(), [_hit(1, (now - timedelta(hours=2)).isoformat())], now=now)
    assert block.startswith(f"# Memory now={now:%Y-%m-%d %H:%M}")


def test_hit_line_three_tier_relative():
    now = _now()
    hits = [
        _hit(1, (now - timedelta(hours=3)).isoformat()),
        _hit(2, (now - timedelta(days=5)).isoformat()),
        _hit(3, (now - timedelta(days=400)).isoformat()),
    ]
    block = MemoryEngine.context_block(_shell(), hits, now=now)
    assert "t=10-12 12:00（3小时前）" in block
    assert "t=10-07（5天前）" in block
    assert "t=2025-09-07（400天前）" in block


def test_event_card_span_min_max_each_formatted():
    now = _now()
    turns = {
        1: SimpleNamespace(
            node_id=1, user_text="第一件事", assistant_text="嗯",
            started_at=(now - timedelta(days=2)).isoformat()),
        2: SimpleNamespace(
            node_id=2, user_text="第二件事", assistant_text="好",
            started_at=(now - timedelta(hours=3)).isoformat()),
    }
    lines = MemoryEngine._format_card_lines(
        _shell(), 7, [1, 2], turns, now)
    assert lines[0].startswith("- 事件卡#7（2 条 · ")
    # span 行：min（2 天前档）~max（3 小时前档）各自格式化
    assert "10-10（2天前）~10-12 12:00（3小时前）" in lines[0]
    assert "t=10-10（2天前） [mem:1]" in lines[1]
    assert "t=10-12 12:00（3小时前） [mem:2]" in lines[2]


# ── compaction 摘要日期纪律 ────────────────────────────────────────


def test_summary_prompt_keeps_time_info_discipline():
    assert "保留事件的时间信息" in _SUMMARY_PROMPT
    assert "[今天]/[距上条消息]" in _SUMMARY_PROMPT
    # 既有四节标题纪律不动
    assert "## 待办与未决" in _SUMMARY_PROMPT


def test_built_summary_prompt_carries_discipline():
    prompt = build_summary_prompt(
        [{"role": "user", "content": "今晚去睡"},
         {"role": "assistant", "content": "好"}])
    assert "保留事件的时间信息" in prompt
