"""night29-emotion-state：情绪事件源套件（全离线，时钟注入）。

覆盖：事件追加与 kind CHECK fail-loud、读时衰减合成数学（urge 半衰
期 24h / attachment 72h 精确断言）、维度独立、负 delta 合法（预留）、
空史零值、config affect_enabled 总闸（默认关/类型 fail-loud/example
同步）、wake 埋点两态（池到货+撞心事，affect_enabled 开态才记关态
零开销、埋点失败不挡评估）。
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.affect import (
    EMOTION_HALF_LIFE_HOURS,
    EMOTION_KINDS,
    INCREMENT_CONCERN_HIT_URGE,
    INCREMENT_POOL_ARRIVAL_URGE,
    AffectStore,
)
from agent.config import Config, _validate
from agent.concern import ConcernStack
from agent.eventmail import EventMailStore
from agent.plugins.base import PluginContext
from agent.plugins.builtin.wake_plugin import WakePlugin
from agent.proactive_governance import ProactiveGovernance
from agent.wake import WakeState

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET = "qqbot:c2c:owner"
BASE = time.mktime(time.strptime("2026-09-30 12:00:00", "%Y-%m-%d %H:%M:%S"))
OLD = BASE - 25 * 3600
HOUR = 3600.0

CLEAN_DRAFT = "我最近一直在想推荐算法。刚刷到一条相关的，跟我想的不太一样。"
GOOD_REACTION = ("<entry_reaction>\n"
                 "noticed: yes\n"
                 "noticed_why: 撞上心事\nstance: 有点怀疑\ndoubt: 没来源\n"
                 "memory_link: none\nrelated_memory_ids: \n"
                 "continue_thinking: yes\n"
                 "expression_motive: self_reaction\n</entry_reaction>")


class FakeProvider:
    """反应调用（entry_reaction 契约）与生成稿调用分流。"""
    streams_deltas = False

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   **kwargs):
        prompt = messages[-1]["content"]
        if "entry_reaction" in prompt:
            return SimpleNamespace(tool_calls=None, content=GOOD_REACTION)
        return SimpleNamespace(tool_calls=None, content=CLEAN_DRAFT)


class FakeBus:
    def __init__(self) -> None:
        self.inbound: list = []

    async def publish_inbound(self, msg) -> None:
        self.inbound.append(msg)

    def stop(self) -> None:
        pass


def _store(tmp_path) -> AffectStore:
    return AffectStore(tmp_path / "affect.db")


# ── 事件源（写只增 / 读时衰减合成） ──────────────────────────────

class TestEmotionEventSource:
    def test_record_appends_and_returns(self, tmp_path):
        store = _store(tmp_path)
        event = store.record_emotion("urge", 0.3, now=BASE)
        assert event["event_id"] > 0
        assert event["kind"] == "urge" and event["delta"] == 0.3

    def test_bad_kind_fails_loud(self, tmp_path):
        store = _store(tmp_path)
        with pytest.raises(ValueError, match="kind"):
            store.record_emotion("mood", 0.3, now=BASE)
        with pytest.raises(ValueError, match="kind"):
            store.current_emotion("mood", BASE)

    def test_urge_decay_exact_half_life(self, tmp_path):
        store = _store(tmp_path)
        store.record_emotion("urge", 0.3, now=BASE - 24 * HOUR)  # 恰衰减一半
        store.record_emotion("urge", 0.5, now=BASE)
        assert store.current_emotion("urge", BASE) == pytest.approx(
            0.3 * 0.5 + 0.5)
        assert EMOTION_HALF_LIFE_HOURS["urge"] == 24.0

    def test_attachment_decay_exact_half_life(self, tmp_path):
        store = _store(tmp_path)
        store.record_emotion("attachment", 0.4, now=BASE - 72 * HOUR)
        assert store.current_emotion("attachment", BASE) == \
            pytest.approx(0.2)  # 恰衰减一半
        assert EMOTION_HALF_LIFE_HOURS["attachment"] == 72.0

    def test_dimensions_independent(self, tmp_path):
        store = _store(tmp_path)
        store.record_emotion("urge", 1.0, now=BASE)
        assert store.current_emotion("attachment", BASE) == 0.0
        store.record_emotion("attachment", 0.4, now=BASE)
        assert store.current_emotion("urge", BASE) == pytest.approx(1.0)
        assert store.current_emotions(BASE) == {
            "urge": pytest.approx(1.0), "attachment": pytest.approx(0.4)}

    def test_negative_delta_allowed(self, tmp_path):
        store = _store(tmp_path)
        store.record_emotion("urge", 1.0, now=BASE)
        store.record_emotion("urge", -0.4, now=BASE)  # 预留主动回落
        assert store.current_emotion("urge", BASE) == pytest.approx(0.6)

    def test_empty_history_zero(self, tmp_path):
        store = _store(tmp_path)
        assert store.current_emotion("urge", BASE) == 0.0

    def test_kinds_and_constants_declared(self):
        assert EMOTION_KINDS == ("urge", "attachment")
        # 增量常数模块内声明（显式假设，NOTES 登记）
        assert INCREMENT_POOL_ARRIVAL_URGE == 0.3
        assert INCREMENT_CONCERN_HIT_URGE == 0.5
        from agent.affect import (
            INCREMENT_REPLY_ATTACHMENT,
            INCREMENT_REPLY_URGE,
            INCREMENT_USER_MESSAGE_ATTACHMENT,
        )
        assert INCREMENT_USER_MESSAGE_ATTACHMENT == 0.4
        assert INCREMENT_REPLY_URGE == 0.5
        assert INCREMENT_REPLY_ATTACHMENT == 0.5


# ── config affect_enabled 总闸 ───────────────────────────────────

class TestConfigKey:
    def test_default(self):
        fields = Config.__dataclass_fields__
        assert fields["affect_enabled"].default is False

    def test_load_maps_key(self, tmp_path):
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({
            "provider": "qwen", "model": "m", "affect_enabled": True,
        }), encoding="utf-8")
        assert Config.load(cfg).affect_enabled is True

    def test_type_fail_loud(self):
        for bad in ("yes", 1, None):
            with pytest.raises(ValueError) as ei:
                _validate({"affect_enabled": bad})
            assert "config.affect_enabled" in str(ei.value)

    def test_example_synced(self):
        example = json.loads(
            (REPO_ROOT / "config.example.json").read_text(encoding="utf-8"))
        assert example["affect_enabled"] is False


# ── wake 埋点（池到货 + 撞心事） ─────────────────────────────────

def _wake(tmp_path, *, affect_enabled=True, expression_v2_enabled=False,
          store=None):
    mail = EventMailStore(tmp_path / "eventmail.db")
    for i in range(3):
        mail.submit_content("weekly", f"b{i}",
                            [{"title": f"推荐算法的新文章{i}",
                              "url": f"https://e/{i}", "summary": "摘要"}],
                            now=OLD)
    state = WakeState(tmp_path / "wake.db")
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                              clock=lambda: BASE)
    plugin = WakePlugin(
        targets=[TARGET], governance=gov, wake_state=state, eventmail=mail,
        clock=lambda: BASE, daily_cap=0,
        expression_v2_enabled=expression_v2_enabled,
        concern_readend=lambda: ConcernStack(
            interests_readend=lambda: ["推荐算法"], half_life_hours=72.0),
        affect_store=store or _store(tmp_path / "affect.db"),
        affect_enabled=affect_enabled)
    plugin.initialize(PluginContext(
        bus=FakeBus(), provider=FakeProvider(), model="m", max_tokens=512))
    return plugin, state


class TestWakeInstrumentation:
    def test_pool_arrival_recorded_in_old_path(self, tmp_path):
        """影子态（v2 关 + affect 开）：旧路径池到货照记——影子期即对
        现状的全量观测。"""
        plugin, _state = _wake(tmp_path)
        store = plugin._affect_store
        assert asyncio.run(plugin.tick(BASE)) == 1  # 旧路径照常分享
        events = store._conn.execute(
            "SELECT kind, delta FROM emotion_events").fetchall()
        assert len(events) == 1
        assert events[0]["kind"] == "urge"
        assert events[0]["delta"] == pytest.approx(
            INCREMENT_POOL_ARRIVAL_URGE)

    def test_concern_hit_recorded_in_v2(self, tmp_path):
        plugin, _state = _wake(tmp_path, expression_v2_enabled=True)
        store = plugin._affect_store
        assert asyncio.run(plugin.tick(BASE)) == 1
        deltas = sorted(
            r["delta"] for r in store._conn.execute(
                "SELECT delta FROM emotion_events").fetchall())
        assert deltas == pytest.approx(sorted(
            [INCREMENT_POOL_ARRIVAL_URGE, INCREMENT_CONCERN_HIT_URGE]))

    def test_affect_off_zero_records(self, tmp_path):
        plugin, _state = _wake(tmp_path, affect_enabled=False)
        store = plugin._affect_store
        assert asyncio.run(plugin.tick(BASE)) == 1  # 行为照常
        rows = store._conn.execute(
            "SELECT COUNT(*) AS n FROM emotion_events").fetchone()
        assert rows["n"] == 0  # 关态零记录

    def test_instrumentation_failure_does_not_block(self, tmp_path):
        plugin, _state = _wake(tmp_path)

        def _boom(*a, **k):
            raise RuntimeError("db locked")
        plugin._affect_store.record_emotion = _boom
        assert asyncio.run(plugin.tick(BASE)) == 1  # 埋点失败不挡评估
