"""self-state 衰减接线套件（PLAN-subjectivity-audit-fix P1；全离线时钟注入）。

覆盖：wake tick 每周期恰一次 fade_expired（必须⑪）、状态按 stale/drop
窗口迁移（必须⑫）、expires_at 到期直接 dropped、迁移留痕表达 jsonl、
状态库关闭零操作、数据库异常 fail-open 不挡评估、重复 tick 幂等、
config 两键默认与校验、fading/expressed/dropped 不进注意源读端。
"""
from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime

import pytest

from agent.config import Config, _INT_KEYS
from agent.eventmail import EventMailStore
from agent.plugins.base import PluginContext
from agent.plugins.builtin.wake_plugin import WakePlugin
from agent.proactive_governance import ProactiveGovernance
from agent.self_state import SelfStateStore
from agent.wake import WakeState
from agent.concern import ConcernStack

TARGET = "qqbot:c2c:owner"
BASE = time.mktime(time.strptime("2026-10-11 12:00:00",
                                 "%Y-%m-%d %H:%M:%S"))
HOUR = 3600.0


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).isoformat(timespec="seconds")


def _wake(tmp_path, *, store=None, provider=None, stale=72, drop=168):
    """v2 开态 wake 插件（池恒空——衰减接线在周期起点，与池无关）。"""
    mail = EventMailStore(tmp_path / "eventmail.db")
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                              clock=lambda: BASE)
    plugin = WakePlugin(
        targets=[TARGET], governance=gov, wake_state=WakeState(
            tmp_path / "wake.db"),
        eventmail=mail, clock=lambda: BASE, daily_cap=0,
        expression_v2_enabled=True,
        concern_readend=lambda: ConcernStack(
            interests_readend=lambda: ["推荐算法"], half_life_hours=72.0),
        self_state_store=store, natural_expression_enabled=True,
        self_state_stale_hours=stale, self_state_drop_hours=drop,
        expression_log_path=tmp_path / "expr.jsonl")
    plugin.initialize(PluginContext(
        bus=type("B", (), {"publish_inbound": staticmethod(asyncio.sleep(0)),
                           "stop": staticmethod(lambda: None)})(),
        provider=provider, model="fake-model", max_tokens=512))
    return plugin


class _NopProvider:
    streams_deltas = False

    async def chat(self, **kwargs):  # pragma: no cover - 池空不触达
        raise AssertionError("池空不应触达 provider")


def _seed(store, *, content="念头", age_hours=0.0, status=None,
          energy=1.0, now=BASE, expires_at=None):
    """按白名单逐步迁移到目标状态（noticed→simmering→active→fading）。"""
    state = store.create_state(content=content, origin="feed",
                               energy=energy, expires_at=expires_at,
                               now=now - age_hours * HOUR)
    if status:
        path = {"simmering": ["simmering"],
                "active": ["simmering", "active"],
                "fading": ["simmering", "active", "fading"],
                "expressed": ["simmering", "active", "expressed"],
                "dropped": ["simmering", "dropped"]}
        for target in path.get(status, []):
            store.update_state(state["state_id"], status=target,
                               now=now - age_hours * HOUR)
    return state


class TestFadeWiring:
    def test_tick_invokes_fade_stale_to_fading(self, tmp_path):
        """必须⑪⑫：wake tick 调用 fade_expired——active 久置超 stale
        window（默认 72h）→ fading + 能量减半；jsonl 留痕。"""
        store = SelfStateStore(tmp_path / "exploration.db")
        state = _seed(store, content="久置的念头", age_hours=73.0,
                      status="active", energy=1.0)
        plugin = _wake(tmp_path, store=store, provider=_NopProvider())
        assert asyncio.run(plugin.tick(BASE)) == 0  # 池空，衰减照跑
        row = store.get_state(state["state_id"])
        assert row["status"] == "fading"
        assert row["energy"] == pytest.approx(0.5)
        rows = [json.loads(line) for line in (tmp_path / "expr.jsonl")
                .read_text(encoding="utf-8").splitlines()]
        fades = [r for r in rows if r.get("type") == "state_fade"]
        assert len(fades) == 1
        assert fades[0]["from"] == "active" and fades[0]["to"] == "fading"

    def test_expires_at_drops_directly(self, tmp_path):
        store = SelfStateStore(tmp_path / "exploration.db")
        state = _seed(store, content="限时念头", age_hours=2.0,
                      status="simmering",
                      expires_at=_iso(BASE - HOUR))
        plugin = _wake(tmp_path, store=store, provider=_NopProvider())
        asyncio.run(plugin.tick(BASE))
        assert store.get_state(state["state_id"])["status"] == "dropped"

    def test_fading_drops_after_drop_window(self, tmp_path):
        store = SelfStateStore(tmp_path / "exploration.db")
        state = _seed(store, content="淡出尽头", age_hours=169.0,
                      status="fading", energy=0.5)
        plugin = _wake(tmp_path, store=store, provider=_NopProvider())
        asyncio.run(plugin.tick(BASE))
        assert store.get_state(state["state_id"])["status"] == "dropped"

    def test_recent_states_untouched(self, tmp_path):
        store = SelfStateStore(tmp_path / "exploration.db")
        state = _seed(store, content="新鲜念头", age_hours=1.0,
                      status="simmering")
        plugin = _wake(tmp_path, store=store, provider=_NopProvider())
        asyncio.run(plugin.tick(BASE))
        assert store.get_state(state["state_id"])["status"] == "simmering"

    def test_custom_windows_via_config_params(self, tmp_path):
        """stale/drop 窗口经构造参注入（config 键在 main 接线）。"""
        store = SelfStateStore(tmp_path / "exploration.db")
        state = _seed(store, content="窗口可调", age_hours=5.0,
                      status="active")
        plugin = _wake(tmp_path, store=store, provider=_NopProvider(),
                       stale=4, drop=48)
        asyncio.run(plugin.tick(BASE))
        assert store.get_state(state["state_id"])["status"] == "fading"

    def test_tick_idempotent_no_double_transition(self, tmp_path):
        """重复 tick 幂等：fading 刚迁移后 last_updated 已刷新，下一
        周期零再迁移。"""
        store = SelfStateStore(tmp_path / "exploration.db")
        state = _seed(store, content="幂等念头", age_hours=73.0,
                      status="active")
        plugin = _wake(tmp_path, store=store, provider=_NopProvider())
        asyncio.run(plugin.tick(BASE))
        assert store.get_state(state["state_id"])["status"] == "fading"
        asyncio.run(plugin.tick(BASE + 60))
        assert store.get_state(state["state_id"])["status"] == "fading"

    def test_store_absent_zero_op(self, tmp_path):
        """状态库关闭时零操作：tick 照常完成。"""
        plugin = _wake(tmp_path, store=None, provider=_NopProvider())
        assert asyncio.run(plugin.tick(BASE)) == 0  # 不抛异常即零操作

    def test_broken_store_fail_open(self, tmp_path, caplog):
        """数据库异常 fail-open：衰减失败记 warning，不挡评估。"""
        store = SelfStateStore(tmp_path / "exploration.db")
        store.close()  # 连接已关：fade_expired 必抛

        class _Broken:
            def fade_expired(self, **kwargs):
                raise RuntimeError("database is closed")

        plugin = _wake(tmp_path, store=store, provider=_NopProvider())
        with caplog.at_level("WARNING",
                             logger="agent.plugins.builtin.wake_plugin"):
            assert asyncio.run(plugin.tick(BASE)) == 0
        assert any("状态衰减失败" in r.message for r in caplog.records)


class TestDecayConfigAndReadend:
    def test_config_keys_defaults_and_validation(self):
        """两键默认 72/168 且属正整数校验域。"""
        assert Config.self_state_stale_hours == 72
        assert Config.self_state_drop_hours == 168
        assert "self_state_stale_hours" in _INT_KEYS
        assert "self_state_drop_hours" in _INT_KEYS

    def test_fading_not_in_attention_readends(self, tmp_path):
        """ConcernStack 供源不返回 fading/expressed/dropped（衰减后
        念头退出注意源；fading 重激活须先经 update 迁回 active）。"""
        store = SelfStateStore(tmp_path / "exploration.db")
        fading = _seed(store, content="淡出的念头", age_hours=73.0,
                       status="active")
        expressible = _seed(store, content="活跃的念头", age_hours=1.0,
                            status="simmering")
        asyncio.run(_wake(tmp_path, store=store,
                          provider=_NopProvider()).tick(BASE))
        listed = [s["state_id"] for s in store.list_active(limit=10)]
        assert fading["state_id"] not in listed
        assert expressible["state_id"] in listed
