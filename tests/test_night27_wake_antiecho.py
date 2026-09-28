"""night27-wake-antiecho 离线测试：反回音配额（每 N 次分享 1 条随机
刷低兴趣匹配"意外发现"）/ 非配额次逐位照旧 / 无 feed 条目回退不耗
计数 / 非 feed 源按常规 / every=0 关态逐位同旧 / config 键默认与
0/负校验 / main 装配透传。

兴趣三档打分（0.8/0.3/0.5）、池阈值、24h 滞留、每日上限、全局冷却
语义零变化的回归锚散布在各用例（同账本断言）。
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import main as main_module
from agent.config import Config
from agent.eventmail import EventMailStore
from agent.plugins.builtin.wake_plugin import (
    FEED_SOURCE_PREFIX,
    WakePlugin,
    _is_feed_mode,
)
from agent.proactive_governance import ProactiveGovernance
from agent.wake import WakeState
from bus.events import InboundMessage

TARGET = "qqbot:c2c:owner"


def _local_epoch(spec: str) -> float:
    return time.mktime(time.strptime(spec, "%Y-%m-%d %H:%M:%S"))


BASE = _local_epoch("2026-09-28 12:00:00")
OLD = BASE - 25 * 3600  # 滞留已满 24h 的入箱时刻


class FakeBus:
    def __init__(self) -> None:
        self.inbound: list = []

    async def publish_inbound(self, msg) -> None:
        self.inbound.append(msg)


class _Ctx(SimpleNamespace):
    pass


def _ctx(bus) -> _Ctx:
    return _Ctx(bus=bus)


def _mail(tmp_path):
    return EventMailStore(tmp_path / "eventmail.db")


def _feed_item(mail, source: str, title: str, offset: int,
               now=OLD) -> None:
    """单条入箱（25h 龄，滞留合格；created_at 秒级递增保序）。"""
    mail.submit_content(source, f"b-{source}-{offset}",
                        [{"title": title,
                          "url": f"https://example.com/{offset}",
                          "summary": f"{title}的摘要"}],
                        now=now + offset)


def _plugin(tmp_path, mail, *, every=3, keywords=("观星",), cap=0):
    state = WakeState(tmp_path / "wake.db")
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                              clock=lambda: BASE)
    plugin = WakePlugin(targets=[TARGET], governance=gov,
                        wake_state=state, eventmail=mail,
                        clock=lambda: BASE, daily_cap=cap,
                        quiet_hours="", keywords=list(keywords),
                        serendipity_every=every)
    plugin.initialize(_ctx(FakeBus()))
    return plugin


def _shared_titles(plugin) -> list:
    return [msg.content for msg in plugin._ctx.bus.inbound]


# ── 反回音选品 ───────────────────────────────────────────────────

class TestSerendipitySelection:
    def test_quota_tick_picks_lowest_interest_feed_item(self, tmp_path):
        """第 N 次分享（every=3）：意外发现=随机刷里兴趣最低者，而非
        全池 top-1（高兴趣命中条目）。"""
        mail = _mail(tmp_path)
        _feed_item(mail, "w1", "观星甲", 0)            # 0.8
        _feed_item(mail, "w2", "观星乙", 1)            # 0.8
        _feed_item(mail, FEED_SOURCE_PREFIX, "随机刷丙", 2)   # 0.3
        _feed_item(mail, FEED_SOURCE_PREFIX, "随机刷丁", 3)   # 0.3
        _feed_item(mail, "w3", "观星戊", 4)            # 0.8
        plugin = _plugin(tmp_path, mail, every=3)
        # tick1（seq0 非配额）：top-1=同分 latest=命中戊
        assert asyncio.run(plugin.tick(BASE)) == 1
        assert "观星戊" in _shared_titles(plugin)[-1]
        # tick2（seq1 非配额）：剩 命中甲/乙+两随机刷 → top-1=命中乙
        assert asyncio.run(plugin.tick(BASE)) == 1
        assert "观星乙" in _shared_titles(plugin)[-1]
        # tick3（seq2 配额）：意外发现=随机刷丙（0.3 最低，tie 取先）
        assert asyncio.run(plugin.tick(BASE)) == 1
        last = _shared_titles(plugin)[-1]
        assert "随机刷丙" in last
        assert "观星甲" not in last  # 不是 top-1
        assert plugin._share_seq == 3

    def test_non_quota_ticks_behave_as_before(self, tmp_path):
        """非配额次逐位照旧：rank top-1（同分取晚创建）。"""
        mail = _mail(tmp_path)
        _feed_item(mail, "w1", "观星甲", 0)
        _feed_item(mail, "w2", "观星乙", 1)
        _feed_item(mail, FEED_SOURCE_PREFIX, "随机刷丙", 2)
        plugin = _plugin(tmp_path, mail, every=3)
        assert asyncio.run(plugin.tick(BASE)) == 1
        assert "观星乙" in _shared_titles(plugin)[-1]  # top-1
        assert plugin._share_seq == 1

    def test_no_feed_items_fallback_without_consuming_quota(
            self, tmp_path):
        """配额位上无随机刷条目 → 回退常规 top-1 且配额计数不推进
        （名额顺延，直到池里出现 feed 条目）。"""
        mail = _mail(tmp_path)
        for i in range(4):
            _feed_item(mail, f"w{i}", f"观星{i}", i)
        plugin = _plugin(tmp_path, mail, every=2)
        assert asyncio.run(plugin.tick(BASE)) == 1   # seq0 非配额
        assert plugin._share_seq == 1
        assert asyncio.run(plugin.tick(BASE)) == 1   # seq1 配额位
        # 回退分享：计数不消耗
        assert plugin._share_seq == 1
        assert asyncio.run(plugin.tick(BASE)) == 1   # 仍配额位
        assert plugin._share_seq == 1
        # 池里出现 feed 条目 → 名额兑现：低分随机刷条目被选中
        _feed_item(mail, FEED_SOURCE_PREFIX, "随机刷迟到", 10)
        assert asyncio.run(plugin.tick(BASE)) == 1
        assert "随机刷迟到" in _shared_titles(plugin)[-1]
        assert plugin._share_seq == 2

    def test_non_feed_sources_treated_regular(self, tmp_path):
        """mode 缺失/非 feed 源（知乎热榜/搜索/常规源）不作意外发现
        候选——every=1 时每次都是配额位，仍走 top-1。"""
        mail = _mail(tmp_path)
        _feed_item(mail, "feeds:zhihu_hot", "观星热榜", 0)  # 0.8 = top-1
        _feed_item(mail, "weekly", "常规乙", 1)            # 0.3
        _feed_item(mail, "weekly", "常规丙", 2)            # 0.3
        _feed_item(mail, "weekly", "常规丁", 3)            # 0.3
        _feed_item(mail, "weekly", "常规戊", 4)            # 0.3
        plugin = _plugin(tmp_path, mail, every=1)
        assert asyncio.run(plugin.tick(BASE)) == 1
        last = _shared_titles(plugin)[-1]
        assert "观星热榜" in last  # top-1（0.8 唯一最高）
        assert plugin._share_seq == 0  # 名额空放不推进
        assert _is_feed_mode("feeds:xhs_feed") is True
        assert _is_feed_mode("feeds:xhs_search") is False
        assert _is_feed_mode("weekly") is False
        assert _is_feed_mode(None) is False

    def test_every_zero_off_switch_bitwise_old_behavior(self, tmp_path):
        """every=0 关态：选品逐位同旧（全部 top-1），序列号照常推进。"""
        mail = _mail(tmp_path)
        _feed_item(mail, "w1", "观星甲", 0)
        _feed_item(mail, "w2", "观星乙", 1)
        _feed_item(mail, "w3", "观星丙", 2)
        _feed_item(mail, FEED_SOURCE_PREFIX, "随机刷丁", 3)
        plugin = _plugin(tmp_path, mail, every=0)
        for i, expected in enumerate(("观星丙", "观星乙", "观星甲")):
            assert asyncio.run(plugin.tick(BASE)) == 1
            assert expected in _shared_titles(plugin)[-1]
            assert plugin._share_seq == i + 1

    def test_serendipity_shares_same_ledger(self, tmp_path):
        """意外发现分享同账本：每日上限计数与全局冷却照常记账。"""
        mail = _mail(tmp_path)
        _feed_item(mail, "w1", "观星甲", 0)
        _feed_item(mail, FEED_SOURCE_PREFIX, "随机刷乙", 1)
        plugin = _plugin(tmp_path, mail, every=1, cap=5)
        assert asyncio.run(plugin.tick(BASE)) == 1  # 配额位：feed 候选
        assert "随机刷乙" in _shared_titles(plugin)[-1]
        today = "2026-09-28"
        assert plugin._push_counts.get(today) == 1  # 同一每日上限账本
        assert plugin.governance.pushes_today(BASE) == 1  # 全局冷却记账

    def test_negative_every_treated_as_off(self, tmp_path):
        mail = _mail(tmp_path)
        _feed_item(mail, "w1", "观星甲", 0)
        _feed_item(mail, FEED_SOURCE_PREFIX, "随机刷乙", 1)
        plugin = _plugin(tmp_path, mail, every=-2)
        assert plugin._serendipity_every == 0
        assert asyncio.run(plugin.tick(BASE)) == 1
        assert "观星甲" in _shared_titles(plugin)[-1]  # top-1 同旧


# ── config 键 ────────────────────────────────────────────────────

class TestConfigKey:
    def _load(self, tmp_path, payload: dict) -> Config:
        path = tmp_path / "config.json"
        path.write_text(json.dumps(
            dict({"provider": "qwen", "model": "m", "api_key": "k"},
                 **payload), ensure_ascii=False), encoding="utf-8")
        return Config.load(path)

    def test_default_three(self, tmp_path):
        assert self._load(tmp_path, {}).wake_serendipity_every == 3

    def test_zero_and_negative_valid(self, tmp_path):
        # 0/负合法（校验特例同 wake_daily_cap）
        assert self._load(tmp_path, {
            "wake_serendipity_every": 0}).wake_serendipity_every == 0
        assert self._load(tmp_path, {
            "wake_serendipity_every": -1}).wake_serendipity_every == -1

    def test_non_int_fails_loud(self, tmp_path):
        with pytest.raises(ValueError, match="wake_serendipity_every"):
            self._load(tmp_path, {"wake_serendipity_every": "3"})

    def test_example_template_synced(self):
        example = Path(__file__).resolve().parents[1] / \
            "config.example.json"
        data = json.loads(example.read_text(encoding="utf-8"))
        assert data["wake_serendipity_every"] == 3


# ── main 装配透传 ────────────────────────────────────────────────

class TestAssembly:
    def _build(self, tmp_path, monkeypatch, payload: dict):
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps(dict({
            "provider": "qwen", "model": "qwen-max", "api_key": "k",
            "db_path": str(tmp_path / "isla.db"),
            "schedule_targets": [TARGET],
            "schedule_db_path": str(tmp_path / "schedules.db"),
            "wake_enabled": True,
        }, **payload), ensure_ascii=False), encoding="utf-8")
        monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
        return main_module.build_agent(str(cfg))

    def test_passthrough_configured(self, tmp_path, monkeypatch):
        loop, bus = self._build(tmp_path, monkeypatch,
                                {"wake_serendipity_every": 7})
        wake = [p for p in loop._plugins.plugins if p.name == "wake"][0]
        assert wake._serendipity_every == 7
        loop.stop()
        bus.stop()

    def test_passthrough_default_three(self, tmp_path, monkeypatch):
        loop, bus = self._build(tmp_path, monkeypatch, {})
        wake = [p for p in loop._plugins.plugins if p.name == "wake"][0]
        assert wake._serendipity_every == 3
        loop.stop()
        bus.stop()

    def test_passthrough_zero(self, tmp_path, monkeypatch):
        loop, bus = self._build(tmp_path, monkeypatch,
                                {"wake_serendipity_every": 0})
        wake = [p for p in loop._plugins.plugins if p.name == "wake"][0]
        assert wake._serendipity_every == 0
        loop.stop()
        bus.stop()
