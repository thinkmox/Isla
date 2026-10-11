"""self-state 库套件（PLAN-subjectivity-state 数据层；全离线时钟注入）。

覆盖：表结构与索引、创建（字段校验 fail-loud/幂等去重=同一念头更新
而非无限重复/相似内容 Jaccard 归并/合并语义=stance 新值覆盖旧值保留
+能量累加+状态推进 noticed→simmering/fading→active）、读取（get/
list_active active 优先于 simmering 能量降序/list_states 过滤）、
admit_reaction（noticed→simmering、expressed→active、dropped 拒绝）、
mark_expressed（仅 active、last_expressed_at 落盘）、record_response
（回应加成+expressed→active、未回应能量减半、负信号 dropped）、
fade_expired（过期 dropped/久置 fading 能量减半/fading 久置
dropped/时间锚损坏跳过）、回应归因纯函数与 record_pending_responses
编排（幂等/ε 排除/负信号 dropped）、指标纯函数六率、损坏库 fail-loud。
"""
from __future__ import annotations

import sqlite3
import time
from datetime import datetime

import pytest

from agent.self_state import (
    ADMIT_ENERGY_DELTA,
    RELATION_STRENGTHS,
    STATUSES,
    SelfStateStore,
    attribute_state_response,
    compute_subjectivity_metrics,
    normalize_content,
)
from agent.self_state import record_pending_responses

BASE = time.mktime(time.strptime("2026-10-11 12:00:00",
                                 "%Y-%m-%d %H:%M:%S"))
HOUR = 3600.0


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).isoformat(timespec="seconds")


def _store(tmp_path) -> SelfStateStore:
    return SelfStateStore(tmp_path / "exploration.db")


# ── 表结构与创建 ─────────────────────────────────────────────────

class TestCreate:
    def test_schema_and_index_exist(self, tmp_path):
        store = _store(tmp_path)
        tables = {r[0] for r in store._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        assert "self_states" in tables
        indexes = {r[1] for r in store._conn.execute(
            "PRAGMA index_list(self_states)")}
        assert "idx_self_states_status" in indexes

    def test_create_defaults_noticed(self, tmp_path):
        store = _store(tmp_path)
        state = store.create_state(
            content="推荐算法的时长权重到底怎么算", origin="reflection",
            now=BASE)
        assert state["state_id"].startswith("state_")
        assert state["status"] == "noticed"  # 生命周期起点
        assert state["relation_strength"] == "none"
        assert state["energy"] == 0.0
        assert state["related_memory_ids"] == []
        assert state["first_seen_at"] == _iso(BASE)
        assert state["last_expressed_at"] is None

    @pytest.mark.parametrize("kwargs, match", [
        ({"content": "  ", "origin": "feed"}, "content"),
        ({"content": "x", "origin": "bogus"}, "origin"),
        ({"content": "x", "origin": "feed",
          "relation_strength": "maybe"}, "relation_strength"),
    ])
    def test_create_validation_fail_loud(self, tmp_path, kwargs, match):
        store = _store(tmp_path)
        with pytest.raises(ValueError, match=match):
            store.create_state(now=BASE, **kwargs)

    def test_duplicate_content_updates_not_duplicates(self, tmp_path):
        """必须覆盖⑥：同一状态会更新而不是无限重复。"""
        store = _store(tmp_path)
        first = store.create_state(
            content="推荐算法的时长权重到底怎么算", origin="reflection",
            stance="时长被低估", now=BASE)
        again = store.create_state(
            content="推荐算法的时长权重到底怎么算", origin="reflection",
            stance="越来越确信时长被低估", energy=0.1, now=BASE + HOUR)
        assert again["state_id"] == first["state_id"]
        assert again["dedup"] is True
        assert again["status"] == "simmering"  # noticed→simmering（重复即发酵）
        assert again["stance"] == "越来越确信时长被低估"  # 新值合并
        assert again["energy"] == pytest.approx(ADMIT_ENERGY_DELTA)
        assert len(store.list_states()) == 1  # 零重复行

    def test_similar_content_merged_by_jaccard(self, tmp_path):
        store = _store(tmp_path)
        first = store.create_state(
            content="论文实验结果为什么总对不上理论预期", origin="reflection",
            now=BASE)
        again = store.create_state(
            content="论文实验的结果为什么总对不上理论预期呢", origin="reflection",
            now=BASE + HOUR)
        assert again["dedup"] is True
        assert again["state_id"] == first["state_id"]

    def test_dropped_content_recreates_fresh(self, tmp_path):
        """dropped 终态不复活：同一念头被明确终止后再次出现=新语境新
        状态（去重域只覆盖非终态）。"""
        store = _store(tmp_path)
        first = store.create_state(content="一个旧念头", origin="feed",
                                   now=BASE)
        store.update_state(first["state_id"], status="simmering",
                           now=BASE)
        store.update_state(first["state_id"], status="dropped", now=BASE)
        again = store.create_state(content="一个旧念头", origin="feed",
                                   now=BASE + HOUR)
        assert again["dedup"] is False
        assert again["state_id"] != first["state_id"]
        assert again["status"] == "noticed"

    def test_fading_reactivates_on_repeat(self, tmp_path):
        """fading→active 重新激活（同念头再现）+ reactivated_at 留痕。"""
        store = _store(tmp_path)
        first = store.create_state(content="一个念头", origin="feed",
                                   now=BASE)
        store.update_state(first["state_id"], status="simmering", now=BASE)
        store.update_state(first["state_id"], status="active", now=BASE)
        store.update_state(first["state_id"], status="fading", now=BASE)
        again = store.create_state(content="一个念头", origin="feed",
                                   now=BASE + HOUR)
        assert again["dedup"] is True
        assert again["status"] == "active"
        assert again["metadata"].get("reactivated_at") == _iso(BASE + HOUR)


# ── 读取 ─────────────────────────────────────────────────────────

class TestRead:
    def test_list_active_active_before_simmering_energy_desc(self,
                                                             tmp_path):
        store = _store(tmp_path)
        sim = store.create_state(content="推荐算法的公平性问题",
                                 origin="feed", energy=0.9, now=BASE)
        store.update_state(sim["state_id"], status="simmering", now=BASE)
        act = store.create_state(content="论文实验对不上理论预期",
                                 origin="feed", energy=0.1, now=BASE)
        store.update_state(act["state_id"], status="simmering", now=BASE)
        store.update_state(act["state_id"], status="active", now=BASE)
        act2 = store.create_state(content="换模型还是先清洗数据",
                                  origin="feed", energy=0.5, now=BASE)
        store.update_state(act2["state_id"], status="simmering", now=BASE)
        store.update_state(act2["state_id"], status="active", now=BASE)
        listed = store.list_active(limit=3)
        # active 优先（energy 降序），simmering 殿后
        assert [s["state_id"] for s in listed] == [
            act2["state_id"], act["state_id"], sim["state_id"]]

    def test_list_active_excludes_terminal_and_expressed(self, tmp_path):
        store = _store(tmp_path)
        dropped = store.create_state(content="终态念头", origin="feed",
                                     now=BASE)
        store.update_state(dropped["state_id"], status="simmering",
                           now=BASE)
        store.update_state(dropped["state_id"], status="dropped",
                           now=BASE)
        fading = store.create_state(content="淡出念头", origin="feed",
                                    now=BASE)
        store.update_state(fading["state_id"], status="simmering",
                           now=BASE)
        store.update_state(fading["state_id"], status="fading", now=BASE)
        assert store.list_active(limit=10) == []

    def test_list_states_status_filter_and_validation(self, tmp_path):
        store = _store(tmp_path)
        store.create_state(content="A", origin="feed", now=BASE)
        with pytest.raises(ValueError, match="未知状态"):
            store.list_states(status="bogus")

    def test_corrupt_db_fails_loud(self, tmp_path):
        bad = tmp_path / "exploration.db"
        bad.write_bytes(b"not sqlite at all")
        with pytest.raises(sqlite3.DatabaseError):
            SelfStateStore(bad)


# ── admission / 表达 / 回应 ──────────────────────────────────────

class TestAdmitAndExpress:
    def test_admit_moves_noticed_to_simmering(self, tmp_path):
        store = _store(tmp_path)
        state = store.create_state(content="念头", origin="feed", now=BASE)
        out = store.admit_reaction(state["state_id"], stance="立场",
                                   unresolved_question="疑问",
                                   continue_thinking=True, now=BASE + HOUR)
        assert out["status"] == "simmering"
        assert out["stance"] == "立场"
        assert out["unresolved_question"] == "疑问"
        assert out["energy"] == pytest.approx(
            ADMIT_ENERGY_DELTA + 0.2)  # continue_thinking 加成

    def test_admit_reactivates_expressed(self, tmp_path):
        store = _store(tmp_path)
        state = store.create_state(content="念头", origin="feed", now=BASE)
        store.update_state(state["state_id"], status="simmering", now=BASE)
        store.update_state(state["state_id"], status="active", now=BASE)
        store.mark_expressed(state["state_id"], now=BASE)
        out = store.admit_reaction(state["state_id"], now=BASE + HOUR)
        assert out["status"] == "active"  # expressed→active 再激活

    def test_admit_on_dropped_rejected(self, tmp_path):
        store = _store(tmp_path)
        state = store.create_state(content="念头", origin="feed", now=BASE)
        store.update_state(state["state_id"], status="simmering", now=BASE)
        store.update_state(state["state_id"], status="dropped", now=BASE)
        with pytest.raises(ValueError, match="dropped"):
            store.admit_reaction(state["state_id"], now=BASE)

    def test_mark_expressed_requires_active(self, tmp_path):
        """发送失败不能标记已表达的库面语义：仅 active 可 expressed。"""
        store = _store(tmp_path)
        state = store.create_state(content="念头", origin="feed", now=BASE)
        with pytest.raises(ValueError, match="mark_expressed"):
            store.mark_expressed(state["state_id"], now=BASE)  # noticed
        store.update_state(state["state_id"], status="simmering", now=BASE)
        with pytest.raises(ValueError, match="mark_expressed"):
            store.mark_expressed(state["state_id"], now=BASE)  # simmering

    def test_mark_expressed_records_time(self, tmp_path):
        store = _store(tmp_path)
        state = store.create_state(content="念头", origin="feed", now=BASE)
        store.update_state(state["state_id"], status="simmering", now=BASE)
        store.update_state(state["state_id"], status="active", now=BASE)
        out = store.mark_expressed(state["state_id"], now=BASE + HOUR)
        assert out["status"] == "expressed"
        assert out["last_expressed_at"] == _iso(BASE + HOUR)

    def test_record_response_reinforces_and_reactivates(self, tmp_path):
        """用户回应 → state reinforcement + expressed→active。"""
        store = _store(tmp_path)
        state = store.create_state(content="念头", origin="feed", now=BASE)
        store.update_state(state["state_id"], status="simmering", now=BASE)
        store.update_state(state["state_id"], status="active", now=BASE)
        store.mark_expressed(state["state_id"], now=BASE)
        out = store.record_response(state["state_id"], responded=True,
                                    now=BASE + HOUR)
        assert out["status"] == "active"
        assert out["energy"] > 0
        assert out["metadata"]["response_recorded_at"]

    def test_record_response_no_reply_halves_energy(self, tmp_path):
        """未回应 → 表达冷却与状态衰减（能量减半；未回应≠拒绝不减状
        态——沉默是删失数据）。"""
        store = _store(tmp_path)
        state = store.create_state(content="念头", origin="feed",
                                   energy=0.8, now=BASE)
        store.update_state(state["state_id"], status="simmering", now=BASE)
        store.update_state(state["state_id"], status="active", now=BASE)
        out = store.record_response(state["state_id"], responded=False,
                                    now=BASE + HOUR)
        assert out["energy"] == pytest.approx(0.4)
        assert out["status"] == "active"

    def test_record_response_negative_drops_state(self, tmp_path):
        """明确拒绝 → 状态终止（dropped）；48h 全局硬压制归 affect
        .suppression，两层独立。"""
        store = _store(tmp_path)
        state = store.create_state(content="念头", origin="feed", now=BASE)
        store.update_state(state["state_id"], status="simmering", now=BASE)
        store.update_state(state["state_id"], status="active", now=BASE)
        store.mark_expressed(state["state_id"], now=BASE)
        out = store.record_response(state["state_id"], responded=True,
                                    negative=True, now=BASE + HOUR)
        assert out["status"] == "dropped"
        assert out["metadata"]["rejected_at"]
        with pytest.raises(ValueError, match="非法状态迁移"):
            store.update_state(state["state_id"], status="active",
                               now=BASE)  # 终态零出边


# ── 衰减与终止 ───────────────────────────────────────────────────

class TestFadeExpired:
    def _reach(self, store, state_id, *statuses, base=BASE):
        current = "noticed"
        for target in statuses:
            store.update_state(state_id, status=target, now=base)
            current = target

    def test_stale_noticed_fades_with_energy_halved(self, tmp_path):
        store = _store(tmp_path)
        state = store.create_state(content="念头", origin="feed",
                                   energy=1.0, now=BASE)
        transitions = store.fade_expired(now=BASE + 73 * HOUR,
                                         stale_hours=72)
        assert {"state_id": state["state_id"], "from": "noticed",
                "to": "fading", "why": "stale"} in transitions
        row = store.get_state(state["state_id"])
        assert row["status"] == "fading"
        assert row["energy"] == pytest.approx(0.5)

    def test_expires_at_drops_any_status(self, tmp_path):
        store = _store(tmp_path)
        state = store.create_state(content="限时念头", origin="feed",
                                   expires_at=_iso(BASE + HOUR),
                                   now=BASE)
        transitions = store.fade_expired(now=BASE + 2 * HOUR)
        assert transitions[0]["to"] == "dropped"
        assert transitions[0]["why"] == "expires_at"

    def test_fading_drops_after_drop_window(self, tmp_path):
        store = _store(tmp_path)
        state = store.create_state(content="念头", origin="feed", now=BASE)
        self._reach(store, state["state_id"], "simmering", "fading")
        transitions = store.fade_expired(now=BASE + 169 * HOUR,
                                         stale_hours=72, drop_hours=168)
        assert any(t["to"] == "dropped" and t["from"] == "fading"
                   for t in transitions)

    def test_recent_states_untouched(self, tmp_path):
        store = _store(tmp_path)
        store.create_state(content="新念头", origin="feed", now=BASE)
        assert store.fade_expired(now=BASE + HOUR) == []

    def test_corrupt_time_anchor_skipped(self, tmp_path):
        store = _store(tmp_path)
        state = store.create_state(content="念头", origin="feed", now=BASE)
        store._conn.execute(
            "UPDATE self_states SET last_updated_at='乱码' WHERE"
            " state_id=?", (state["state_id"],))
        store._conn.commit()
        assert store.fade_expired(now=BASE + 1000 * HOUR) == []


# ── 回应归因与编排 ───────────────────────────────────────────────

class TestResponseAttribution:
    def test_attribute_window_and_epsilon(self):
        events = [{"ts": BASE + 30, "text": "（注入回声）"},
                  {"ts": BASE + 10 * 60, "text": "这个有意思"}]
        verdict = attribute_state_response(
            events, BASE, window_hours=24)
        assert verdict["responded"] is True
        assert verdict["reply_text"] == "这个有意思"
        # 全部落在 ε 内 → 未回应
        verdict2 = attribute_state_response(
            [{"ts": BASE + 10, "text": "回声"}], BASE, window_hours=24)
        assert verdict2["responded"] is False

    def test_attribute_bad_anchor_conservative(self):
        verdict = attribute_state_response(
            [{"ts": BASE, "text": "x"}], None, window_hours=24)
        assert verdict["responded"] is False

    def test_record_pending_responses_end_to_end(self, tmp_path):
        """表达后用户回应记录编排：窗口内真实回应 → expressed→active
        +能量加成；幂等（已判定行不再处理）。"""
        store = _store(tmp_path)
        state = store.create_state(content="念头", origin="feed", now=BASE)
        store.update_state(state["state_id"], status="simmering", now=BASE)
        store.update_state(state["state_id"], status="active", now=BASE)
        store.mark_expressed(state["state_id"], now=BASE)
        n = record_pending_responses(
            store,
            lambda s, e: [{"ts": BASE + 5 * 60, "text": "有点意思"}],
            now=BASE + 10 * 60, window_hours=24)
        assert n == 1
        row = store.get_state(state["state_id"])
        assert row["status"] == "active"
        assert row["metadata"]["response_recorded_at"]
        # 幂等：第二轮零处理
        assert record_pending_responses(
            store, lambda s, e: [], now=BASE + 20 * 60, window_hours=24) == 0

    def test_record_pending_negative_signal_drops(self, tmp_path):
        """明确拒绝（「别推了」）→ dropped（状态层）——负信号词表归
        affect.hits_negative_signal。"""
        store = _store(tmp_path)
        state = store.create_state(content="念头", origin="feed", now=BASE)
        store.update_state(state["state_id"], status="simmering", now=BASE)
        store.update_state(state["state_id"], status="active", now=BASE)
        store.mark_expressed(state["state_id"], now=BASE)
        record_pending_responses(
            store,
            lambda s, e: [{"ts": BASE + 5 * 60, "text": "别推了，烦"}],
            now=BASE + 10 * 60, window_hours=24)
        assert store.get_state(state["state_id"])["status"] == "dropped"

    def test_readend_failure_fail_open(self, tmp_path):
        store = _store(tmp_path)
        state = store.create_state(content="念头", origin="feed", now=BASE)
        store.update_state(state["state_id"], status="simmering", now=BASE)
        store.update_state(state["state_id"], status="active", now=BASE)
        store.mark_expressed(state["state_id"], now=BASE)

        def _boom(start, end):
            raise RuntimeError("readend down")
        assert record_pending_responses(store, _boom, now=BASE + 60,
                                        window_hours=24) == 0
        assert store.get_state(state["state_id"])["status"] == "expressed"


# ── 指标（观测面：不把「记忆关联率越高」当目标） ─────────────────

class TestMetrics:
    def test_six_rates(self):
        reactions = [
            {"noticed": True, "memory_link": "weak",
             "related_memory_ids": ["m1"], "expression_motive": "curiosity"},
            {"noticed": True, "memory_link": "strong",
             "related_memory_ids": [], "expression_motive": "none"},
            {"noticed": False, "memory_link": "none",
             "related_memory_ids": [], "expression_motive": "none"},
        ]
        expressions = [
            {"used_memory_ids": ["m1"], "relation_strength": "weak"},
            {"used_memory_ids": [], "relation_strength": "none"},
        ]
        metrics = compute_subjectivity_metrics(
            reactions=reactions, expressions=expressions,
            rejected=["x"], states_created=4, reactivations=1)
        # forced：noticed 且 memory_link!=none 但无 IDs → 1/2
        assert metrics["forced_relation_rate"] == pytest.approx(0.5)
        assert metrics["memory_use_rate"] == pytest.approx(0.5)
        assert metrics["none_relation_share_rate"] == pytest.approx(0.5)
        # silent：motive=none / noticed=1 → 1/2
        assert metrics["silent_decision_rate"] == pytest.approx(0.5)
        # attempts=2 发出+1 拒 → 拒绝率 1/3
        assert metrics["template_violation_rate"] == pytest.approx(1 / 3)
        assert metrics["state_reactivation_rate"] == pytest.approx(0.25)

    def test_zero_denominators_safe(self):
        metrics = compute_subjectivity_metrics()
        assert set(metrics) == {
            "forced_relation_rate", "memory_use_rate",
            "none_relation_share_rate", "silent_decision_rate",
            "template_violation_rate", "state_reactivation_rate"}
        assert all(v == 0.0 for v in metrics.values())


# ── 枚举契约 ─────────────────────────────────────────────────────

class TestEnums:
    def test_contract_enums_match_plan(self):
        assert STATUSES == ("noticed", "simmering", "active", "expressed",
                            "fading", "dropped")
        assert RELATION_STRENGTHS == ("none", "weak", "strong")

    def test_normalize_content(self):
        assert normalize_content("  A  B ") == "a b"
