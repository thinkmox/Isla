"""self-state 库套件（PLAN-subjectivity-state 数据层；全离线时钟注入）。

覆盖：表结构与索引、创建（字段校验 fail-loud/幂等去重=同一念头更新
而非无限重复/相似内容 Jaccard 归并/合并语义=stance 新值覆盖旧值保留
+能量累加+状态推进 noticed→simmering/fading→active）、读取（get/
list_active active 优先于 simmering 能量降序/list_states 过滤）、
admit_reaction（noticed→simmering、expressed→active、dropped 拒绝）、
mark_expressed（仅 active、last_expressed_at 落盘、回应判定锚同清）、
record_response（回应加成+expressed→active、未回应能量减半、负信号
dropped、三字段回应判定 metadata）、fade_expired（过期 dropped/久置
fading 能量减半/fading 久置 dropped/时间锚损坏跳过）、回应归因纯函
数与 record_pending_responses 编排（幂等/ε 排除/负信号 dropped/窗
口语义=PLAN-subjectivity-final-loop，窗口内沉默零写入）、指标纯函数
六率、损坏库 fail-loud。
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
    compute_subjectivity_delivery_metrics,
    compute_subjectivity_metrics,
    normalize_content,
    revisit_shadow_decision,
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
        """用户回应 → state reinforcement + expressed→active。P1 三字
        段 metadata：response_status=responded + observed_at=回复时刻。"""
        store = _store(tmp_path)
        state = store.create_state(content="念头", origin="feed", now=BASE)
        store.update_state(state["state_id"], status="simmering", now=BASE)
        store.update_state(state["state_id"], status="active", now=BASE)
        store.mark_expressed(state["state_id"], now=BASE)
        out = store.record_response(state["state_id"], responded=True,
                                    observed_at=BASE + 5 * 60,
                                    now=BASE + HOUR)
        assert out["status"] == "active"
        assert out["energy"] > 0
        assert out["metadata"]["response_recorded_at"]
        assert out["metadata"]["response_status"] == "responded"
        assert out["metadata"]["response_observed_at"] == \
            _iso(BASE + 5 * 60)

    def test_record_response_no_reply_halves_energy(self, tmp_path):
        """未回应 → 表达冷却与状态衰减（能量减半；未回应≠拒绝不减状
        态——沉默是删失数据）。response_status=unresponded。"""
        store = _store(tmp_path)
        state = store.create_state(content="念头", origin="feed",
                                   energy=0.8, now=BASE)
        store.update_state(state["state_id"], status="simmering", now=BASE)
        store.update_state(state["state_id"], status="active", now=BASE)
        out = store.record_response(state["state_id"], responded=False,
                                    now=BASE + HOUR)
        assert out["energy"] == pytest.approx(0.4)
        assert out["status"] == "active"
        assert out["metadata"]["response_status"] == "unresponded"
        assert "response_observed_at" not in out["metadata"]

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
        assert out["metadata"]["response_status"] == "negative"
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

    def test_expressed_fades_at_stale_boundary_and_then_drops(self, tmp_path):
        store = _store(tmp_path)
        state = store.create_state(content="发过的念头", origin="feed",
                                   energy=1.0, now=BASE)
        sid = state["state_id"]
        self._reach(store, sid, "simmering", "active")
        shared_at = BASE + HOUR
        store.mark_expressed(sid, now=shared_at)
        faded_at = shared_at + 72 * HOUR

        assert store.fade_expired(now=faded_at - 1) == []
        assert store.fade_expired(now=faded_at) == [
            {"state_id": sid, "from": "expressed", "to": "fading", "why": "stale"},
        ]
        row = store.get_state(sid)
        assert row["energy"] == pytest.approx(0.5)
        assert row["last_expressed_at"] == _iso(shared_at)
        assert store.fade_expired(now=faded_at + 168 * HOUR - 1) == []
        assert store.fade_expired(now=faded_at + 168 * HOUR) == [
            {"state_id": sid, "from": "fading", "to": "dropped", "why": "stale"},
        ]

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


# ── 去重优先级（P2：收紧过宽去重） ───────────────────────────────

class TestDedupPriority:
    def test_same_source_ref_merges_across_content(self, tmp_path):
        """锚 1：相同 source_ref（同条目/同意图）= 同一念头，内容表述
        变了也合并。"""
        store = _store(tmp_path)
        first = store.create_state(content="这事太荒唐了", origin="feed",
                                   source_ref="mail_a", now=BASE)
        again = store.create_state(content="这件事越想越离谱",
                                   origin="feed", source_ref="mail_a",
                                   now=BASE + HOUR)
        assert again["dedup"] is True
        assert again["state_id"] == first["state_id"]

    def test_generic_stance_different_source_no_merge(self, tmp_path):
        """必须⑬：不同 source_ref 的泛化 stance 不错误合并——两条不同
        新闻都让人觉得「这事很荒唐」是两个事件两个状态。"""
        store = _store(tmp_path)
        a = store.create_state(content="这事很荒唐", origin="feed",
                               source_ref="mail_a", now=BASE)
        b = store.create_state(content="这事真荒唐", origin="feed",
                               source_ref="mail_b", now=BASE + HOUR)
        assert a["state_id"] != b["state_id"]
        assert b["dedup"] is False
        assert len(store.list_states()) == 2

    def test_same_unresolved_question_merges(self, tmp_path):
        """锚 3：相同 unresolved_question（同未决问题）跨来源合并。"""
        store = _store(tmp_path)
        a = store.create_state(content="事件 A 的说法", origin="feed",
                               source_ref="mail_a",
                               unresolved_question="样本量到底多大",
                               now=BASE)
        b = store.create_state(content="事件 B 的报道", origin="feed",
                               source_ref="mail_b",
                               unresolved_question="样本量到底多大",
                               now=BASE + HOUR)
        assert b["dedup"] is True
        assert b["state_id"] == a["state_id"]

    def test_cross_origin_never_merges(self, tmp_path):
        """不同 origin 默认不跨源合并（同文同锚也不合）。"""
        store = _store(tmp_path)
        feed = store.create_state(content="推荐算法的公平性问题",
                                  origin="feed", source_ref="mail_a",
                                  now=BASE)
        refl = store.create_state(content="推荐算法的公平性问题",
                                  origin="reflection", now=BASE + HOUR)
        assert refl["dedup"] is False
        assert refl["state_id"] != feed["state_id"]

    def test_similarity_fallback_only_when_anchor_free(self, tmp_path):
        """锚 4 兜底：只有 source_ref 与 unresolved_question 双缺时才
        允许相似归并，且只匹无锚行；有锚行绝不相似并入。"""
        store = _store(tmp_path)
        anchored = store.create_state(content="论文实验结果总对不上理论",
                                      origin="reflection",
                                      source_ref="intent_1", now=BASE)
        loose = store.create_state(
            content="论文实验的结果为什么总对不上理论预期呢",
            origin="reflection", now=BASE + HOUR)
        # 新行不并入有锚行（相似度不跨锚）
        assert loose["state_id"] != anchored["state_id"]
        again = store.create_state(
            content="论文实验的结果为什么总对不上理论预期呢",
            origin="reflection", now=BASE + 2 * HOUR)
        # 无锚域内相似归并照常
        assert again["dedup"] is True
        assert again["state_id"] == loose["state_id"]

    def test_generic_short_content_needs_exact_match(self, tmp_path):
        """泛化短句：精确同文恒为同一念头；仅相似（非同文）不归并。"""
        store = _store(tmp_path)
        first = store.create_state(content="这事很荒唐", origin="feed",
                                   now=BASE)
        exact = store.create_state(content="这事很荒唐", origin="feed",
                                   now=BASE + HOUR)
        assert exact["dedup"] is True
        assert exact["state_id"] == first["state_id"]
        other = store.create_state(content="这事真荒唐", origin="feed",
                                   now=BASE + 2 * HOUR)
        assert other["dedup"] is False
        assert other["state_id"] != first["state_id"]


# ── 主动重访候选（P2 shadow） ────────────────────────────────────

class TestRevisitCandidates:
    def test_never_expressed_first_then_responded_then_unresponded(
            self, tmp_path):
        """优先级分层：从未表达 > 表达获回应 > 表达未回应（未回应降
        低表达优先级）；同档能量降序。"""
        store = _store(tmp_path)
        fresh = store.create_state(content="没说过的念头", origin="feed",
                                   energy=0.4, now=BASE)
        store.update_state(fresh["state_id"], status="simmering", now=BASE)
        responded = store.create_state(content="说过的念头", origin="feed",
                                       energy=1.5, now=BASE)
        for s in ("simmering", "active"):
            store.update_state(responded["state_id"], status=s, now=BASE)
        store.mark_expressed(responded["state_id"], now=BASE - 48 * HOUR)
        store.record_response(responded["state_id"], responded=True,
                              now=BASE - 24 * HOUR)
        silent = store.create_state(content="没人理的念头", origin="feed",
                                    energy=1.8, now=BASE)
        for s in ("simmering", "active"):
            store.update_state(silent["state_id"], status=s, now=BASE)
        store.mark_expressed(silent["state_id"], now=BASE - 48 * HOUR)
        store.record_response(silent["state_id"], responded=False,
                              now=BASE - 24 * HOUR)
        listed = store.list_revisit_candidates(now=BASE)
        assert [s["state_id"] for s in listed[:3]] == [
            fresh["state_id"], responded["state_id"], silent["state_id"]]

    def test_expression_cooldown_excludes_recent(self, tmp_path):
        """表达冷却：表达后 N 小时内不进候选。"""
        store = _store(tmp_path)
        recent = store.create_state(content="刚说过的", origin="feed",
                                    energy=2.0, now=BASE)
        for s in ("simmering", "active"):
            store.update_state(recent["state_id"], status=s, now=BASE)
        store.mark_expressed(recent["state_id"], now=BASE - HOUR)
        fresh = store.create_state(content="没说过的", origin="feed",
                                   energy=0.1, now=BASE)
        store.update_state(fresh["state_id"], status="simmering", now=BASE)
        listed = store.list_revisit_candidates(now=BASE)
        assert [s["state_id"] for s in listed] == [fresh["state_id"]]

    def test_shadow_decision_pure_function(self):
        assert revisit_shadow_decision(None)["would_express"] is False
        assert revisit_shadow_decision({"state_id": "s", "energy": 0.4})[
            "would_express"] is False
        ready = revisit_shadow_decision({"state_id": "s", "energy": 0.9})
        assert ready["would_express"] is True
        assert ready["state_id"] == "s"


# ── 投递指标（P1 新增六率） ──────────────────────────────────────

class TestDeliveryMetrics:
    def test_six_new_rates(self):
        metrics = compute_subjectivity_delivery_metrics(
            reactions_total=4, reactions_without_concern=1,
            deliveries_queued=8, deliveries_delivered=6,
            deliveries_failed=1, states_created=10, state_fades=2,
            state_duplicate_merges=3, expressions=5, template_fallbacks=1)
        assert metrics["reaction_without_concern_rate"] == \
            pytest.approx(0.25)
        assert metrics["queued_to_delivered_rate"] == pytest.approx(0.75)
        assert metrics["expression_delivery_failure_rate"] == \
            pytest.approx(0.125)
        assert metrics["state_fade_rate"] == pytest.approx(0.2)
        assert metrics["state_duplicate_merge_rate"] == \
            pytest.approx(0.3)
        assert metrics["template_fallback_rate"] == pytest.approx(0.2)

    def test_zero_denominators_safe(self):
        metrics = compute_subjectivity_delivery_metrics()
        assert set(metrics) == {
            "reaction_without_concern_rate", "queued_to_delivered_rate",
            "expression_delivery_failure_rate", "state_fade_rate",
            "state_duplicate_merge_rate", "template_fallback_rate"}
        assert all(v == 0.0 for v in metrics.values())


# ── 枚举契约 ─────────────────────────────────────────────────────

class TestEnums:
    def test_contract_enums_match_plan(self):
        assert STATUSES == ("noticed", "simmering", "active", "expressed",
                            "fading", "dropped")
        assert RELATION_STRENGTHS == ("none", "weak", "strong")

    def test_normalize_content(self):
        assert normalize_content("  A  B ") == "a b"
