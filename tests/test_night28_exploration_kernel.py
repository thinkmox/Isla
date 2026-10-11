"""night28-exploration-kernel：探索数据层套件（全离线，时钟注入）。

覆盖：意图状态机合法/非法迁移（fail-loud）、幂等（同 origin+归一化
question 活跃窗口内不重复建；超窗/终态后可重建）、失败恢复（重启后
searching/reviewing 状态原样保留可继续——恢复=状态不丢非自动重置）、
六方法全走查（create_intent/claim_next_intent/record_evidence/
complete_reflection/record_share_decision/list_persona_candidates）、
config 6 键（默认值/类型错 fail-loud/0 与负值语义/example 同步）。
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest

from agent.config import Config
from agent.exploration import (
    ACTIVE_WINDOW_HOURS,
    ExplorationStore,
    normalize_question,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

BASE = time.mktime(time.strptime("2026-09-29 12:00:00", "%Y-%m-%d %H:%M:%S"))
HOUR = 3600.0


def _store(tmp_path) -> ExplorationStore:
    return ExplorationStore(tmp_path / "exploration.db")


def _intent(store: ExplorationStore, *, question="小红书的推荐算法如何影响创作者",
            track="independent", origin="self_reflection", now=BASE):
    return store.create_intent(
        track=track, origin=origin, question=question,
        why_now="连续两次对话都绕到了这个话题",
        now=now)


# ── 意图创建与字段校验 ───────────────────────────────────────────

class TestCreateIntent:
    def test_create_returns_proposed_with_defaults(self, tmp_path):
        store = _store(tmp_path)
        result = _intent(store)
        assert result["status"] == "proposed"
        assert result["dedup"] is False
        intent = store.get_intent(result["intent_id"])
        assert intent["track"] == "independent"
        assert intent["origin"] == "self_reflection"
        assert intent["status"] == "proposed"
        assert intent["related_memory_ids"] == []
        assert intent["share_decision"] is None
        assert intent["last_reviewed_at"] is None

    def test_empty_question_rejected(self, tmp_path):
        store = _store(tmp_path)
        with pytest.raises(ValueError, match="question"):
            store.create_intent(track="relationship", origin="conversation",
                                question="   ", why_now="因为用户问了",
                                now=BASE)

    def test_empty_why_now_rejected(self, tmp_path):
        store = _store(tmp_path)
        with pytest.raises(ValueError, match="why_now"):
            store.create_intent(track="relationship", origin="conversation",
                                question="一个问题", why_now="", now=BASE)

    def test_bad_track_rejected(self, tmp_path):
        store = _store(tmp_path)
        with pytest.raises(ValueError, match="track"):
            store.create_intent(track="random", origin="conversation",
                                question="一个问题", why_now="x", now=BASE)

    def test_bad_origin_rejected(self, tmp_path):
        store = _store(tmp_path)
        with pytest.raises(ValueError, match="origin"):
            store.create_intent(track="relationship", origin="twitter",
                                question="一个问题", why_now="x", now=BASE)

    def test_related_memory_ids_persisted(self, tmp_path):
        store = _store(tmp_path)
        result = store.create_intent(
            track="relationship", origin="conversation",
            question="用户的论文进度如何", why_now="用户提到卡了三天",
            related_memory_ids=["m1", "m2"], importance=0.8,
            uncertainty=0.6, now=BASE)
        intent = store.get_intent(result["intent_id"])
        assert intent["related_memory_ids"] == ["m1", "m2"]
        assert intent["importance"] == 0.8
        assert intent["uncertainty"] == 0.6


# ── 幂等（活跃窗口） ─────────────────────────────────────────────

class TestIdempotency:
    def test_duplicate_proposal_within_window_dedups(self, tmp_path):
        store = _store(tmp_path)
        first = _intent(store, now=BASE)
        second = _intent(store, now=BASE + 2 * HOUR)
        assert second["dedup"] is True
        assert second["intent_id"] == first["intent_id"]
        assert len(store.list_intents()) == 1

    def test_normalization_makes_same_question_dedup(self, tmp_path):
        store = _store(tmp_path)
        first = _intent(store, question="小红书  推荐算法 如何影响 创作者",
                        now=BASE)
        second = _intent(store, question="小红书 推荐算法 如何影响 创作者",
                         now=BASE + HOUR)
        assert second["dedup"] is True
        assert second["intent_id"] == first["intent_id"]

    def test_different_origin_same_question_not_dedup(self, tmp_path):
        store = _store(tmp_path)
        first = _intent(store, origin="conversation", now=BASE)
        second = _intent(store, origin="self_reflection", now=BASE + HOUR)
        assert second["dedup"] is False
        assert second["intent_id"] != first["intent_id"]

    def test_window_expiry_allows_new_intent(self, tmp_path):
        store = _store(tmp_path)
        first = _intent(store, now=BASE)
        second = _intent(store, now=BASE + (ACTIVE_WINDOW_HOURS + 1) * HOUR)
        assert second["dedup"] is False
        assert second["intent_id"] != first["intent_id"]
        assert len(store.list_intents()) == 2

    def test_abandoned_intent_allows_reproposal(self, tmp_path):
        store = _store(tmp_path)
        first = _intent(store, now=BASE)
        store.set_intent_status(first["intent_id"], "abandoned", now=BASE)
        second = _intent(store, now=BASE + HOUR)
        assert second["dedup"] is False
        assert second["intent_id"] != first["intent_id"]

    def test_completed_intent_allows_reproposal(self, tmp_path):
        store = _store(tmp_path)
        first = _intent(store, now=BASE)
        store.set_intent_status(first["intent_id"], "approved", now=BASE)
        store.set_intent_status(first["intent_id"], "searching", now=BASE)
        store.set_intent_status(first["intent_id"], "reviewing", now=BASE)
        store.complete_reflection(
            first["intent_id"], initial_belief="原本以为算法偏重图文",
            next_action="remember_fact", now=BASE)
        second = _intent(store, now=BASE + HOUR)
        assert second["dedup"] is False

    def test_normalize_question_contract(self):
        assert normalize_question("  A  B  ") == "a b"
        assert normalize_question("问题") == "问题"


# ── 状态机 ───────────────────────────────────────────────────────

class TestStateMachine:
    def test_happy_path_proposed_to_completed(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        store.set_intent_status(intent_id, "approved", now=BASE)
        store.set_intent_status(intent_id, "searching", now=BASE)
        store.set_intent_status(intent_id, "reviewing", now=BASE)
        result = store.complete_reflection(
            intent_id, initial_belief="原本以为 X", next_action="remember_fact",
            now=BASE)
        assert result["intent_status"] == "completed"
        assert store.get_intent(intent_id)["status"] == "completed"

    def test_searching_failure_returns_to_approved(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        store.set_intent_status(intent_id, "approved", now=BASE)
        store.set_intent_status(intent_id, "searching", now=BASE)
        back = store.set_intent_status(intent_id, "approved", now=BASE)
        assert back["status"] == "approved"

    def test_defer_and_resume(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        store.set_intent_status(intent_id, "deferred", now=BASE)
        assert store.get_intent(intent_id)["status"] == "deferred"
        store.set_intent_status(intent_id, "approved", now=BASE)
        assert store.get_intent(intent_id)["status"] == "approved"

    def test_proposed_keep_observing_is_noop_transition(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        same = store.set_intent_status(intent_id, "proposed", now=BASE)
        assert same["status"] == "proposed"

    @pytest.mark.parametrize("from_status,to_status", [
        ("proposed", "completed"),
        ("proposed", "searching"),
        ("proposed", "reviewing"),
        ("approved", "completed"),
        ("approved", "proposed"),
        ("searching", "completed"),
        ("searching", "deferred"),
        ("reviewing", "approved"),
        ("reviewing", "searching"),
        ("deferred", "searching"),
        ("deferred", "reviewing"),
        ("completed", "proposed"),
        ("completed", "approved"),
        ("abandoned", "approved"),
        ("abandoned", "proposed"),
    ])
    def test_illegal_transitions_fail_loud(self, tmp_path, from_status,
                                           to_status):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        # 经合法路径推进到 from_status（completed/abandoned 终态经
        # reviewing/abandoned 各自到达）
        path = {
            "proposed": [],
            "approved": ["approved"],
            "searching": ["approved", "searching"],
            "reviewing": ["approved", "searching", "reviewing"],
            "deferred": ["deferred"],
            "completed": ["approved", "searching", "reviewing"],
            "abandoned": ["abandoned"],
        }[from_status]
        for status in path:
            store.set_intent_status(intent_id, status, now=BASE)
        if from_status == "completed":
            store.complete_reflection(
                intent_id, initial_belief="原本以为 X",
                next_action="remember_fact", now=BASE)
        with pytest.raises(ValueError, match="非法状态迁移"):
            store.set_intent_status(intent_id, to_status, now=BASE)

    def test_unknown_status_rejected(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        with pytest.raises(ValueError, match="未知意图状态"):
            store.set_intent_status(intent_id, "deleted", now=BASE)

    def test_missing_intent_rejected(self, tmp_path):
        store = _store(tmp_path)
        with pytest.raises(ValueError, match="意图不存在"):
            store.set_intent_status("intent_nope", "approved", now=BASE)

    def test_transition_touches_last_reviewed_at(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        later = BASE + 3 * HOUR
        store.set_intent_status(intent_id, "approved", now=later)
        intent = store.get_intent(intent_id)
        assert intent["last_reviewed_at"] is not None
        assert intent["last_reviewed_at"] >= "2026-09-29T15:00:00"


# ── 认领（claim_next_intent） ────────────────────────────────────

class TestClaimNextIntent:
    def test_claim_empty_returns_none(self, tmp_path):
        store = _store(tmp_path)
        assert store.claim_next_intent(now=BASE) is None

    def test_claim_moves_approved_to_searching(self, tmp_path):
        store = _store(tmp_path)
        first = _intent(store, question="问题一", now=BASE)
        second = _intent(store, question="问题二", origin="conversation",
                         now=BASE + HOUR)
        store.set_intent_status(first["intent_id"], "approved", now=BASE)
        store.set_intent_status(second["intent_id"], "approved", now=BASE)
        claimed = store.claim_next_intent(now=BASE)
        assert claimed["intent_id"] == first["intent_id"]
        assert claimed["status"] == "searching"
        # 队列里剩下一条 approved（first 已 searching）
        remaining = store.list_intents(status="approved")
        assert [i["intent_id"] for i in remaining] == [second["intent_id"]]

    def test_claim_skips_proposed_and_terminal(self, tmp_path):
        store = _store(tmp_path)
        proposed = _intent(store, question="仅提案", now=BASE)
        gone = _intent(store, question="已放弃", origin="conversation",
                       now=BASE)
        store.set_intent_status(gone["intent_id"], "abandoned", now=BASE)
        assert store.claim_next_intent(now=BASE) is None
        assert store.get_intent(proposed["intent_id"])["status"] == \
            "proposed"


# ── 证据 ─────────────────────────────────────────────────────────

class TestEvidence:
    def test_record_evidence_in_searching_state(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        store.set_intent_status(intent_id, "approved", now=BASE)
        store.claim_next_intent(now=BASE)
        result = store.record_evidence(
            intent_id, source_id="feeds:zhihu_search",
            title="一篇讲推荐算法的文章", url="https://example.com/a",
            excerpt="文章说……", source_kind="external", reliability=0.7,
            now=BASE)
        assert result["ok"] is True
        evidence = store.list_evidence(intent_id)
        assert len(evidence) == 1
        assert evidence[0]["source_kind"] == "external"
        assert evidence[0]["observed_at"] is not None

    def test_record_evidence_requires_searching(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        with pytest.raises(ValueError, match="searching"):
            store.record_evidence(intent_id, source_id="feeds:zhihu_search",
                                  title="标题", now=BASE)

    def test_record_evidence_bad_source_kind(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        store.set_intent_status(intent_id, "approved", now=BASE)
        store.claim_next_intent(now=BASE)
        with pytest.raises(ValueError, match="source_kind"):
            store.record_evidence(intent_id, source_id="s", title="t",
                                  source_kind="vibes", now=BASE)

    def test_evidence_title_and_source_required(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        store.set_intent_status(intent_id, "approved", now=BASE)
        store.claim_next_intent(now=BASE)
        with pytest.raises(ValueError, match="title"):
            store.record_evidence(intent_id, source_id="s", title=" ",
                                  now=BASE)
        with pytest.raises(ValueError, match="source_id"):
            store.record_evidence(intent_id, source_id=" ", title="t",
                                  now=BASE)

    def test_missing_intent_evidence_rejected(self, tmp_path):
        store = _store(tmp_path)
        with pytest.raises(ValueError, match="意图不存在"):
            store.record_evidence("intent_nope", source_id="s", title="t",
                                  now=BASE)


# ── 复盘 ─────────────────────────────────────────────────────────

def _to_reviewing(store: ExplorationStore, intent_id: str) -> None:
    store.set_intent_status(intent_id, "approved", now=BASE)
    store.claim_next_intent(now=BASE)
    store.set_intent_status(intent_id, "reviewing", now=BASE)


class TestReflection:
    def test_complete_reflection_persists_and_transitions(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        _to_reviewing(store, intent_id)
        result = store.complete_reflection(
            intent_id, initial_belief="原本以为推荐只看互动量",
            new_evidence="两篇文章都提到时长权重更高",
            belief_change="判断改变：时长权重可能更高",
            remaining_uncertainty="具体权重比例未知",
            next_action="continue_or_observe",
            memory_candidate={"fact": "推荐算法重视观看时长",
                              "source_kind": "external",
                              "url": "https://example.com/a"},
            share_suggestion={"share": False, "reason": "证据还不足"},
            now=BASE)
        assert result["intent_status"] == "deferred"
        reflection = store.get_reflection(intent_id)
        assert reflection["initial_belief"] == "原本以为推荐只看互动量"
        assert reflection["belief_change"].startswith("判断改变")
        assert reflection["memory_candidate"]["source_kind"] == "external"
        assert reflection["share_suggestion"]["share"] is False

    @pytest.mark.parametrize("next_action,expected_status", [
        ("continue_or_observe", "deferred"),
        ("wait_user_feedback", "deferred"),
        ("remember_fact", "completed"),
        ("abandon", "abandoned"),
    ])
    def test_next_action_status_mapping(self, tmp_path, next_action,
                                        expected_status):
        store = _store(tmp_path)
        intent_id = _intent(store, question=f"问题-{next_action}")["intent_id"]
        _to_reviewing(store, intent_id)
        result = store.complete_reflection(
            intent_id, initial_belief="初始判断", next_action=next_action,
            now=BASE)
        assert result["intent_status"] == expected_status
        assert store.get_intent(intent_id)["status"] == expected_status

    def test_reflection_requires_reviewing(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        with pytest.raises(ValueError, match="reviewing"):
            store.complete_reflection(intent_id, initial_belief="x",
                                      next_action="remember_fact", now=BASE)

    def test_reflection_bad_next_action(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        _to_reviewing(store, intent_id)
        with pytest.raises(ValueError, match="next_action"):
            store.complete_reflection(intent_id, initial_belief="x",
                                      next_action="keep_scroll", now=BASE)

    def test_reflection_empty_initial_belief_rejected(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        _to_reviewing(store, intent_id)
        with pytest.raises(ValueError, match="initial_belief"):
            store.complete_reflection(intent_id, initial_belief="",
                                      next_action="abandon", now=BASE)


# ── 分享决策 ─────────────────────────────────────────────────────

class TestShareDecision:
    def test_record_share_decision_persists_and_backfills_intent(
            self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        result = store.record_share_decision(
            intent_id, share=True, audience="user", timeliness="now",
            reason="证据够了且与用户项目相关", opening="从之前聊到的算法说起",
            confidence="medium", now=BASE)
        assert result["share"] is True
        decisions = store.list_share_decisions(intent_id)
        assert len(decisions) == 1
        assert decisions[0]["audience"] == "user"
        assert decisions[0]["confidence"] == "medium"
        intent = store.get_intent(intent_id)
        # 增列审计键随行（motivation/relation_strength 默认 none）
        assert json.loads(intent["share_decision"]) == {
            "share": True, "audience": "user", "confidence": "medium",
            "motivation": "none", "relation_strength": "none"}

    def test_background_record_share_false(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        store.record_share_decision(intent_id, share=False,
                                    audience="internal", timeliness="later",
                                    reason="证据不足", confidence="low",
                                    now=BASE)
        decisions = store.list_share_decisions()
        assert decisions[0]["share"] == 0
        assert decisions[0]["audience"] == "internal"

    def test_share_decision_field_validation(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent(store)["intent_id"]
        with pytest.raises(ValueError, match="share"):
            store.record_share_decision(intent_id, share="yes",
                                        audience="user", timeliness="now",
                                        confidence="high", now=BASE)
        with pytest.raises(ValueError, match="audience"):
            store.record_share_decision(intent_id, share=True,
                                        audience="world", timeliness="now",
                                        confidence="high", now=BASE)
        with pytest.raises(ValueError, match="timeliness"):
            store.record_share_decision(intent_id, share=True,
                                        audience="user", timeliness="someday",
                                        confidence="high", now=BASE)
        with pytest.raises(ValueError, match="confidence"):
            store.record_share_decision(intent_id, share=True,
                                        audience="user", timeliness="now",
                                        confidence="certain", now=BASE)
        with pytest.raises(ValueError, match="意图不存在"):
            store.record_share_decision("intent_nope", share=False,
                                        audience="internal",
                                        timeliness="later",
                                        confidence="low", now=BASE)


# ── 人格候选（本步空表走查） ─────────────────────────────────────

class TestPersonaCandidatesListing:
    def test_empty_listing(self, tmp_path):
        store = _store(tmp_path)
        assert store.list_persona_candidates() == []
        assert store.list_persona_candidates(status="proposed") == []

    def test_unknown_status_rejected(self, tmp_path):
        store = _store(tmp_path)
        with pytest.raises(ValueError, match="未知候选状态"):
            store.list_persona_candidates(status="promoted")


# ── 失败恢复（重启后状态保留可继续） ─────────────────────────────

class TestRecovery:
    def test_searching_state_survives_restart(self, tmp_path):
        path = tmp_path / "exploration.db"
        store = ExplorationStore(path)
        intent_id = _intent(store)["intent_id"]
        store.set_intent_status(intent_id, "approved", now=BASE)
        store.claim_next_intent(now=BASE)
        store.close()
        # 重启：新实例同路径
        reopened = ExplorationStore(path)
        intent = reopened.get_intent(intent_id)
        assert intent["status"] == "searching"  # 原样保留，非自动重置
        # 可继续：证据落库 + 进复盘
        reopened.record_evidence(intent_id, source_id="feeds:zhihu_search",
                                 title="续传的证据", now=BASE)
        reopened.set_intent_status(intent_id, "reviewing", now=BASE)
        reopened.complete_reflection(intent_id, initial_belief="x",
                                     next_action="remember_fact", now=BASE)
        assert reopened.get_intent(intent_id)["status"] == "completed"

    def test_reviewing_state_survives_restart(self, tmp_path):
        path = tmp_path / "exploration.db"
        store = ExplorationStore(path)
        intent_id = _intent(store)["intent_id"]
        _to_reviewing(store, intent_id)
        store.close()
        reopened = ExplorationStore(path)
        assert reopened.get_intent(intent_id)["status"] == "reviewing"
        # 复盘可在重启后完成
        reopened.complete_reflection(intent_id, initial_belief="重启前判断",
                                     next_action="wait_user_feedback",
                                     now=BASE)
        assert reopened.get_intent(intent_id)["status"] == "deferred"

    def test_corrupt_db_fails_loud(self, tmp_path):
        path = tmp_path / "exploration.db"
        path.write_bytes(b"not a sqlite file")
        with pytest.raises(sqlite3.DatabaseError):
            ExplorationStore(path)


# ── config 6 键 ──────────────────────────────────────────────────

class TestConfigKeys:
    def test_defaults(self):
        config = Config(provider="qwen", model="m", api_key="k",
                        system_prompt="s")
        assert config.exploration_enabled is False
        assert config.exploration_db_path == "data/exploration.db"
        assert config.exploration_daily_cap == 2
        assert config.exploration_share_mode == "active"
        assert config.exploration_independent_interest_enabled is True
        assert config.exploration_min_evidence == 2
        assert config.exploration_search_min_interval_minutes == 30

    def test_load_maps_values(self, tmp_path):
        cfg_file = tmp_path / "config.json"
        cfg_file.write_text(json.dumps({
            "provider": "qwen", "model": "m", "api_key": "k",
            "exploration_enabled": True,
            "exploration_db_path": "data/x.db",
            "exploration_daily_cap": 5,
            "exploration_share_mode": "passive",
            "exploration_independent_interest_enabled": False,
            "exploration_min_evidence": 3,
            "exploration_search_min_interval_minutes": 45,
        }, ensure_ascii=False), encoding="utf-8")
        config = Config.load(cfg_file)
        assert config.exploration_enabled is True
        assert config.exploration_db_path == "data/x.db"
        assert config.exploration_daily_cap == 5
        assert config.exploration_share_mode == "passive"
        assert config.exploration_independent_interest_enabled is False
        assert config.exploration_min_evidence == 3
        assert config.exploration_search_min_interval_minutes == 45

    def _load_raw(self, tmp_path, extra) -> None:
        cfg_file = tmp_path / "config.json"
        data = {"provider": "qwen", "model": "m", "api_key": "k"}
        data.update(extra)
        cfg_file.write_text(json.dumps(data, ensure_ascii=False),
                            encoding="utf-8")
        Config.load(cfg_file)

    def test_type_errors_fail_loud(self, tmp_path):
        with pytest.raises(ValueError, match="exploration_enabled"):
            self._load_raw(tmp_path, {"exploration_enabled": "yes"})
        with pytest.raises(ValueError, match="exploration_db_path"):
            self._load_raw(tmp_path, {"exploration_db_path": 123})
        with pytest.raises(ValueError, match="exploration_daily_cap"):
            self._load_raw(tmp_path, {"exploration_daily_cap": "2"})
        with pytest.raises(ValueError, match="exploration_min_evidence"):
            self._load_raw(tmp_path, {"exploration_min_evidence": True})
        with pytest.raises(ValueError,
                           match="exploration_independent_interest_enabled"):
            self._load_raw(
                tmp_path, {"exploration_independent_interest_enabled": 1})
        with pytest.raises(ValueError, match="exploration_share_mode"):
            self._load_raw(tmp_path, {"exploration_share_mode": ["active"]})
        with pytest.raises(ValueError,
                           match="exploration_search_min_interval_minutes"):
            self._load_raw(
                tmp_path, {"exploration_search_min_interval_minutes": "30"})

    def test_daily_cap_zero_means_unlimited_min_evidence_rejects_zero(
            self, tmp_path):
        # daily_cap 0/负 = 不设上限（wake_daily_cap 先例，合法）
        self._load_raw(tmp_path, {"exploration_daily_cap": 0})
        self._load_raw(tmp_path, {"exploration_daily_cap": -1})
        # min_evidence 0/负 = 关证据门槛，违背候选产出最低证据语义，拒绝
        with pytest.raises(ValueError, match="exploration_min_evidence"):
            self._load_raw(tmp_path, {"exploration_min_evidence": 0})
        with pytest.raises(ValueError, match="exploration_min_evidence"):
            self._load_raw(tmp_path, {"exploration_min_evidence": -2})
        # 搜索节流 0/负 = 不限速（合法，特例同 wake_daily_cap）
        self._load_raw(
            tmp_path, {"exploration_search_min_interval_minutes": 0})
        self._load_raw(
            tmp_path, {"exploration_search_min_interval_minutes": -5})

    def test_example_json_in_sync_with_config(self):
        example = json.loads(
            (REPO_ROOT / "config.example.json").read_text(encoding="utf-8"))
        config = Config.load(REPO_ROOT / "config.example.json")
        for key, default in (
            ("exploration_enabled", False),
            ("exploration_db_path", "data/exploration.db"),
            ("exploration_daily_cap", 2),
            ("exploration_share_mode", "active"),
            ("exploration_independent_interest_enabled", True),
            ("exploration_min_evidence", 2),
            ("exploration_search_min_interval_minutes", 30),
        ):
            assert key in example, key
            assert example[key] == default, key
            assert getattr(config, key) == default, key
