"""night28-persona-candidates：人格候选生命周期套件（全离线）。

覆盖：候选创建六要素（内容/支持探索 ID/支持对话 ID/反例冲突/首现/
最近验证+状态，「只能由复盘产出」机械钉）；候选状态机
proposed→supported→conflicted→retired（非法迁移 fail-loud）；撤销
隔离（探索 abandoned → 关联候选自动 retired、abandoned 拒绝新建候
选）；溯源审计链（候选→探索→证据→复盘→分享决策全链可查）；晋升
不存在性（SELF 写入路径零调用源断言）；整理边界回归（night27 纪律
行两态在位 + build_consolidation_prompt 字节零改动——night26 字节
钉复验）。
"""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import pytest

from agent.consolidation import build_consolidation_prompt
from agent.exploration import ExplorationStore

REPO_ROOT = Path(__file__).resolve().parents[1]

BASE = time.mktime(time.strptime("2026-09-29 12:00:00", "%Y-%m-%d %H:%M:%S"))


def _store(tmp_path) -> ExplorationStore:
    return ExplorationStore(tmp_path / "exploration.db")


def _intent_with_reflection(store, *, status="completed",
                            question="推荐算法的时长权重"):
    created = store.create_intent(
        track="independent", origin="self_reflection", question=question,
        why_now="反复好奇", now=BASE)
    intent_id = created["intent_id"]
    store.set_intent_status(intent_id, "approved", now=BASE)
    store.claim_next_intent(now=BASE)
    store.record_evidence(intent_id, source_id="feeds:zhihu_search",
                          title="技术文", url="https://e/1", excerpt="摘录",
                          source_kind="external", now=BASE)
    store.record_evidence(intent_id, source_id="feeds:zhihu_search",
                          title="技术文二", url="https://e/2",
                          excerpt="摘录二", source_kind="external",
                          now=BASE)
    store.set_intent_status(intent_id, "reviewing", now=BASE)
    next_action = {"abandoned": "abandon", "deferred":
                   "continue_or_observe"}.get(status, "remember_fact")
    store.complete_reflection(intent_id, initial_belief="原本以为只看互动",
                              next_action=next_action, now=BASE)
    if status == "abandoned":
        pass  # 复盘 abandon 已直达终态
    elif status == "deferred":
        pass  # 复盘 continue_or_observe 已直达 deferred
    elif status != "completed":
        store.set_intent_status(intent_id, status, now=BASE)
    return intent_id


# ── 候选创建（六要素） ───────────────────────────────────────────

class TestCandidateCreation:
    def test_six_elements_present_on_creation(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent_with_reflection(store)
        result = store.create_persona_candidate(
            content="我对推荐机制有持续的好奇",
            intent_id=intent_id, conversation_id="sess_abc",
            conflicts="与早期「只对工具感兴趣」的自述张力", now=BASE)
        assert result["status"] == "proposed"
        candidate = store.get_persona_candidate(result["candidate_id"])
        assert candidate["content"] == "我对推荐机制有持续的好奇"
        assert candidate["intent_id"] == intent_id      # 支持探索 ID
        assert candidate["conversation_id"] == "sess_abc"  # 支持对话 ID
        assert "张力" in candidate["conflicts"]         # 反例冲突
        assert candidate["first_seen_at"] is not None   # 首现时间
        assert candidate["last_verified_at"] is not None  # 最近验证
        assert candidate["status"] == "proposed"        # 状态

    def test_only_from_reflection(self, tmp_path):
        store = _store(tmp_path)
        created = store.create_intent(
            track="independent", origin="self_reflection",
            question="无复盘的意图", why_now="好奇", now=BASE)
        with pytest.raises(ValueError, match="只能由复盘产出"):
            store.create_persona_candidate(content="候选",
                                           intent_id=created["intent_id"],
                                           now=BASE)

    def test_requires_content_and_intent(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent_with_reflection(store)
        with pytest.raises(ValueError, match="候选内容"):
            store.create_persona_candidate(content="  ",
                                           intent_id=intent_id, now=BASE)
        with pytest.raises(ValueError, match="支持探索 ID"):
            store.create_persona_candidate(content="候选",
                                           intent_id="  ", now=BASE)
        with pytest.raises(ValueError, match="意图不存在"):
            store.create_persona_candidate(content="候选",
                                           intent_id="intent_nope",
                                           now=BASE)

    def test_abandoned_intent_refuses_creation(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent_with_reflection(store, status="abandoned")
        with pytest.raises(ValueError, match="已撤销"):
            store.create_persona_candidate(content="候选",
                                           intent_id=intent_id, now=BASE)


# ── 候选状态机 ───────────────────────────────────────────────────

class TestCandidateStateMachine:
    def _candidate(self, store):
        intent_id = _intent_with_reflection(store)
        return store.create_persona_candidate(
            content="候选", intent_id=intent_id, now=BASE)["candidate_id"]

    def test_proposed_to_supported_updates_verification(self, tmp_path):
        store = _store(tmp_path)
        candidate_id = self._candidate(store)
        later = BASE + 24 * 3600
        updated = store.set_persona_candidate_status(
            candidate_id, "supported", now=later)
        assert updated["status"] == "supported"
        assert updated["last_verified_at"] >= "2026-09-30T12:00:00"

    def test_supported_conflicted_cycle(self, tmp_path):
        store = _store(tmp_path)
        candidate_id = self._candidate(store)
        store.set_persona_candidate_status(candidate_id, "supported",
                                           now=BASE)
        conflicted = store.set_persona_candidate_status(
            candidate_id, "conflicted", now=BASE)
        assert conflicted["status"] == "conflicted"  # 反例/负反馈
        back = store.set_persona_candidate_status(
            candidate_id, "supported", now=BASE)  # 再验证可回来
        assert back["status"] == "supported"

    @pytest.mark.parametrize("from_status,to_status,path", [
        ("proposed", "supported", []),
        ("proposed", "retired", []),
        ("supported", "conflicted", ["supported"]),
        ("supported", "retired", ["supported"]),
        ("conflicted", "retired", ["supported", "conflicted"]),
    ])
    def test_legal_transitions(self, from_status, to_status, path,
                               tmp_path):
        store = _store(tmp_path)
        candidate_id = self._candidate(store)
        for status in path:
            store.set_persona_candidate_status(candidate_id, status,
                                               now=BASE)
        result = store.set_persona_candidate_status(
            candidate_id, to_status, now=BASE)
        assert result["status"] == to_status

    @pytest.mark.parametrize("path,target", [
        (["supported"], "proposed"),   # supported→proposed 非法
        (["supported", "conflicted"], "proposed"),
        (["supported", "retired"], "supported"),  # retired 终态零出边
    ])
    def test_illegal_transitions_fail_loud(self, tmp_path, path, target):
        store = _store(tmp_path)
        candidate_id = self._candidate(store)
        for status in path:
            store.set_persona_candidate_status(candidate_id, status,
                                               now=BASE)
        with pytest.raises(ValueError, match="非法候选状态迁移"):
            store.set_persona_candidate_status(candidate_id, target,
                                               now=BASE)

    def test_unknown_status_and_missing_candidate(self, tmp_path):
        store = _store(tmp_path)
        candidate_id = self._candidate(store)
        with pytest.raises(ValueError, match="未知候选状态"):
            store.set_persona_candidate_status(candidate_id, "promoted",
                                               now=BASE)
        with pytest.raises(ValueError, match="候选不存在"):
            store.set_persona_candidate_status("pcand_nope", "supported",
                                               now=BASE)


# ── 撤销隔离 ─────────────────────────────────────────────────────

class TestRevocationIsolation:
    def test_abandoned_intent_auto_retires_candidates(self, tmp_path):
        store = _store(tmp_path)
        # deferred（继续观察）意图可被撤销（deferred→abandoned 合法）
        intent_id = _intent_with_reflection(store, status="deferred")
        candidate = store.create_persona_candidate(
            content="候选甲", intent_id=intent_id, now=BASE)
        candidate_b = store.create_persona_candidate(
            content="候选乙", intent_id=intent_id, now=BASE)
        store.set_persona_candidate_status(candidate["candidate_id"],
                                           "supported", now=BASE)
        # 探索撤销 → 关联候选自动 retired（删除隔离语义）
        store.set_intent_status(intent_id, "abandoned", now=BASE + 3600)
        for cand in (candidate, candidate_b):
            final = store.get_persona_candidate(cand["candidate_id"])
            assert final["status"] == "retired"
        # retired 不再参与任何人格更新：终态零出边（状态机守卫）
        with pytest.raises(ValueError, match="非法候选状态迁移"):
            store.set_persona_candidate_status(candidate["candidate_id"],
                                               "supported", now=BASE)

    def test_manual_retire_batch(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent_with_reflection(store)
        store.create_persona_candidate(content="候选甲",
                                       intent_id=intent_id, now=BASE)
        store.create_persona_candidate(content="候选乙",
                                       intent_id=intent_id, now=BASE)
        retired = store.retire_candidates_for_intent(intent_id, now=BASE)
        assert retired == 2
        assert store.list_persona_candidates(status="retired") and \
            all(c["status"] == "retired" for c in
                store.list_persona_candidates())


# ── 溯源审计链 ───────────────────────────────────────────────────

class TestTraceChain:
    def test_full_chain_queryable(self, tmp_path):
        store = _store(tmp_path)
        intent_id = _intent_with_reflection(store)
        store.record_share_decision(intent_id, share=False,
                                    audience="internal",
                                    timeliness="later", reason="证据一般",
                                    confidence="medium", now=BASE)
        candidate = store.create_persona_candidate(
            content="我对推荐机制有持续的好奇", intent_id=intent_id,
            conversation_id="sess_1", now=BASE)
        trace = store.trace_persona_candidate(candidate["candidate_id"])
        assert trace["candidate"]["candidate_id"] == \
            candidate["candidate_id"]
        assert trace["intent"]["intent_id"] == intent_id
        assert len(trace["evidence"]) == 2  # 证据全链可查
        assert trace["reflection"]["initial_belief"] == \
            "原本以为只看互动"
        assert trace["share_decisions"][0]["share"] == 0
        # 链路一致性：candidate→intent→evidence 的 intent_id 逐级对上
        assert all(e["intent_id"] == intent_id
                   for e in trace["evidence"])

    def test_trace_missing_returns_none(self, tmp_path):
        store = _store(tmp_path)
        assert store.trace_persona_candidate("pcand_nope") is None


# ── 晋升不存在性（SELF 写入路径零调用） ──────────────────────────

class TestNoPromoter:
    def test_exploration_faces_never_touch_self_write_paths(self):
        """晋升器不存在：探索两文件零 SELF 写入引用（apply_draft/
        ProfileStore/write_self 零出现；consolidation 零 import）。"""
        for rel in ("agent/exploration.py",
                    "agent/plugins/builtin/exploration_plugin.py"):
            source = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for forbidden in ("apply_draft", "ProfileStore", "write_self",
                              "from agent.consolidation",
                              "import agent.consolidation"):
                assert forbidden not in source, (rel, forbidden)

    def test_conditions_unmet_produces_no_candidate_row(self, tmp_path):
        from agent.exploration import finalize_reflection, parse_reflection
        store = _store(tmp_path)
        intent_id = _intent_with_reflection(store)
        parsed = parse_reflection(
            "<exploration_reflection>\n"
            "initial_belief: x\nobserved: y\n"
            "next_action: remember_fact\nresult_kind: self_insight\n"
            "persona_candidate: 我对推荐有好奇\nshare_suggestion: no\n"
            "</exploration_reflection>")
        finalized = finalize_reflection(
            parsed, evidence=store.list_evidence(intent_id),
            min_evidence=2, same_focus_explorations=1,  # 条件不足
            reappeared_after=True)
        assert finalized["persona_candidate"] is None  # 候选未产出
        assert store.list_persona_candidates() == []   # 零行

    def test_candidate_lands_proposed_never_auto_supported(self, tmp_path):
        """四条件满足也只落 proposed——v1 无任何自动 supported 路径
        （晋升器挂账，night29+ 专项立项）。"""
        store = _store(tmp_path)
        intent_id = _intent_with_reflection(store)
        candidate = store.create_persona_candidate(
            content="我对推荐机制有持续的好奇", intent_id=intent_id,
            now=BASE)
        assert candidate["status"] == "proposed"  # 非 supported
        assert store.list_persona_candidates(status="supported") == []


# ── 整理边界回归（纪律行 + 字节零改动） ──────────────────────────

class TestConsolidationBoundary:
    def test_discipline_line_present_in_both_states(self):
        default_prompt = build_consolidation_prompt("M", "S", "T")
        evolved_prompt = build_consolidation_prompt("M", "S", "T",
                                                    evolved=True)
        for prompt in (default_prompt, evolved_prompt):
            assert "只可作为用户见闻写入" in prompt
            assert "不得写成 Isla 自己的特质、立场、兴趣或关系变化" \
                in prompt

    def test_build_consolidation_prompt_byte_unchanged(self):
        """build_consolidation_prompt 字节零改动（night26 字节钉复验
        ——本轮零触 sanction 未发生）。"""
        spec = importlib.util.spec_from_file_location(
            "night26_self_interest_pin",
            REPO_ROOT / "tests" / "test_night26_self_interest.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        replica = module.TestBuildConsolidationPromptEvolved.\
            _legacy_prompt("M", "S", "T")
        assert build_consolidation_prompt("M", "S", "T") == replica
