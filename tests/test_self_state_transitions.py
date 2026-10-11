"""self-state 状态迁移矩阵套件（PLAN-subjectivity-state 迁移契约）。

全矩阵逐边验证（合法边到达+非法边 ValueError fail-loud）：

    noticed   → simmering | dropped
    simmering → active | fading | dropped
    active    → expressed | fading | dropped
    expressed → active | fading | dropped
    fading    → active | dropped
    dropped   → 终态（零出边）

另覆盖：同态迁移幂等零变化、迁移留痕（last_updated_at 推进）、重激
活路径（expressed→active 经回应/fading→active 经同念头再现）与终态
不可逆。路径构造只走 update_state/mark_expressed/record_response 三
个合法迁移入口（admission 的隐式迁移另有 test_self_state 覆盖）。
"""
from __future__ import annotations

import time

import pytest

from agent.self_state import SelfStateStore

BASE = time.mktime(time.strptime("2026-10-11 12:00:00",
                                 "%Y-%m-%d %H:%M:%S"))
HOUR = 3600.0
MIN = 60.0

# 合法迁移边（PLAN 原文迁移表）
VALID_EDGES = {
    ("noticed", "simmering"), ("noticed", "dropped"),
    ("simmering", "active"), ("simmering", "fading"),
    ("simmering", "dropped"),
    ("active", "expressed"), ("active", "fading"),
    ("active", "dropped"),
    ("expressed", "active"), ("expressed", "fading"),
    ("expressed", "dropped"),
    ("fading", "active"), ("fading", "dropped"),
}


def _store(tmp_path) -> SelfStateStore:
    return SelfStateStore(tmp_path / "exploration.db")


def _reach(store, statuses, *, tmp_path) -> str:
    """按路径建状态并逐步迁移，返回 state_id（内容含唯一随机标签——
    同测试多状态互不触发 create_state 相似去重）。"""
    import uuid
    tag = uuid.uuid4().hex[:6]
    state = store.create_state(content=f"念头{tag}-{'-'.join(statuses)}",
                               origin="feed", now=BASE)
    current = "noticed"
    for target in statuses:
        if current != target:
            store.update_state(state["state_id"], status=target,
                               now=BASE + len(statuses) * MIN)
        current = target
    return state["state_id"]


def _path_to(source: str) -> list:
    """从 noticed 到 source 的合法迁移路径（迁移表最短路）。"""
    if source == "noticed":
        return []
    if source == "simmering":
        return ["simmering"]
    if source == "active":
        return ["simmering", "active"]
    if source == "expressed":
        return ["simmering", "active", "expressed"]
    if source == "fading":
        return ["simmering", "fading"]
    if source == "dropped":
        return ["simmering", "dropped"]
    raise AssertionError(source)


# ── 合法边逐条到达 ───────────────────────────────────────────────

class TestValidTransitions:
    @pytest.mark.parametrize("source,target", sorted(VALID_EDGES))
    def test_edge_reaches(self, tmp_path, source, target):
        store = _store(tmp_path)
        sid = _reach(store, _path_to(source), tmp_path=tmp_path)
        state = store.update_state(sid, status=target,
                                   now=BASE + HOUR)
        assert state["status"] == target

    def test_express_edge_via_mark_expressed(self, tmp_path):
        """active→expressed 走 mark_expressed 专用入口（带表达时间
        落盘语义，update_state 不提供该迁移的时间戳）。"""
        store = _store(tmp_path)
        sid = _reach(store, ["simmering", "active"], tmp_path=tmp_path)
        state = store.mark_expressed(sid, now=BASE + 2 * HOUR)
        assert state["status"] == "expressed"
        assert state["last_expressed_at"] is not None


# ── 非法边逐条拒绝 ───────────────────────────────────────────────

class TestInvalidTransitions:
    @pytest.mark.parametrize("source,target", [
        ("noticed", "active"), ("noticed", "expressed"),
        ("noticed", "fading"),
        ("simmering", "expressed"), ("simmering", "noticed"),
        ("active", "simmering"), ("active", "noticed"),
        ("expressed", "simmering"), ("expressed", "noticed"),
        ("fading", "simmering"), ("fading", "expressed"),
        ("fading", "noticed"),
        ("dropped", "noticed"), ("dropped", "simmering"),
        ("dropped", "active"), ("dropped", "expressed"),
        ("dropped", "fading"),
    ])
    def test_edge_rejected_fail_loud(self, tmp_path, source, target):
        store = _store(tmp_path)
        sid = _reach(store, _path_to(source), tmp_path=tmp_path)
        with pytest.raises(ValueError, match="非法状态迁移"):
            store.update_state(sid, status=target, now=BASE + HOUR)

    def test_unknown_status_rejected(self, tmp_path):
        store = _store(tmp_path)
        sid = _reach(store, [], tmp_path=tmp_path)
        with pytest.raises(ValueError, match="未知状态"):
            store.update_state(sid, status="brewing", now=BASE)

    def test_unknown_state_id_rejected(self, tmp_path):
        store = _store(tmp_path)
        with pytest.raises(ValueError, match="状态不存在"):
            store.update_state("state_missing", status="simmering",
                               now=BASE)


# ── 幂等与留痕 ───────────────────────────────────────────────────

class TestIdempotencyAndAudit:
    def test_same_status_update_noop(self, tmp_path):
        store = _store(tmp_path)
        sid = _reach(store, ["simmering"], tmp_path=tmp_path)
        before = store.get_state(sid)
        after = store.update_state(sid, status="simmering",
                                   now=BASE + HOUR)
        assert after["status"] == before["status"]

    def test_update_touches_last_updated(self, tmp_path):
        store = _store(tmp_path)
        sid = _reach(store, [], tmp_path=tmp_path)
        out = store.update_state(sid, stance="新立场", now=BASE + HOUR)
        assert out["last_updated_at"] > out["first_seen_at"]
        assert out["stance"] == "新立场"

    def test_transition_reactivation_paths(self, tmp_path):
        """重激活两路径：expressed→active（用户回应）；fading→active
        （同念头再现，经 create_state 幂等归并）。"""
        store = _store(tmp_path)
        # ① expressed →（回应）→ active
        sid = _reach(store, ["simmering", "active"], tmp_path=tmp_path)
        store.mark_expressed(sid, now=BASE + 2 * HOUR)
        store.record_response(sid, responded=True, now=BASE + 3 * HOUR)
        assert store.get_state(sid)["status"] == "active"
        # ② fading →（同念头再现）→ active
        sid2 = _reach(store, ["simmering", "fading"], tmp_path=tmp_path)
        fading_row = store.get_state(sid2)
        out = store.create_state(content=fading_row["content"],
                                 origin="feed", now=BASE + 4 * HOUR)
        assert out["dedup"] is True
        assert out["state_id"] == sid2
        assert out["status"] == "active"

    def test_dropped_is_terminal(self, tmp_path):
        store = _store(tmp_path)
        sid = _reach(store, ["simmering", "dropped"], tmp_path=tmp_path)
        for target in ("noticed", "simmering", "active", "expressed",
                       "fading"):
            with pytest.raises(ValueError, match="非法状态迁移"):
                store.update_state(sid, status=target, now=BASE + HOUR)
