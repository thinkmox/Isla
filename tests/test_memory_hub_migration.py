"""night20-hub-migration：存量 hub id 迁移工具的离线测试。

构造三类库：撞号存量（老 hub id 3/5 已被 turn 轨道追平）、不撞号存
量（老 hub id 501 <1e6）、night19 后新库（hub 全 ≥1e6）。覆盖：
dry-run 零改动 → apply 后不变量全绿 → 重启续接 → 新库幂等 no-op。
工具绝不默认生产库（--db 显式必填）；生产执行归 owner（手册见工具
docstring）。全部离线（FakeEmbedder，tmp 库）。
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from agent.memory.engine import HUB_NODE_BASE, MemoryEngine
from agent.memory.model import Edge, HubRecord, MEMBERSHIP, MemoryConfig
from agent.memory.store import MemoryStore
from tests.test_memory_hub import FakeEmbedder
from tools.memory_migrate_hubs import main

T0 = "2026-09-23T10:00:00+08:00"


def _commit_turns(engine: MemoryEngine, texts: list[str]) -> None:
    for index, text in enumerate(texts):
        engine.commit_turn(
            "cli", text, "旁白",
            started_at=(T0[:11] + f"1{index}:00" + T0[16:]),
        )


def _insert_legacy_hub(store: MemoryStore, node_id: int, created_event: int,
                       sources: list[int]) -> None:
    """手工插一个老式 hub 行 + membership 成员边（模拟 night19 前存量）。"""

    store.upsert_hub(HubRecord(
        node_id=node_id, created_event=created_event, threshold=0.5,
        innovation_mass=0.3, member_edge_ids=(),
    ))
    for source in sources:
        store.upsert_edge(Edge(
            source=source, target=node_id, kind=MEMBERSHIP,
            weight=0.4, resource=0.6, plasticity_threshold=0.1,
            created_event=created_event, last_updated=created_event,
        ))


def _hub_table_rows(db_path: Path) -> list[tuple]:
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute(
            "SELECT node_id, created_event FROM hub_nodes ORDER BY node_id"
        ).fetchall()
    finally:
        conn.close()


def _collided_store(tmp_path: Path) -> Path:
    """撞号存量库：turn 0..6 + 老式 hub 3/5（与 turn 3/5 撞号）+ 新库
    分配的 ≥1e6 hub。"""

    db_path = tmp_path / "collided.db"
    store = MemoryStore(db_path)
    engine = MemoryEngine(store, FakeEmbedder(), MemoryConfig())
    _commit_turns(engine, ["一", "二", "三", "四", "五", "六", "七"])
    assert 3 in {t.node_id for t in store.load_turns()}
    assert 5 in {t.node_id for t in store.load_turns()}
    _insert_legacy_hub(store, 3, 2, [1, 2])
    _insert_legacy_hub(store, 5, 4, [4, 6])
    store.close()
    return db_path


def _run_cli(argv: list[str], capsys) -> tuple[int, dict]:
    rc = main(argv)
    out = capsys.readouterr().out
    return rc, (json.loads(out) if out.strip() else {})


def _legacy_member_sources(db_path: Path, target: int) -> list[int]:
    conn = sqlite3.connect(str(db_path))
    try:
        return sorted(
            int(r[0]) for r in conn.execute(
                "SELECT source FROM edges WHERE kind = 0 AND target = ?",
                (target,)).fetchall()
        )
    finally:
        conn.close()


# ── dry-run 面 ───────────────────────────────────────────────────


def test_dry_run_prints_plan_and_changes_nothing(tmp_path, capsys):
    db_path = _collided_store(tmp_path)
    before_hubs = _hub_table_rows(db_path)
    before_members_3 = _legacy_member_sources(db_path, 3)

    rc, plan = _run_cli(["--db", str(db_path)], capsys)

    assert rc == 0
    assert plan["ok"] and plan["dry_run"] is True
    assert plan["migrate_count"] == 2
    assert plan["affected_membership_edges"] == 4
    assert set(plan["mapping"].keys()) == {"3", "5"}
    new_ids = list(plan["mapping"].values())
    assert all(int(v) >= HUB_NODE_BASE for v in new_ids)
    assert new_ids == sorted(new_ids)  # 连续续接
    # 逐位零改动
    assert _hub_table_rows(db_path) == before_hubs
    assert _legacy_member_sources(db_path, 3) == before_members_3


# ── apply 护栏面 ─────────────────────────────────────────────────


def test_apply_without_backup_refused(tmp_path, capsys):
    db_path = _collided_store(tmp_path)
    before_hubs = _hub_table_rows(db_path)
    rc, out = _run_cli(["--db", str(db_path), "--apply"], capsys)
    assert rc == 1 and "--backup" in out["error"]
    assert _hub_table_rows(db_path) == before_hubs  # 零改动


def test_apply_refuses_existing_backup(tmp_path, capsys):
    db_path = _collided_store(tmp_path)
    backup = tmp_path / "backup.db"
    backup.write_bytes(b"existing")
    rc, out = _run_cli(
        ["--db", str(db_path), "--backup", str(backup), "--apply"], capsys)
    assert rc == 1 and "拒绝覆盖" in out["error"]


def test_apply_missing_db_fails_loud(tmp_path, capsys):
    rc, out = _run_cli(["--db", str(tmp_path / "nope.db")], capsys)
    assert rc == 1 and "不存在" in out["error"]


# ── apply 主面（撞号存量）────────────────────────────────────────


def test_apply_migrates_invariants_and_reopen(tmp_path, capsys):
    db_path = _collided_store(tmp_path)
    members_before = {3: _legacy_member_sources(db_path, 3),
                      5: _legacy_member_sources(db_path, 5)}
    weights_before = _membership_weights(db_path, 3)

    backup = tmp_path / "backup.db"
    rc, plan = _run_cli(
        ["--db", str(db_path), "--backup", str(backup), "--apply"], capsys)

    assert rc == 0
    assert plan["dry_run"] is False
    assert plan["invariants"] == "pass"
    assert plan["reopen_check"] == "pass"
    assert backup.exists() and backup.stat().st_size > 0

    mapping = {int(k): int(v) for k, v in plan["mapping"].items()}
    conn = sqlite3.connect(str(db_path))
    try:
        hub_ids = {int(r[0]) for r in conn.execute(
            "SELECT node_id FROM hub_nodes").fetchall()}
        turn_ids = {int(r[0]) for r in conn.execute(
            "SELECT node_id FROM turn_nodes").fetchall()}
    finally:
        conn.close()
    assert all(h >= HUB_NODE_BASE for h in hub_ids)
    assert hub_ids.isdisjoint(turn_ids)  # 撞号清除
    assert set(mapping.values()) <= hub_ids
    # 成员边随迁、source 不变、权重面零变化
    for old, new in mapping.items():
        assert _legacy_member_sources(db_path, new) == members_before[old]
        assert _legacy_member_sources(db_path, old) == []
    assert _membership_weights(db_path, mapping[3]) == weights_before
    # turn 3/5 的 temporal 边不受牵连（temporal 归 turn 轨道）
    assert _temporal_targets(db_path, 3) > 0  # turn 3 仍有时间边指向

    # 重开引擎复核：hub_members 逐 hub 等价 + 召回可用 + 新分配续接
    store = MemoryStore(db_path)
    engine = MemoryEngine(store, FakeEmbedder(), MemoryConfig())
    for old, new in mapping.items():
        assert sorted(engine.hub_members(new)) == sorted(members_before[old])
    hits = engine.recall("一", limit=8)
    assert hits
    hubs_before_commit = set(engine.hubs)
    engine.commit_turn("cli", "八这一点", "旁白",
                       started_at="2026-09-23T18:00:00+08:00")
    fresh_hubs = set(engine.hubs) - hubs_before_commit
    assert fresh_hubs, "迁移后续接 commit 应产出新 hub"
    assert all(h > max(mapping.values()) for h in fresh_hubs)
    store.close()


def _membership_weights(db_path: Path, target: int) -> list[float]:
    conn = sqlite3.connect(str(db_path))
    try:
        return sorted(
            round(float(r[0]), 12) for r in conn.execute(
                "SELECT weight FROM edges WHERE kind = 0 AND target = ?",
                (target,)).fetchall()
        )
    finally:
        conn.close()


def _temporal_targets(db_path: Path, turn_id: int) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        return int(conn.execute(
            "SELECT COUNT(*) FROM edges WHERE kind != 0 AND target = ?",
            (turn_id,)).fetchone()[0])
    finally:
        conn.close()


# ── 不撞号存量也迁移（全部 <1e6 都在扫描范围）────────────────────


def test_non_collided_legacy_hub_migrates(tmp_path, capsys):
    db_path = tmp_path / "legacy-clean.db"
    store = MemoryStore(db_path)
    engine = MemoryEngine(store, FakeEmbedder(), MemoryConfig())
    _commit_turns(engine, ["一", "二", "三"])
    _insert_legacy_hub(store, 501, 2, [0, 1])
    store.close()

    backup = tmp_path / "backup.db"
    rc, plan = _run_cli(
        ["--db", str(db_path), "--backup", str(backup), "--apply"], capsys)
    assert rc == 0 and plan["migrate_count"] == 1
    new_id = int(plan["mapping"]["501"])
    store = MemoryStore(db_path)
    engine2 = MemoryEngine(store, FakeEmbedder(), MemoryConfig())
    assert 501 not in engine2.hubs and new_id in engine2.hubs
    assert sorted(engine2.hub_members(new_id)) == [0, 1]
    store.close()


# ── night19 后新库：幂等 no-op ───────────────────────────────────


def test_fresh_store_apply_is_noop(tmp_path, capsys):
    db_path = tmp_path / "fresh.db"
    store = MemoryStore(db_path)
    engine = MemoryEngine(store, FakeEmbedder(), MemoryConfig())
    _commit_turns(engine, ["一", "二", "三", "四"])
    assert engine.hubs
    assert all(h >= HUB_NODE_BASE for h in engine.hubs)
    store.close()
    before = _hub_table_rows(db_path)

    rc, plan = _run_cli(["--db", str(db_path)], capsys)
    assert rc == 0 and plan["migrate_count"] == 0 and plan.get("noop") is True
    assert _hub_table_rows(db_path) == before

    backup = tmp_path / "backup.db"
    rc, plan = _run_cli(
        ["--db", str(db_path), "--backup", str(backup), "--apply"], capsys)
    assert rc == 0 and plan["migrate_count"] == 0 and plan.get("noop") is True
    assert _hub_table_rows(db_path) == before
    assert not backup.exists()  # no-op 不产生备份
