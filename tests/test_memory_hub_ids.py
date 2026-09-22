"""night19-hub-id：hub 节点 id 撞号修复的离线测试。

分配规则（偏离记 docs/memory.md）：hub id 一律从
[HUB_NODE_BASE,∞) 按 max(现有 hub node_id)+1 单调续接（确定性、重启
续接，只依赖 store 内已存 hub 集合）；turn id 连续轨道 [0,HUB_NODE_
BASE) 结构性无撞。原式 turn_count+event 把 hub id 落进后续 turn 的
连续 id 轨道（night18 调优层实测奇数位撞号污染种子扩散区）。存量老
hub id 原样保留不迁移（迁移工具留 night20 评估）。
"""
from __future__ import annotations

from pathlib import Path

from agent.memory import evalset, evalset2
from agent.memory.engine import HUB_NODE_BASE, MemoryEngine
from agent.memory.model import HubRecord, MemoryConfig
from agent.memory.store import MemoryStore
from tests.test_memory_hub import FakeEmbedder

T0 = "2026-09-23T10:00:00+08:00"
T1 = "2026-09-23T10:05:00+08:00"
T2 = "2026-09-23T10:10:00+08:00"
T3 = "2026-09-23T10:15:00+08:00"


def _make_engine(tmp_path: Path, name: str = "memory.db") -> MemoryEngine:
    store = MemoryStore(tmp_path / name)
    return MemoryEngine(store, FakeEmbedder(), MemoryConfig())


def test_fresh_store_full_chain_hub_ids_never_hit_turn_ids(tmp_path):
    """新库全链 commit：∀hub.node_id ∉ turn_id 集合（hub id 全部
    ≥ HUB_NODE_BASE，turn id 全部 < HUB_NODE_BASE）。"""

    engine = _make_engine(tmp_path)
    for index, text in enumerate(("一", "二", "三", "四")):
        engine.commit_turn(
            "cli", text, "旁白",
            started_at=(T0[:11] + f"1{index}:00" + T0[16:]),
        )
    turn_ids = {turn.node_id for turn in engine.store.load_turns()}
    hub_ids = set(engine.hubs)
    assert hub_ids, "全链 commit 应产出 hub"
    assert all(hub_id >= HUB_NODE_BASE for hub_id in hub_ids)
    assert turn_ids and max(turn_ids) < HUB_NODE_BASE
    assert hub_ids.isdisjoint(turn_ids)
    # 成员边仍指向 hub 节点、成员仍为 turn 节点
    for hub_id in hub_ids:
        members = engine.hub_members(hub_id)
        assert len(members) >= 2
        assert all(member in turn_ids for member in members)


def test_legacy_store_with_old_hubs_stays_collision_free(tmp_path):
    """存量库（含老式 id 的 hub，如旧公式产生的 3-turn 库 hub id 3/5）
    追加 commit：新 hub 不与 turn 撞号，老 hub 原样保留、追加 turn 不
    回填老 hub 记录（存量不迁移）。"""

    store = MemoryStore(tmp_path / "legacy.db")
    engine = MemoryEngine(store, FakeEmbedder(), MemoryConfig())
    # 手工构造「老式 hub」：模拟 night18 前存量库（turn id 0..2、老
    # hub id 3/5 之上的任意历史 id），并用新引擎跑满 3 turn 产生新 hub
    store.upsert_hub(HubRecord(
        node_id=501, created_event=2, threshold=0.5,
        innovation_mass=0.0, member_edge_ids=(),
    ))
    engine = MemoryEngine(store, FakeEmbedder(), MemoryConfig())
    for text, t in (("一", T0), ("二", T1), ("三", T2), ("四", T3)):
        engine.commit_turn("cli", text, "旁白", started_at=t)
    turn_ids = {turn.node_id for turn in store.load_turns()}
    hub_ids = set(engine.hubs)
    # 老 hub（501）原样保留；新 hub 从墙后单调分配，均不与 turn 撞
    assert 501 in hub_ids
    assert all(hub_id >= HUB_NODE_BASE for hub_id in hub_ids - {501})
    assert hub_ids.isdisjoint(turn_ids)
    store.close()


def test_hub_id_allocation_survives_restart(tmp_path):
    """重启续接：重开 store 后新 hub id 严格大于重启前全部 hub id
    （max(现有 hub)+1 只依赖已存状态，无重号）。"""

    store = MemoryStore(tmp_path / "restart.db")
    engine = MemoryEngine(store, FakeEmbedder(), MemoryConfig())
    engine.commit_turn("cli", "一", "一", started_at=T0)
    engine.commit_turn("cli", "二", "二", started_at=T1)
    hubs_before = sorted(engine.hubs)
    assert hubs_before

    engine2 = MemoryEngine(store, FakeEmbedder(), MemoryConfig())
    assert sorted(engine2.hubs) == hubs_before
    engine2.commit_turn("cli", "三", "三", started_at=T2)
    engine2.commit_turn("cli", "四", "四", started_at=T3)
    hubs_after = set(engine2.hubs)
    fresh_hub_ids = [
        hub_id for hub_id in hubs_after if hub_id not in hubs_before
    ]
    assert fresh_hub_ids, "重启后应继续产出 hub"
    assert all(hub_id > max(hubs_before) for hub_id in fresh_hub_ids)
    store.close()


def test_v1_golden_and_tuning_regression(tmp_path):
    """v1 golden 门与调优层在 hub id 新空间下零回归（默认配置）。"""

    store = MemoryStore(tmp_path / "golden.db")
    engine = evalset.build_engine(store)
    result = evalset.run_eval(engine)
    assert result["hit_at_1"] == 1.0
    assert result["hit_at_3"] == 1.0
    assert result["mean_rank"] <= 2.0
    assert all(hub >= HUB_NODE_BASE for hub in engine.hubs)
    tuning = evalset2.run_tuning(engine)
    ax = tuning["axes"]
    assert ax["basic_extraction"]["engine"]["hit_at_3"] == 1.0
    assert ax["interference"]["engine_ranks"] == [1, 1, 1]
    assert ax["indirect_association"]["fresh"]["engine"]["hit_at_3"] == 1.0
    assert ax["dynamic_anchors"]["reconsolidation"]["pass"] is True
    store.close()
