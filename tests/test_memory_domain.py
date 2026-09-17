"""e2-domain-store：域模型与单库存储的离线测试（临时库，无网络）。"""
from __future__ import annotations

import math
import sqlite3

import pytest

from agent.memory.model import (
    MEMBERSHIP,
    TEMPORAL_BACKWARD,
    TEMPORAL_FORWARD,
    Edge,
    MemoryConfig,
    PlasticityClock,
    Turn,
)
from agent.memory.config import memory_config_from_dict
from agent.memory.store import MemoryStore, load_vector


def _make_turn(node_id: int, text: str = "你好") -> Turn:
    return Turn(
        node_id=node_id,
        turn_id=f"t-{node_id}",
        channel="cli",
        user_text=text,
        assistant_text=f"回复：{text}",
        user_dense=(1.0, 0.0, 0.0),
        assistant_dense=(0.0, 1.0, 0.0),
        started_at="2026-09-18T01:00:00+08:00",
        committed_at="2026-09-18T01:00:05+08:00",
        inter_gap_seconds=12.5 if node_id else None,
    )


def test_memory_config_defaults_match_upstream():
    """默认值照搬 plugins/memory/domain/model.py。"""

    config = MemoryConfig()
    assert config.restart == 0.25
    assert config.tolerance == 1e-7
    assert config.learning_rate == 0.5
    assert config.activation_power == 2.0
    assert config.recurrent_budget == 1.0
    assert config.reverse_temporal_ratio == 0.25
    assert config.forgetting_enabled is True
    assert config.memory_db_path == "data/memory.db"
    config.validate()


def test_memory_config_validate_rejects_bad_dynamics():
    with pytest.raises(ValueError):
        MemoryConfig(learning_rate=0.0).validate()
    with pytest.raises(ValueError):
        MemoryConfig(reverse_temporal_ratio=1.0).validate()


def test_memory_config_from_dict():
    config = memory_config_from_dict(None)
    assert config == MemoryConfig()
    config = memory_config_from_dict({"learning_rate": 0.3, "memory_db_path": "x.db"})
    assert config.learning_rate == 0.3
    assert config.memory_db_path == "x.db"
    with pytest.raises(ValueError):
        memory_config_from_dict({"unknown_key": 1})


def test_turn_roundtrip(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    store.upsert_turn(_make_turn(0))
    turn = _make_turn(1, " distinct-key")
    store.upsert_turn(turn)
    # upsert 幂等：同 node_id 再写不产生新行
    store.upsert_turn(_make_turn(0))

    turns = store.load_turns()
    assert [t.node_id for t in turns] == [0, 1]
    assert turns[0].inter_gap_seconds is None
    assert turns[1].inter_gap_seconds == 12.5
    assert turns[1].user_text == " distinct-key"
    assert turns[1].channel == "cli"
    # float32 精度往返
    assert turns[1].user_dense is not None
    for got, want in zip(turns[1].user_dense, (1.0, 0.0, 0.0)):
        assert math.isclose(got, want, rel_tol=1e-6)
    assert turns[0].assistant_dense is not None
    for got, want in zip(turns[0].assistant_dense, (0.0, 1.0, 0.0)):
        assert math.isclose(got, want, rel_tol=1e-6)
    assert store.turn_count() == 2
    store.close()


def test_turn_without_vectors(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    turn = _make_turn(0)
    turn.user_dense = None
    turn.assistant_dense = None
    store.upsert_turn(turn)
    loaded = store.load_turns()[0]
    assert loaded.user_dense is None
    assert loaded.assistant_dense is None
    store.close()


def test_edge_roundtrip_and_update(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    edge = Edge(
        source=0, target=1, kind=TEMPORAL_FORWARD,
        weight=0.4, resource=0.9, plasticity_threshold=0.1,
        observed_credit=0.5, last_support_seconds=3.0,
        last_stimulated_seconds=3.0, created_event=1, last_updated=1,
    )
    edge_id = store.upsert_edge(edge)
    assert edge_id is not None

    loaded = store.load_edges()
    assert len(loaded) == 1
    assert loaded[0].edge_id == edge_id
    assert loaded[0].source == 0 and loaded[0].target == 1
    assert loaded[0].kind == TEMPORAL_FORWARD
    assert math.isclose(loaded[0].weight, 0.4)

    # 学习路径：update_edge 只按 edge_id 更新状态
    loaded[0].weight = 0.8
    loaded[0].resource = 0.5
    loaded[0].last_updated = 2
    store.update_edge(loaded[0])
    again = store.load_edges()[0]
    assert math.isclose(again.weight, 0.8)
    assert math.isclose(again.resource, 0.5)
    assert again.last_updated == 2

    # upsert 同 (source,target,kind) 幂等，不产生新行
    edge2 = Edge(source=0, target=1, kind=TEMPORAL_FORWARD, weight=0.2,
                 resource=1.0, plasticity_threshold=0.0, created_event=1,
                 last_updated=1)
    same_id = store.upsert_edge(edge2)
    assert same_id == edge_id
    assert len(store.load_edges()) == 1

    with pytest.raises(ValueError):
        store.update_edge(Edge(source=9, target=9, kind=MEMBERSHIP,
                               weight=0.1, resource=1.0,
                               plasticity_threshold=0.0))
    store.close()


def test_edge_state_value_ranges_enforced(tmp_path):
    """边级三态必须在 [0,1]（照搬原 _SCHEMA 的 CHECK 语义）。"""

    store = MemoryStore(tmp_path / "memory.db")
    for field, bad in (
        ("weight", 1.5), ("weight", -0.1),
        ("resource", 1.2), ("resource", -0.2),
        ("plasticity_threshold", 1.3), ("plasticity_threshold", -0.3),
    ):
        params = {"weight": 0.5, "resource": 0.5, "plasticity_threshold": 0.5}
        params[field] = bad
        edge = Edge(source=0, target=1, kind=TEMPORAL_BACKWARD,
                    created_event=0, last_updated=0, **params)
        with pytest.raises(sqlite3.IntegrityError):
            store.upsert_edge(edge)
    assert store.load_edges() == []
    store.close()


def test_clock_singleton(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    clock = store.get_or_init_clock()
    assert clock == PlasticityClock()

    clock.elapsed_seconds = 42.0
    clock.short_log_gap = 1.5
    clock.long_log_gap = 4.0
    clock.short_gap_count = 3
    clock.recurrence_log_mean = 2.0
    clock.recurrence_log_m2 = 0.5
    clock.recurrence_weight = 7.0
    store.save_clock(clock)

    again = store.get_or_init_clock()
    assert again.elapsed_seconds == 42.0
    assert again.short_log_gap == 1.5
    assert again.long_log_gap == 4.0
    assert again.short_gap_count == 3
    assert again.recurrence_log_mean == 2.0
    assert math.isclose(again.recurrence_log_m2, 0.5)
    assert again.recurrence_weight == 7.0

    # 单例：只有一行
    with sqlite3.connect(str(store.db_path)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM plasticity_clock").fetchone()[0]
    assert count == 1
    store.close()


def test_metadata(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    assert store.get_metadata("absent") is None
    store.set_metadata("embedding_space", "text-embedding-v4:1024")
    assert store.get_metadata("embedding_space") == "text-embedding-v4:1024"
    store.set_metadata("embedding_space", "changed:1")
    assert store.get_metadata("embedding_space") == "changed:1"
    store.close()
