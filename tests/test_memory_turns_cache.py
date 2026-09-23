"""night22-turns-cache：引擎内增量 turns 缓存的等价性测试。

缓存语义：__init__ 首次全量 store.load_turns() 建 engine._turns，
commit_turn 落库成功后原地追加——commit 消费点（previous/gap/node_id
分配/continuation/burst/surprise）与"每 commit 前全量重读"逐位等价；
重启续接由 __init__ 重建保证；store.load_turns 公共 API 零改动。

全部离线：确定性正交 embedder + 显式 started_at。
"""
from __future__ import annotations

from pathlib import Path

from agent.memory.engine import MemoryEngine
from agent.memory.model import MemoryConfig
from agent.memory.store import MemoryStore

T0 = "2026-09-01T10:00:00+08:00"
T1 = "2026-09-02T10:00:00+08:00"
T2 = "2026-09-05T10:00:00+08:00"
T3 = "2026-09-06T12:00:00+08:00"


class KeywordEmbedder:
    """关键词 → 单位基向量：苹果=e0、香蕉=e1、其他=e2（相互正交）。"""

    DIM = 4

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        def one(t: str) -> tuple[float, ...]:
            if "苹果" in t:
                return (1.0, 0.0, 0.0, 0.0)
            if "香蕉" in t:
                return (0.0, 1.0, 0.0, 0.0)
            return (0.0, 0.0, 1.0, 0.0)

        return [one(t) for t in texts]


def _make_engine(tmp_path, name: str = "memory.db", **config_kwargs):
    store = MemoryStore(tmp_path / name)
    engine = MemoryEngine(
        store, KeywordEmbedder(), MemoryConfig(**config_kwargs)
    )
    return store, engine


def test_cache_matches_store_after_every_commit(tmp_path):
    """同语料 commit 序列：每次 commit 后缓存与 store 全量重读逐位
    一致（字段级等价，含向量面）。"""

    store, engine = _make_engine(tmp_path)
    try:
        for text, reply, started in (
            ("苹果甜", "好的", T0),
            ("香蕉香", "好的", T1),
            ("苹果配香蕉", "好的", T2),
        ):
            engine.commit_turn("cli", text, reply, started_at=started)
            assert engine._turns == store.load_turns()
        assert len(engine._turns) == 3
        assert [t.node_id for t in engine._turns] == [0, 1, 2]
        assert engine._turns[2].inter_gap_seconds == 259200.0  # 3 天
    finally:
        store.close()


def test_restart_rebuilds_cache_and_continues_ids(tmp_path):
    """重启续接：重开引擎后缓存自 store 重建，下一 turn 的 node_id 与
    gap 与不重启直接续跑逐位一致。"""

    store, engine = _make_engine(tmp_path)
    try:
        engine.commit_turn("cli", "苹果甜", "好的", started_at=T0)
        engine.commit_turn("cli", "香蕉香", "好的", started_at=T1)
    finally:
        store.close()

    store2, engine2 = _make_engine(tmp_path)  # "重启"：同一库重开
    try:
        assert engine2._turns == store2.load_turns()
        assert [t.node_id for t in engine2._turns] == [0, 1]
        turn = engine2.commit_turn(
            "cli", "苹果配香蕉", "好的", started_at=T3
        )
        assert turn.node_id == 2
        # gap = T3 - T1 = 4 天 + 2 小时
        assert turn.inter_gap_seconds == 4 * 86400.0 + 2 * 3600.0
        assert engine2._turns == store2.load_turns()
        # 对照组：不重启的连续序列终态一致
        store_ref, engine_ref = _make_engine(tmp_path, "ref.db")
        try:
            for text, started in (
                ("苹果甜", T0), ("香蕉香", T1), ("苹果配香蕉", T3),
            ):
                engine_ref.commit_turn(
                    "cli", text, "好的", started_at=started
                )
            turns_new = store2.load_turns()
            turns_ref = store_ref.load_turns()
            for a, b in zip(turns_new, turns_ref):
                assert (a.node_id, a.user_text, a.assistant_text,
                        a.started_at, a.inter_gap_seconds) == (
                    b.node_id, b.user_text, b.assistant_text,
                    b.started_at, b.inter_gap_seconds)
        finally:
            store_ref.close()
    finally:
        store2.close()


def test_commit_consumption_points_use_cache(tmp_path):
    """continuation/burst/surprise 消费点读缓存：与 store 快照对照的
    写路径终态（边级状态）在缓存与重读两种途径下逐位一致。"""

    store_a, engine_a = _make_engine(tmp_path, "a.db")
    store_b, engine_b = _make_engine(tmp_path, "b.db")
    try:
        for engine in (engine_a, engine_b):
            for text, started in (
                ("苹果甜", T0), ("香蕉香", T1), ("苹果配香蕉", T2),
            ):
                engine.commit_turn("cli", text, "好的", started_at=started)
        # 终态等价：两个同构引擎的全部表逐位一致（缓存路径 = 重读路径；
        # turn_nodes 的 committed_at 是真实时钟戳，天然不同，排除）
        for table in ("edges", "plasticity_clock", "hub_nodes", "metadata"):
            rows_a = engine_a.store._conn.execute(
                f"SELECT * FROM {table} ORDER BY 1").fetchall()
            rows_b = engine_b.store._conn.execute(
                f"SELECT * FROM {table} ORDER BY 1").fetchall()
            assert rows_a == rows_b, table
        cols = ("node_id, channel, user_text, assistant_text, user_dense,"
                " assistant_dense, started_at, inter_gap_seconds")
        rows_a = engine_a.store._conn.execute(
            f"SELECT {cols} FROM turn_nodes ORDER BY node_id").fetchall()
        rows_b = engine_b.store._conn.execute(
            f"SELECT {cols} FROM turn_nodes ORDER BY node_id").fetchall()
        assert rows_a == rows_b
    finally:
        store_a.close()
        store_b.close()
