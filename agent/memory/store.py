"""图记忆单库存储（sqlite3）。

常规设计三库（turn 索引 / 记忆快照 / 稀疏索引）在 Isla 合为一库，
表结构精简自 infrastructure/persistence.py 的 _SCHEMA。向量以
float32 BLOB 存取（stdlib array，不引入 numpy）。三态在边级：
edges.weight / edges.resource / edges.plasticity_threshold。
"""
from __future__ import annotations

import sqlite3
from array import array
from datetime import datetime, timezone
from pathlib import Path

from .model import Edge, HubRecord, PlasticityClock, Turn

_SCHEMA = """
CREATE TABLE IF NOT EXISTS turn_nodes (
    node_id INTEGER PRIMARY KEY,
    turn_id TEXT NOT NULL UNIQUE,
    channel TEXT NOT NULL,
    user_text TEXT NOT NULL,
    assistant_text TEXT NOT NULL,
    user_dense BLOB,
    assistant_dense BLOB,
    started_at TEXT NOT NULL,
    committed_at TEXT NOT NULL,
    inter_gap_seconds REAL
);

CREATE TABLE IF NOT EXISTS edges (
    edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source INTEGER NOT NULL,
    target INTEGER NOT NULL,
    kind INTEGER NOT NULL CHECK(kind IN (0, 1, 2)),
    weight REAL NOT NULL CHECK(weight >= 0.0 AND weight <= 1.0),
    resource REAL NOT NULL CHECK(resource >= 0.0 AND resource <= 1.0),
    plasticity_threshold REAL NOT NULL
        CHECK(plasticity_threshold >= 0.0 AND plasticity_threshold <= 1.0),
    observed_credit REAL NOT NULL DEFAULT 0.0,
    recurrent_credit REAL NOT NULL DEFAULT 0.0,
    support_credit REAL NOT NULL DEFAULT 0.0,
    independent_credit REAL NOT NULL DEFAULT 0.0,
    last_support_seconds REAL NOT NULL DEFAULT 0.0,
    last_stimulated_seconds REAL NOT NULL DEFAULT 0.0,
    created_event INTEGER NOT NULL,
    last_updated INTEGER NOT NULL,
    UNIQUE(source, target, kind)
);

CREATE INDEX IF NOT EXISTS ix_edges_source ON edges(source, kind);
CREATE INDEX IF NOT EXISTS ix_edges_target ON edges(target, kind);

CREATE TABLE IF NOT EXISTS plasticity_clock (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    elapsed_seconds REAL NOT NULL,
    short_log_gap REAL,
    long_log_gap REAL,
    short_gap_count INTEGER NOT NULL DEFAULT 0,
    long_gap_count INTEGER NOT NULL DEFAULT 0,
    short_recurrence_log_gap REAL,
    long_recurrence_log_gap REAL,
    short_recurrence_log_m2 REAL NOT NULL DEFAULT 0.0,
    long_recurrence_log_m2 REAL NOT NULL DEFAULT 0.0,
    short_recurrence_weight REAL NOT NULL DEFAULT 0.0,
    long_recurrence_weight REAL NOT NULL DEFAULT 0.0,
    recurrence_log_mean REAL,
    recurrence_log_m2 REAL NOT NULL DEFAULT 0.0,
    recurrence_weight REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS embeddings_cache (
    content_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    embedding BLOB NOT NULL,
    dim INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (content_hash, model)
);

CREATE TABLE IF NOT EXISTS hub_nodes (
    node_id INTEGER PRIMARY KEY,
    created_event INTEGER NOT NULL,
    threshold REAL NOT NULL,
    innovation_mass REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event TEXT NOT NULL CHECK(event IN ('recall', 'cited')),
    node_id INTEGER NOT NULL,
    channel TEXT,
    turn_id TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_memory_usage_node ON memory_usage(node_id, event);
"""


def dump_vector(vector: tuple[float, ...] | None) -> bytes | None:
    """L2 归一化 float32 向量 → BLOB。"""

    if vector is None:
        return None
    return array("f", vector).tobytes()


def load_vector(blob: bytes | None) -> tuple[float, ...] | None:
    """BLOB → float32 序列（float32 精度，读回为 Python float 元组）。"""

    if blob is None:
        return None
    values = array("f")
    values.frombytes(blob)
    return tuple(float(v) for v in values)


class MemoryStore:
    """单个 sqlite 库承载全部记忆状态（路径可注入，测试用临时库）。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ── turn 节点 ─────────────────────────────────────────────────

    def upsert_turn(self, turn: Turn) -> None:
        self._conn.execute(
            """
            INSERT INTO turn_nodes (
                node_id, turn_id, channel, user_text, assistant_text,
                user_dense, assistant_dense, started_at, committed_at,
                inter_gap_seconds
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(node_id) DO UPDATE SET
                turn_id = excluded.turn_id,
                channel = excluded.channel,
                user_text = excluded.user_text,
                assistant_text = excluded.assistant_text,
                user_dense = excluded.user_dense,
                assistant_dense = excluded.assistant_dense,
                started_at = excluded.started_at,
                committed_at = excluded.committed_at,
                inter_gap_seconds = excluded.inter_gap_seconds
            """,
            (
                turn.node_id, turn.turn_id, turn.channel,
                turn.user_text, turn.assistant_text,
                dump_vector(turn.user_dense), dump_vector(turn.assistant_dense),
                turn.started_at, turn.committed_at, turn.inter_gap_seconds,
            ),
        )
        self._conn.commit()

    def load_turns(self) -> list[Turn]:
        rows = self._conn.execute(
            """
            SELECT node_id, turn_id, channel, user_text, assistant_text,
                   user_dense, assistant_dense, started_at, committed_at,
                   inter_gap_seconds
            FROM turn_nodes ORDER BY node_id
            """
        ).fetchall()
        return [
            Turn(
                node_id=row[0], turn_id=row[1], channel=row[2],
                user_text=row[3], assistant_text=row[4],
                user_dense=load_vector(row[5]),
                assistant_dense=load_vector(row[6]),
                started_at=row[7], committed_at=row[8],
                inter_gap_seconds=row[9],
            )
            for row in rows
        ]

    def turn_count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM turn_nodes").fetchone()
        return int(row[0])

    # ── 边 ────────────────────────────────────────────────────────

    def upsert_edge(self, edge: Edge) -> int:
        """按 (source, target, kind) 幂等写入整条边，返回 edge_id。"""

        row = self._conn.execute(
            "SELECT edge_id FROM edges WHERE source = ? AND target = ? AND kind = ?",
            (edge.source, edge.target, edge.kind),
        ).fetchone()
        if row is None:
            cur = self._conn.execute(
                """
                INSERT INTO edges (
                    source, target, kind, weight, resource, plasticity_threshold,
                    observed_credit, recurrent_credit, support_credit,
                    independent_credit, last_support_seconds,
                    last_stimulated_seconds, created_event, last_updated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._edge_params(edge),
            )
            edge.edge_id = int(cur.lastrowid)
        else:
            edge.edge_id = int(row[0])
            self._conn.execute(
                """
                UPDATE edges SET
                    weight = ?, resource = ?, plasticity_threshold = ?,
                    observed_credit = ?, recurrent_credit = ?, support_credit = ?,
                    independent_credit = ?, last_support_seconds = ?,
                    last_stimulated_seconds = ?, created_event = ?, last_updated = ?
                WHERE edge_id = ?
                """,
                (*self._edge_state_params(edge), edge.edge_id),
            )
        self._conn.commit()
        return edge.edge_id

    def update_edge(self, edge: Edge) -> None:
        """按 edge_id 更新边级状态（学习路径用，不改拓扑）。"""

        if edge.edge_id is None:
            raise ValueError("update_edge 需要 edge_id；新边请用 upsert_edge")
        cur = self._conn.execute(
            """
            UPDATE edges SET
                weight = ?, resource = ?, plasticity_threshold = ?,
                observed_credit = ?, recurrent_credit = ?, support_credit = ?,
                independent_credit = ?, last_support_seconds = ?,
                last_stimulated_seconds = ?, created_event = ?, last_updated = ?
            WHERE edge_id = ?
            """,
            (*self._edge_state_params(edge), edge.edge_id),
        )
        if cur.rowcount == 0:
            raise ValueError(f"edge_id 不存在: {edge.edge_id}")
        self._conn.commit()

    def update_edges(self, edges: list[Edge]) -> None:
        """按 edge_id 批量更新边级状态（单事务一次 commit）。

        逐条 UPDATE 复用 update_edge 的 SQL 与校验（edge_id 缺失或不存在
        抛 ValueError），整体只提交一次；空列表 no-op。opt9-memory-batch：
        修 commit_turn 热路径逐条 commit 的 O(n²) 落盘；边终态与更新
        顺序无关（字段值均来自调用方内存态）。
        """
        if not edges:
            return
        for edge in edges:
            if edge.edge_id is None:
                raise ValueError("update_edge 需要 edge_id；新边请用 upsert_edge")
        try:
            for edge in edges:
                cur = self._conn.execute(
                    """
                    UPDATE edges SET
                        weight = ?, resource = ?, plasticity_threshold = ?,
                        observed_credit = ?, recurrent_credit = ?, support_credit = ?,
                        independent_credit = ?, last_support_seconds = ?,
                        last_stimulated_seconds = ?, created_event = ?, last_updated = ?
                    WHERE edge_id = ?
                    """,
                    (*self._edge_state_params(edge), edge.edge_id),
                )
                if cur.rowcount == 0:
                    raise ValueError(f"edge_id 不存在: {edge.edge_id}")
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def load_edges(self) -> list[Edge]:
        rows = self._conn.execute(
            """
            SELECT edge_id, source, target, kind, weight, resource,
                   plasticity_threshold, observed_credit, recurrent_credit,
                   support_credit, independent_credit, last_support_seconds,
                   last_stimulated_seconds, created_event, last_updated
            FROM edges ORDER BY edge_id
            """
        ).fetchall()
        return [
            Edge(
                edge_id=row[0], source=row[1], target=row[2], kind=row[3],
                weight=row[4], resource=row[5], plasticity_threshold=row[6],
                observed_credit=row[7], recurrent_credit=row[8],
                support_credit=row[9], independent_credit=row[10],
                last_support_seconds=row[11], last_stimulated_seconds=row[12],
                created_event=row[13], last_updated=row[14],
            )
            for row in rows
        ]

    @staticmethod
    def _edge_params(edge: Edge) -> tuple:
        return (
            edge.source, edge.target, edge.kind,
            *MemoryStore._edge_state_params(edge),
        )

    @staticmethod
    def _edge_state_params(edge: Edge) -> tuple:
        return (
            edge.weight, edge.resource, edge.plasticity_threshold,
            edge.observed_credit, edge.recurrent_credit,
            edge.support_credit, edge.independent_credit,
            edge.last_support_seconds, edge.last_stimulated_seconds,
            edge.created_event, edge.last_updated,
        )

    # ── 塑性时钟 ──────────────────────────────────────────────────

    def get_or_init_clock(self) -> PlasticityClock:
        row = self._conn.execute(
            "SELECT * FROM plasticity_clock WHERE singleton = 1"
        ).fetchone()
        if row is not None:
            return self._clock_from_row(row)
        clock = PlasticityClock()
        self.save_clock(clock)
        return clock

    def save_clock(self, clock: PlasticityClock) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO plasticity_clock (
                singleton, elapsed_seconds, short_log_gap, long_log_gap,
                short_gap_count, long_gap_count,
                short_recurrence_log_gap, long_recurrence_log_gap,
                short_recurrence_log_m2, long_recurrence_log_m2,
                short_recurrence_weight, long_recurrence_weight,
                recurrence_log_mean, recurrence_log_m2, recurrence_weight
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clock.elapsed_seconds, clock.short_log_gap, clock.long_log_gap,
                clock.short_gap_count, clock.long_gap_count,
                clock.short_recurrence_log_gap, clock.long_recurrence_log_gap,
                clock.short_recurrence_log_m2, clock.long_recurrence_log_m2,
                clock.short_recurrence_weight, clock.long_recurrence_weight,
                clock.recurrence_log_mean, clock.recurrence_log_m2,
                clock.recurrence_weight,
            ),
        )
        self._conn.commit()

    @staticmethod
    def _clock_from_row(row: sqlite3.Row | tuple) -> PlasticityClock:
        return PlasticityClock(
            elapsed_seconds=row[1], short_log_gap=row[2], long_log_gap=row[3],
            short_gap_count=row[4], long_gap_count=row[5],
            short_recurrence_log_gap=row[6], long_recurrence_log_gap=row[7],
            short_recurrence_log_m2=row[8], long_recurrence_log_m2=row[9],
            short_recurrence_weight=row[10], long_recurrence_weight=row[11],
            recurrence_log_mean=row[12], recurrence_log_m2=row[13],
            recurrence_weight=row[14],
        )

    # ── 元数据 ────────────────────────────────────────────────────

    def set_metadata(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            (key, value),
        )
        self._conn.commit()

    def get_metadata(self, key: str) -> str | None:
        row = self._conn.execute(
            "SELECT value FROM metadata WHERE key = ?", (key,)
        ).fetchone()
        return None if row is None else str(row[0])

    # ── 向量缓存（语义照搬 session/embedding_store.py）────────────

    def get_cached_embedding(
        self, content_hash: str, model: str
    ) -> tuple[float, ...] | None:
        """命中须 content_hash 一致；取回长度与 dim 失配时视为未命中（重算）。"""

        row = self._conn.execute(
            "SELECT embedding, dim FROM embeddings_cache "
            "WHERE content_hash = ? AND model = ?",
            (content_hash, model),
        ).fetchone()
        if row is None:
            return None
        vector = load_vector(row[0])
        if vector is None or len(vector) != int(row[1]):
            return None
        return vector

    def put_cached_embedding(
        self, content_hash: str, model: str, vector: tuple[float, ...]
    ) -> None:
        if not vector:
            raise ValueError("缓存向量不能为空")
        self._conn.execute(
            """
            INSERT OR REPLACE INTO embeddings_cache
                (content_hash, model, embedding, dim, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                content_hash, model, dump_vector(vector), len(vector),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self._conn.commit()

    # ── usage 审计（night15-citation：只加不改，追加式记录）──────

    def record_usage(
        self,
        event: str,
        node_id: int,
        channel: str | None = None,
        turn_id: str | None = None,
        created_at: str | None = None,
    ) -> None:
        """记录一条 usage 事件（recall=召回曝光 / cited=回复引用）。

        追加式只写不改；event 非法在此 fail-loud（调用方插件层容错）。
        """
        if event not in ("recall", "cited"):
            raise ValueError(f"event 必须为 'recall'/'cited'，实际 {event!r}")
        self._conn.execute(
            """
            INSERT INTO memory_usage (event, node_id, channel, turn_id, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                event, node_id, channel, turn_id,
                created_at or datetime.now(timezone.utc).isoformat(),
            ),
        )
        self._conn.commit()

    def list_recent(self, limit: int = 50) -> list[dict]:
        """最近 limit 条 usage（按写入序倒序），字典列表（JSON 友好）。"""
        rows = self._conn.execute(
            """
            SELECT id, event, node_id, channel, turn_id, created_at
            FROM memory_usage ORDER BY id DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            {
                "id": row[0], "event": row[1], "node_id": row[2],
                "channel": row[3], "turn_id": row[4], "created_at": row[5],
            }
            for row in rows
        ]

    def count_by_node(self) -> dict[int, int]:
        """各节点被引用（cited）次数映射：node_id → 次数（未出现 = 0）。"""
        rows = self._conn.execute(
            "SELECT node_id, COUNT(*) FROM memory_usage "
            "WHERE event = 'cited' GROUP BY node_id"
        ).fetchall()
        return {int(row[0]): int(row[1]) for row in rows}

    # ── hub 印迹 ──────────────────────────────────────────────────
    def upsert_hub(self, hub: HubRecord) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO hub_nodes
                (node_id, created_event, threshold, innovation_mass)
            VALUES (?, ?, ?, ?)
            """,
            (hub.node_id, hub.created_event, hub.threshold, hub.innovation_mass),
        )
        self._conn.commit()

    def load_hubs(self) -> list[HubRecord]:
        rows = self._conn.execute(
            "SELECT node_id, created_event, threshold, innovation_mass "
            "FROM hub_nodes ORDER BY node_id"
        ).fetchall()
        # 语义照搬原 _restore_hubs：成员边从 membership 边按 target 重建
        memberships: dict[int, list[int]] = {}
        for edge_id, target in self._conn.execute(
            "SELECT edge_id, target FROM edges WHERE kind = 0 ORDER BY edge_id"
        ):
            memberships.setdefault(int(target), []).append(int(edge_id))
        return [
            HubRecord(
                node_id=row[0], created_event=row[1],
                threshold=row[2], innovation_mass=row[3],
                member_edge_ids=tuple(memberships.get(row[0], ())),
            )
            for row in rows
        ]
