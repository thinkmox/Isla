"""表达投递结算账本（PLAN-subjectivity-audit-fix P1，纯 stdlib sqlite）。

把「入队」与「真实投递」拆开：publish_inbound 返回只代表进入 inbound
队列，不代表 provider 生成成功或渠道真实投递成功。表达生命周期：

    queued（入队） → generated（出站定稿就绪） → delivered（渠道真实
                      ├→ generation_failed（provider 异常/空回复/中断/
                      │    发送成功）        质量稿缺失）
                      └→ delivery_failed（渠道发送失败）

generated 的含义按路径分两种（PLAN-subjectivity-final-loop P1）：旧
programmatic 路径=AgentLoop 生成成功；final expression 路径=插件内
已过质量检查的定稿进入出站分发（零 provider 调用，文本即最终文本）。

结算纪律（审计修复的语义核心）：

- **只有 delivered 回执才结算表达**——mark_expressed、
  governance.mark_pushed、affect.record_push、推送计数全部由 delivered
  回执驱动；queued/generated 不结束表达状态，不推进任何治理计数。
- **结算幂等**：delivered / generation_failed / delivery_failed 都是
  终态，同一 expression_id 只结算一次（重复回执返回 False）。
- provider 异常、空回复、渠道失败不得标记 expressed，也不得增加推送
  计数——失败进账本留痕（expression_delivery_failure_rate 数据源）。

账本独立 sqlite（默认 data/expression_delivery.db，路径可注入）；时钟
经参数注入（now → ISO 串落盘，self_state 同款离线测试手法）；损坏库
文件首个 execute 即抛 sqlite3.DatabaseError（fail-loud）。
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

# 生命周期状态（CHECK 白名单一次定准）
STATUS_QUEUED = "queued"
STATUS_GENERATED = "generated"
STATUS_DELIVERED = "delivered"
STATUS_GENERATION_FAILED = "generation_failed"
STATUS_DELIVERY_FAILED = "delivery_failed"

# 终态（结算域之外——重复回执一律抑制）
_TERMINAL_STATUSES = (STATUS_DELIVERED, STATUS_GENERATION_FAILED,
                      STATUS_DELIVERY_FAILED)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS expression_deliveries (
    expression_id TEXT PRIMARY KEY,
    source TEXT NOT NULL DEFAULT '',
    state_id TEXT NOT NULL DEFAULT '',
    intent_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK (status IN
      ('queued','generated','delivered','generation_failed',
       'delivery_failed')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    settled_at TEXT,
    detail TEXT
)
"""

# 表达路径 metadata 列（PLAN-subjectivity-final-loop P2：每条主动表
# 达经 expression_id 可追踪路径——expression_path/fallback_reason 随
# prepare 落账）。旧库零破坏迁移（pragma 守卫增列，reactions 同款）。
_METADATA_MIGRATION_SQL = (
    "ALTER TABLE expression_deliveries ADD COLUMN metadata_json TEXT")


def _iso(now: float | None) -> str:
    if now is None:
        now = datetime.now().timestamp()
    return datetime.fromtimestamp(now).isoformat(timespec="seconds")


class ExpressionDeliveryLedger:
    """表达投递账本：expression_deliveries 单表（路径注入）。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else Path(
            "data/expression_delivery.db")
        if str(self.db_path) != ":memory:":
            # :memory: 是 sqlite 进程内库（插件直构兜底），不做目录落盘
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # 损坏文件首个 execute 即抛 sqlite3.DatabaseError——fail-loud
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_SCHEMA)
        cols = {r[1] for r in self._conn.execute(
            "PRAGMA table_info(expression_deliveries)").fetchall()}
        if "metadata_json" not in cols:
            self._conn.execute(_METADATA_MIGRATION_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ── 记账 ─────────────────────────────────────────────────────

    def prepare(self, expression_id: str, *, source: str = "",
                state_id: str = "", intent_id: str = "",
                metadata: dict | None = None,
                now: float | None = None) -> None:
        """入队记账（queued 起点）。INSERT OR IGNORE：同 expression_id
        重复 prepare 幂等保留首行（发布面重试不重置生命周期）。
        metadata：表达路径溯源（expression_path/fallback_reason，
        PLAN-subjectivity-final-loop P2——经 expression_id 可追踪路径
        与最终结果）。"""
        now_iso = _iso(now)
        self._conn.execute(
            "INSERT OR IGNORE INTO expression_deliveries"
            " (expression_id, source, state_id, intent_id, status,"
            "  created_at, updated_at, settled_at, detail, metadata_json)"
            " VALUES (?, ?, ?, ?, 'queued', ?, ?, NULL, NULL, ?)",
            (str(expression_id), str(source or ""), str(state_id or ""),
             str(intent_id or ""), now_iso, now_iso,
             json.dumps(dict(metadata), ensure_ascii=False)
             if metadata else None))
        self._conn.commit()

    def mark_generated(self, expression_id: str, *,
                       now: float | None = None) -> bool:
        """agent 生成成功（queued→generated）。已是 generated 或更后
        返回 False（幂等）；行不存在返回 False。"""
        return self._transition(expression_id, STATUS_GENERATED, now=now)

    def settle_delivered(self, expression_id: str, *,
                         now: float | None = None,
                         detail: str = "") -> bool:
        """渠道真实投递成功结算（唯一触发 mark_expressed/治理记账的
        状态）。返回 True 仅当本次是首次结算（幂等锚）。"""
        return self._settle(expression_id, STATUS_DELIVERED, now=now,
                            detail=detail)

    def settle_failed(self, expression_id: str, *, stage: str,
                      now: float | None = None, detail: str = "") -> bool:
        """失败留痕（generation_failed / delivery_failed）；不结算表达
        ——失败进账本只作观测，状态照旧后台。返回 True 仅当首次。"""
        if stage not in (STATUS_GENERATION_FAILED, STATUS_DELIVERY_FAILED):
            raise ValueError(
                f"失败阶段非法: {stage!r}（合法: "
                f"{STATUS_GENERATION_FAILED}, {STATUS_DELIVERY_FAILED}）")
        return self._settle(expression_id, stage, now=now, detail=detail)

    # ── 读取 ─────────────────────────────────────────────────────

    def get(self, expression_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM expression_deliveries WHERE expression_id = ?",
            (str(expression_id),)).fetchone()
        if row is None:
            return None
        out = dict(row)
        out["metadata"] = (json.loads(out["metadata_json"])
                           if out.get("metadata_json") else {})
        return out

    def counts(self) -> dict:
        """按状态计数（queued_to_delivered_rate 等指标的数据源）。"""
        rows = self._conn.execute(
            "SELECT status, COUNT(*) AS n FROM expression_deliveries"
            " GROUP BY status").fetchall()
        out = {status: 0 for status in
               (STATUS_QUEUED, STATUS_GENERATED, STATUS_DELIVERED,
                STATUS_GENERATION_FAILED, STATUS_DELIVERY_FAILED)}
        for row in rows:
            out[row["status"]] = int(row["n"])
        return out

    def in_flight(self, source: str | None = None) -> int:
        """在途表达数（queued/generated 未结算）——日上限占用面；
        source 过滤可选（wake/exploration 各自只看自己的在途量）。"""
        sql = ("SELECT COUNT(*) FROM expression_deliveries"
               " WHERE status IN (?, ?)")
        params: list = [STATUS_QUEUED, STATUS_GENERATED]
        if source is not None:
            sql += " AND source = ?"
            params.append(str(source))
        return int(self._conn.execute(sql, params).fetchone()[0])

    # ── 内部 ─────────────────────────────────────────────────────

    def _transition(self, expression_id: str, target: str, *,
                    now: float | None) -> bool:
        cur = self._conn.execute(
            "UPDATE expression_deliveries SET status = ?, updated_at = ?"
            " WHERE expression_id = ? AND status = ?",
            (target, _iso(now), str(expression_id), STATUS_QUEUED))
        self._conn.commit()
        return cur.rowcount > 0

    def _settle(self, expression_id: str, target: str, *, now,
                detail: str) -> bool:
        cur = self._conn.execute(
            "UPDATE expression_deliveries SET status = ?, updated_at = ?,"
            " settled_at = ?, detail = ?"
            " WHERE expression_id = ? AND status IN (?, ?)",
            (target, _iso(now), _iso(now), str(detail or ""),
             str(expression_id), STATUS_QUEUED, STATUS_GENERATED))
        self._conn.commit()
        return cur.rowcount > 0
