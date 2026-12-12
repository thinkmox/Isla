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

# ── 已投递分享记录（PLAN-proactive-continuity-expression step3）────
# 有界的「分享.context」记录：成功投递的主动分享关联目标
# (channel, chat_id)、assistant seq、定稿与当时反应素材——用户追问
# 「十七天是什么」时能找回事件背景。与 expression_deliveries 同库：
# 插件在 prepare 时落上下文（record_share_context），AgentLoop 在
# delivered 回执时补 seq/目标/投递时间（mark_share_delivered）；
# 失败投递永不带 delivered_at（recent 读端只取已投递）。行数有界
# （MAX_SHARE_RECORDS，超出按时间锚淘汰最旧）。
_SHARE_RECORDS_SCHEMA = """
CREATE TABLE IF NOT EXISTS share_records (
    expression_id TEXT PRIMARY KEY,
    source TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL DEFAULT '',
    chat_id TEXT NOT NULL DEFAULT '',
    seq INTEGER,
    content TEXT NOT NULL DEFAULT '',
    source_ref TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    stance TEXT NOT NULL DEFAULT '',
    doubt TEXT NOT NULL DEFAULT '',
    state_id TEXT NOT NULL DEFAULT '',
    intent_id TEXT NOT NULL DEFAULT '',
    prepared_at TEXT NOT NULL,
    delivered_at TEXT
)
"""

# 记录上限（全表；recent 读端按目标过滤——单目标可见量自然更小）。
MAX_SHARE_RECORDS = 200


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
        self._conn.execute(_SHARE_RECORDS_SCHEMA)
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

    def repair_from_authority(self, expression_id: str, status: str, *,
                              now: float | None = None,
                              detail: str = "") -> bool:
        """镜像修复（PLAN-proactive-authoritative-settlement §三：账
        本与权威状态冲突时按权威证据修复，不静默吞掉真实结果）——终
        态互转直改 + repair 痕迹；仅权威协调器在检测到镜像冲突时调用
        （正常镜像同步走 settle_delivered/settle_failed 的幂等首写）。
        返回是否发生修复。"""
        if status not in _TERMINAL_STATUSES:
            raise ValueError(f"修复目标非法: {status!r}")
        cur = self._conn.execute(
            "UPDATE expression_deliveries SET status = ?, updated_at = ?,"
            " settled_at = ?, detail = ? WHERE expression_id = ?",
            (status, _iso(now), _iso(now),
             str(detail or "repair_from_authority"),
             str(expression_id)))
        self._conn.commit()
        return cur.rowcount > 0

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

    def latest_delivered_at(self, source: str) -> float | None:
        """Return the latest successful settlement time for this source."""
        settled_at = self._conn.execute(
            "SELECT MAX(settled_at) FROM expression_deliveries"
            " WHERE source = ? AND status = ?",
            (source, STATUS_DELIVERED)).fetchone()[0]
        return datetime.fromisoformat(settled_at).timestamp() if settled_at else None

    def in_flight(self, source: str | None = None,
                  today: str | None = None) -> int:
        """在途表达数（queued/generated 未结算）——日上限占用面；
        source 过滤可选（wake/exploration 各自只看自己的在途量）。

        today（PLAN step2：在途额度按日期计算）非 None 时只计创建日
        为该本地日期（YYYY-MM-DD）的在旧行——崩溃滞留的陈旧 pending
        不永久占所有未来日额度（跨日后自然释放；不自动重发未知送达
        消息）。None 保持全量在途语义（兼容面）。"""
        sql = ("SELECT COUNT(*) FROM expression_deliveries"
               " WHERE status IN (?, ?)")
        params: list = [STATUS_QUEUED, STATUS_GENERATED]
        if source is not None:
            sql += " AND source = ?"
            params.append(str(source))
        if today is not None:
            sql += " AND substr(created_at, 1, 10) = ?"
            params.append(str(today))
        return int(self._conn.execute(sql, params).fetchone()[0])

    # ── 已投递分享记录（step3 连续性检索面） ─────────────────────

    def record_share_context(self, expression_id: str, *, source: str,
                             channel: str, chat_id: str, content: str,
                             source_ref: str = "", title: str = "",
                             summary: str = "", stance: str = "",
                             doubt: str = "", state_id: str = "",
                             intent_id: str = "",
                             now: float | None = None) -> None:
        """prepare 时落分享上下文（INSERT OR IGNORE 幂等——发布面重试
        不重置首行）：定稿 + 目标 + 来源（source_ref=mail_id/intent_id）
        + 当时反应素材（stance/doubt）。delivered_at 此处必空——只有
        真实投递回执才补（失败/在途记录不得冒充已投递）。"""
        self._conn.execute(
            "INSERT OR IGNORE INTO share_records"
            " (expression_id, source, channel, chat_id, seq, content,"
            "  source_ref, title, summary, stance, doubt, state_id,"
            "  intent_id, prepared_at, delivered_at)"
            " VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
            (str(expression_id), str(source or ""), str(channel or ""),
             str(chat_id or ""), str(content or ""), str(source_ref or ""),
             str(title or ""), str(summary or ""), str(stance or ""),
             str(doubt or ""), str(state_id or ""), str(intent_id or ""),
             _iso(now)))
        self._prune_share_records()
        self._conn.commit()

    def mark_share_delivered(self, expression_id: str, *, channel: str,
                             chat_id: str, seq: int | None,
                             now: float | None = None) -> bool:
        """delivered 回执时结算分享记录：补 seq/目标/投递时间。幂等语
        义：delivered_at 首写 wins（重复回执不翻时间）；seq/channel/
        chat_id 只在空位时回填（AgentLoop 先到带权威 seq，兜底调用后
        到不覆盖）。行不存在时以最小行落（上下文缺失不阻断结算）。
        返回是否本次首次结算。"""
        now_iso = _iso(now)
        self._conn.execute(
            "INSERT OR IGNORE INTO share_records"
            " (expression_id, source, channel, chat_id, seq, content,"
            "  prepared_at, delivered_at) VALUES (?, '', ?, ?, ?, '', ?, NULL)",
            (str(expression_id), str(channel or ""), str(chat_id or ""),
             int(seq) if seq is not None else None, now_iso))
        cur = self._conn.execute(
            "UPDATE share_records SET delivered_at = ?,"
            " seq = COALESCE(seq, ?),"
            " channel = CASE WHEN channel = '' THEN ? ELSE channel END,"
            " chat_id = CASE WHEN chat_id = '' THEN ? ELSE chat_id END"
            " WHERE expression_id = ? AND delivered_at IS NULL",
            (now_iso, int(seq) if seq is not None else None,
             str(channel or ""), str(chat_id or ""), str(expression_id)))
        self._prune_share_records()
        self._conn.commit()
        return cur.rowcount > 0

    def attach_share_target(self, expression_id: str, *, channel: str,
                            chat_id: str, seq: int | None,
                            now: float | None = None) -> None:
        """落库时即持久目标关联（REVIEW P1：恢复/对账的目标过滤依据—
        —关联不能等回执，回执可能永不到来）。INSERT OR IGNORE + 空位
        回填，**不触碰 delivered_at**——投递与否只由回执结算。"""
        self._conn.execute(
            "INSERT OR IGNORE INTO share_records"
            " (expression_id, source, channel, chat_id, seq, content,"
            "  prepared_at, delivered_at)"
            " VALUES (?, '', ?, ?, ?, '', ?, NULL)",
            (str(expression_id), str(channel or ""), str(chat_id or ""),
             int(seq) if seq is not None else None, _iso(now)))
        self._conn.execute(
            "UPDATE share_records SET"
            " seq = COALESCE(seq, ?),"
            " channel = CASE WHEN channel = '' THEN ? ELSE channel END,"
            " chat_id = CASE WHEN chat_id = '' THEN ? ELSE chat_id END"
            " WHERE expression_id = ?",
            (int(seq) if seq is not None else None, str(channel or ""),
             str(chat_id or ""), str(expression_id)))
        self._prune_share_records()
        self._conn.commit()

    def get_share_by_event(self, channel: str, seq: int) -> dict | None:
        """事件 (channel, seq) → 分享记录（含未投递行——目标过滤需要
        完整关联面）；无关联返回 None。"""
        row = self._conn.execute(
            "SELECT * FROM share_records WHERE channel = ? AND seq = ?"
            " ORDER BY COALESCE(delivered_at, prepared_at) DESC,"
            " expression_id DESC LIMIT 1",
            (str(channel or ""), int(seq))).fetchone()
        return self._share_row(row) if row is not None else None

    def recent_delivered_shares(self, channel: str, chat_id: str,
                                limit: int = 3) -> list:
        """某目标的最近已投递分享（delivered_at 降序）；失败/在途记录
        永不出现（delivered_at 空即不可见）。目标隔离：channel+chat_id
        精确匹配。"""
        rows = self._conn.execute(
            "SELECT * FROM share_records WHERE channel = ? AND chat_id = ?"
            " AND delivered_at IS NOT NULL"
            " ORDER BY delivered_at DESC, expression_id DESC LIMIT ?",
            (str(channel or ""), str(chat_id or ""),
             max(0, int(limit)))).fetchall()
        return [self._share_row(r) for r in rows]

    def get_share(self, expression_id: str) -> dict | None:
        """按 expression_id 取分享记录（含未投递——审计面）。"""
        row = self._conn.execute(
            "SELECT * FROM share_records WHERE expression_id = ?",
            (str(expression_id),)).fetchone()
        return self._share_row(row) if row is not None else None

    def search_shares(self, query: str, *, channel: str | None = None,
                      chat_id: str | None = None,
                      limit: int = 5) -> list:
        """按关键词查已投递分享（content/title/summary 的 LIKE 子串，
        不区分大小写；空查询返回空——不给全量导出口）。供 recall_share
        工具查回较早分享（原文/标题检索）。LIKE 的 %/_ 按**字面**子串
        转义（身份收口设计三：普通文本不得被当作通配符；候选仍需回
        事件库核验，本查询只产候选）。"""
        needle = str(query or "").strip().casefold()
        if not needle:
            return []
        escaped = (needle.replace("\\", "\\\\")
                   .replace("%", "\\%").replace("_", "\\_"))
        like = f"%{escaped}%"
        sql = ("SELECT * FROM share_records WHERE delivered_at IS NOT NULL"
               " AND (lower(content) LIKE ? ESCAPE '\\'"
               " OR lower(title) LIKE ? ESCAPE '\\'"
               " OR lower(summary) LIKE ? ESCAPE '\\')")
        params: list = [like, like, like]
        if channel is not None:
            sql += " AND channel = ?"
            params.append(str(channel))
        if chat_id is not None:
            sql += " AND chat_id = ?"
            params.append(str(chat_id))
        sql += " ORDER BY delivered_at DESC, expression_id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        return [self._share_row(r) for r in
                self._conn.execute(sql, params).fetchall()]

    @staticmethod
    def _share_row(row) -> dict:
        out = dict(row)
        out["seq"] = int(out["seq"]) if out.get("seq") is not None else None
        return out

    def _prune_share_records(self) -> None:
        """有界化：超出 MAX_SHARE_RECORDS 淘汰时间锚最旧行（delivered
        优先保留语义由时间锚自然体现——未投递行 prepared_at 不随回执
        推进，最旧最先淘汰）。"""
        self._conn.execute(
            "DELETE FROM share_records WHERE expression_id NOT IN"
            " (SELECT expression_id FROM share_records"
            "  ORDER BY COALESCE(delivered_at, prepared_at) DESC"
            "  LIMIT ?)", (int(MAX_SHARE_RECORDS),))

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
