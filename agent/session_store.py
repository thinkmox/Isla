"""append-only 会话事件存储（sqlite3）。

这是事件日志模型，不是聊天线程模型：一行即一条事件，
seq 为渠道内单调递增序号，delivery_status 记录投递状态。
只追加、不更新、不删除（E5 的投递状态机在此日志之上演化）；
唯一例外是投递状态结算（mark_delivery_status/settle_share_receipt）
与 /undo 的末轮删除：final expression 路径的事件先以 pending 落库、
渠道回执后原地将 delivery_status 结算为 delivered/delivery_failed/
generation_failed——正文与角色永不改写（PLAN-proactive-continuity-
expression step2：避免失败分享在重启后被恢复成「已发送」）。

事件类别与目标归属（PLAN-proactive-complete-remediation §3.1）：
events 行是历史事实的唯一权威来源，行上直接持久——

- chat_id：真实目标（普通回合=发消息的会话；分享=被投递的目标；
  绝不是 sender=wake/exploration 这类程序标识）；
- event_kind：user（普通用户）/ assistant（普通助手）/
  programmatic_task（内部程序任务书，user 角色行）/ share（主动
  分享，assistant 角色行）——模型上下文读端按它分类，不再长期依靠
  「正文是否包含标题文本」猜来源；
- expression_id：分享事件的表达 ID（非分享为 NULL）；
- delivered_at：真实投递成功时刻（只有 delivered 终态写，首写保留
  ——失败终态永不写、后到的冲突回执不覆盖已确定事实）。

归属与 pending 正文在同一条 INSERT 内原子落下（「正文已持久化而
类别/归属未落」的窗口不存在）；正文检索缓存（share_records）可以
有界淘汰，事件行上的归属至少保留到事件自身被明确清理。

身份与顺序分别负责（PLAN-proactive-identity-receipt-closure 设计一）：

- events.id 是稳定事件主键（AUTOINCREMENT），实际状态修改必须定位
  该 ID——回执结算走 settle_share_receipt（expression_id + share
  类别 + 稳定主键联合定位，读取与更新同一事务）；
- channel_sequences(channel, last_seq)：seq 分配器的高水位表。写事
  件在同一事务内分配并推进；删除事件不回退 last_seq——seq 永不复
  用。初始高水位 = max(该渠道存活行 MAX(seq), events 的
  AUTOINCREMENT 高水位)（后者 ≥ 任何渠道曾经分配过的最大 seq，包
  含已删除行）；旧缓存/摘要的可核查序号上界经
  ensure_channel_floor 由迁移工具补齐并在报告中记录来源；
- expression_identities(expression_id, first_event_id, deleted)：表
  达身份登记（精简删除标记）。同一 expression_id 只允许绑定一个事
  件；删除后身份保留（deleted=1）且不得复用于新分享（append 时
  fail-loud 拒绝）——正文缓存不承担此职责。share 类别唯一索引
  idx_events_share_expression_unique 提供库级保证（存在历史重复时
  迁移先报告、不自动挑最新）；
- share_sources(expression_id, event_id, source_kind/source_ref/
  title/summary)：与事件同库同寿命的精简来源表。新来源字段与表达
  事件原子写入；事件删除时同步删除；summary 有界保存。缓存淘汰后
  标题检索与作者确认仍有效；已删事件不能因来源表/缓存残留复活。

旧库迁移：列经 pragma 守卫幂等加列（旧行为 NULL=归属未知）；归属
未知的旧行不进入按目标的模型上下文读端（load_history 指定 chat_id
时精确匹配，NULL 行只在目标为空串时可见），回填由
tools/backfill_event_targets.py 凭可核对证据显式执行。
"""
from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Iterable
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from agent.outbound import OutboundMessage
from agent.share_context import share_context_snapshot

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    seq INTEGER,
    channel TEXT,
    role TEXT,
    content TEXT,
    delivery_status TEXT,
    created_at TEXT,
    chat_id TEXT,
    event_kind TEXT,
    expression_id TEXT,
    delivered_at TEXT
)
"""

# seq 分配器高水位（设计一：seq 永不复用——删除不回退）
_SEQ_SCHEMA = """
CREATE TABLE IF NOT EXISTS channel_sequences (
    channel TEXT PRIMARY KEY,
    last_seq INTEGER NOT NULL
)
"""

# 表达身份登记（设计一：表达 ID 唯一 + 删除后不复用）
_IDENTITY_SCHEMA = """
CREATE TABLE IF NOT EXISTS expression_identities (
    expression_id TEXT PRIMARY KEY,
    first_event_id INTEGER,
    created_at TEXT,
    deleted INTEGER NOT NULL DEFAULT 0
)
"""

# 精简来源表（设计三：与事件同寿命的标题/来源持久——缓存淘汰后
# 标题检索仍有效；summary 有界）
_SHARE_SOURCES_SCHEMA = """
CREATE TABLE IF NOT EXISTS share_sources (
    expression_id TEXT PRIMARY KEY,
    event_id INTEGER,
    source_kind TEXT NOT NULL DEFAULT '',
    source_ref TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT ''
)
"""

# 结算结果持久表（PLAN-proactive-authoritative-settlement §三）：表达
# 终态与结算结果在同一 SQLite 事务写入；主键 = 稳定 settlement_id
# （expression_id + 固定终态派生），不使用可淘汰正文缓存。同一表达
# 在 first-terminal-wins 下至多一条结算结果行——已确定的成功事实不
# 因事件其后被删而反转（delete_last_turn 不触碰本表）；consumers_done
# 是每个消费者的完成进度（JSON 串），崩溃后经权威事件补完未完成项。
_SETTLEMENT_SCHEMA = """
CREATE TABLE IF NOT EXISTS expression_settlements (
    settlement_id TEXT PRIMARY KEY,
    expression_id TEXT NOT NULL,
    event_id INTEGER,
    channel TEXT NOT NULL DEFAULT '',
    chat_id TEXT NOT NULL DEFAULT '',
    source_kind TEXT NOT NULL DEFAULT '',
    state_id TEXT NOT NULL DEFAULT '',
    intent_id TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT 'share',
    status TEXT NOT NULL,
    outcome TEXT NOT NULL,
    delivered_at TEXT,
    created_at TEXT NOT NULL,
    consumers_done TEXT NOT NULL DEFAULT '[]'
)
"""

# 结算模式（mode 取值域）：share=final expression 分享（事件权威核
# 验后产生）；programmatic_compat=旧 programmatic 路径（prepare 记录
# 显式登记 delivery_mode 才允许的限定兼容——无 share 事件不自动降
# 级）；generation=事件 INSERT 之前的内部生成失败入口（可信准备记录
# 核验，不来自任意 raw 回执的 missing）。
SETTLE_MODE_SHARE = "share"
SETTLE_MODE_COMPAT = "programmatic_compat"
SETTLE_MODE_GENERATION = "generation"

# 幂等加列迁移（旧库零破坏：已存在的列跳过）
_MIGRATION_COLUMNS = (
    ("chat_id", "TEXT"),
    ("event_kind", "TEXT"),
    ("expression_id", "TEXT"),
    ("delivered_at", "TEXT"),
)

# 目标过滤索引（filter-first-then-limit 读端的查询面）
_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_events_channel_chat"
    " ON events(channel, chat_id, id)",
    "CREATE INDEX IF NOT EXISTS idx_events_expression"
    " ON events(expression_id) WHERE expression_id IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_share_sources_event"
    " ON share_sources(event_id)",
    "CREATE INDEX IF NOT EXISTS idx_settlements_expression"
    " ON expression_settlements(expression_id)",
)

# share 表达唯一性约束（设计一）：禁止相同 expression_id 对应多个
# 活跃 share 事件。历史重复存在时创建失败——迁移报告歧义，不自动
# 挑「最新一条」掩盖问题（见 _try_unique_share_expression_index）。
_UNIQUE_SHARE_EXPR = (
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_events_share_expression_unique"
    " ON events(expression_id)"
    " WHERE expression_id IS NOT NULL AND event_kind = 'share'"
)

# 事件类别（event_kind 取值域）
KIND_USER = "user"
KIND_ASSISTANT = "assistant"
KIND_PROGRAMMATIC_TASK = "programmatic_task"
KIND_SHARE = "share"

# 终态（首次终态结算后不再改写为其他终态；同值幂等）
_TERMINAL_DELIVERY = ("delivered", "delivery_failed", "generation_failed")

# settle_share_receipt 结果（设计一回执定位协议）
SETTLE_SETTLED = "settled"        # 首次结算成功
SETTLE_DUPLICATE = "duplicate"    # 同值重复（不改 delivered_at）
SETTLE_CONFLICT = "conflict"      # 冲突终态（first-terminal-wins）
SETTLE_MISSING = "missing"        # 已删除/不存在/身份不符/归属未知

# share_sources.summary 有界保存上限（来源要点不是反应日志全集）
_SOURCE_SUMMARY_MAX = 500


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


def _escape_like(needle: str) -> str:
    """LIKE 字面子串转义（设计三）：% _ \\ 按字面匹配，防止普通文本
    被意外当作通配符。配合 `LIKE ? ESCAPE '\\'` 使用。"""
    return (str(needle).replace("\\", "\\\\")
            .replace("%", "\\%").replace("_", "\\_"))


class SessionStore:
    """单个 sqlite 库承载全部渠道的事件日志。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        # 默认 ./data/isla.db，可被 agent/config.py 的 db_path 配置覆盖
        self.db_path = Path(db_path) if db_path else Path("./data/isla.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute(_SCHEMA)
        cols = {r[1] for r in self._conn.execute(
            "PRAGMA table_info(events)").fetchall()}
        for name, decl in _MIGRATION_COLUMNS:
            if name not in cols:
                self._conn.execute(
                    f"ALTER TABLE events ADD COLUMN {name} {decl}")
        self._conn.execute(_SEQ_SCHEMA)
        self._conn.execute(_IDENTITY_SCHEMA)
        self._conn.execute(_SHARE_SOURCES_SCHEMA)
        source_cols = {r[1] for r in self._conn.execute(
            "PRAGMA table_info(share_sources)")}
        if "context_json" not in source_cols:
            self._conn.execute(
                "ALTER TABLE share_sources ADD COLUMN context_json TEXT NOT NULL DEFAULT '{}'")
        self._conn.execute(_SETTLEMENT_SCHEMA)
        for stmt in _INDEXES:
            self._conn.execute(stmt)
        self._backfill_expression_identities()
        self._try_unique_share_expression_index()
        self._conn.commit()

    # ── 身份与 seq 分配器（设计一） ─────────────────────────────

    def _backfill_expression_identities(self) -> None:
        """既有 share 行的表达身份一次性登记（幂等：已有身份行不动，
        重复表达历史按先到者登记——歧义由迁移工具报告，不在此裁决）。"""
        self._conn.execute(
            "INSERT OR IGNORE INTO expression_identities"
            " (expression_id, first_event_id, created_at, deleted)"
            " SELECT expression_id, MIN(id), MIN(created_at), 0"
            " FROM events WHERE event_kind = 'share'"
            " AND expression_id IS NOT NULL GROUP BY expression_id")

    def _try_unique_share_expression_index(self) -> bool:
        """share 表达唯一索引：历史重复存在时跳过并留痕（迁移报告歧
        义，不自动挑最新掩盖问题）；解决重复后重开本库即补建。"""
        try:
            self._conn.execute(_UNIQUE_SHARE_EXPR)
            return True
        except sqlite3.IntegrityError:
            dupes = self._conn.execute(
                "SELECT expression_id, COUNT(*) FROM events"
                " WHERE event_kind = 'share' AND expression_id IS NOT NULL"
                " GROUP BY expression_id HAVING COUNT(*) > 1 LIMIT 5"
            ).fetchall()
            logger.warning(
                "share 表达唯一索引未建立：存在重复表达身份 %s"
                "（先运行 tools/backfill_event_targets.py 报告并裁决，"
                "不自动挑最新）", dupes)
            return False

    def _channel_high_water(self, channel: str) -> int:
        """初始高水位（设计一）：max(该渠道存活行 MAX(seq), events 的
        AUTOINCREMENT 高水位)。后者 ≥ 任何渠道曾经分配过的最大 seq
        （含已删除行）——不能只用「当前未删除行 MAX(seq)」。"""
        row = self._conn.execute(
            "SELECT COALESCE(MAX(seq), 0) FROM events WHERE channel = ?",
            (channel,),
        ).fetchone()
        high = int(row[0] or 0)
        try:
            hw = self._conn.execute(
                "SELECT seq FROM sqlite_sequence WHERE name = 'events'"
            ).fetchone()
            if hw is not None:
                high = max(high, int(hw[0] or 0))
        except sqlite3.OperationalError:
            pass  # sqlite_sequence 尚不存在（从未插入过 AUTOINCREMENT 行）
        return high

    def ensure_channel_floor(self, channel: str, floor_seq: int) -> bool:
        """抬升渠道 seq 高水位下限（迁移工具用：旧缓存/摘要的可核查
        序号上界补齐）。只升不降；返回是否发生变更。"""
        cur = self._conn.execute(
            "INSERT INTO channel_sequences (channel, last_seq)"
            " VALUES (?, ?) ON CONFLICT(channel) DO UPDATE SET"
            " last_seq = MAX(last_seq, excluded.last_seq)",
            (str(channel), int(floor_seq)),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def channel_last_seq(self, channel: str) -> int:
        """当前渠道 seq 高水位（无行返回 0）——迁移报告与诊断面。"""
        row = self._conn.execute(
            "SELECT last_seq FROM channel_sequences WHERE channel = ?",
            (str(channel),),
        ).fetchone()
        return int(row[0]) if row is not None else 0

    def next_seq(self, channel: str) -> int:
        """返回该渠道下一个可用序号（高水位 + 1；删除不回退）。

        只读不写：分配与推进由 append_event 在同一事务内完成；
        渠道无高水位行时按 _channel_high_water 初始化计算。"""
        row = self._conn.execute(
            "SELECT last_seq FROM channel_sequences WHERE channel = ?",
            (channel,),
        ).fetchone()
        if row is not None:
            return int(row[0]) + 1
        return self._channel_high_water(channel) + 1

    def _guard_expression_identity(self, expression_id: str) -> None:
        """表达身份唯一性守卫：同一 expression_id 只允许绑定一个事件；
        删除后身份保留且不得复用于新分享（fail-loud）。"""
        row = self._conn.execute(
            "SELECT first_event_id, deleted FROM expression_identities"
            " WHERE expression_id = ?", (str(expression_id),),
        ).fetchone()
        if row is not None:
            raise ValueError(
                f"表达身份 {expression_id!r} 已绑定事件 "
                f"{row[0]}（deleted={row[1]}），禁止复用于新分享")

    # ── 写入 ─────────────────────────────────────────────────────

    def append_event(
        self, msg: OutboundMessage, *,
        event_kind: str | None = None,
        expression_id: str | None = None,
        delivered_at: str | None = None,
        share_source: dict | None = None,
    ) -> OutboundMessage:
        """追加一条事件，分配 seq，返回带 seq/event_id 的新
        OutboundMessage。

        类别/归属（chat_id/event_kind/expression_id）与正文在同一条
        INSERT 内原子落下；传入 msg.chat_id=None 时按空串落库（与读
        端「空串目标」匹配语义一致）。

        分配 seq、推进 channel_sequences 高水位、INSERT 事件、表达身
        份登记与来源表写入在同一事务内完成（设计一/三：seq 不复用、
        来源字段与表达事件原子写入）。share_source（可空）：
        {source_kind, source_ref, title, summary}——summary 截断到
        _SOURCE_SUMMARY_MAX 有界保存。"""
        channel = str(msg.channel or "")
        seq = self.next_seq(channel)
        if expression_id:
            self._guard_expression_identity(expression_id)
        created_at = _now_iso()
        try:
            cur = self._conn.execute(
                "INSERT INTO events (seq, channel, role, content,"
                " delivery_status, created_at, chat_id, event_kind,"
                " expression_id, delivered_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (seq, channel, msg.role, msg.text, msg.delivery_status,
                 created_at, str(msg.chat_id or ""), event_kind,
                 str(expression_id) if expression_id else None, delivered_at),
            )
            event_id = cur.lastrowid
            self._conn.execute(
                "INSERT INTO channel_sequences (channel, last_seq)"
                " VALUES (?, ?) ON CONFLICT(channel) DO UPDATE SET"
                " last_seq = MAX(last_seq, excluded.last_seq)",
                (channel, seq),
            )
            if expression_id:
                self._conn.execute(
                    "INSERT OR IGNORE INTO expression_identities"
                    " (expression_id, first_event_id, created_at, deleted)"
                    " VALUES (?, ?, ?, 0)",
                    (str(expression_id), event_id, created_at),
                )
            if share_source is not None and expression_id:
                summary = str(share_source.get("summary") or "")
                self._conn.execute(
                    "INSERT OR IGNORE INTO share_sources"
                    " (expression_id, event_id, source_kind, source_ref,"
                    "  title, summary, context_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (str(expression_id), event_id,
                     str(share_source.get("source_kind") or ""),
                     str(share_source.get("source_ref") or ""),
                     str(share_source.get("title") or ""),
                     summary[:_SOURCE_SUMMARY_MAX],
                     json.dumps(share_context_snapshot(share_source.get("context")),
                                ensure_ascii=False)),
                )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return replace(msg, seq=seq, event_id=event_id)

    # ── 读取 ─────────────────────────────────────────────────────

    _EVENT_COLS = ("id, seq, channel, role, content, delivery_status,"
                   " created_at, chat_id, event_kind, expression_id,"
                   " delivered_at")

    _RECALL_SCOPE = (
        " FROM events WHERE channel=? AND chat_id=?"
        " AND ((role='user' AND (event_kind IS NULL OR event_kind='user'))"
        " OR (role='assistant' AND delivery_status='delivered'))"
    )

    def recall_history_source_rows(self, channel: str, chat_id: str, *,
                                   before_seq: int | None = None) -> list[dict]:
        """Return chronological originals eligible for scoped history reads."""
        if not channel or not chat_id:
            return []
        sql = "SELECT id, seq, role, content, created_at, event_kind" + self._RECALL_SCOPE
        params = [channel, chat_id]
        if before_seq is not None:
            sql += " AND seq<?"
            params.append(before_seq)
        return [
            {"event_id": eid, "seq": seq, "role": role, "content": content,
             "created_at": created, "event_kind": kind}
            for eid, seq, role, content, created, kind in self._conn.execute(sql + " ORDER BY seq, id", params)
            if content and self._recallable_text(role, content)
        ]

    @staticmethod
    def _recallable_text(role: str, content: str) -> bool:
        return role != "user" or not any(marker in content for marker in
                                       ("【定时播报任务】", "定时时间到了", "【后台探索任务】"))

    def recall_history(self, channel: str, chat_id: str, *, query: str = "",
                       event_id: int | None = None, limit: int = 5,
                       offset: int = 0, before_seq: int | None = None) -> list[dict]:
        """Scope-first ordinary conversation search and lossless paged reads."""
        if not channel or not chat_id:
            return []
        from agent.history_terms import history_query_terms, term_positions

        sql = "SELECT id, role, content, created_at" + self._RECALL_SCOPE
        params: list = [channel, chat_id]
        if before_seq is not None:
            sql += " AND seq<?"
            params.append(before_seq)
        if event_id is not None:
            sql += " AND id=?"
            params.append(event_id)
        elif not query.strip():
            return []
        rows = self._conn.execute(sql, params).fetchall()
        terms = history_query_terms(query) if event_id is None else set()
        ranked = []
        for eid, role, content, created in rows:
            content = content or ""
            if not self._recallable_text(role, content):
                continue
            positions = term_positions(content, terms)
            if event_id is None:
                if not terms:
                    positions = term_positions(content, [query.strip()])
                if not positions:
                    continue
                size = 600
                start = max(0, min(min(positions) - 120, len(content) - size))
            else:
                start, size = max(0, int(offset)), 6000
            page = content[start:start+size]
            item = {"event_id": eid, "role": role,
                "created_at": created, "content": page, "offset": start,
                "next_offset": start+len(page) if start+len(page)<len(content) else None,
                "total_chars": len(content)}
            if event_id is None:
                item["is_complete"] = len(page) == len(content)
            ranked.append((len(positions), eid, item))
        ranked.sort(key=lambda item: (-item[0], -item[1]))
        return [item[2] for item in ranked[:max(1, min(limit, 10))]]

    def load_history(self, channel: str, limit: int = 100,
                     since_seq: int | None = None,
                     chat_id: str | None = None) -> list[OutboundMessage]:
        """按 seq 升序返回该渠道最近 limit 条事件。

        since_seq 非空时只取 seq > since_seq 的事件（compaction 恢复用），
        None 时行为不变。created_at 随读路径回填（night32-time-anchor：
        时间锚基准恢复用，写路径 append_event 不设）。

        chat_id 非 None 时按目标过滤（filter-first-then-limit：过滤在
        LIMIT 之前——某目标的最近 limit 条是它自己的最近 limit 条，不
        是全渠道窗口里恰好属于它的零头）。匹配语义：事件行 chat_id 与
        目标精确相等；旧行 chat_id 为 NULL 视为空串（只在目标为空串时
        可见——归属未知的旧内容不进入具体目标的模型上下文，回填走
        tools/backfill_event_targets.py 的显式归属映射）。
        """
        query = (
            f"SELECT {self._EVENT_COLS}"
            " FROM events WHERE channel = ?"
        )
        params: list[object] = [channel]
        if chat_id is not None:
            target = str(chat_id or "")
            if target:
                query += " AND chat_id = ?"
                params.append(target)
            else:
                query += " AND (chat_id IS NULL OR chat_id = '')"
        if since_seq is not None:
            query += " AND seq > ?"
            params.append(since_seq)
        query += " ORDER BY seq DESC LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_msg(row) for row in reversed(rows)]

    def resolve_event_ids_by_seqs(self, channel: str, chat_id: str,
                                  seqs: Iterable[int]) -> dict[int, int]:
        """Resolve event locators using the same target matching as load_history."""
        target = str(chat_id or "")
        target_sql = "chat_id = ?" if target else "(chat_id IS NULL OR chat_id = '')"
        params = (channel, target) if target else (channel,)
        requested = list(dict.fromkeys(seqs))
        result = {}
        for start in range(0, len(requested), 500):
            batch = requested[start:start + 500]
            placeholders = ", ".join("?" for _ in batch)
            rows = self._conn.execute(
                f"SELECT seq, id FROM events WHERE channel = ? AND {target_sql}"
                f" AND seq IN ({placeholders})", (*params, *batch))
            result.update(rows)
        return result

    @staticmethod
    def _row_to_msg(row) -> OutboundMessage:
        (event_id, seq, channel, role, content, status, created_at,
         chat_id, event_kind, expression_id, delivered_at) = row
        return OutboundMessage(
            channel=channel, role=role, text=content,
            seq=seq, delivery_status=status, created_at=created_at,
            chat_id=chat_id, event_kind=event_kind,
            expression_id=expression_id, delivered_at=delivered_at,
            event_id=event_id,
        )

    def load_share_events(self, channel: str, chat_id: str,
                          limit: int = 32) -> list[OutboundMessage]:
        """某目标的已投递主动分享事件（seq 降序）——对账/检索的身份
        权威来源（归属在事件行上，不依赖可有界淘汰的正文缓存）。
        只认 event_kind='share' 且 delivery_status='delivered'；失败/
        在途/他方目标永不出现。"""
        rows = self._conn.execute(
            f"SELECT {self._EVENT_COLS}"
            " FROM events WHERE channel = ? AND chat_id = ?"
            " AND role = 'assistant' AND event_kind = 'share'"
            " AND delivery_status = 'delivered'"
            " ORDER BY seq DESC LIMIT ?",
            (str(channel or ""), str(chat_id or ""), max(0, int(limit))),
        ).fetchall()
        return [self._row_to_msg(r) for r in rows]

    def get_event_by_expression(self, expression_id: str
                                ) -> OutboundMessage | None:
        """expression_id → 分享事件行（回执内存映射丢失时的持久恢复
        面）；无关联返回 None。"""
        row = self._conn.execute(
            f"SELECT {self._EVENT_COLS}"
            " FROM events WHERE expression_id = ?"
            " ORDER BY id DESC LIMIT 1",
            (str(expression_id or ""),),
        ).fetchone()
        return self._row_to_msg(row) if row is not None else None

    def get_expression_by_seq(self, channel: str, seq: int) -> str | None:
        """(channel, seq) → share 事件的表达 ID（压缩覆盖身份映射的
        受控内部读端；seq 永不复用后该地址稳定）。无关联返回 None。"""
        row = self._conn.execute(
            "SELECT expression_id FROM events WHERE channel = ? AND seq = ?"
            " AND event_kind = 'share' AND expression_id IS NOT NULL"
            " ORDER BY id DESC LIMIT 1",
            (str(channel or ""), int(seq)),
        ).fetchone()
        return str(row[0]) if row is not None else None

    # ── 精简来源表（设计三：缓存淘汰后标题检索/作者确认仍有效） ──

    def get_share_source(self, expression_id: str) -> dict | None:
        """expression_id → 精简来源行（title/source_ref/summary）；无
        关联返回 None。调用方必须先经事件核验（来源行不独立承担身
        份——已删事件不能因来源残留复活）。"""
        row = self._conn.execute(
            "SELECT expression_id, event_id, source_kind, source_ref,"
            " title, summary, context_json FROM share_sources WHERE expression_id = ?",
            (str(expression_id or ""),),
        ).fetchone()
        if row is None:
            return None
        result = {"expression_id": row[0], "event_id": row[1],
                "source_kind": row[2], "source_ref": row[3],
                "title": row[4], "summary": row[5]}
        result.update(share_context_snapshot(json.loads(row[6] or "{}")))
        return result

    def find_share_ids_by_body(self, channel: str, chat_id: str,
                               needle: str, limit: int = 50) -> list[str]:
        """事件正文子串查询 → share 候选 expression_id（已核验目标/
        类别/状态；LIKE 字面转义）。"""
        like = f"%{_escape_like(needle)}%"
        rows = self._conn.execute(
            "SELECT expression_id FROM events WHERE channel = ?"
            " AND chat_id = ? AND role = 'assistant'"
            " AND event_kind = 'share' AND delivery_status = 'delivered'"
            " AND lower(content) LIKE ? ESCAPE '\\'"
            " ORDER BY seq DESC LIMIT ?",
            (str(channel or ""), str(chat_id or ""), like,
             max(1, int(limit))),
        ).fetchall()
        return [str(r[0]) for r in rows if r[0] is not None]

    def find_share_ids_by_source(self, channel: str, chat_id: str,
                                 needle: str, limit: int = 50) -> list[str]:
        """持久来源表 title/summary 子串查询 → 候选 expression_id。
        JOIN 事件行同验目标/类别/状态——来源行只补检索面，不独立承
        担身份（已删事件不能因来源残留命中）。"""
        like = f"%{_escape_like(needle)}%"
        rows = self._conn.execute(
            "SELECT s.expression_id FROM share_sources s"
            " JOIN events e ON e.expression_id = s.expression_id"
            " WHERE e.channel = ? AND e.chat_id = ?"
            " AND e.role = 'assistant' AND e.event_kind = 'share'"
            " AND e.delivery_status = 'delivered'"
            " AND (lower(s.title) LIKE ? ESCAPE '\\'"
            "      OR lower(s.summary) LIKE ? ESCAPE '\\')"
            " ORDER BY e.seq DESC LIMIT ?",
            (str(channel or ""), str(chat_id or ""), like, like,
             max(1, int(limit))),
        ).fetchall()
        return [str(r[0]) for r in rows if r[0] is not None]

    # ── 状态结算（设计一回执定位协议） ───────────────────────────

    def settle_share_receipt(
        self, expression_id: str, status: str, *,
        expected_event_id: int | None = None,
        delivered_at: str | None = None,
    ) -> "tuple[str, OutboundMessage | None]":
        """终态回执结算（唯一以稳定身份定位的状态修改点）。

        从事件库按 expression_id 读取 share 事件行并核验（读取与更新
        同一事务）：
        1. 行仍存在（已删除 → missing，不复活、不猜）；
        2. role=assistant 且 event_kind=share；
        3. expression_id 与回执完全一致（查询条件本体）；
        4. expected_event_id 给出时必须与行 id 一致（内存映射核验）；
        5. 目标非未知（chat_id 非空）；当前状态允许本次终态转移
           （pending → 任意终态；终态同值 → duplicate；终态异值 →
           conflict，first-terminal-wins）。

        UPDATE 以稳定主键 id + expression_id + share 类别为条件。
        返回 (outcome, 权威事件行)：outcome ∈ settled / duplicate /
        conflict / missing；missing 含「已删除、不存在、身份不符、归
        属未知、多行歧义（拒绝裁决）」。"""
        expr = str(expression_id or "")
        if status not in _TERMINAL_DELIVERY:
            raise ValueError(f"非法终态: {status!r}")
        with self._conn:
            rows = self._conn.execute(
                f"SELECT {self._EVENT_COLS}"
                " FROM events WHERE expression_id = ?"
                " AND role = 'assistant' AND event_kind = 'share'"
                " ORDER BY id",
                (expr,),
            ).fetchall()
            if not rows:
                return SETTLE_MISSING, None
            if len(rows) > 1:
                logger.warning(
                    "表达身份对应多行 share 事件（迁移歧义，拒绝结算）:"
                    " expression=%s rows=%d", expr, len(rows))
                return SETTLE_MISSING, None
            event = self._row_to_msg(rows[0])
            if expected_event_id is not None \
                    and event.event_id != int(expected_event_id):
                logger.info(
                    "回执事件 ID 与内存映射不符（忽略回执）:"
                    " expression=%s event_id=%s expected=%s",
                    expr, event.event_id, expected_event_id)
                return SETTLE_MISSING, None
            if not str(event.chat_id or "").strip():
                logger.warning(
                    "分享事件归属未知（拒绝结算）: expression=%s", expr)
                return SETTLE_MISSING, None
            current = str(event.delivery_status or "pending")
            if current in _TERMINAL_DELIVERY:
                if current == str(status):
                    return SETTLE_DUPLICATE, event
                return SETTLE_CONFLICT, event
            stamp = delivered_at if str(status) == "delivered" else None
            self._conn.execute(
                "UPDATE events SET delivery_status = ?,"
                " delivered_at = CASE WHEN ? = 'delivered'"
                "   THEN COALESCE(delivered_at, ?) ELSE delivered_at END"
                " WHERE id = ? AND expression_id = ?"
                " AND event_kind = 'share'",
                (str(status), str(status), stamp,
                 event.event_id, expr),
            )
            event = replace(
                event, delivery_status=str(status),
                delivered_at=stamp if stamp else event.delivered_at,
            )
            return SETTLE_SETTLED, event

    # ── 结算结果持久（PLAN-proactive-authoritative-settlement §三）──

    _SETTLEMENT_COLS = ("settlement_id, expression_id, event_id, channel,"
                        " chat_id, source_kind, state_id, intent_id, mode,"
                        " status, outcome, delivered_at, created_at,"
                        " consumers_done")

    @staticmethod
    def _settlement_row_to_record(row) -> dict:
        (settlement_id, expression_id, event_id, channel, chat_id,
         source_kind, state_id, intent_id, mode, status, outcome,
         delivered_at, created_at, consumers_done) = row
        try:
            done = json.loads(consumers_done or "[]")
            if not isinstance(done, list):
                done = []
        except ValueError:
            done = []
        return {"settlement_id": settlement_id,
                "expression_id": expression_id,
                "event_id": event_id,
                "channel": channel or "",
                "chat_id": chat_id or "",
                "source_kind": source_kind or "",
                "state_id": state_id or "",
                "intent_id": intent_id or "",
                "mode": mode or SETTLE_MODE_SHARE,
                "status": status,
                "outcome": outcome,
                "delivered_at": delivered_at,
                "created_at": created_at,
                "consumers_done": [str(x) for x in done]}

    def get_settlement(self, expression_id: str) -> dict | None:
        """expression_id → 已持久结算结果（同表达在 first-terminal-wins
        下至多一条）；无关联返回 None。"""
        row = self._conn.execute(
            f"SELECT {self._SETTLEMENT_COLS} FROM expression_settlements"
            " WHERE expression_id = ? ORDER BY created_at LIMIT 1",
            (str(expression_id or ""),)).fetchone()
        return self._settlement_row_to_record(row) if row else None

    def list_settlements(self, *, status: str | None = None,
                         source_kind: str | None = None) -> list[dict]:
        """结算结果清单（恢复/重建/审计读端）；status/source_kind 可
        选过滤，created_at 升序。"""
        query = f"SELECT {self._SETTLEMENT_COLS} FROM expression_settlements"
        params: list[object] = []
        clauses = []
        if status is not None:
            clauses.append("status = ?")
            params.append(str(status))
        if source_kind is not None:
            clauses.append("source_kind = ?")
            params.append(str(source_kind))
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at, settlement_id"
        return [self._settlement_row_to_record(r)
                for r in self._conn.execute(query, params).fetchall()]

    def settlement_mark_consumers(self, settlement_id: str,
                                  names) -> list[str]:
        """消费者完成进度登记（恢复进度；存储动作本身各自按表达身份
        幂等，本标记只作恢复进度）。返回登记后的完成清单。"""
        done: list[str] = []
        with self._conn:
            row = self._conn.execute(
                "SELECT consumers_done FROM expression_settlements"
                " WHERE settlement_id = ?",
                (str(settlement_id),)).fetchone()
            if row is None:
                return []
            try:
                done = json.loads(row[0] or "[]")
                if not isinstance(done, list):
                    done = []
            except ValueError:
                done = []
            for name in names:
                if str(name) not in done:
                    done.append(str(name))
            self._conn.execute(
                "UPDATE expression_settlements SET consumers_done = ?"
                " WHERE settlement_id = ?",
                (json.dumps(done, ensure_ascii=False),
                 str(settlement_id)))
        return done

    def _settlement_existing(self, expr: str):
        """已持久结算结果（同表达唯一终态）：返回 (record, None) 或
        (None, conflict)。"""
        rows = self._conn.execute(
            f"SELECT {self._SETTLEMENT_COLS} FROM expression_settlements"
            " WHERE expression_id = ? ORDER BY created_at",
            (expr,)).fetchall()
        return rows

    def _settle_with_result(
        self, expression_id: str, status: str, *,
        mode: str, expected_event_id: int | None,
        delivered_at: str | None, source_kind: str, state_id: str,
        intent_id: str, channel: str, chat_id: str,
        require_event: bool,
    ) -> "tuple[str, dict | None]":
        """终态结算 + 结算结果持久（同一 SQLite 事务——表达终态与结
        算结果的写入窗口不存在）。先查结算结果行：已确定事实不因事件
        其后被删而反转（已结算成功后删历史 → 同值重复复用原结果，含
        原 delivered_at；异值 → conflict）。share 模式再经事件权威核验
        （同 settle_share_receipt 的身份/目标/状态转移规则）。"""
        expr = str(expression_id or "")
        if status not in _TERMINAL_DELIVERY:
            raise ValueError(f"非法终态: {status!r}")
        settlement_id = f"{expr}:{status}"
        with self._conn:
            existing = self._settlement_existing(expr)
            if existing:
                for row in existing:
                    if row[9] == str(status):
                        return (SETTLE_DUPLICATE,
                                self._settlement_row_to_record(row))
                logger.warning(
                    "结算结果终态冲突（first-terminal-wins，拒绝）:"
                    " expression=%s new=%s", expr, status)
                return SETTLE_CONFLICT, None
            event_id = None
            if require_event:
                rows = self._conn.execute(
                    f"SELECT {self._EVENT_COLS}"
                    " FROM events WHERE expression_id = ?"
                    " AND role = 'assistant' AND event_kind = 'share'"
                    " ORDER BY id",
                    (expr,),
                ).fetchall()
                if not rows:
                    return SETTLE_MISSING, None
                if len(rows) > 1:
                    logger.warning(
                        "表达身份对应多行 share 事件（迁移歧义，拒绝结算）:"
                        " expression=%s rows=%d", expr, len(rows))
                    return SETTLE_MISSING, None
                event = self._row_to_msg(rows[0])
                if expected_event_id is not None \
                        and event.event_id != int(expected_event_id):
                    logger.info(
                        "回执事件 ID 与内存映射不符（忽略回执）:"
                        " expression=%s event_id=%s expected=%s",
                        expr, event.event_id, expected_event_id)
                    return SETTLE_MISSING, None
                if not str(event.chat_id or "").strip():
                    logger.warning(
                        "分享事件归属未知（拒绝结算）: expression=%s", expr)
                    return SETTLE_MISSING, None
                current = str(event.delivery_status or "pending")
                if current in _TERMINAL_DELIVERY:
                    if current == str(status):
                        # 事件终态先于结算结果行的崩溃窗口（迁移/崩溃
                        # 恢复）：从权威事件补建结果，不重新生成时间
                        stamp = event.delivered_at or delivered_at
                    else:
                        return SETTLE_CONFLICT, None
                else:
                    stamp = delivered_at if str(status) == "delivered" \
                        else None
                    self._conn.execute(
                        "UPDATE events SET delivery_status = ?,"
                        " delivered_at = CASE WHEN ? = 'delivered'"
                        "   THEN COALESCE(delivered_at, ?) ELSE"
                        "   delivered_at END"
                        " WHERE id = ? AND expression_id = ?"
                        " AND event_kind = 'share'",
                        (str(status), str(status), stamp,
                         event.event_id, expr),
                    )
                event_id = event.event_id
                channel = str(event.channel or "")
                chat_id = str(event.chat_id or "")
            else:
                stamp = delivered_at if str(status) == "delivered" else None
            created = _now_iso()
            record = {
                "settlement_id": settlement_id,
                "expression_id": expr,
                "event_id": event_id,
                "channel": str(channel or ""),
                "chat_id": str(chat_id or ""),
                "source_kind": str(source_kind or ""),
                "state_id": str(state_id or ""),
                "intent_id": str(intent_id or ""),
                "mode": str(mode),
                "status": str(status),
                "outcome": "settled",
                "delivered_at": stamp,
                "created_at": created,
                "consumers_done": [],
            }
            self._conn.execute(
                "INSERT INTO expression_settlements ("
                " settlement_id, expression_id, event_id, channel, chat_id,"
                " source_kind, state_id, intent_id, mode, status, outcome,"
                " delivered_at, created_at, consumers_done)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'settled', ?, ?,"
                " '[]')",
                (settlement_id, expr, event_id, record["channel"],
                 record["chat_id"], record["source_kind"],
                 record["state_id"], record["intent_id"], record["mode"],
                 record["status"], stamp, created),
            )
            return SETTLE_SETTLED, record

    def settle_share_with_result(
        self, expression_id: str, status: str, *,
        expected_event_id: int | None = None,
        delivered_at: str | None = None,
        source_kind: str = "", state_id: str = "", intent_id: str = "",
    ) -> "tuple[str, dict | None]":
        """share 路径终态结算 + 结算结果持久（原子；事件权威核验规则
        与 settle_share_receipt 一致）。返回 (outcome, 结算结果)：
        outcome ∈ settled / duplicate / conflict / missing。"""
        return self._settle_with_result(
            expression_id, status, mode=SETTLE_MODE_SHARE,
            expected_event_id=expected_event_id,
            delivered_at=delivered_at, source_kind=source_kind,
            state_id=state_id, intent_id=intent_id, channel="",
            chat_id="", require_event=True)

    def settle_compat_programmatic(
        self, expression_id: str, status: str, *,
        delivered_at: str | None = None,
        source_kind: str = "", state_id: str = "", intent_id: str = "",
        channel: str = "", chat_id: str = "",
    ) -> "tuple[str, dict | None]":
        """旧 programmatic 路径的限定兼容结算（prepare 记录显式登记
        delivery_mode 后由协调器调用；不查 share 事件——不能仅因「没
        找到 share 事件」自动降级，降级前提是显式登记）。"""
        return self._settle_with_result(
            expression_id, status, mode=SETTLE_MODE_COMPAT,
            expected_event_id=None, delivered_at=delivered_at,
            source_kind=source_kind, state_id=state_id,
            intent_id=intent_id, channel=channel, chat_id=chat_id,
            require_event=False)

    def record_generation_failure(
        self, expression_id: str, *,
        source_kind: str = "", state_id: str = "", intent_id: str = "",
        channel: str = "", chat_id: str = "",
    ) -> "tuple[str, dict | None]":
        """内部生成失败入口（事件 INSERT 之前的失败——空稿/provider
        失败；经可信准备记录核验后由协调器调用，不来自任意 raw 回执
        的 missing）。"""
        return self._settle_with_result(
            expression_id, "generation_failed",
            mode=SETTLE_MODE_GENERATION, expected_event_id=None,
            delivered_at=None, source_kind=source_kind,
            state_id=state_id, intent_id=intent_id, channel=channel,
            chat_id=chat_id, require_event=False)

    def mark_delivery_status(self, channel: str, seq: int, status: str,
                             delivered_at: str | None = None) -> bool:
        """投递状态结算（兼容面：(channel, seq) 定位后经稳定主键更新
        ——seq 永不复用后该定位可靠；回执路径一律走
        settle_share_receipt 的表达身份核验）。终态保守规则与
        settle_share_receipt 一致；返回 False = 行不存在或冲突终态。"""
        row = self._conn.execute(
            "SELECT id, delivery_status FROM events"
            " WHERE channel = ? AND seq = ?",
            (str(channel), int(seq)),
        ).fetchone()
        if row is None:
            return False
        event_id, current = int(row[0]), str(row[1] or "pending")
        if current in _TERMINAL_DELIVERY and current != str(status):
            return False  # 冲突终态：保留先确定的事实
        stamp = delivered_at if str(status) == "delivered" else None
        with self._conn:
            self._conn.execute(
                "UPDATE events SET delivery_status = ?,"
                " delivered_at = CASE WHEN ? = 'delivered'"
                "   THEN COALESCE(delivered_at, ?) ELSE delivered_at END"
                " WHERE id = ?",
                (str(status), str(status), stamp, event_id),
            )
        return True

    def delete_last_turn(self, channel: str,
                         chat_id: str | None = None
                         ) -> "tuple[int, int] | None":
        """删除末尾 assistant 事件与其前最近 user 事件（night25-commands
        /undo 的存储面，语义同原版 _find_last_passive_turn 的 toy 版：
        Isla 事件表只含 user/assistant，无 context 帧）。

        chat_id 非 None 时按目标取「末轮」（多目标同渠道：/undo 只删
        当前目标的末轮，不碰他方目标的事件行）；None 保持既有渠道级
        语义（兼容面）。末轮 assistant 是分享事件时同样可删（撤销一
        轮=事件行删除；表达身份转 deleted 标记——seq 不回退、身份不
        复用；来源表同步删除——已删事件不能因来源残留复活）。

        返回 (user_seq, assistant_seq)；空历史、末尾非 assistant、或其
        前无 user 时返回 None。只动 events/配套表（投递账本在独立
        inbox-*.db，不受影响）。
        """
        params: list[object] = [str(channel)]
        query = ("SELECT id, seq, role, chat_id, event_kind, expression_id"
                 " FROM events WHERE channel = ?")
        if chat_id is not None:
            target = str(chat_id or "")
            query += (" AND (CASE WHEN chat_id IS NULL THEN '' ELSE chat_id"
                      " END) = ?")
            params.append(target)
        query += " ORDER BY seq"
        rows = self._conn.execute(query, params).fetchall()
        if not rows or rows[-1][2] != "assistant":
            return None
        tail = rows[-1]
        assistant_id, assistant_seq = int(tail[0]), tail[1]
        user_id = user_seq = None
        for row in reversed(rows[:-1]):
            if row[2] == "user":
                user_id, user_seq = int(row[0]), row[1]
                break
        if user_id is None:
            return None
        try:
            self._conn.execute(
                "DELETE FROM events WHERE id IN (?, ?)",
                (user_id, assistant_id),
            )
            # 表达身份删除标记（不复用）+ 来源表同步删除（不复活）
            self._conn.execute(
                "UPDATE expression_identities SET deleted = 1"
                " WHERE first_event_id IN (?, ?)",
                (user_id, assistant_id),
            )
            self._conn.execute(
                "DELETE FROM share_sources WHERE event_id IN (?, ?)",
                (user_id, assistant_id),
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return (user_seq, assistant_seq)

    def close(self) -> None:
        self._conn.close()
