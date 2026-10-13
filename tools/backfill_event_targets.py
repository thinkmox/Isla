#!/usr/bin/env python3
"""事件目标归属回填迁移工具（PLAN-proactive-complete-remediation
step6；PLAN-proactive-identity-receipt-closure 设计四：按稳定证据回
填，歧义拒绝，seq 高水位初始化）。

背景：events 行直接持久目标（chat_id）与类别（event_kind）。旧库行
这两列为 NULL=「归属未知」，默认不进入任何具体目标的模型上下文读端
（恢复/对话材料/检索）。本工具用**可核对证据**回填，从不猜测：

1. 表达身份精确关联（最强证据）：events.expression_id 与
   share_records.expression_id 相等——仍需正文一致性（两侧正文都非
   空时必须相等）、角色（assistant）、状态相干共同验证。
2. 旧缓存 (channel, seq) 关联（弱证据，候选而已）：seq 在身份收口
   设计一之前可复用——不能直接认定身份；需 role=assistant、正文一
   致、可核查时间关系（prepared_at ≤ 事件 created_at + 容忍）、状态
   相干（缓存成功时间不覆盖事件失败事实）共同验证。已删除表达残留
   的缓存不得绑定到复用 seq 的新行（正文不一致即拒绝）。
3. 显式归属映射（操作者证据）：--map channel=chat_id 把该渠道剩余
   NULL 行回填为映射目标。单目标历史渠道由操作者核对后显式给出；
   工具绝不凭白名单/唯一性自动分配；映射也**不能**把歧义/被拒绝的
   缓存候选改成「已确认主动分享」（普通行按映射回填归属，类别保持
   原状或任务书重分类）。任务书样式的旧 user 行同时按标识子串重分
   类为 event_kind='programmatic_task'（一次性）。

其他行为：
- 重复表达身份（同 expression_id 多行 share）→ 报告为 ambiguous，
  不自动挑「最新一条」裁决；涉及行保持未知；
- delivered_at 只在事件行缺失、事件状态已 delivered 且缓存时间通过
  可核查性验证时补写；不可靠时如实报告跳过计数，不补猜日期；
- 来源信息（title/source_ref/source_kind）随回填写入 share_sources
  （与事件同寿命的精简来源表；summary 有界）；事件删除时由存储层
  同步删除；
- channel_sequences 高水位初始化：floor = max(该渠道 events 最大
  seq, events AUTOINCREMENT 高水位, 旧缓存 seq 上界, 旧 checkpoint
  covered_seqs 上界)，初始化来源与结果写入报告（设计一：seq 永不
  复用——删除不回退高水位；本工具只升不降）。

旧渠道级 checkpoint（session_key 为空）不迁移、不应用到任何会话
（报告数量；承接旧摘要需可核验归属后另行处理）。

用法（默认 dry-run，只报告不写库）：
    python tools/backfill_event_targets.py \
        --events data/isla.db --ledger data/expression_delivery.db
    python tools/backfill_event_targets.py ... --apply \
        --map qqbot=c2c:owner [--backup /tmp/isla-backup.db]

旧库先复制副本验证（--backup 可在 apply 前自动复制事件库；工具不
删除行，只 UPDATE NULL 归属列与补写来源/高水位，幂等可重跑）。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# 旧数据（event_kind 为 NULL）任务书的针对性识别样式——与表达对话读
# 端的 legacy 过滤同源；只用于一次性迁移分类，新行不再依赖正文判断
_TASK_BOOK_MARKERS = ("【主动分享任务】", "【定时播报任务")

# 与 agent/session_store.py 同构的精简来源表 DDL（旧库直开时补建）
_SHARE_SOURCES_DDL = """
CREATE TABLE IF NOT EXISTS share_sources (
    expression_id TEXT PRIMARY KEY,
    event_id INTEGER,
    source_kind TEXT NOT NULL DEFAULT '',
    source_ref TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT ''
)
"""

_SEQ_DDL = """
CREATE TABLE IF NOT EXISTS channel_sequences (
    channel TEXT PRIMARY KEY,
    last_seq INTEGER NOT NULL
)
"""

# 时间关系容忍（同进程时钟写入，60s 覆盖亚秒漂移与落库时差）
_TIME_TOLERANCE_SECONDS = 60


def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
    return column in cols


def _parse_iso(value) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--events", default="data/isla.db",
                    help="会话事件库路径（默认 data/isla.db）")
    ap.add_argument("--ledger", default="data/expression_delivery.db",
                    help="投递账本库路径（默认 data/expression_delivery.db）")
    ap.add_argument("--map", action="append", default=[],
                    metavar="CHANNEL=CHAT_ID",
                    help="显式归属映射（可多次）；只有它能把普通旧行"
                         "回填到目标")
    ap.add_argument("--backup", default="",
                    help="apply 前把事件库复制到该路径（可选护栏）")
    ap.add_argument("--apply", action="store_true",
                    help="执行回填（缺省 dry-run 只报告）")
    args = ap.parse_args(argv)

    events_path = Path(args.events)
    if not events_path.exists():
        print(f"事件库不存在: {events_path}", file=sys.stderr)
        return 2
    conn = sqlite3.connect(str(events_path))
    conn.row_factory = sqlite3.Row
    for col in ("chat_id", "event_kind", "expression_id"):
        if not _has_column(conn, "events", col):
            print(f"事件库缺列 {col}（旧 schema，先以新代码打开一次完成"
                  "幂等迁移）", file=sys.stderr)
            return 2
    conn.execute(_SHARE_SOURCES_DDL)
    conn.execute(_SEQ_DDL)
    conn.commit()

    mapping: dict[str, str] = {}
    for item in args.map:
        if "=" not in item:
            print(f"--map 形如 channel=chat_id，得到: {item}", file=sys.stderr)
            return 2
        channel, chat_id = item.split("=", 1)
        mapping[channel.strip()] = chat_id.strip()

    # ── 旧缓存证据索引（share_records；候选而非身份） ────────────
    cache_by_expr: dict[str, list[dict]] = defaultdict(list)
    cache_by_seq: dict[tuple, list[dict]] = defaultdict(list)
    cache_seq_max: dict[str, int] = {}
    ledger_path = Path(args.ledger)
    if ledger_path.exists():
        ledger = sqlite3.connect(str(ledger_path))
        ledger.row_factory = sqlite3.Row
        try:
            has_share_records = ledger.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table'"
                " AND name='share_records'").fetchone() is not None
            rows = ledger.execute(
                "SELECT expression_id, channel, chat_id, seq, content,"
                " title, source_ref, prepared_at, delivered_at"
                " FROM share_records WHERE chat_id != ''").fetchall() \
                if has_share_records else []
            for r in rows:
                chat_id = str(r["chat_id"] or "")
                if not chat_id:
                    continue
                item = {
                    "expression_id": str(r["expression_id"]),
                    "channel": str(r["channel"] or ""),
                    "chat_id": chat_id,
                    "seq": r["seq"],
                    "content": str(r["content"] or ""),
                    "title": str(r["title"] or ""),
                    "source_ref": str(r["source_ref"] or ""),
                    "prepared_at": str(r["prepared_at"] or ""),
                    "delivered_at": str(r["delivered_at"] or ""),
                }
                cache_by_expr[item["expression_id"]].append(item)
                if r["seq"] is not None:
                    key = (item["channel"], int(r["seq"]))
                    cache_by_seq[key].append(item)
                    ch = item["channel"]
                    cache_seq_max[ch] = max(cache_seq_max.get(ch, 0),
                                            int(r["seq"]))
        finally:
            ledger.close()

    # ── 重复表达身份（ambiguous：不自动裁决） ─────────────────────
    duplicate_exprs = {
        str(r["expression_id"]): int(r["c"])
        for r in conn.execute(
            "SELECT expression_id, COUNT(*) AS c FROM events"
            " WHERE event_kind = 'share' AND expression_id IS NOT NULL"
            " GROUP BY expression_id HAVING COUNT(*) > 1")
    }

    stats: dict[str, dict] = defaultdict(lambda: {
        "share_backfill": 0, "share_rejected": 0, "share_ambiguous": 0,
        "status_conflict": 0, "delivered_time_backfill": 0,
        "delivered_time_skipped": 0, "source_backfill": 0,
        "map_backfill": 0, "task_reclass": 0, "unknown_left": 0})
    unknown_samples: list[str] = []

    rows = conn.execute(
        "SELECT id, seq, channel, role, content, created_at, event_kind,"
        " chat_id, delivery_status, expression_id, delivered_at"
        " FROM events WHERE chat_id IS NULL OR chat_id = ''"
        " ORDER BY id").fetchall()
    updates: list[dict] = []  # 待写行（apply 事务内执行）

    for r in rows:
        channel = str(r["channel"] or "")
        seq = r["seq"]
        row = {
            "id": int(r["id"]),
            "seq": seq,
            "channel": channel,
            "role": str(r["role"] or ""),
            "content": str(r["content"] or ""),
            "created_at": str(r["created_at"] or ""),
            "event_kind": r["event_kind"],
            "delivery_status": str(r["delivery_status"] or ""),
            "expression_id": r["expression_id"],
            "delivered_at": r["delivered_at"],
        }
        chat_backfill = None
        kind_backfill = None
        time_backfill = None
        source_backfill = None
        verdict = None  # share 证据裁决：verified/rejected/ambiguous
        candidates: list[dict] = []
        if row["expression_id"]:
            if row["expression_id"] in duplicate_exprs:
                verdict = "ambiguous"
                stats[channel]["share_ambiguous"] += 1
            else:
                candidates = cache_by_expr.get(
                    str(row["expression_id"]), [])
        elif seq is not None:
            candidates = cache_by_seq.get((channel, int(seq)), [])
        if verdict is None and candidates:
            verdict, chat_id, item = _verify_share_candidate(row, candidates)
            if verdict == "verified":
                chat_backfill = chat_id
                kind_backfill = "share"
                stats[channel]["share_backfill"] += 1
                # 状态相干：缓存成功时间不覆盖事件失败事实
                if item.get("delivered_at") and row["delivery_status"] in (
                        "delivery_failed", "generation_failed"):
                    stats[channel]["status_conflict"] += 1
                elif (item.get("delivered_at")
                        and row["delivery_status"] == "delivered"
                        and not row["delivered_at"]):
                    # delivered_at 仅在事件缺失且状态已成功时补写
                    time_backfill = item["delivered_at"]
                    stats[channel]["delivered_time_backfill"] += 1
                elif item.get("delivered_at"):
                    stats[channel]["delivered_time_skipped"] += 1
                if item.get("title") or item.get("source_ref"):
                    source_backfill = {
                        "source_kind": "share_record_cache",
                        "source_ref": item.get("source_ref") or "",
                        "title": item.get("title") or "",
                        "summary": "",
                    }
                    stats[channel]["source_backfill"] += 1
            elif verdict == "rejected":
                stats[channel]["share_rejected"] += 1
            else:
                stats[channel]["share_ambiguous"] += 1
        if chat_backfill is None and verdict is None:
            # 非分享证据行：任务书重分类 / 显式映射 / 保持未知
            if row["event_kind"] in (None, "") \
                    and row["role"] == "user" \
                    and any(m in row["content"] for m in _TASK_BOOK_MARKERS):
                kind_backfill = "programmatic_task"
                if channel in mapping:
                    chat_backfill = mapping[channel]
                    stats[channel]["task_reclass"] += 1
                else:
                    stats[channel]["unknown_left"] += 1
                    if len(unknown_samples) < 10:
                        unknown_samples.append(
                            f"  id={row['id']} channel={channel} "
                            f"role=user（任务书，无映射）")
            elif channel in mapping:
                chat_backfill = mapping[channel]
                stats[channel]["map_backfill"] += 1
            else:
                stats[channel]["unknown_left"] += 1
                if len(unknown_samples) < 10:
                    unknown_samples.append(
                        f"  id={row['id']} channel={channel} "
                        f"role={row['role']} seq={seq}")
        if (chat_backfill is not None or kind_backfill is not None
                or time_backfill is not None or source_backfill is not None):
            updates.append({"id": row["id"], "chat_id": chat_backfill,
                            "kind": kind_backfill, "time": time_backfill,
                            "source": source_backfill})

    # ── seq 高水位初始化来源核对（设计一） ────────────────────────
    hw_row = None
    try:
        hw_row = conn.execute(
            "SELECT seq FROM sqlite_sequence WHERE name = 'events'"
        ).fetchone()
    except sqlite3.OperationalError:
        pass
    autoinc_hw = int(hw_row[0]) if hw_row is not None else 0
    cp_seq_max: dict[str, int] = {}
    legacy_checkpoints = -1
    cp_path = events_path.parent / "compaction.db"
    if cp_path.exists():
        conn2 = sqlite3.connect(str(cp_path))
        try:
            if _has_column(conn2, "checkpoints", "session_key"):
                legacy_checkpoints = conn2.execute(
                    "SELECT COUNT(*) FROM checkpoints"
                    " WHERE session_key IS NULL OR session_key = ''"
                ).fetchone()[0]
            if _has_column(conn2, "checkpoints", "covered_seqs"):
                for ch, raw in conn2.execute(
                        "SELECT channel, covered_seqs FROM checkpoints"):
                    try:
                        seqs = [int(s) for s in json.loads(raw or "[]")]
                    except (TypeError, ValueError):
                        continue
                    if seqs:
                        cp_seq_max[str(ch or "")] = max(
                            cp_seq_max.get(str(ch or ""), 0), max(seqs))
        finally:
            conn2.close()
    event_seq_max: dict[str, int] = {}
    for ch, mx in conn.execute(
            "SELECT channel, COALESCE(MAX(seq), 0) FROM events"
            " GROUP BY channel"):
        event_seq_max[str(ch or "")] = int(mx)
    floors: dict[str, dict] = {}
    for ch in sorted(set(event_seq_max) | set(cache_seq_max)
                     | set(cp_seq_max)):
        floors[ch] = {
            "events_max_seq": event_seq_max.get(ch, 0),
            "cache_max_seq": cache_seq_max.get(ch, 0),
            "checkpoint_max_seq": cp_seq_max.get(ch, 0),
            "autoinc_high_water": autoinc_hw,
        }
        floors[ch]["floor"] = max(floors[ch].values())

    print(f"事件库: {events_path}"
          f"{'（dry-run，不写库）' if not args.apply else '（apply）'}")
    print(f"share_records 证据: expression 关联 "
          f"{sum(len(v) for v in cache_by_expr.values())} 条，"
          f"(channel,seq) 关联 {sum(len(v) for v in cache_by_seq.values())} 条")
    if duplicate_exprs:
        sample = list(duplicate_exprs.items())[:5]
        print(f"重复表达身份（ambiguous，不自动裁决）: {len(duplicate_exprs)}"
              f" 个 {sample}")
    for channel, s in sorted(stats.items()):
        print(f"  渠道 {channel}: 分享回填 {s['share_backfill']}，"
              f"缓存证据拒绝 {s['share_rejected']}，"
              f"缓存证据歧义 {s['share_ambiguous']}，"
              f"状态冲突 {s['status_conflict']}，"
              f"投递时间补写 {s['delivered_time_backfill']}，"
              f"投递时间跳过 {s['delivered_time_skipped']}，"
              f"来源回填 {s['source_backfill']}，"
              f"映射回填 {s['map_backfill']}，"
              f"任务书重分类 {s['task_reclass']}，"
              f"保持未知 {s['unknown_left']}")
    if unknown_samples:
        print("  未知归属样例（最多 10 条）:")
        print("\n".join(unknown_samples))
    print("channel_sequences 高水位初始化来源（floor=max，只升不降）:")
    for ch, f in floors.items():
        print(f"  渠道 {ch}: floor={f['floor']}"
              f"（events 最大 seq={f['events_max_seq']}，"
              f"旧缓存上界={f['cache_max_seq']}，"
              f"checkpoint 上界={f['checkpoint_max_seq']}，"
              f"events AUTOINCREMENT 高水位={f['autoinc_high_water']}）")
    print(f"旧渠道级 checkpoint: {legacy_checkpoints} 代"
          f"（{'不迁移、不应用到任何会话' if legacy_checkpoints >= 0 else '无 compaction 库'}）")
    print(f"映射目标: {mapping or '无（普通旧行将保持未知）'}")

    if not args.apply:
        print("dry-run 完成；确认后加 --apply 执行（建议先复制数据库副本验证，"
              "或用 --backup 让工具在 apply 前复制）。")
        conn.close()
        return 0

    if args.backup:
        shutil.copy2(events_path, args.backup)
        print(f"apply 前备份: {args.backup}")

    with conn:
        for u in updates:
            if u["chat_id"] is not None:
                conn.execute(
                    "UPDATE events SET chat_id = ?,"
                    " event_kind = COALESCE(event_kind, ?)"
                    " WHERE id = ? AND (chat_id IS NULL OR chat_id = '')",
                    (u["chat_id"], u["kind"], u["id"]))
            elif u["kind"] is not None:
                conn.execute(
                    "UPDATE events SET event_kind = ? WHERE id = ?",
                    (u["kind"], u["id"]))
            if u["time"] is not None:
                conn.execute(
                    "UPDATE events SET delivered_at = ?"
                    " WHERE id = ? AND delivered_at IS NULL"
                    " AND delivery_status = 'delivered'",
                    (u["time"], u["id"]))
            if u["source"] is not None:
                conn.execute(
                    "INSERT OR IGNORE INTO share_sources"
                    " (expression_id, event_id, source_kind, source_ref,"
                    "  title, summary)"
                    " SELECT expression_id, id, ?, ?, ?, '' FROM events"
                    " WHERE id = ? AND expression_id IS NOT NULL",
                    (u["source"]["source_kind"],
                     u["source"]["source_ref"],
                     u["source"]["title"], u["id"]))
        # seq 高水位初始化（结果随报告记录；只升不降）
        for ch, f in floors.items():
            conn.execute(
                "INSERT INTO channel_sequences (channel, last_seq)"
                " VALUES (?, ?) ON CONFLICT(channel) DO UPDATE SET"
                " last_seq = MAX(last_seq, excluded.last_seq)",
                (ch, f["floor"]))
    total = len(updates)
    print(f"apply 完成：更新 {total} 行 + 高水位 {len(floors)} 渠道"
          f"（幂等，可重跑）。")
    conn.close()
    return 0


def _verify_share_candidate(row: dict, candidates: list[dict]
                            ) -> "tuple[str, str | None, dict | None]":
    """缓存候选 → 事件行的身份核验（设计四）：role、share 候选类别、
    正文一致性、可核查时间关系、状态相干共同验证。

    返回 (verdict, chat_id, 命中缓存行)：verdict ∈ verified / rejected
    / ambiguous。歧义（多目标/多缓存行不一致）明确报告，不自动挑
    「最新一条」掩盖问题。"""
    if row["role"] != "assistant":
        return "rejected", None, None  # share 事件必为 assistant 行
    row_content = row["content"].strip()
    consistent = []
    for item in candidates:
        cache_content = (item.get("content") or "").strip()
        if row_content and cache_content and cache_content != row_content:
            continue  # 正文不一致：复用 seq 的他条事件（拒绝关联）
        consistent.append(item)
    if not consistent:
        return "rejected", None, None
    targets = {item.get("chat_id") or "" for item in consistent}
    if len(targets) > 1:
        return "ambiguous", None, None
    chat_id = targets.pop()
    if not chat_id:
        return "ambiguous", None, None
    # 可核查时间关系：prepared_at ≤ 事件 created_at + 容忍
    created = _parse_iso(row["created_at"])
    item = consistent[0]
    if created is not None:
        prepared = _parse_iso(item.get("prepared_at"))
        if prepared is not None:
            slack = created.timestamp() + _TIME_TOLERANCE_SECONDS
            if prepared.timestamp() > slack:
                return "rejected", None, None  # 时间关系不可核查
    return "verified", chat_id, item


if __name__ == "__main__":
    raise SystemExit(main())
