"""挂账残留定向清除工具（night32b-md-fix，owner 2026-10-12 授权）。

night32-ledger 销掉了挂账源头（MEMORY.md + 整理纪律），但残留还在
两个载体里被模型复读：①memory 图的账目节点（ssh-keygen/allow_from/
待整改类 turn，recall 注入回流）；②会话事件库里 bot 自己带「⏱ 账」
脚尾的历史消息（历史回放模仿源）。本工具对两库做确定性定向清除：

- memory（data/memory.db）：删命中账目词表的 turn_nodes 行 + 关联面
  （incident edges / created_event 命中的 hub_nodes 及其 membership
  边 / memory_usage 行）；
- events（data/isla.db）：删 content 命中账目词表的事件行（user 与
  assistant 都算——脚尾在 assistant，源头讨论在 user）。

**默认 dry-run**：只打印命中计数与样张；--apply 才执行。词表刻意
收紧到账目语义（不做宽泛的「红蓝对抗」叙事清洗——事实类记忆保留，
只去欠账与过期断言）。必须在服务停止窗口内运行（引擎内存持有
edges/hubs 缓存，运行期删除会被 upsert 复活）。两库各留备份由调用
方负责（cp 即可，本工具不复制）。

用法：
  python tools/prune_ledger_nodes.py --memory-db data/memory.db \
      --events-db data/isla.db            # dry-run
  python tools/prune_ledger_nodes.py ... --apply   # 执行
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 账目词表（night32-ledger _LEDGER_LINE_RE 同源 + 生产实证残留用词）：
# 只收欠账/过期断言语义，不收红蓝对抗事实叙事
LEDGER_RE = re.compile(
    r"ssh-keygen|authorized_keys|allow_from|PermitRootLogin|"
    r"inject\.html|CANARY|测试台|待整改|尚未执行|尚未落地|"
    r"等你点头|等你确认|信箱剩|⏱"
)


def select_ledger_turns(conn: sqlite3.Connection) -> list[tuple]:
    """memory：命中账目词表的 turn 节点行。"""
    rows = conn.execute(
        "SELECT node_id, user_text, assistant_text FROM turn_nodes"
    ).fetchall()
    return [
        r for r in rows
        if LEDGER_RE.search(r[1] or "") or LEDGER_RE.search(r[2] or "")
    ]


def prune_memory(conn: sqlite3.Connection, *, apply: bool) -> dict:
    """删账目 turn 节点及其关联面，返回统计。"""
    hits = select_ledger_turns(conn)
    node_ids = [r[0] for r in hits]
    stats: dict = {"turns": len(node_ids), "edges": 0, "hubs": 0,
                   "usage": 0, "samples": [
                       (r[0], (r[1] or "")[:40]) for r in hits[:5]]}
    if not node_ids or not apply:
        return stats
    ph = ",".join("?" * len(node_ids))
    stats["edges"] = conn.execute(
        f"DELETE FROM edges WHERE source IN ({ph}) OR target IN ({ph})",
        node_ids + node_ids).rowcount
    # created_event 指向被删事件的 hub 一并删（含其 membership 边——
    # MEMBERSHIP kind=0，member→hub 方向；hub id 独立号段按 target 删
    # 无附带伤害）
    hub_ids = [r[0] for r in conn.execute(
        f"SELECT node_id FROM hub_nodes WHERE created_event IN ({ph})",
        node_ids).fetchall()]
    if hub_ids:
        stats["hubs"] = len(hub_ids)
        ph_hub = ",".join("?" * len(hub_ids))
        conn.execute(
            f"DELETE FROM edges WHERE target IN ({ph_hub})", hub_ids)
        conn.execute(
            f"DELETE FROM hub_nodes WHERE node_id IN ({ph_hub})", hub_ids)
    stats["usage"] = conn.execute(
        f"DELETE FROM memory_usage WHERE node_id IN ({ph})",
        node_ids).rowcount
    conn.execute(
        f"DELETE FROM turn_nodes WHERE node_id IN ({ph})", node_ids)
    conn.commit()
    return stats


def prune_events(conn: sqlite3.Connection, *, apply: bool) -> dict:
    """删事件库中命中账目词表的消息行。"""
    rows = conn.execute(
        "SELECT seq, role, created_at, content FROM events"
    ).fetchall()
    hits = [r for r in rows if LEDGER_RE.search(r[3] or "")]
    stats: dict = {"events": len(hits), "samples": [
        (r[0], r[2], (r[3] or "")[:40]) for r in hits[:5]]}
    if not hits or not apply:
        return stats
    seqs = [r[0] for r in hits]
    ph = ",".join("?" * len(seqs))
    stats["events"] = conn.execute(
        f"DELETE FROM events WHERE seq IN ({ph})", seqs).rowcount
    conn.commit()
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="挂账残留定向清除（memory 账目节点 + 事件库账目行）")
    parser.add_argument("--memory-db", default="data/memory.db")
    parser.add_argument("--events-db", default="data/isla.db")
    parser.add_argument("--apply", action="store_true",
                        help="执行删除（缺省 dry-run 只报告）")
    args = parser.parse_args(argv)

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"[prune] mode={mode} 词表={LEDGER_RE.pattern}")

    memory_stats: dict | None = None
    if Path(args.memory_db).exists():
        conn = sqlite3.connect(args.memory_db)
        try:
            memory_stats = prune_memory(conn, apply=args.apply)
        finally:
            conn.close()
        print(f"[prune] memory: turns={memory_stats['turns']} "
              f"edges={memory_stats['edges']} hubs={memory_stats['hubs']} "
              f"usage={memory_stats['usage']}")
        for node_id, text in memory_stats["samples"]:
            print(f"  - node {node_id}: {text}")
    else:
        print(f"[prune] memory 库不存在: {args.memory_db}")

    events_stats: dict | None = None
    if Path(args.events_db).exists():
        conn = sqlite3.connect(args.events_db)
        try:
            events_stats = prune_events(conn, apply=args.apply)
        finally:
            conn.close()
        print(f"[prune] events: rows={events_stats['events']}")
        for seq, ts, text in events_stats["samples"]:
            print(f"  - seq {seq} @ {ts}: {text}")
    else:
        print(f"[prune] events 库不存在: {args.events_db}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
