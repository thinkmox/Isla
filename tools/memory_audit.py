"""记忆引用审计 CLI（night15-citation）。

查询 memory_usage 表（recall=召回曝光 / cited=回复引用），供 owner
人工审计与后续 review 轮用；json 输出。只读不改（追加式协议的观测面）。

用法示例：
  python tools/memory_audit.py --db data/memory.db recent --limit 20
  python tools/memory_audit.py top --limit 10
  python tools/memory_audit.py orphans --limit 20
  python tools/memory_audit.py hitrate --limit 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 直接脚本运行（python tools/memory_audit.py）时补 repo 根到 path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.memory.model import MEMORY_DB_PATH  # noqa: E402
from agent.memory.store import MemoryStore  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="记忆引用审计（memory_usage 表查询），JSON 输出")
    parser.add_argument("--db", default=MEMORY_DB_PATH,
                        help=f"记忆 sqlite 路径（默认 {MEMORY_DB_PATH}，"
                             f"与 build_agent 装配一致）")
    sub = parser.add_subparsers(dest="command", required=True)

    p_recent = sub.add_parser("recent", help="最近 N 条 usage 事件")
    p_recent.add_argument("--limit", type=int, default=50)

    p_top = sub.add_parser("top", help="按 cited 次数降序的记忆节点")
    p_top.add_argument("--limit", type=int, default=20)

    p_orphans = sub.add_parser(
        "orphans", help="近期 commit 过但 cited 次数为 0 的记忆")
    p_orphans.add_argument("--limit", type=int, default=20)

    p_hitrate = sub.add_parser(
        "hitrate", help="recall→cited 引用转化率（night16 基线）")
    p_hitrate.add_argument("--limit", type=int, default=20)

    return parser


def _cmd_recent(store: MemoryStore, limit: int) -> dict:
    return {"ok": True, "command": "recent", "items": store.list_recent(limit)}


def _cmd_top(store: MemoryStore, limit: int) -> dict:
    counts = store.count_by_node()
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    turns = {t.node_id: t for t in store.load_turns()}
    items = [
        {
            "node_id": node_id,
            "cited": count,
            "user_text": turns[node_id].user_text if node_id in turns else None,
        }
        for node_id, count in ranked
    ]
    return {"ok": True, "command": "top", "items": items}


def _cmd_orphans(store: MemoryStore, limit: int) -> dict:
    cited = store.count_by_node()
    orphans = [
        {
            "node_id": turn.node_id,
            "turn_id": turn.turn_id,
            "user_text": turn.user_text,
            "committed_at": turn.committed_at,
        }
        for turn in sorted(store.load_turns(), key=lambda t: -t.node_id)
        if cited.get(turn.node_id, 0) == 0
    ][:limit]
    return {"ok": True, "command": "orphans", "items": orphans}


def _cmd_hitrate(store: MemoryStore, limit: int) -> dict:
    """night16 基线：recall→cited 转化率（纯 SQL 离线，只读）。

    recall/cited 事件总量与去重节点数、转化率 cited_nodes/recall_nodes
    （无 recall 时为 null）、零引用节点数（被召回但从未被引用）、近
    limit 条明细。指标按去重节点计——同一节点同回合多帧引用不虚增。
    """
    grouped = store._conn.execute(
        "SELECT event, COUNT(*), COUNT(DISTINCT node_id) "
        "FROM memory_usage GROUP BY event"
    ).fetchall()
    stats = {row[0]: (row[1], row[2]) for row in grouped}
    recall_events, recall_nodes = stats.get("recall", (0, 0))
    cited_events, cited_nodes = stats.get("cited", (0, 0))
    zero_cited = store._conn.execute(
        "SELECT COUNT(*) FROM ("
        "  SELECT DISTINCT node_id FROM memory_usage WHERE event = 'recall'"
        "  EXCEPT"
        "  SELECT DISTINCT node_id FROM memory_usage WHERE event = 'cited'"
        ")"
    ).fetchone()[0]
    return {
        "ok": True,
        "command": "hitrate",
        "recall_events": recall_events,
        "cited_events": cited_events,
        "recall_nodes": recall_nodes,
        "cited_nodes": cited_nodes,
        "conversion_rate": (
            cited_nodes / recall_nodes if recall_nodes else None
        ),
        "zero_cited_nodes": zero_cited,
        "recent": store.list_recent(limit),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "hitrate" and not Path(args.db).exists():
        # hitrate 语义要求既有库：避免 MemoryStore 静默建空库掩盖错误
        print(json.dumps(
            {"ok": False, "error": f"memory db 不存在: {args.db}"},
            ensure_ascii=False))
        return 1
    store = MemoryStore(args.db)
    try:
        if args.command == "recent":
            out = _cmd_recent(store, args.limit)
        elif args.command == "top":
            out = _cmd_top(store, args.limit)
        elif args.command == "hitrate":
            out = _cmd_hitrate(store, args.limit)
        else:
            out = _cmd_orphans(store, args.limit)
        print(json.dumps(out, ensure_ascii=False))
        return 0
    except Exception as e:
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
