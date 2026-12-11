"""Recover legacy wake-share context from exact saved reactions; dry-run default.

Only delivered shares with matching expression/source/stance/doubt are eligible.
No new model explanations are generated, and existing snapshots stay unchanged.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.share_context import share_context_snapshot


def backfill(root: Path, *, apply: bool = False) -> int:
    def read(name):
        c = sqlite3.connect((root / name).resolve().as_uri() + "?mode=ro", uri=True)
        c.row_factory = sqlite3.Row
        return c
    events = read("isla.db")
    ledger = read("expression_delivery.db")
    affect = read("affect.db")
    writer = sqlite3.connect(root / "isla.db") if apply else None
    try:
        has_context = "context_json" in {r[1] for r in events.execute("PRAGMA table_info(share_sources)")}
        if apply and not has_context:
            raise RuntimeError("Run the new SessionStore schema migration before applying")
        count = 0
        for event in events.execute(
                "SELECT e.expression_id,e.created_at,e.channel,e.chat_id,s.* FROM events e "
                "JOIN share_sources s ON s.expression_id=e.expression_id AND s.event_id=e.id "
                "WHERE e.role='assistant' AND e.event_kind='share' "
                "AND e.delivery_status='delivered' AND s.source_kind='wake'"):
            if has_context and json.loads(event["context_json"] or "{}").get("stance"):
                continue
            cached = ledger.execute("SELECT * FROM share_records WHERE expression_id=?",
                                    (event["expression_id"],)).fetchone()
            if (cached is None or cached["source_ref"] != event["source_ref"]
                    or cached["channel"] != event["channel"] or cached["chat_id"] != event["chat_id"]):
                continue
            reaction = affect.execute(
                "SELECT * FROM reactions WHERE mail_id=? AND stance=? AND doubt=? "
                "AND created_at<=? ORDER BY created_at DESC LIMIT 1",
                (event["source_ref"], cached["stance"], cached["doubt"], event["created_at"])).fetchone()
            if reaction is None:
                continue
            context = share_context_snapshot({
                "noticed_why": reaction["noticed_why"], "stance": reaction["stance"],
                "doubt": reaction["doubt"], "motivation": reaction["expression_motive"],
                "relation_strength": reaction["memory_link"],
                "used_memory_ids": json.loads(reaction["related_memory_ids"] or "[]")})
            # Legacy recall delivery is not provable here; do not invent its text.
            if writer is not None:
                writer.execute("UPDATE share_sources SET context_json=? WHERE expression_id=?",
                               (json.dumps(context, ensure_ascii=False), event["expression_id"]))
            count += 1
        if writer is not None:
            writer.commit()
        return count
    finally:
        events.close(); ledger.close(); affect.close()
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print(json.dumps({"apply": args.apply, "matched": backfill(args.data_dir, apply=args.apply)}))
