"""eventmail 同机直投 CLI（night13 sched13-eventmail）。

给 systemd timer 脚本（health_probe/feed_watch 场景外的手工投递）与
人工排障用：argparse 解析 → 直投本机 sqlite → stdout 输出 JSON 回执。
重复提交天然幂等（同批次/同 event_id 返回原回执，dedup=true）。

用法示例：
  python tools/eventmail_submit.py --type alert --source health \\
      --event-id disk-high-20260921 --payload '{"usage": 0.9}'
  python tools/eventmail_submit.py --type content --source ruanyifeng \\
      --batch-id 2026w38 --title "科技爱好者周刊" --url "https://..."
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 直接脚本运行（python tools/eventmail_submit.py）时补 repo 根到 path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.eventmail import EventMailStore  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="eventmail 信箱同机直投（alert/content），JSON 回执输出")
    parser.add_argument("--db", default="data/eventmail.db",
                        help="信箱 sqlite 路径（默认 data/eventmail.db）")
    parser.add_argument("--type", dest="kind", required=True,
                        choices=["alert", "content"], help="投递类型")
    parser.add_argument("--source", required=True, help="来源标识 source_id")
    parser.add_argument("--event-id", default=None,
                        help="alert：幂等事件 id（必填）")
    parser.add_argument("--batch-id", default=None,
                        help="content：幂等批次 id（必填）")
    parser.add_argument("--deadline", default=None,
                        help="alert：处理截止（ISO 串，超期进 expired_alerts）")
    parser.add_argument("--not-before", default=None,
                        help=" ISO 串：在此之前不投递")
    parser.add_argument("--payload", default=None,
                        help="alert：payload JSON 串或纯文本")
    parser.add_argument("--title", default=None, help="content：条目标题")
    parser.add_argument("--url", default=None, help="content：条目链接")
    parser.add_argument("--summary", default=None, help="content：条目摘要")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = EventMailStore(args.db)
    try:
        if args.kind == "alert":
            if not args.event_id:
                print(json.dumps({"ok": False,
                                  "error": "alert 需要 --event-id"},
                                 ensure_ascii=False))
                return 2
            payload = args.payload
            if payload is not None:
                try:
                    payload = json.loads(payload)
                except json.JSONDecodeError:
                    pass  # 非 JSON：按纯文本事实保存
            receipt = store.report_alert(
                args.source, args.event_id, payload,
                deadline=args.deadline, not_before=args.not_before)
        else:
            if not args.batch_id or not args.title:
                print(json.dumps({"ok": False,
                                  "error": "content 需要 --batch-id 与 --title"},
                                 ensure_ascii=False))
                return 2
            receipt = store.submit_content(
                args.source, args.batch_id,
                [{"title": args.title, "url": args.url or "",
                  "summary": args.summary or ""}])
        print(json.dumps(receipt, ensure_ascii=False))
        return 0
    except ValueError as e:  # identity conflict 等
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
