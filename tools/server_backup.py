"""服务器数据库备份/体检工具（night11 r11-data-retention，纯 stdlib）。

用法：
    python tools/server_backup.py backup --dest /opt/backups \\
        /opt/isla/data/isla.db /opt/isla/data/memory.db
    python tools/server_backup.py report /opt/isla/data/isla.db

backup：sqlite3 backup API 逐库快照到 dest_dir（目标名
<库名>-YYYYMMDD.db，同名覆盖当日），并清理 dest_dir 内超 keep_days
天的过期快照（按文件名内日期判定，只动形如 *-YYYYMMDD.db 的快照）。
report：只读体检（每库文件大小与各表行数），mode=ro 打开不写库。

systemd 定时：见 systemd/isla-backup.service 与 isla-backup.timer
（安装命令在单元文件头注释）。
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path


def backup_dbs(db_paths, dest_dir, keep_days: int = 14) -> tuple[list[str], list[str]]:
    """逐库快照到 dest_dir 并清理过期快照。

    返回 (快照路径列表, 被清理的过期快照名列表)。
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    date_tag = datetime.now().strftime("%Y%m%d")

    snapshots: list[str] = []
    for db_path in db_paths:
        src_path = Path(db_path)
        if not src_path.exists():
            print(f"backup: 跳过不存在的库 {src_path}", file=sys.stderr)
            continue
        target = dest / f"{src_path.stem}-{date_tag}.db"
        src = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
        dst = sqlite3.connect(str(target))
        try:
            src.backup(dst)  # sqlite3 backup API：在线一致快照
        finally:
            dst.close()
            src.close()
        snapshots.append(str(target))

    removed = _prune_snapshots(dest, keep_days)
    return snapshots, removed


def _prune_snapshots(dest: Path, keep_days: int) -> list[str]:
    """清理 dest_dir 内快照日期早于 now-keep_days 的 *-YYYYMMDD.db。"""
    removed: list[str] = []
    cutoff = datetime.now() - timedelta(days=keep_days)
    for f in sorted(dest.glob("*.db")):
        snap_date = _parse_snapshot_date(f)
        if snap_date is not None and snap_date < cutoff:
            f.unlink()
            removed.append(f.name)
    return removed


def _parse_snapshot_date(path: Path) -> "datetime | None":
    """从快照名 <库名>-YYYYMMDD.db 解析日期；不合格式返回 None。"""
    name = path.name
    if not name.endswith(".db"):
        return None
    date_part = name[:-3].rsplit("-", 1)[-1]
    if len(date_part) != 8 or not date_part.isdigit():
        return None
    try:
        return datetime.strptime(date_part, "%Y%m%d")
    except ValueError:
        return None


def report(db_paths) -> list[str]:
    """只读体检：每库文件大小与各表行数（mode=ro，不写库）。"""
    lines: list[str] = []
    for db_path in db_paths:
        p = Path(db_path)
        if not p.exists():
            lines.append(f"[缺失] {p}")
            continue
        lines.append(f"{p.name}: {p.stat().st_size} bytes")
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        try:
            tables = [
                r[0] for r in conn.execute(
                    "SELECT name FROM sqlite_master"
                    " WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                )
            ]
            for t in tables:
                n = conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                lines.append(f"  {t}: {n} 行")
        finally:
            conn.close()
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="server_backup",
        description="Isla 数据库备份/体检（纯 stdlib sqlite3）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_backup = sub.add_parser("backup", help="逐库快照并清理过期快照")
    p_backup.add_argument("--dest", required=True, help="快照目标目录")
    p_backup.add_argument("--keep-days", type=int, default=14,
                          help="快照保留天数（默认 14）")
    p_backup.add_argument("dbs", nargs="+", help="源库路径")

    p_report = sub.add_parser("report", help="只读体检（大小/表行数）")
    p_report.add_argument("dbs", nargs="+", help="库路径")

    args = parser.parse_args(argv)
    if args.command == "backup":
        snapshots, removed = backup_dbs(args.dbs, args.dest,
                                        keep_days=args.keep_days)
        for s in snapshots:
            print(f"backup: {s}")
        for r in removed:
            print(f"pruned: {r}")
    else:
        for line in report(args.dbs):
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
