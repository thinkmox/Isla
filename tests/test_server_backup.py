"""night11 r11-data-retention：server_backup 备份/体检工具。

tmp 双库 → backup 后目标文件存在且可用 sqlite 打开查询同内容、过期
快照被清理、report 输出含库名与表行数、CLI 入口可跑。全部离线。
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from tools.server_backup import backup_dbs, main, report


def _make_db(path: Path, table: str = "items") -> None:
    conn = sqlite3.connect(str(path))
    conn.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, note TEXT)")
    conn.execute(f"INSERT INTO {table} (note) VALUES ('hello')")
    conn.commit()
    conn.close()


def test_backup_creates_queryable_snapshots(tmp_path):
    a = tmp_path / "isla.db"
    b = tmp_path / "memory.db"
    _make_db(a)
    _make_db(b, table="turns")
    dest = tmp_path / "backups"

    snapshots, removed = backup_dbs([str(a), str(b)], str(dest))

    assert removed == []
    today = datetime.now().strftime("%Y%m%d")
    snap_a = Path(snapshots[0])
    assert snap_a.name == f"isla-{today}.db"
    conn = sqlite3.connect(str(snap_a))
    rows = conn.execute("SELECT note FROM items").fetchall()
    conn.close()
    assert rows == [("hello",)]  # 快照可打开且内容一致


def test_backup_prunes_expired_snapshots(tmp_path):
    a = tmp_path / "isla.db"
    _make_db(a)
    dest = tmp_path / "backups"
    dest.mkdir()
    stale_date = (datetime.now() - timedelta(days=20)).strftime("%Y%m%d")
    stale = dest / f"isla-{stale_date}.db"
    stale.write_bytes(b"stale")  # 过期快照（格式合法即被清理）
    keep_date = (datetime.now() - timedelta(days=3)).strftime("%Y%m%d")
    keep = dest / f"isla-{keep_date}.db"
    keep.write_bytes(b"keep")  # 保留期内 → 不清理（当日快照会覆盖它）
    stray = dest / "unrelated.db"
    stray.write_bytes(b"stray")  # 无日期格式 → 不动

    snapshots, removed = backup_dbs([str(a)], str(dest), keep_days=14)

    assert removed == [stale.name]
    assert not stale.exists()
    assert keep.exists()
    assert stray.exists()
    assert Path(snapshots[0]).exists()


def test_report_lists_size_and_tables(tmp_path):
    a = tmp_path / "isla.db"
    _make_db(a)
    lines = report([str(a)])
    assert any("isla.db" in line for line in lines)
    assert any("items" in line and "1 行" in line for line in lines)


def test_cli_backup_and_report(tmp_path, capsys):
    a = tmp_path / "isla.db"
    _make_db(a)
    dest = tmp_path / "backups"

    assert main(["backup", "--dest", str(dest), str(a)]) == 0
    out = capsys.readouterr().out
    assert "backup:" in out

    assert main(["report", str(a)]) == 0
    out = capsys.readouterr().out
    assert "isla.db" in out


def test_cli_missing_source_skipped(tmp_path, capsys):
    dest = tmp_path / "backups"
    ghost = tmp_path / "ghost.db"  # 不存在 → 跳过不崩
    assert main(["backup", "--dest", str(dest), str(ghost)]) == 0
    assert "backup:" not in capsys.readouterr().out
