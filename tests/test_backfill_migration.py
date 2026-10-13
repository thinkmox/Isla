"""迁移与回填测试（PLAN-proactive-complete-remediation step6）。

覆盖：旧库幂等加列迁移、backfill 工具 dry-run/apply、share_records
可信证据回填、显式归属映射、任务书重分类、未知行对目标读端不可见、
重复迁移幂等、旧渠道级 checkpoint 不应用。
"""
from __future__ import annotations

import asyncio
import sqlite3
import subprocess
import sys
from pathlib import Path

from agent.loop import AgentLoop
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

CHANNEL = "qqbot"
CHAT = "c2c:owner"
TOOL = Path(__file__).resolve().parents[1] / "tools" / \
    "backfill_event_targets.py"


def _old_schema_db(path: Path) -> None:
    """构造升级前的旧库形态（无 chat_id/event_kind/expression_id/
    delivered_at 列）。"""
    conn = sqlite3.connect(str(path))
    conn.execute("""
        CREATE TABLE events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            seq INTEGER,
            channel TEXT,
            role TEXT,
            content TEXT,
            delivery_status TEXT,
            created_at TEXT
        )""")
    rows = [
        (1, CHANNEL, "user", "旧的用户消息", "received"),
        (2, CHANNEL, "assistant", "旧的回复", "delivered"),
        (3, CHANNEL, "user", "【主动分享任务】旧任务书", "received"),
        (4, CHANNEL, "assistant", "旧的失败分享", "delivery_failed"),
    ]
    conn.executemany(
        "INSERT INTO events (seq, channel, role, content, delivery_status)"
        " VALUES (?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()


def _ledger_with_share(path: Path) -> None:
    conn = sqlite3.connect(str(path))
    conn.execute("""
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
        )""")
    conn.execute(
        "INSERT INTO share_records (expression_id, source, channel,"
        " chat_id, seq, content, prepared_at, delivered_at)"
        " VALUES ('w:old:1', 'wake', ?, ?, 4, ?, '2026-10-12T22:00:00',"
        " '2026-10-12T22:00:05')", (CHANNEL, "c2c:other", "旧的失败分享"))
    conn.commit()
    conn.close()


def test_old_db_idempotent_migration(tmp_path):
    """旧库（无新列）首次以新代码打开：幂等加列 + 索引；旧事实全保
    留；重复打开不再变更。"""
    db = tmp_path / "isla.db"
    _old_schema_db(db)
    store = SessionStore(db)
    events = store.load_history(CHANNEL)
    assert len(events) == 4, "旧事实零丢失"
    assert all(e.chat_id is None for e in events), "旧行归属未知（NULL）"
    store.close()
    # 重复打开（幂等）
    store2 = SessionStore(db)
    assert len(store2.load_history(CHANNEL)) == 4
    store2.close()


def test_backfill_dry_run_and_apply(tmp_path):
    """dry-run 零写入；--apply 回填 share 证据行 + 显式映射行 + 任务
    书重分类；无映射行保持未知；重复 apply 幂等。"""
    db = tmp_path / "isla.db"
    ledger_db = tmp_path / "expression_delivery.db"
    _old_schema_db(db)
    _ledger_with_share(ledger_db)
    store = SessionStore(db)  # 触发幂等迁移
    store.close()

    def run(*extra):
        return subprocess.run(
            [sys.executable, str(TOOL), "--events", str(db),
             "--ledger", str(ledger_db), *extra],
            capture_output=True, text=True)

    # dry-run：报告但不写库
    r = run()
    assert r.returncode == 0, r.stderr
    assert "dry-run" in r.stdout
    store = SessionStore(db)
    rows = {e.seq: e for e in store.load_history(CHANNEL)}
    assert all(e.chat_id is None for e in rows.values()), \
        "dry-run 不得写库"
    store.close()

    # apply：显式映射 + share 证据
    r = run("--apply", "--map", f"{CHANNEL}={CHAT}")
    assert r.returncode == 0, r.stderr
    store = SessionStore(db)
    rows = {e.seq: e for e in store.load_history(CHANNEL)}
    assert rows[1].chat_id == CHAT and rows[2].chat_id == CHAT, \
        "映射行回填"
    assert rows[3].event_kind == "programmatic_task", \
        "任务书按标识重分类（一次性迁移）"
    assert rows[4].chat_id == "c2c:other" and rows[4].event_kind == "share", \
        "share_records 可信证据回填（不凭映射猜测分享归属）"
    store.close()

    # 重复 apply 幂等（第二次无行可动）
    r2 = run("--apply", "--map", f"{CHANNEL}={CHAT}")
    assert r2.returncode == 0
    store = SessionStore(db)
    rows2 = {e.seq: e for e in store.load_history(CHANNEL)}
    assert (rows2[1].chat_id, rows2[4].chat_id) == (CHAT, "c2c:other")
    store.close()


def test_unknown_rows_invisible_until_backfill(tmp_path):
    """归属未知的旧行不进具体目标的模型上下文（恢复读端）；显式回填
    后恢复可见——「未知不越权」与「显式映射恢复单目标旧历史」。"""
    db = tmp_path / "isla.db"
    _old_schema_db(db)
    store = SessionStore(db)
    bus = MessageBus()
    loop = AgentLoop(bus=bus, provider=object(), tools=ToolRegistry(),
                     session_store=store)
    history, _ = loop._restore_history(CHANNEL, session_key=f"{CHANNEL}:{CHAT}")
    assert history == [], "未知归属旧行不进目标会话"
    bus.stop()
    store.close()

    # 显式回填后可见
    r = subprocess.run(
        [sys.executable, str(TOOL), "--events", str(db),
         "--ledger", str(tmp_path / "missing.db"), "--apply",
         "--map", f"{CHANNEL}={CHAT}"],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    store = SessionStore(db)
    bus = MessageBus()
    loop = AgentLoop(bus=bus, provider=object(), tools=ToolRegistry(),
                     session_store=store)
    history, _ = loop._restore_history(CHANNEL, session_key=f"{CHANNEL}:{CHAT}")
    texts = [str(m["content"]) for m in history]
    assert "旧的用户消息" in texts and "旧的回复" in texts
    # 失败分享行（delivery_failed）仍不入史；任务书不入 user 消息断言
    # 由读端 event_kind 过滤（restore 恒回放 user 行——任务书属生成上
    # 下文，表达材料读端另行排除）
    assert not any("旧的失败分享" in t for t in texts)
    bus.stop()
    store.close()


def test_no_mapping_keeps_unknown(tmp_path):
    """无映射时普通旧行保持未知（不凭白名单/唯一性自动分配）。"""
    db = tmp_path / "isla.db"
    _old_schema_db(db)
    store = SessionStore(db)
    store.close()
    r = subprocess.run(
        [sys.executable, str(TOOL), "--events", str(db),
         "--ledger", str(tmp_path / "missing.db"), "--apply"],
        capture_output=True, text=True)
    assert r.returncode == 0
    assert "保持未知" in r.stdout
    store = SessionStore(db)
    assert all(e.chat_id is None for e in store.load_history(CHANNEL))
    store.close()


def test_production_legacy_ledger_without_share_records(tmp_path):
    db = tmp_path / "isla.db"
    _old_schema_db(db)
    SessionStore(db).close()
    ledger = tmp_path / "expression_delivery.db"
    with sqlite3.connect(ledger) as conn:
        conn.execute("CREATE TABLE expression_deliveries(expression_id TEXT PRIMARY KEY)")
    result = subprocess.run(
        [sys.executable, str(TOOL), "--events", str(db), "--ledger", str(ledger),
         "--map", f"{CHANNEL}={CHAT}", "--apply"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    store = SessionStore(db)
    assert len(store.load_history(CHANNEL, chat_id=CHAT)) == 4
    store.close()
