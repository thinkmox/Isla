"""night13 sched13-eventmail：信箱本体 + submit CLI。

全离线：tmp sqlite 注入 + 注入时钟 + subprocess CLI。
- 幂等提交（重复 batch 同回执、同 id 不同 payload 报 identity conflict）；
- append-only（信封行创建后不可变：全 API 流转前后快照一致）；
- Alert 状态机（defer 保持 pending / deliver / expire / skip + 幂等）；
- due/expired 查询（not_before / deadline 语义）；
- Context supersede（同 source 新事实替旧事实）；
- CLI 端到端（subprocess 投递 → 库中可见）。
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pytest

from agent.eventmail import EventMailStore

BASE = 1_700_000_000.0
REPO = Path(__file__).resolve().parents[1]
CLI = REPO / "tools" / "eventmail_submit.py"


def _iso(epoch: float) -> str:
    """与实现一致的本地 ISO 串（字符串比较 = 时间比较，同一格式）。"""
    return datetime.fromtimestamp(epoch).isoformat(timespec="seconds")


@pytest.fixture()
def store(tmp_path):
    s = EventMailStore(tmp_path / "eventmail.db")
    yield s
    s.close()


# ── Content：幂等提交 ─────────────────────────────────────────────

def test_submit_content_idempotent_and_conflict(store):
    items = [{"title": "周刊 38 期", "url": "https://a/38", "summary": "s"}]
    r1 = store.submit_content("ruanyifeng", "2026w38", items, now=BASE)
    assert r1["ok"] and r1["count"] == 1 and r1["dedup"] is False
    r2 = store.submit_content("ruanyifeng", "2026w38", items, now=BASE + 5)
    assert r2["dedup"] is True
    assert r2["mail_ids"] == r1["mail_ids"]  # 原回执，零新信封
    assert store.envelope_count() == 1

    with pytest.raises(ValueError, match="identity conflict"):
        store.submit_content("ruanyifeng", "2026w38",
                             [{"title": "篡改版", "url": "x"}], now=BASE + 6)
    # 空 items 拒绝
    with pytest.raises(ValueError):
        store.submit_content("ruanyifeng", "2026w39", [], now=BASE)


def test_unsettled_content_listing(store):
    store.submit_content("src", "b1", [
        {"title": "T1", "url": "u1", "summary": "s1"},
        {"title": "T2", "url": "u2", "summary": "s2"},
    ], now=BASE)
    rows = store.unsettled_content()
    assert sorted(r["title"] for r in rows) == ["T1", "T2"]
    by_title = {r["title"]: r for r in rows}
    assert by_title["T1"]["url"] == "u1" and by_title["T1"]["summary"] == "s1"


# ── append-only：信封不可变 ───────────────────────────────────────

def test_envelopes_append_only_never_mutated(store):
    r = store.report_alert("health", "disk-high", {"usage": 0.9},
                           deadline="2026-12-31T00:00:00", now=BASE)
    store.submit_content("src", "b1",
                         [{"title": "T", "url": "u", "summary": ""}], now=BASE)
    store.report_context("host", "ctx-1", {"uptime": "1d"}, now=BASE)

    def snapshot():
        return store._conn.execute(
            "SELECT seq, mail_id, kind, source_id, event_id, revision,"
            " payload_json, observed_at, not_before, expires_at, created_at"
            " FROM mail_envelopes ORDER BY seq").fetchall()

    before = [tuple(row) for row in snapshot()]
    # 全部流转 API：信封表只增不改
    store.defer_alert("disk-high", "2027-01-01T00:00:00", now=BASE + 1)
    store.deliver_alert("disk-high", "outbound-seq-1", now=BASE + 2)
    store.settle_content(store.unsettled_content()[0]["mail_id"],
                         "digest-job-1", now=BASE + 3)
    store.report_context("host", "ctx-2", {"uptime": "2d"}, now=BASE + 4)
    after = [tuple(row) for row in snapshot()]
    assert after[:len(before)] == before  # 既有信封逐字节不变
    assert len(after) == len(before) + 1  # 仅新增 context 信封
    # 无 UPDATE API：信封写路径唯一是 INSERT（结构约束，此处人工复核）


# ── Alert：状态机 ─────────────────────────────────────────────────

def test_alert_flow_states(store):
    a = store.report_alert("health", "ev-1", {"check": "disk"}, now=BASE)
    assert a["status"] == "pending" and a["dedup"] is False
    # 幂等：同 event_id 重报（源重试）返回原状态
    again = store.report_alert("health", "ev-1", {"check": "disk"}, now=BASE + 1)
    assert again["dedup"] is True and again["mail_id"] == a["mail_id"]

    # defer：保持 pending，not_before 推后（相对未来时刻）
    assert store.defer_alert("ev-1", _iso(BASE + 100), now=BASE + 2) is True
    assert store.due_alerts(BASE + 3) == []  # 查询侧：未到 not_before 不出
    # 到期 → 查询出 → 投递结算（deliver 只守 pending 态，due 是查询纪律）
    pulled = store.due_alerts(BASE + 101)
    assert [x["event_id"] for x in pulled] == ["ev-1"]
    assert store.deliver_alert("ev-1", "msg-1", now=BASE + 101) is True
    assert store.due_alerts(BASE + 102) == []  # delivered 后不再出
    assert store.deliver_alert("ev-1", "msg-1", now=BASE + 102) is False  # 幂等
    actions = [t["action"] for t in store.transitions_for(a["mail_id"])]
    assert actions == ["submitted", "deferred", "delivered"]


def test_alert_expire_and_skip(store):
    # deadline 在过去 → 报告即已超期（字符串 ISO 同格式可比较）
    store.report_alert("health", "ev-x", {}, deadline=_iso(BASE - 100),
                       now=BASE)
    store.report_alert("health", "ev-s", {}, now=BASE)
    expired = store.expired_alerts(BASE + 10)
    assert [x["event_id"] for x in expired] == ["ev-x"]
    # due/expired 不相交：超期者归过期路径，未设 deadline 的照常 due
    assert [x["event_id"] for x in store.due_alerts(BASE + 10)] == ["ev-s"]
    assert store.expire_alert("ev-x", now=BASE + 11) is True
    assert store.expired_alerts(BASE + 12) == []
    assert store.skip_alert("ev-s", reason="dup", now=BASE + 12) is True
    assert store.skip_alert("ev-s", now=BASE + 13) is False  # 非 pending


# ── Context：supersede ────────────────────────────────────────────

def test_context_supersedes_old_fact(store):
    c1 = store.report_context("host", "ctx-1", {"uptime": "1d"}, now=BASE)
    assert store.active_context(BASE + 1)[0]["payload"] == {"uptime": "1d"}
    c2 = store.report_context("host", "ctx-2", {"uptime": "2d"}, now=BASE + 2)
    assert c2["superseded"] == 1
    active = store.active_context(BASE + 3)
    assert len(active) == 1
    assert active[0]["payload"] == {"uptime": "2d"}  # 新事实在场
    actions = [t["action"] for t in store.transitions_for(c1["mail_id"])]
    assert "superseded" in actions  # 旧事实打 superseded transition（信封不动）
    # expires_at 过滤：过期事实不 active
    store.report_context("host", "ctx-3", {"u": "3"},
                         expires_at=_iso(BASE - 1), now=BASE + 4)
    assert store.active_context(BASE + 100) == []


# ── CLI 端到端 ────────────────────────────────────────────────────

def test_cli_alert_roundtrip(tmp_path):
    db = tmp_path / "cli.db"
    r = subprocess.run(
        [sys.executable, str(CLI), "--db", str(db), "--type", "alert",
         "--source", "health", "--event-id", "disk-20260921",
         "--payload", '{"usage": 0.9}', "--deadline", "2026-12-31T00:00:00"],
        capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    receipt = json.loads(r.stdout)
    assert receipt["ok"] is True and receipt["dedup"] is False

    store = EventMailStore(db)
    due = store.due_alerts(BASE + 1)
    assert [x["event_id"] for x in due] == ["disk-20260921"]
    store.close()

    # 幂等重投：CLI 再跑一次 → dedup 回执
    r2 = subprocess.run(
        [sys.executable, str(CLI), "--db", str(db), "--type", "alert",
         "--source", "health", "--event-id", "disk-20260921",
         "--payload", '{"usage": 0.9}'],
        capture_output=True, text=True, timeout=60)
    assert json.loads(r2.stdout)["dedup"] is True


def test_cli_content_roundtrip(tmp_path):
    db = tmp_path / "cli2.db"
    r = subprocess.run(
        [sys.executable, str(CLI), "--db", str(db), "--type", "content",
         "--source", "ruanyifeng", "--batch-id", "2026w38",
         "--title", "科技爱好者周刊", "--url", "https://example.com/38",
         "--summary", "本期话题"],
        capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["count"] == 1

    store = EventMailStore(db)
    rows = store.unsettled_content()
    assert rows[0]["title"] == "科技爱好者周刊"
    store.close()

    # 缺参数：报错非零退出
    r3 = subprocess.run(
        [sys.executable, str(CLI), "--db", str(db), "--type", "alert",
         "--source", "health"],
        capture_output=True, text=True, timeout=60)
    assert r3.returncode == 2
