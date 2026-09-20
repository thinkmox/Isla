"""night15-citation：记忆引用协议 + 召回审计（memory_usage 表 + CLI）。

全离线：tmp MemoryStore / 假 engine / 真 MemoryPlugin；CLI 直接调
main(argv) + capsys 捕获 stdout。
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from agent.memory.engine import MemoryEngine
from agent.memory.model import MemoryConfig, RecallHit, Turn
from agent.memory.store import MemoryStore
from agent.plugins.builtin.memory_plugin import MemoryPlugin
from bus.events import InboundMessage
from tools.memory_audit import main as cli_main


T0 = "2026-09-01T10:00:00+08:00"


class KeywordEmbedder:
    """关键词 → 单位基向量（test_memory_recall 同款简化）。"""

    DIM = 4

    def embed(self, text: str) -> tuple[float, ...]:
        return (1.0, 0.0, 0.0, 0.0)

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        return [self.embed(t) for t in texts]


def _make_engine(tmp_path) -> tuple[MemoryStore, MemoryEngine]:
    store = MemoryStore(tmp_path / "memory.db")
    engine = MemoryEngine(store, KeywordEmbedder(), MemoryConfig())
    return store, engine


class _FakeEngine:
    """真 store + 假召回/commit（citation 记录面单测用）。"""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store
        self.committed: list[dict] = []

    def recall(self, query_text: str) -> list[RecallHit]:
        return []

    def context_block(self, hits) -> str:
        return ""

    def commit_turn(self, **kwargs) -> None:
        self.committed.append(kwargs)


def _seed_turn(store: MemoryStore, node_id: int) -> None:
    store.upsert_turn(Turn(
        node_id=node_id, turn_id=f"turn-{node_id}", channel="cli",
        user_text=f"事实{node_id}", assistant_text="好的",
        user_dense=None, assistant_dense=None,
        started_at=T0, committed_at=T0, inter_gap_seconds=None,
    ))


def _handle(channel: str = "cli", reply: str | None = None,
            content: str = "你好") -> SimpleNamespace:
    msg = InboundMessage(channel=channel, sender="u", chat_id="c", content=content)
    handle = SimpleNamespace(
        msg=msg, session_key=f"{channel}:c", channel=channel,
        history=[], seqs=[], ctx={}, scratch={}, reply=reply,
    )
    return handle


# ── usage API ─────────────────────────────────────────────────────


def test_usage_record_and_query(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    store.record_usage("recall", 3, channel="cli", turn_id="turn-3")
    store.record_usage("cited", 3, channel="cli")
    store.record_usage("cited", 5, channel="web")
    recent = store.list_recent(limit=10)
    assert [r["event"] for r in recent] == ["cited", "cited", "recall"]  # 倒序
    assert recent[0]["node_id"] == 5 and recent[0]["channel"] == "web"
    assert recent[2]["turn_id"] == "turn-3"
    assert store.count_by_node() == {3: 1, 5: 1}  # 只计 cited
    store.record_usage("cited", 3)
    assert store.count_by_node()[3] == 2
    assert store.list_recent(limit=2) == store.list_recent(limit=10)[:2]


def test_usage_invalid_event_fails_loud(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    try:
        store.record_usage("bogus", 1)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_empty_usage_queries(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    assert store.list_recent() == []
    assert store.count_by_node() == {}


# ── context_block 标注与引用指令 ──────────────────────────────────


def test_context_block_annotations_and_protocol_line(tmp_path):
    _store, engine = _make_engine(tmp_path)
    hits = [
        RecallHit(node_id=5, turn_id="turn-5", user_text="a", assistant_text="b",
                  started_at=T0, score=0.5, seed=0.4, direct=True),
        RecallHit(node_id=7, turn_id="turn-7", user_text="c", assistant_text="d",
                  started_at=T0, score=0.3, seed=0.0, direct=False),
    ]
    text = engine.context_block(hits)
    assert "[mem:5]" in text and "[mem:7]" in text  # 逐 hit 行尾标注
    assert "<mem:ID>" in text and "引用协议" in text  # 块尾指令行
    assert "## 左脑记忆：精确回忆" in text and "## 右脑联想：潜意识第一反应" in text
    # 两段式结构原样：指令行在最后，标题相对顺序不变
    assert text.index("## 左脑记忆") < text.index("## 右脑联想") < text.index("引用协议")
    assert text.rstrip().endswith("未用到不要标注。）")


def test_context_block_empty_unchanged(tmp_path):
    _store, engine = _make_engine(tmp_path)
    assert engine.context_block([]) == ""


# ── citation 解析（MemoryPlugin）──────────────────────────────────


def test_recall_events_recorded_in_before_turn(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    hits = [
        RecallHit(node_id=0, turn_id="turn-0", user_text="a", assistant_text="b",
                  started_at=T0, score=0.5, seed=0.4, direct=True),
        RecallHit(node_id=1, turn_id="turn-1", user_text="c", assistant_text="d",
                  started_at=T0, score=0.3, seed=0.2, direct=True),
    ]
    engine = _FakeEngine(store)
    engine.recall = lambda q: hits  # type: ignore[assignment]
    plugin = MemoryPlugin(engine)
    handle = _handle()
    asyncio.run(plugin.before_turn(handle))
    records = store.list_recent(10)
    assert [r["event"] for r in records].count("recall") == 2
    assert {r["node_id"] for r in records} == {0, 1}
    assert all(r["channel"] == "cli" for r in records)
    assert {r["turn_id"] for r in records} == {"turn-0", "turn-1"}


def test_cited_parse_dedup_and_unknown_ignored(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    _seed_turn(store, 0)
    _seed_turn(store, 1)
    plugin = MemoryPlugin(_FakeEngine(store))
    handle = _handle(reply="用过 <mem:0> 和 <mem:0>，还有 <mem:1>、"
                           "<mem:99>、<mem:abc>、<mem:1>。")
    asyncio.run(plugin.after_turn(handle))
    cited = sorted(
        r["node_id"] for r in store.list_recent(50) if r["event"] == "cited"
    )
    assert cited == [0, 1]  # 去重；未知 99 与非整数 abc 忽略


def test_no_tags_zero_cited_records(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    _seed_turn(store, 0)
    plugin = MemoryPlugin(_FakeEngine(store))
    handle = _handle(reply="普通回复，没有标注。")
    asyncio.run(plugin.after_turn(handle))
    assert all(
        r["event"] != "cited" for r in store.list_recent(50)
    )


def test_usage_failure_does_not_break_turn(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    _seed_turn(store, 0)

    class _BrokenStore(SimpleNamespace):
        pass

    engine = _FakeEngine(store)
    def _boom(*a, **k):
        raise RuntimeError("usage db locked")
    engine.store = SimpleNamespace(
        record_usage=_boom, load_turns=store.load_turns,
    )
    plugin = MemoryPlugin(engine)
    handle = _handle(reply="引用 <mem:0>")
    asyncio.run(plugin.after_turn(handle))  # 不抛
    assert len(engine.committed) == 1  # commit 照常


def test_recall_usage_failure_keeps_injection(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    hits = [RecallHit(node_id=0, turn_id="turn-0", user_text="a",
                      assistant_text="b", started_at=T0, score=0.5,
                      seed=0.4, direct=True)]
    engine = _FakeEngine(store)
    engine.recall = lambda q: hits  # type: ignore[assignment]
    engine.store = SimpleNamespace(record_usage=lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("locked")))
    plugin = MemoryPlugin(engine)
    handle = _handle()
    asyncio.run(plugin.before_turn(handle))  # 不抛
    assert "memory_block" in handle.ctx  # 注入不受审计故障影响
    assert handle.scratch.get("recall_hits") == hits  # scratch 交接语义不变


# ── CLI ───────────────────────────────────────────────────────────


def test_cli_recent_top_orphans(tmp_path, capsys):
    db = str(tmp_path / "m.db")
    store = MemoryStore(db)
    _seed_turn(store, 0)
    _seed_turn(store, 1)
    _seed_turn(store, 2)
    store.record_usage("recall", 0, channel="cli", turn_id="turn-0")
    store.record_usage("cited", 0, channel="cli")
    store.record_usage("cited", 0, channel="cli")
    store.record_usage("cited", 2, channel="cli")
    store.close()

    assert cli_main(["--db", db, "recent", "--limit", "3"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and len(out["items"]) == 3
    assert out["items"][0]["event"] == "cited"  # 倒序：最后写入在前

    assert cli_main(["--db", db, "top", "--limit", "10"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["items"][0] == {"node_id": 0, "cited": 2, "user_text": "事实0"}
    assert [i["node_id"] for i in out["items"]] == [0, 2]  # cited=0 的节点不在 top

    assert cli_main(["--db", db, "orphans", "--limit", "10"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [i["node_id"] for i in out["items"]] == [1]  # 只有 1 从未被引用


def test_cli_missing_db_reports_error(tmp_path, capsys):
    # 不存在的库路径：MemoryStore 会建新库 → recent 输出空集（不报错）
    db = str(tmp_path / "fresh.db")
    assert cli_main(["--db", db, "recent"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"ok": True, "command": "recent", "items": []}
