"""Read-only dashboard queries, telemetry hooks, and HTTP entry points."""

import asyncio
import sqlite3
import subprocess
from contextlib import closing
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

import agent.observability as observability
from agent.affect import AffectStore
from agent.compaction import CompactionStore
from agent.dispatch.inbox import DeliveryInbox
from agent.eventmail import EventMailStore
from agent.exploration import ExplorationStore
from agent.expression_delivery import ExpressionDeliveryLedger
from agent.loop import AgentLoop
from agent.memory.store import MemoryStore
from agent.observability import ObservabilityReader, ObservabilityStore
from agent.plugins.base import Plugin
from agent.plugins.builtin.observability_plugin import ObservabilityPlugin
from agent.provider import LLMResponse
from agent.scheduler import ScheduleStore
from agent.self_state import SelfStateStore
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from agent.wake import WakeState
from bus.events import InboundMessage
from bus.queue import MessageBus
from channels.web import create_app, create_observability_app
from tools.feed_watch import WatermarkStore


def test_empty_reader_does_not_create_files(tmp_path):
    reader = ObservabilityReader(tmp_path, include_journal=False)
    overview = reader.get_overview()
    assert overview["turns"] == {
        "traces": [], "events": [], "memory_recalls": [], "compactions": [], "journal_usage": [],
    }
    assert overview["eventmail"] == {
        "unread_content": [], "unread_content_count": 0, "pending_alerts": [],
        "pending_alerts_count": 0, "recent_transitions": [], "transition_counts": {}, "jobs": [],
    }
    assert overview["proactive"] == {
        "wake_state": None, "wake_attempt": None, "wake_scores": [], "share_decisions": [],
        "decision_counts": {"shared": 0, "silenced": 0}, "self_states": [], "intents": [],
        "reactions": [], "suppressions": [], "push_count": 0,
    }
    assert overview["health"] == {
        "expression_delivery_counts": {}, "expression_deliveries": [], "channel_deliveries": [],
        "channel_delivery_counts": {}, "feed_sources": [], "error_events": [], "journal_warnings": [],
    }
    assert all(not db["exists"] and db["size_bytes"] == 0 for db in overview["summary"]["db_files"])
    assert list(tmp_path.iterdir()) == []


def _seed(store, path, sql):
    with closing(store(path)._conn) as db:
        db.executescript(sql)


@pytest.fixture
def production_data(tmp_path):
    # Let the runtime stores create and migrate the actual schemas.
    _seed(SessionStore, tmp_path / "isla.db", """
        INSERT INTO events (seq, channel, role, content, delivery_status, created_at, chat_id)
        VALUES (1, 'qqbot', 'user', 'hello', 'delivered', '2026-12-12T12:00:00', 'chat'),
               (2, 'web', 'assistant', replace(hex(zeroblob(150)), '00', '你好'),
                'delivered', '2026-12-12T12:01:00', 'chat');
    """)
    _seed(MemoryStore, tmp_path / "memory.db", """
        INSERT INTO turn_nodes (node_id, turn_id, channel, user_text, assistant_text, started_at, committed_at)
        VALUES (1, 'turn', 'qqbot', replace(hex(zeroblob(150)), '00', '记忆'),
                'remembered answer', '2026-12-12', '2026-12-12');
        INSERT INTO memory_usage (event, node_id, channel, turn_id, created_at)
        VALUES ('recall', 1, 'qqbot', 'turn', '2026-12-12'),
               ('recall', 2, 'qqbot', 'missing', '2026-12-12'),
               ('cited', 1, 'qqbot', 'turn', '2026-12-12');
    """)
    _seed(CompactionStore, tmp_path / "compaction.db", """
        INSERT INTO checkpoints (channel, generation, summary, created_at, covered_expression_ids, coverage_version)
        VALUES ('qqbot', 3, hex(zeroblob(400)), '2026-12-12', '["expr"]', 2);
    """)
    _seed(EventMailStore, tmp_path / "eventmail.db", """
        INSERT INTO mail_envelopes (mail_id, kind, source_id, event_id, payload_json, created_at)
        VALUES ('mail', 'content', 'feed', 'event', '{}', '2026-12-12');
        INSERT INTO content_pending VALUES
            ('mail', 'feed', 'unread item', '2026-12-12'), ('new', 'feed', 'new item', '2026-12-13');
        INSERT INTO alert_projection VALUES
            ('alarm', 'alert', 'pending', '2026-12-12', NULL),
            ('expired', 'old', 'expired', '2026-12-11', '2026-12-12');
        INSERT INTO mail_transitions (mail_id, action, created_at)
        VALUES ('missing', 'skipped', '2026-12-12'), ('mail', 'submitted', '2026-12-12');
    """)
    _seed(ScheduleStore, tmp_path / "schedules.db", """
        INSERT INTO jobs (id, name, trigger, enabled, next_fire)
        VALUES ('off', 'disabled', 'at', 0, 1), ('late', 'enabled later', 'every', 1, 300),
               ('soon', 'enabled soon', 'at', 1, 200);
    """)
    _seed(WakeState, tmp_path / "wake.db", """
        UPDATE wake_state SET last_evaluate_at = '2026-12-12', content_high_watermark = 7;
        INSERT INTO attempt_state (singleton, attempt_id, status, outcome, started_at)
        VALUES (1, 'attempt', 'finished', 'no_due', '2026-12-12');
        INSERT INTO content_scores VALUES ('feed', 'item', '1', 4.0, 0.5, '2026-12-12');
    """)
    _seed(ExplorationStore, tmp_path / "exploration.db", """
        INSERT INTO exploration_intents
            (intent_id, track, origin, question, question_key, why_now, status, created_at)
        VALUES ('intent', 'independent', 'self_reflection', 'What changed?', 'change',
                'new evidence', 'approved', '2026-12-12');
        INSERT INTO share_decisions
            (intent_id, share, audience, timeliness, reason, confidence, created_at)
        VALUES ('intent', 1, 'user', 'now', 'New evidence', 'high', '2026-12-12'),
               ('intent', 0, 'internal', 'later', 'Already covered', 'high', '2026-12-12');
    """)
    _seed(SelfStateStore, tmp_path / "exploration.db", """
        INSERT INTO self_states
            (state_id, content, origin, relation_strength, status, first_seen_at, last_updated_at)
        VALUES ('state', 'thought', 'reflection', 'none', 'noticed', '2026-12-12', '2026-12-12');
    """)
    _seed(AffectStore, tmp_path / "affect.db", """
        INSERT INTO reactions (reaction_id, mail_id, noticed_why, stance, doubt, share_worthy, created_at)
        VALUES ('reaction', 'mail', 'interesting', 'curious', 'uncertain', 1, '2026-12-12');
        INSERT INTO suppression VALUES ('negative_signal', '2026-12-13');
        INSERT INTO push_log VALUES ('push', 'wake', '2026-12-12');
    """)
    _seed(ExpressionDeliveryLedger, tmp_path / "expression_delivery.db", """
        INSERT INTO expression_deliveries (expression_id, status, created_at, updated_at, metadata_json)
        VALUES ('expr', 'delivered', '2026-12-12', '2026-12-12T12:00:00', '{}'),
               ('expr2', 'delivery_failed', '2026-12-12', '2026-12-12T12:01:00', '{}');
        INSERT INTO share_records (expression_id, prepared_at) VALUES ('expr', '2026-12-12');
    """)
    _seed(DeliveryInbox, tmp_path / "inbox-qqbot.db", """
        INSERT INTO deliveries VALUES
            ('d1', 'qqbot', hex(zeroblob(150)), 'delivered', '2026-12-12', '2026-12-12T12:03:00'),
            ('d2', 'qqbot', 'old', 'failed', '2026-12-12', '2026-12-12T12:01:00');
    """)
    _seed(DeliveryInbox, tmp_path / "inbox-telegram.db", """
        INSERT INTO deliveries VALUES
            ('d3', 'telegram', 'new', 'pending', '2026-12-12', '2026-12-12T12:02:00');
    """)
    _seed(WatermarkStore, tmp_path / "feed_watermark.db", """
        INSERT INTO source_state VALUES ('feed', '2026-12-12', 'HTTP 503', 2);
    """)
    store = ObservabilityStore(tmp_path / "observability.db")
    store.record_turn(channel="qqbot", total_tokens=42, user_preview="问" * 400)
    store.record_error(channel="qqbot", session_key="qqbot:chat", error_type="RuntimeError",
                       message="upstream unavailable")
    return tmp_path


def test_reader_queries_production_databases_without_writes(production_data):
    def snapshot():
        return {path.name: (path.stat().st_mtime_ns, path.read_bytes())
                for path in production_data.iterdir()}

    before = snapshot()
    reader = ObservabilityReader(production_data, include_journal=False)
    overview = reader.get_overview(limit=2)
    turns, mail, proactive, health = (overview[key] for key in ("turns", "eventmail", "proactive", "health"))
    assert turns["traces"][0]["total_tokens"] == 42
    assert turns["traces"][0]["user_preview"] == "问" * 240
    assert [event["seq"] for event in turns["events"]] == [2, 1]
    assert turns["events"][0]["content"] == "你好" * 120
    assert [row["user_text"] for row in turns["memory_recalls"]] == [None, "记忆" * 120]
    assert turns["memory_recalls"][1]["assistant_text"] == "remembered answer"
    checkpoint = turns["compactions"][0]
    assert checkpoint["generation"] == 3
    assert checkpoint["summary_preview"] == "0" * 240 and checkpoint["summary"] == "0" * 600
    assert checkpoint["covered_expression_ids"] == '["expr"]'

    assert mail["unread_content_count"] == 2 and mail["unread_content"][0]["mail_id"] == "new"
    assert mail["pending_alerts_count"] == 1 and mail["pending_alerts"][0]["event_id"] == "alarm"
    assert mail["transition_counts"] == {"skipped": 1, "submitted": 1}
    assert [row["source_id"] for row in mail["recent_transitions"]] == ["feed", None]
    assert [job["id"] for job in mail["jobs"]] == ["soon", "late"]

    assert proactive["wake_state"]["content_high_watermark"] == 7
    assert proactive["wake_attempt"]["outcome"] == "no_due"
    assert proactive["wake_scores"][0]["semantic_interest"] == 0.5
    assert [(row["shared"], row["reason"]) for row in proactive["share_decisions"]] == [
        (False, "Already covered"), (True, "New evidence"),
    ]
    assert proactive["decision_counts"] == {"shared": 1, "silenced": 1}
    assert proactive["self_states"][0]["content"] == "thought"
    assert proactive["intents"][0]["question"] == "What changed?"
    assert proactive["reactions"][0]["noticed_why"] == "interesting"
    assert proactive["suppressions"][0]["kind"] == "negative_signal"
    assert proactive["push_count"] == 1

    assert health["expression_delivery_counts"] == {"delivered": 1, "delivery_failed": 1}
    assert health["expression_deliveries"][0]["expression_id"] == "expr2"
    assert [row["channel"] for row in health["channel_deliveries"]] == ["qqbot", "telegram"]
    assert health["channel_deliveries"][0]["db_file"] == "inbox-qqbot.db"
    assert health["channel_deliveries"][0]["text"] == "0" * 240
    assert health["channel_delivery_counts"] == {"delivered": 1, "failed": 1, "pending": 1}
    assert health["feed_sources"][0]["last_error"] == "HTTP 503"
    assert health["error_events"][0]["message"] == "upstream unavailable"
    assert overview["summary"]["active_jobs_count"] == 2
    assert overview["summary"]["recent_error_count"] == 1
    assert overview["summary"]["shared_decisions_count"] == overview["summary"]["silenced_decisions_count"] == 1
    assert {db["name"] for db in overview["summary"]["db_files"] if db["exists"]} == set(before)
    assert snapshot() == before


def test_live_wal_missing_tables_and_limit_bounds(tmp_path):
    path = tmp_path / "observability.db"
    store = ObservabilityStore(path)
    reader = ObservabilityReader(tmp_path, include_journal=False)
    with closing(sqlite3.connect(path)) as writer:
        assert writer.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        writer.executemany("INSERT INTO turn_traces (latency_ms) VALUES (?)", [(n,) for n in range(205)])
        writer.commit()
        assert len(reader.get_turns(limit=999)["traces"]) == 200
        assert [row["latency_ms"] for row in reader.get_turns(limit=-3)["traces"]] == [204]
        with closing(sqlite3.connect(tmp_path / "memory.db")) as empty_db:
            empty_db.execute("CREATE TABLE unrelated (id INTEGER)")
        assert reader.get_turns()["memory_recalls"] == []
    store.record_turn(latency_ms=205)
    assert reader.get_turns(limit=1)["traces"][0]["latency_ms"] == 205


def test_store_prunes_both_tables_and_fails_open(tmp_path):
    store = ObservabilityStore(tmp_path / "observability.db", max_rows=2)
    for index in range(3):
        store.record_turn(total_tokens=index, recalled_preview="r" * 300)
        store.record_error(channel="cli", session_key="cli:chat", error_type="RuntimeError",
                           message=str(index) * 300)
    reader = ObservabilityReader(tmp_path, include_journal=False)
    assert [row["total_tokens"] for row in reader.get_turns()["traces"]] == [2, 1]
    assert [row["message"] for row in reader.get_health()["error_events"]] == ["2" * 240, "1" * 240]
    blocked = tmp_path / "file"
    blocked.write_text("unchanged", encoding="utf-8")
    unavailable = ObservabilityStore(blocked / "observability.db")
    unavailable.record_turn(user_preview="hello")
    unavailable.record_error(channel="cli", session_key="cli:chat", error_type="OSError", message="test")
    assert blocked.read_text(encoding="utf-8") == "unchanged"


def test_journal_is_bounded_and_fails_open(tmp_path, monkeypatch):
    monkeypatch.setattr(observability, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(observability.shutil, "which", lambda name: name)
    run = Mock(side_effect=[
        SimpleNamespace(stdout="noise\nllm usage: model=test finish=stop prompt=8 completion=2 total=10\n"
                                  "llm usage: model=test finish=None prompt=None completion=3 total=None\n"),
        SimpleNamespace(stdout="first warning\nlast warning\n"),
        subprocess.TimeoutExpired("journalctl", 2.0),
    ])
    monkeypatch.setattr(observability.subprocess, "run", run)
    reader = ObservabilityReader(tmp_path, service_name="example.service")
    usage = reader.get_turns()["journal_usage"]
    assert [row["total_tokens"] for row in usage] == [None, 10]
    assert [(row["model"], row["finish"], row["completion_tokens"]) for row in usage] == [
        ("test", "None", 3), ("test", "stop", 2),
    ]
    assert reader.get_health(limit=1)["journal_warnings"] == ["last warning"]
    assert reader.get_health()["journal_warnings"] == []
    assert [call.args[0] for call in run.call_args_list[:2]] == [
        ["journalctl", "-u", "example.service", "-n", "300", "--no-pager"],
        ["journalctl", "-u", "example.service", "-p", "warning..emerg", "-n", "1", "--no-pager"],
    ]
    assert all(call.kwargs["timeout"] == 2.0 for call in run.call_args_list)
    assert ObservabilityReader(tmp_path, include_journal=False).get_turns()["journal_usage"] == []
    assert run.call_count == 3


def test_plugin_through_agent_loop(tmp_path):
    class ContextPlugin(Plugin):
        name = "test-context"

        async def before_turn(self, turn):
            turn.ctx["memory_block"] = "- A [mem:12]\n- B [mem:34]"
            turn.ctx["compaction_generation"] = 4

        async def after_turn(self, turn):
            turn.ctx["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    async def exercise():
        bus = MessageBus()
        provider = SimpleNamespace(chat=AsyncMock(side_effect=[LLMResponse("reply"), RuntimeError("boom")]))
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry())
        loop.register_plugin(ContextPlugin())
        loop.register_plugin(ObservabilityPlugin(ObservabilityStore(tmp_path / "observability.db")))
        msg = InboundMessage(channel="cli", sender="user", chat_id="chat", content="hello")
        reply = await loop.handle_message(msg)
        assert reply.text == "reply"

        # Service-mode errors are dispatched by run(), after publishing the error reply.
        await bus.publish_inbound(msg)
        task = asyncio.create_task(loop.run())
        reader = ObservabilityReader(tmp_path, include_journal=False)
        async def wait_for_error():
            while not reader.get_health()["error_events"]:
                await asyncio.sleep(0.01)

        try:
            await asyncio.wait_for(wait_for_error(), timeout=5)
        finally:
            loop.stop()
            await asyncio.wait_for(task, timeout=3)

    asyncio.run(exercise())
    overview = ObservabilityReader(tmp_path, include_journal=False).get_overview()
    trace, = overview["turns"]["traces"]
    assert trace["session_key"] == "cli:chat" and trace["channel"] == "cli" and trace["chat_id"] == "chat"
    assert datetime.fromisoformat(trace["started_at"]) <= datetime.fromisoformat(trace["finished_at"])
    assert trace["latency_ms"] >= 0 and trace["status"] == "ok"
    assert (trace["prompt_tokens"], trace["completion_tokens"], trace["total_tokens"]) == (10, 5, 15)
    assert trace["recalled_count"] == 2 and "[mem:12]" in trace["recalled_preview"]
    assert trace["compaction_generation"] == 4
    assert (trace["user_preview"], trace["reply_preview"]) == ("hello", "reply")
    error, = overview["health"]["error_events"]
    assert (error["channel"], error["session_key"], error["error_type"], error["message"]) == (
        "cli", "cli:chat", "RuntimeError", "boom",
    )


@pytest.mark.parametrize("standalone", [False, True])
def test_observability_get_routes(production_data, standalone):
    if standalone:
        app = create_observability_app(production_data, include_journal=False)
    else:
        loop = SimpleNamespace(session_store=SimpleNamespace(db_path=production_data / "isla.db"))
        app = create_app(loop)
    with TestClient(app) as client:
        for path in ("/observability", "/dashboard"):
            response = client.get(path)
            assert response.status_code == 200
            assert "text/html" in response.headers["content-type"]
            assert "Isla Observability" in response.text
        assert ("Isla Observability" in client.get("/").text) is standalone
        for endpoint, keys in {
            "overview": {"summary", "turns", "eventmail", "proactive", "health"},
            "turns": {"traces", "events", "memory_recalls", "compactions", "journal_usage"},
            "eventmail": {"unread_content", "pending_alerts", "recent_transitions", "jobs"},
            "proactive": {"wake_state", "share_decisions", "self_states", "intents", "reactions"},
            "health": {"expression_deliveries", "channel_deliveries", "error_events", "journal_warnings"},
        }.items():
            response = client.get(f"/api/observability/{endpoint}?limit=1")
            assert response.status_code == 200
            assert keys <= response.json().keys()
        overview = client.get("/api/observability/overview?limit=1").json()
        assert len(overview["turns"]["events"]) == 1
        assert overview["summary"]["unread_content_count"] == 2
        assert overview["summary"]["active_jobs_count"] == 2
        assert client.post("/api/observability/overview").status_code == 405


def test_standalone_cli_uses_configuration_without_building_agent(tmp_path, monkeypatch):
    import main
    import uvicorn

    run = Mock()
    monkeypatch.setattr(uvicorn, "run", run)
    monkeypatch.setattr(main, "build_agent", Mock(side_effect=AssertionError("agent initialized")))
    config = tmp_path / "config.json"
    config.write_text(
        '{"provider": "qwen", "model": "test", "db_path": "telemetry/isla.db", "web_host": "127.0.0.2"}',
        encoding="utf-8",
    )
    args = main.parse_args(["--observability", "--data-dir", str(tmp_path), "--port", "8181", str(config)])
    assert args.observability
    main.run_observability(args.config, args.port, args.data_dir)
    assert run.call_args.kwargs == {"host": "127.0.0.2", "port": 8181}
    with TestClient(run.call_args.args[0]) as client:
        summary = client.get("/api/observability/overview").json()["summary"]
    assert summary["data_dir"] == str(tmp_path)
    main.run_observability(str(config))
    assert run.call_args.kwargs == {"host": "127.0.0.2", "port": 8080}
    with TestClient(run.call_args.args[0]) as client:
        summary = client.get("/api/observability/overview").json()["summary"]
    assert summary["data_dir"] == str(Path("telemetry").resolve())
