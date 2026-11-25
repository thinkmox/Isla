"""Replay archived conversation cases and benchmark the context policies.

Offline uses captured candidate lists when offline.json is present. Dataset-only
replay runs both engines using archived embeddings (or lexical scores for misses).
Live submits the selected archived conversations to the configured DeepSeek API.
Reports, including live answers, belong in a private output directory.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
from statistics import median
import subprocess
import sys
import tempfile
import time
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "6361a5096f8600d6f3b36c954cac23743d0d4660"
ARCHIVE = ROOT
LIVE_CASES = ("real-1076", "real-1003", "real-762", "real-1081", "real-1064")
PRICING_URL = "https://api-docs.deepseek.com/quick_start/pricing/"
# Peak USD / million tokens, used as an upper-bound estimate. Override for
# a different tariff or provider account.
FLASH_RATES = (0.006, 0.30, 1.20)
PRO_RATES = (0.044, 1.32, 3.96)
# Session events store the host's local wall time without an offset. Memory
# turns use the same host clock with an offset and finer precision.
_MEMORY_WALL_TIME = "julianday(substr(committed_at, 1, 23))"
_QUERY_WALL_TIME = "julianday(substr(?, 1, 23))"

# The worker loads the actual baseline package in a separate interpreter.
sys.path.insert(0, os.environ.get("ISLA_EVAL_CODE_ROOT", str(ROOT)))

from agent.compaction import CompactionCheckpoint, CompactionConfig, CompactionManager, CompactionStore, estimate_tokens
from agent.config import Config
from agent.loop import AgentLoop, current_turn_scope
from agent.memory.config import memory_config_from_dict
from agent.memory.engine import MemoryEngine
from agent.memory.model import RecallHit
from agent.memory.store import MemoryStore
from agent.prompting import (
    PromptAssembler, PromptBlock, behavior_rules_block,
    memory_block, session_context_block,
)
from agent.provider import LLMProvider, LLMResponse, ToolCall
from agent.session_store import SessionStore
from agent.tools.base import Tool
from agent.tools.history_recall import HistoryRecallTool
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def database_path(snapshot: Path, name: str) -> Path:
    nested = snapshot / "data" / name
    return nested if nested.is_file() else snapshot / name


@contextmanager
def snapshot_source(path: Path):
    """Read a frozen snapshot without ever creating SQLite sidecars beside it."""
    wal = path.with_name(path.name + "-wal")
    journal = path.with_name(path.name + "-journal")
    if journal.is_file() and journal.stat().st_size:
        raise ValueError(f"Snapshot must have its rollback journal settled: {path.name}")
    if wal.is_file() and wal.stat().st_size:
        # SQLite needs writable shared-memory bookkeeping for a WAL snapshot.
        # Keep it beside a temporary copy of the frozen DB and WAL.
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as handle:
            copy = Path(handle.name)
        copied_wal = copy.with_name(copy.name + "-wal")
        try:
            shutil.copyfile(path, copy)
            shutil.copyfile(wal, copied_wal)
            with closing(sqlite3.connect(copy.as_uri() + "?mode=ro", uri=True)) as source:
                yield source
        finally:
            copy.with_name(copy.name + "-shm").unlink(missing_ok=True)
            copied_wal.unlink(missing_ok=True)
            copy.unlink(missing_ok=True)
    else:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as source:
            yield source


def open_snapshot(store_class, path: Path):
    with snapshot_source(path) as source:
        store = store_class(":memory:")
        try:
            source.backup(store._conn)
        except BaseException:
            store.close()
            raise
        return store


@dataclass(frozen=True)
class ArchiveCase:
    question: dict
    history: list[dict]
    visible_ids: list[int]
    required_old: list[int]
    capture: dict | None

    @property
    def id(self) -> str:
        return self.question["id"]

    @property
    def scope(self) -> tuple[str, str]:
        channel, chat_id = self.question["scope"]
        return str(channel), str(chat_id)


def archive_cases(private: Path, session: SessionStore) -> tuple[list[ArchiveCase], dict]:
    dataset = private / "dataset-v1.json"
    offline = private / "offline.json"
    if not offline.is_file():
        offline = private / "reranker-experiment-20261123" / "offline.json"
    dataset_data = read_json(dataset) if dataset.is_file() else {}
    annotations = {question["id"]: question for question in dataset_data.get("questions", [])}
    if offline.is_file():
        manifest_path = offline.with_name("offline-manifest.json")
        manifest = read_json(manifest_path) if manifest_path.is_file() else {}
        revision = manifest.get("baseline")
        if revision is not None and revision != BASELINE:
            raise ValueError(f"Offline archive baseline is {revision}, expected {BASELINE}")
        rows = read_json(offline)
        return [
            ArchiveCase(
                {**annotations.get(row["q"]["id"], {}), **row["q"]},
                row["history"], row["visible_ids"], row["required_old"], row,
            )
            for row in rows
        ], {"mode": "captured_candidates", "archive": str(offline), "verified_revision": revision}
    if not annotations:
        raise ValueError("Provide offline.json or dataset-v1.json in --private-dir")
    cases = []
    fixture_only = []
    for question in annotations.values():
        if question.get("event_id") is None:
            # These annotations have separate fixture corpora and no cut
            # point in the conversation snapshot supplied to this benchmark.
            fixture_only.append(question["id"])
            continue
        channel, chat_id = question["scope"]
        seq = cutoff(session, question)
        rows = session.recall_history_source_rows(channel, chat_id, before_seq=seq)[-4:]
        visible = [row["event_id"] for row in rows]
        cases.append(ArchiveCase(
            question, [{"role": row["role"], "content": row["content"]} for row in rows],
            visible, sorted(set(question.get("required_sources", ())) - set(visible)), None,
        ))
    return cases, {"mode": "engine_replay", "archive": str(dataset), "verified_revision": BASELINE,
                   "fixture_only_cases_without_snapshot_cutoff": fixture_only}


def cutoff(session: SessionStore, question: dict) -> int:
    found = session._conn.execute(
        "SELECT seq FROM events WHERE channel=? AND chat_id=? AND id=?",
        (*question["scope"], question["event_id"]),
    ).fetchone()
    if found is None:
        raise ValueError(f"{question['id']}: archived event is absent from its snapshot scope")
    return found[0]


def query_time(session: SessionStore, case: ArchiveCase) -> str:
    return session._conn.execute(
        "SELECT created_at FROM events WHERE id=?", (case.question["event_id"],)
    ).fetchone()[0]


class ArchivedEmbedder:
    """Use captured vectors locally. A cache miss leaves the lexical lane active."""

    def __init__(self, private: Path):
        path = private / "vectors-v1.json"
        self.vectors = read_json(path) if path.is_file() else {}
        self.dimension = len(next(iter(self.vectors.values()), []))
        self.misses = 0

    def embed(self, text: str) -> tuple[float, ...]:
        vector = self.vectors.get(text)
        if vector is None:
            self.misses += 1
            return (0.0,) * self.dimension
        return tuple(vector)

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        return [self.embed(text) for text in texts]


def capture_hits(case: ArchiveCase) -> list[RecallHit]:
    # The archive's usable mask applies its time and target fence before replay.
    return [RecallHit(**candidate["hit"]) for candidate in case.capture["candidates"]
            if candidate.get("usable", True)]


def prior_memory(store: MemoryStore, session: SessionStore, case: ArchiveCase) -> None:
    """Fence the cloned graph at the archived query time before fresh recall."""
    created_at = query_time(session, case)
    connection = store._conn
    connection.execute(
        f"DELETE FROM turn_nodes WHERE {_MEMORY_WALL_TIME} >= {_QUERY_WALL_TIME}", (created_at,)
    )
    connection.execute(
        "DELETE FROM hub_nodes WHERE created_event NOT IN (SELECT node_id FROM turn_nodes)"
    )
    connection.execute(
        "DELETE FROM edges WHERE source NOT IN (SELECT node_id FROM turn_nodes UNION SELECT node_id FROM hub_nodes)"
        " OR target NOT IN (SELECT node_id FROM turn_nodes UNION SELECT node_id FROM hub_nodes)"
    )
    connection.commit()


def memory_corpus(store, before: str | None = None):
    sql = "SELECT user_text, assistant_text FROM turn_nodes"
    params = ()
    if before is not None:
        sql += f" WHERE {_MEMORY_WALL_TIME} < {_QUERY_WALL_TIME}"
        params = (before,)
    for user, assistant in store._conn.execute(sql, params):
        yield f"{user}\n{assistant}"


def selected_evidence(block: str, source_rows: list[dict], required: list[int]) -> dict:
    full, locators = [], []
    by_id = {row["event_id"]: row["content"] for row in source_rows}
    for eid in required:
        text = by_id.get(eid)
        quoted = json.dumps(text, ensure_ascii=False)
        if text and (f"[完整原文 event_id={eid}，" in block or
                     any(f"{role}={quoted}" in block or f"\n{role}: {text}\n" in block
                         for role in ("user", "assistant"))):
            full.append(eid)
        elif re.search(rf"(?m)^\[原文摘录 [^\n]+recall_history\(event_id={eid}\)", block):
            locators.append(eid)
    return {"full": full, "locator_only": locators,
            "missing": sorted(set(required) - set(full) - set(locators))}


def baseline_blocks(args, cases, session, config) -> dict[str, str]:
    results = {}
    embedder = ArchivedEmbedder(args.private_dir)
    for case in cases:
        if case.capture is not None:
            results[case.id] = case.capture["baseline"]
            continue
        with closing(open_snapshot(MemoryStore, database_path(args.snapshot_dir, "memory.db"))) as memory:
            prior_memory(memory, session, case)
            engine = MemoryEngine(memory, embedder, memory_config_from_dict(config.memory))
            results[case.id] = engine.context_block(engine.recall(case.question["query"]))
    return results


def offline_eval(args, cases, session, config, baseline: dict[str, str], provenance: dict) -> dict:
    from agent.memory_gate import MemoryGate, classify_query, extract_user_remark

    gate = MemoryGate()
    rows = []
    embedder = ArchivedEmbedder(args.private_dir) if provenance["mode"] == "engine_replay" else None
    memory_path = database_path(args.snapshot_dir, "memory.db")
    with closing(open_snapshot(MemoryStore, memory_path)) as corpus_store:
        for case in cases:
            raw = case.question["query"]
            before_seq = cutoff(session, case.question)
            start = time.perf_counter()
            skip = gate.should_skip_recall(raw, case.history)
            pre_ms = (time.perf_counter() - start) * 1000
            recall_ms = 0.0
            post_ms = 0.0

            def render(hits, corpus):
                nonlocal post_ms
                start = time.perf_counter()
                block = gate.select_and_render(
                    raw, hits, case.history, store=session, channel=case.scope[0],
                    chat_id=case.scope[1], before_seq=before_seq, corpus=corpus,
                )
                post_ms = (time.perf_counter() - start) * 1000
                return block

            block = ""
            if not skip and case.capture is not None:
                block = render(capture_hits(case), memory_corpus(corpus_store, query_time(session, case)))
                recall_ms = None  # Recall was captured. Only gate work was timed here.
            elif not skip:
                with closing(open_snapshot(MemoryStore, memory_path)) as memory:
                    prior_memory(memory, session, case)
                    engine = MemoryEngine(memory, embedder, memory_config_from_dict(config.memory))
                    start = time.perf_counter()
                    hits = engine.recall(raw)
                    recall_ms = (time.perf_counter() - start) * 1000
                    block = render(hits, memory_corpus(memory))

            evidence = session.recall_history_source_rows(*case.scope, before_seq=before_seq)
            old = baseline[case.id]
            rows.append({
                "id": case.id, "category": case.question["category"], "visible_ids": case.visible_ids,
                "intent": classify_query(extract_user_remark(raw)[0]), "pre_recall_skip": skip,
                "required_old": case.required_old, "pre_gate_ms": pre_ms, "post_gate_ms": post_ms,
                "gate_ms": pre_ms + post_ms, "recall_ms": recall_ms,
                "baseline_recall_ms": (case.capture or {}).get("baseline_recall_ms"),
                "baseline": {"chars": len(old), "estimated_tokens": estimate_tokens(old),
                             **selected_evidence(old, evidence, case.required_old)},
                "new": {"chars": len(block), "estimated_tokens": estimate_tokens(block),
                        **selected_evidence(block, evidence, case.required_old)},
            })

    no_history = [row for row in rows if row["category"] == "no_history"]
    self_contained = [row for row in no_history if not row["required_old"]]
    evidence_cases = [row for row in rows if row["category"] in {"explicit", "implicit"}]

    def zero_rate(group):
        return sum(row["new"]["chars"] == 0 for row in group) / len(group) if group else None

    def coverage(group, policy):
        count = sum(len(row["required_old"]) for row in group)
        full = sum(len(row[policy]["full"]) for row in group)
        locator = sum(len(row[policy]["locator_only"]) for row in group)
        return {"required_sources": count, "full_sources": full, "locator_only_sources": locator,
                "full_source_coverage": full / count if count else None}

    policies = ("baseline", "new")
    return {
        "baseline_revision": BASELINE, "provenance": provenance,
        "embedding_cache_misses": embedder.misses if embedder is not None else None,
        "case_count": len(rows), "no_history_case_count": len(no_history),
        "no_history_zero_rate": zero_rate(no_history),
        "baseline_no_history_zero_rate": (
            sum(row["baseline"]["chars"] == 0 for row in no_history) / len(no_history)
            if no_history else None
        ),
        "self_contained_no_history_case_count": len(self_contained),
        "self_contained_no_history_zero_rate": zero_rate(self_contained),
        "median_gate_ms": median(row["gate_ms"] for row in rows),
        "max_fast_path_ms": max((row["gate_ms"] for row in rows if row["pre_recall_skip"]), default=None),
        "totals": {
            policy: {
                "chars": sum(row[policy]["chars"] for row in rows),
                "estimated_tokens": sum(row[policy]["estimated_tokens"] for row in rows),
                **coverage(evidence_cases, policy),
            }
            for policy in policies
        },
        "coverage_by_category": {
            category: {policy: coverage([row for row in rows if row["category"] == category], policy)
                       for policy in policies}
            for category in sorted({row["category"] for row in rows})
        },
        "cases": rows,
    }


async def summary_only() -> dict:
    with closing(CompactionStore(":memory:")) as store:
        manager = CompactionManager(store, CompactionConfig(context_window_tokens=50, keep_recent_tokens=1))
        manager.store.save(CompactionCheckpoint(
            channel="eval", session_key="eval:summary", summary="旧" * 100, source_from_seq=42,
        ))
        history = [manager.summary_prefix_message("旧" * 100), {"role": "user", "content": "新"}]
        calls = 0

        async def summarize(_):
            nonlocal calls
            calls += 1
            return "summary"

        result = await manager.compact_if_needed(
            "eval", history, summarize, seqs=[None, 43], session_key="eval:summary",
        )
        latest = manager.latest("eval", session_key="eval:summary")
        return {"llm_compaction_calls": calls, "unchanged": result == history,
                "initial_source_from_seq": 42, "source_from_seq": latest.source_from_seq}


def wire_bytes(system, messages) -> bytes:
    return json.dumps([system, messages], ensure_ascii=False, separators=(",", ":")).encode("utf-8")


async def stress() -> dict:
    from agent.context_dehydration import estimate_wire_tokens

    head = "Opening\n\n## Options\n1. First item\n2. Second item\n\n"
    reply = head + "详" * (4000 - estimate_tokens(head))
    output = "详" * 6000

    class HeavyTool(Tool):
        name = "heavy"
        description = "Return the benchmark payload."
        parameters = {"type": "object", "properties": {}}

        async def execute(self, **kwargs):
            return output

    class StressProvider:
        def __init__(self):
            self.requests = []
            self.compactions = 0

        async def chat(self, messages, tools, model, max_tokens, system=None, **kwargs):
            if system is None:
                self.compactions += 1
                return LLMResponse(content="summary")
            self.requests.append((list(messages), system, tools))
            if messages[-1]["role"] == "tool":
                return LLMResponse(content=reply)
            if messages[-1]["content"].startswith("heavy"):
                return LLMResponse(content=None, tool_calls=[ToolCall("heavy-call", "heavy", {})])
            return LLMResponse(content="short reply")

    provider = StressProvider()
    tools = ToolRegistry()
    tools.register(HeavyTool())
    prompts = PromptAssembler().add(PromptBlock("stable", 1, lambda _: "Stable")).add(session_context_block())
    with closing(SessionStore(":memory:")) as session, closing(CompactionStore(":memory:")) as compaction:
        manager = CompactionManager(compaction, CompactionConfig(
            context_window_tokens=32768, keep_recent_tokens=10_000,
            summary_max_tokens=2048, min_saving_tokens=4000,
        ))
        loop = AgentLoop(
            MessageBus(), provider, tools, "stress", max_tokens=8192, prompts=prompts,
            session_store=session, compaction=manager, context_projection_enabled=True,
            context_dehydration_enabled=True, history_time_markers_enabled=False,
        )
        turns = []
        continuation_identity = []
        for index in range(11):
            start = len(provider.requests)
            text = f"heavy {index}" if index < 8 else f"probe {index}"
            await loop.handle_message(InboundMessage("eval", "eval", "stress", text))
            first, *continuations = provider.requests[start:]
            messages, system, _ = first
            turns.append((messages[:-2], system))
            for messages_next, system_next, _ in continuations:
                continuation_identity.append(
                    wire_bytes(system, messages) == wire_bytes(system_next, messages_next[:len(messages)])
                )
        sizes = [estimate_wire_tokens(wire, system=system, tools=schemas)
                 for wire, system, schemas in provider.requests]
        folded = [message["content"] for message in turns[-1][0]
                  if message["role"] == "assistant" and "长回复已折叠" in (message["content"] or "")]
        stable_pairs, watermark_pairs = [], []
        for index, ((old, system), (new, next_system)) in enumerate(zip(turns, turns[1:]), 1):
            prefix = new[:len(old)]
            if sum("长回复已折叠" in (message.get("content") or "") or
                   "历史工具输出已折叠" in (message.get("content") or "") for message in prefix) > sum(
                   "长回复已折叠" in (message.get("content") or "") or
                   "历史工具输出已折叠" in (message.get("content") or "") for message in old):
                watermark_pairs.append(index)
            else:
                stable_pairs.append({"turn": index, "byte_identical":
                                     wire_bytes(system, old) == wire_bytes(next_system, prefix)})
        bounded = max(sizes) <= 32768 - 8192
        numbering = len(folded) == 8 and all("1. First item\n2. Second item" in text for text in folded)
        passed = (bounded and numbering and provider.compactions == 0 and
                  len(continuation_identity) == 8 and all(continuation_identity)
                  and bool(watermark_pairs) and bool(stable_pairs)
                  and all(pair["byte_identical"] for pair in stable_pairs))
        return {
            "passed": passed, "heavy_turns": 8, "probe_turns": 3,
            "reply_tokens": estimate_tokens(reply), "tool_output_tokens": estimate_tokens(output),
            "wire_tokens": sizes, "input_limit_tokens": 32768 - 8192, "bounded": bounded,
            "llm_compaction_calls": provider.compactions, "list_numbering_preserved": numbering,
            "steady_pairs": stable_pairs, "watermark_pairs": watermark_pairs,
            "tool_continuation_byte_identity": continuation_identity,
        }


def price_rates(model: str, override: list[float] | None) -> tuple[float, float, float]:
    if override is not None:
        if any(not 0 <= rate < float("inf") for rate in override):
            raise ValueError("Prices must be finite nonnegative USD per million tokens")
        return tuple(override)
    if model in {"deepseek-flash", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp"}:
        return FLASH_RATES
    if model == "deepseek-v4-pro":
        return PRO_RATES
    raise ValueError("Supply --prices HIT MISS OUTPUT for this DeepSeek model")


def field(value, name):
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


class MeteredProvider(LLMProvider):
    """Read raw provider usage so both code revisions retain cache counters."""

    def __init__(self, config: Config):
        super().__init__(api_key=config.api_key, base_url=config.base_url,
                         temperature=config.llm_temperature, frequency_penalty=config.llm_frequency_penalty)
        self.requests: list[dict] = []
        self.started = 0.0
        self._create = self._client.chat.completions.create
        self._client.chat.completions.create = self._metered_create

    async def _metered_create(self, **kwargs):
        # Avoid the httpx2 Brotli decoder incompatibility when streaming SSE.
        headers = {
            name: value for name, value in (kwargs.get("extra_headers") or {}).items()
            if name.lower() != "accept-encoding"
        }
        headers["Accept-Encoding"] = "identity"
        kwargs["extra_headers"] = headers
        started = time.perf_counter()
        stream = await self._create(**kwargs)
        messages = kwargs["messages"]
        request = {
            "kind": "compaction" if not kwargs.get("tools") else
            "tool_continuation" if messages[-1].get("role") == "tool" else "initial",
            "prompt_tokens": None, "cached_tokens": None, "completion_tokens": None,
            "ttft_ms": None, "first_text_ms": None,
            "prefix_sha256": hashlib.sha256(wire_bytes(None, messages[:-1])).hexdigest(),
        }
        self.requests.append(request)

        async def chunks():
            try:
                async for chunk in stream:
                    now = time.perf_counter()
                    usage = field(chunk, "usage")
                    if usage is not None:
                        request["prompt_tokens"] = field(usage, "prompt_tokens")
                        request["completion_tokens"] = field(usage, "completion_tokens")
                        cached = field(usage, "prompt_cache_hit_tokens")
                        if cached is None:
                            cached = field(field(usage, "prompt_tokens_details"), "cached_tokens")
                        request["cached_tokens"] = cached
                    for choice in field(chunk, "choices") or ():
                        delta = field(choice, "delta")
                        text = field(delta, "content")
                        if request["ttft_ms"] is None and (
                            text or field(delta, "reasoning_content") or field(delta, "tool_calls")
                        ):
                            request["ttft_ms"] = (now - started) * 1000
                            if request["kind"] != "compaction":
                                request["turn_ttft_ms"] = (now - self.started) * 1000
                        if text and request["first_text_ms"] is None:
                            request["first_text_ms"] = (now - started) * 1000
                    yield chunk
            finally:
                request["latency_ms"] = (time.perf_counter() - started) * 1000

        return chunks()


def live_turn_metrics(requests: list[dict], rates: tuple[float, float, float]) -> dict:
    def total(name):
        values = [request[name] for request in requests]
        return sum(values) if values and all(value is not None for value in values) else None

    prompt, cached, completion = map(total, ("prompt_tokens", "cached_tokens", "completion_tokens"))
    cost = None
    if None not in (prompt, cached, completion):
        hit, miss, output = rates
        cost = (cached * hit + (prompt - cached) * miss + completion * output) / 1_000_000
    first = next((request for request in requests if request["kind"] != "compaction"), {})
    return {
        "first_prompt_tokens": first.get("prompt_tokens"), "first_cached_tokens": first.get("cached_tokens"),
        "prompt_tokens": prompt, "cached_tokens": cached, "completion_tokens": completion,
        "ttft_ms": first.get("turn_ttft_ms"), "provider_ttft_ms": first.get("ttft_ms"),
        "tool_continuations": sum(request["kind"] == "tool_continuation" for request in requests),
        "compaction_calls": sum(request["kind"] == "compaction" for request in requests),
        "estimated_cost_usd": cost,
    }


def live_prompts(snapshot: Path) -> PromptAssembler:
    from agent.plugins.builtin.consolidation_plugin import long_term_memory_text

    class Profiles:
        def read_memory(self):
            return (snapshot / "memory" / "MEMORY.md").read_text(encoding="utf-8-sig")

        def read_self(self):
            return (snapshot / "memory" / "SELF.md").read_text(encoding="utf-8-sig")

    profiles = long_term_memory_text(Profiles())
    veda_path = snapshot / "memory" / "VEDA.md"
    persona = veda_path.read_text(encoding="utf-8-sig") if veda_path.is_file() else ""
    return (PromptAssembler().add(PromptBlock("veda", 10, lambda _: persona))
            .add(PromptBlock("long_term_memory", 30, lambda _: profiles))
            .add(memory_block()).add(session_context_block()))


async def live_eval(args, cases, config: Config, *, baseline: bool) -> dict:
    if config.provider.lower() != "deepseek" or not config.api_key:
        raise ValueError("--live requires a DeepSeek provider and API key in --config")
    rates = price_rates(config.model, args.prices)
    embedder = ArchivedEmbedder(args.private_dir)
    provider = MeteredProvider(config)
    try:
        results = {}
        for case in cases:
            with (
                closing(open_snapshot(SessionStore, database_path(args.snapshot_dir, "isla.db"))) as session,
                closing(open_snapshot(MemoryStore, database_path(args.snapshot_dir, "memory.db"))) as store,
                closing(CompactionStore(":memory:")) as compaction,
            ):
                prior_memory(store, session, case)
                if args.history_mode == "four":
                    seq_map = dict(session._conn.execute(
                        "SELECT id, seq FROM events WHERE channel=? AND chat_id=?", case.scope))
                session._conn.execute("DELETE FROM events WHERE id>=?", (case.question["event_id"],))
                session._conn.commit()
                tools = ToolRegistry()
                tools.register(HistoryRecallTool(session, current_turn_scope))
                cfg = dict(
                    context_window_tokens=config.context_window_tokens,
                    soft_limit_ratio=config.compaction_soft_limit_ratio,
                    keep_recent_tokens=config.compaction_keep_recent_tokens,
                    summary_max_tokens=config.compaction_summary_max_tokens,
                )
                policy = {}
                if not baseline:
                    from agent.context_dehydration import DehydrationConfig

                    cfg["min_saving_tokens"] = config.compaction_min_saving_tokens
                    policy = dict(
                        context_projection_enabled=True, context_dehydration_enabled=True,
                        memory_gate_enabled=True, conversation_isolation_enabled=True,
                        dehydration_config=DehydrationConfig(
                            high_watermark_tokens=config.dehydration_high_watermark_tokens,
                            low_target_tokens=config.dehydration_low_target_tokens,
                            hot_turns=config.dehydration_hot_turns,
                            hot_max_tokens=config.dehydration_hot_max_tokens,
                            single_msg_cap_tokens=config.dehydration_single_msg_cap_tokens,
                            tool_inline_max_tokens=config.tool_inline_max_tokens,
                        ),
                    )
                prompts = live_prompts(args.snapshot_dir).add(behavior_rules_block(config.system_prompt))
                loop = AgentLoop(
                    MessageBus(), provider, tools, config.model, max_tokens=config.max_tokens,
                    max_iterations=config.max_iterations, prompts=prompts, session_store=session,
                    memory=MemoryEngine(store, embedder, memory_config_from_dict(config.memory)),
                    compaction=CompactionManager(compaction, CompactionConfig(**cfg)),
                    thinking_enabled=config.thinking_enabled, show_thinking=config.show_thinking,
                    history_time_markers_enabled=False, commands_enabled=False, **policy,
                )
                channel, chat_id = case.scope
                inbound = InboundMessage(channel, "replay", chat_id, case.question["query"])
                if args.history_mode == "four":
                    loop._history[inbound.session_key] = [dict(message) for message in case.history]
                    loop._seqs[inbound.session_key] = (
                        [seq_map.get(eid) for eid in case.visible_ids]
                        if len(case.visible_ids) == len(case.history) else [None] * len(case.history)
                    )
                turns = []
                vector_misses = embedder.misses
                queries = [inbound.content]
                if args.live_follow_ups:
                    queries.extend(("请用一句话概括刚才的答案。", "把上一句再简化一些。"))
                for query in queries:
                    provider.requests.clear()
                    provider.started = time.perf_counter()
                    reply = await loop.handle_message(InboundMessage(channel, "replay", chat_id, query))
                    elapsed = (time.perf_counter() - provider.started) * 1000
                    requests = list(provider.requests)
                    turns.append({
                        "answer": reply.text, "total_latency_ms": elapsed, "requests": requests,
                        **live_turn_metrics(requests, rates),
                    })
                results[case.id] = {"turns": turns, "embedding_cache_misses": embedder.misses - vector_misses}
        return {"model": config.model, "estimated_price_usd_per_million": {
            "cache_hit": rates[0], "cache_miss": rates[1], "output": rates[2],
        }, "price_basis": "override" if args.prices is not None else "published peak estimate",
                "price_source": PRICING_URL, "cases": results}
    finally:
        await provider._client.close()


def baseline_worker(args, baseline_root: Path, action: str, cases=()) -> dict:
    request = {"action": action, "cases": [asdict(replace(case, capture=None)) for case in cases],
               "args": {key: str(value) if isinstance(value, Path) else value
                        for key, value in vars(args).items()}}
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker"],
        input=json.dumps(request), encoding="utf-8", capture_output=True,
        env={**os.environ, "ISLA_EVAL_CODE_ROOT": str(baseline_root), "PYTHONIOENCODING": "utf-8",
             "PYTHONDONTWRITEBYTECODE": "1"},
        cwd=ROOT,
    )
    if proc.returncode != 0:
        # Stack traces from provider calls can contain private request content.
        raise RuntimeError(f"Baseline worker failed during {action} (exit {proc.returncode})")
    return json.loads(proc.stdout)


def worker() -> int:
    request = json.load(sys.stdin)
    args = argparse.Namespace(**request["args"])
    for key in ("private_dir", "snapshot_dir", "config", "out_dir"):
        setattr(args, key, Path(getattr(args, key)))
    action = request["action"]
    if action == "summary":
        result = asyncio.run(summary_only())
    else:
        cases = [ArchiveCase(**case) for case in request["cases"]]
        config = Config.load(args.config)
        if action == "live":
            result = asyncio.run(live_eval(args, cases, config, baseline=True))
        elif action == "baseline_blocks":
            with closing(open_snapshot(SessionStore, database_path(args.snapshot_dir, "isla.db"))) as session:
                result = baseline_blocks(args, cases, session, config)
        else:
            raise ValueError(f"Unknown worker action {action}")
    print(json.dumps(result, ensure_ascii=False))
    return 0


@contextmanager
def export_baseline():
    # Import the selected revision directly from Git's zip archive. This
    # avoids a worktree, checkout hooks, and any files beside the snapshot.
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as handle:
        archive = Path(handle.name)
    try:
        subprocess.run(
            ["git", "archive", "--format=zip", f"--output={archive}",
             BASELINE, "agent", "bus", "channels"],
            cwd=ROOT, check=True,
        )
        yield archive
    finally:
        archive.unlink(missing_ok=True)


def write_report(output: Path, name: str, report: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output / name)
    finally:
        temporary.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-dir", type=Path,
                        default=ARCHIVE / ".conversation-context-production-current" / "snapshot")
    parser.add_argument("--private-dir", type=Path, default=ARCHIVE / ".context-memory-private")
    parser.add_argument("--config", type=Path, default=ARCHIVE / "config.json")
    parser.add_argument("--out-dir", type=Path, help="Defaults to context-dehydration-20261125 in --private-dir")
    parser.add_argument("--live", action="store_true", help="Send the selected archived cases to DeepSeek")
    parser.add_argument("--history-mode", choices=("four", "restored"), default="four",
                        help="Use four archived messages or restore session history for live cases")
    parser.add_argument("--cases", nargs="+", help="Case IDs for --live (defaults to the five plan cases)")
    parser.add_argument("--live-follow-ups", action="store_true", help="Add two cache probes after each live case")
    parser.add_argument("--prices", nargs=3, type=float, metavar=("HIT", "MISS", "OUTPUT"),
                        help="Override cache-hit, cache-miss and output USD per million tokens")
    return parser


def main(argv=None) -> int:
    if (sys.argv[1:] if argv is None else argv) == ["--worker"]:
        return worker()
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.cases or args.prices or args.live_follow_ups) and not args.live:
        parser.error("--cases, --prices and --live-follow-ups require --live")
    for key in ("snapshot_dir", "private_dir", "config"):
        setattr(args, key, getattr(args, key).resolve())
    args.out_dir = (args.out_dir or args.private_dir / "context-dehydration-20261125").resolve()
    if args.out_dir.is_relative_to(args.snapshot_dir):
        parser.error("--out-dir must be outside the snapshot")
    config = Config.load(args.config)
    with (
        closing(open_snapshot(SessionStore, database_path(args.snapshot_dir, "isla.db"))) as session,
        export_baseline() as baseline_root,
    ):
        cases, provenance = archive_cases(args.private_dir, session)
        if not cases or len({case.id for case in cases}) != len(cases):
            raise ValueError("Archive must contain nonempty, unique case IDs")
        if provenance["mode"] == "engine_replay":
            baseline = baseline_worker(args, baseline_root, "baseline_blocks", cases)
        else:
            baseline = baseline_blocks(args, cases, session, config)
        report = offline_eval(args, cases, session, config, baseline, provenance)
        report["stress"] = asyncio.run(stress())
        old_summary = baseline_worker(args, baseline_root, "summary")
        new_summary = asyncio.run(summary_only())
        report["summary_only_compaction"] = {
            "baseline": old_summary, "new": new_summary,
            "passed": (new_summary["llm_compaction_calls"] == 0 and new_summary["unchanged"]
                       and new_summary["source_from_seq"] == new_summary["initial_source_from_seq"]),
        }
        write_report(args.out_dir, "context-dehydration-offline.json", report)
        print(f"Offline report: {args.out_dir / 'context-dehydration-offline.json'}")
        if args.live:
            by_id = {case.id: case for case in cases}
            ids = args.cases or LIVE_CASES
            if missing := set(ids) - by_id.keys():
                parser.error(f"Unknown live case IDs: {', '.join(sorted(missing))}")
            selected = [by_id[case_id] for case_id in ids]
            old = baseline_worker(args, baseline_root, "live", selected)
            new = asyncio.run(live_eval(args, selected, config, baseline=False))
            write_report(args.out_dir, "context-dehydration-live.json",
                         {"baseline_revision": BASELINE, "baseline": old, "new": new})
            print(f"Live report: {args.out_dir / 'context-dehydration-live.json'}")
    return 0 if report["stress"]["passed"] and report["summary_only_compaction"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
