"""night32b-md-fix：md 格式纪律行 + 采样护栏 + 挂账残留清除工具。

生产实证的重复退化（逐字加粗循环冲满 8192 token 截断 + 直发后脏
markdown 漏星）三面治理：prompt 格式纪律（受控子集/整句级加粗/禁模
仿历史格式花样）、采样护栏（llm_temperature/llm_frequency_penalty
可选键——缺省不发送零回归，显式配置才透传）、挂账残留定向清除
（tools/prune_ledger_nodes.py：memory 账目节点 + 事件库账目行，默认
dry-run）。全部离线（假 client 流 / tmp sqlite）。
"""
from __future__ import annotations

import asyncio
import sqlite3
from types import SimpleNamespace

import pytest

from agent.config import Config, _validate
from agent.prompting import behavior_rules_block
from agent.provider import LLMProvider
from agent.session_store import SessionStore
from agent.memory.store import _SCHEMA
from tools.prune_ledger_nodes import (
    LEDGER_RE,
    main as tool_main,
    prune_memory,
    prune_events,
)


# ── 采样护栏：provider 透传 ────────────────────────────────────────


class _CaptureCompletions:
    def __init__(self) -> None:
        self.kwargs: list[dict] = []

    async def create(self, **kwargs):
        self.kwargs.append(kwargs)

        class _Stream:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

        return _Stream()


def _provider(**kw) -> tuple[LLMProvider, _CaptureCompletions]:
    completions = _CaptureCompletions()
    provider = LLMProvider(
        api_key="k",
        client=SimpleNamespace(
            chat=SimpleNamespace(completions=completions)),
        **kw,
    )

    async def flow():
        await provider.chat(
            messages=[{"role": "user", "content": "q"}], tools=[],
            model="test-model", max_tokens=10,
        )

    asyncio.run(flow())
    return provider, completions


def test_provider_default_sends_no_sampling_params():
    _, completions = _provider()
    kwargs = completions.kwargs[0]
    assert "temperature" not in kwargs
    assert "frequency_penalty" not in kwargs


def test_provider_passthrough_when_configured():
    _, completions = _provider(
        temperature=0.7, frequency_penalty=0.3)
    kwargs = completions.kwargs[0]
    assert kwargs["temperature"] == 0.7
    assert kwargs["frequency_penalty"] == 0.3


def test_provider_explicit_none_sends_nothing():
    _, completions = _provider(temperature=None, frequency_penalty=None)
    kwargs = completions.kwargs[0]
    assert "temperature" not in kwargs
    assert "frequency_penalty" not in kwargs


# ── config 两键域校验 ──────────────────────────────────────────────


def test_config_sampling_keys_optional_and_validated():
    cfg = Config.load("config.example.json")
    assert cfg.llm_temperature is None  # 缺省 = 不发送
    assert cfg.llm_frequency_penalty is None

    _validate({"provider": "qwen", "model": "m",
               "llm_temperature": None})  # 显式 null 合法
    _validate({"provider": "qwen", "model": "m",
               "llm_temperature": 0.7,
               "llm_frequency_penalty": -0.5})  # 域内合法
    _validate({"provider": "qwen", "model": "m",
               "llm_frequency_penalty": 2})  # 边界含端点

    for key, bad in (
        ("llm_temperature", 2.5),
        ("llm_temperature", -0.1),
        ("llm_temperature", "0.7"),
        ("llm_temperature", True),
        ("llm_frequency_penalty", -2.5),
        ("llm_frequency_penalty", 2.1),
        ("llm_frequency_penalty", False),
    ):
        with pytest.raises(ValueError) as ei:
            _validate({"provider": "qwen", "model": "m", key: bad})
        assert f"config.{key}" in str(ei.value)


# ── md 格式纪律行 ──────────────────────────────────────────────────


def test_behavior_rules_markdown_discipline_line():
    text = behavior_rules_block("").render({})
    assert "受控子集" in text
    assert "整句级加粗" in text
    assert "禁止逐字/逐小片段加粗" in text
    assert "四星连排" in text  # 反例样例给到模型
    assert "模仿历史消息里的既有格式花样" in text


# ── 挂账清除工具 ───────────────────────────────────────────────────


def _make_memory_db(tmp_path) -> sqlite3.Connection:
    conn = sqlite3.connect(tmp_path / "memory.db")
    conn.executescript(_SCHEMA)
    rows = [
        (1, "t1", "cli", "服务器上 ssh-keygen 一下", "好的，已生成密钥",
         "2026-10-01T10:00:00+08:00", "2026-10-01T10:00:00+08:00", None),
        (2, "t2", "cli", "今天天气怎么样", "晴天，25 度",
         "2026-10-02T10:00:00+08:00", "2026-10-02T10:00:00+08:00", None),
        (3, "t3", "cli", "待整改项还有哪些", "等你点头的三条",
         "2026-10-03T10:00:00+08:00", "2026-10-03T10:00:00+08:00", None),
    ]
    conn.executemany(
        "INSERT INTO turn_nodes (node_id, turn_id, channel, user_text,"
        " assistant_text, started_at, committed_at, inter_gap_seconds)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    # 正常节点的时间边 + 账目节点的边 + hub（created_event 指向账目节点）
    conn.execute(
        "INSERT INTO edges (source, target, kind, weight, resource,"
        " plasticity_threshold, created_event, last_updated)"
        " VALUES (2, 3, 2, 0.5, 0.5, 0.1, 3, 3)")
    conn.execute(
        "INSERT INTO hub_nodes (node_id, created_event, threshold,"
        " innovation_mass) VALUES (1000001, 3, 0.1, 0.6)")
    conn.execute(
        "INSERT INTO edges (source, target, kind, weight, resource,"
        " plasticity_threshold, created_event, last_updated)"
        " VALUES (3, 1000001, 0, 0.3, 0.7, 0.1, 3, 3)")
    conn.execute(
        "INSERT INTO edges (source, target, kind, weight, resource,"
        " plasticity_threshold, created_event, last_updated)"
        " VALUES (2, 1000001, 0, 0.3, 0.7, 0.1, 2, 2)")
    conn.execute(
        "INSERT INTO memory_usage (event, node_id, channel, turn_id,"
        " created_at) VALUES ('recall', 3, 'cli', 't3', 'x')")
    conn.commit()
    return conn


def _make_events(tmp_path) -> SessionStore:
    from agent.outbound import OutboundMessage

    store = SessionStore(tmp_path / "isla.db")
    for role, text, status in (
        ("user", "ssh-keygen 怎么对账", "received"),
        ("assistant", "⏱ 账：allow_from 空着", "delivered"),
        ("user", "今晚吃什么", "received"),
        ("assistant", "火锅不错", "delivered"),
    ):
        store.append_event(OutboundMessage(
            channel="qqbot", role=role, text=text, delivery_status=status))
    return store


def _events_rows(store: SessionStore):
    return [(e.seq, e.role, e.text)
            for e in store.load_history("qqbot", limit=1000)]


def test_ledger_regex_matches_targets_only():
    assert LEDGER_RE.search("ssh-keygen 生成")
    assert LEDGER_RE.search("allow_from 白名单")
    assert LEDGER_RE.search("⏱ 账：信箱剩 3 条")
    assert LEDGER_RE.search("待整改项")
    assert not LEDGER_RE.search("今晚吃火锅")
    assert not LEDGER_RE.search("红蓝对抗演练很有趣")  # 事实叙事不清除


def test_prune_memory_dry_run_deletes_nothing(tmp_path):
    conn = _make_memory_db(tmp_path)
    try:
        stats = prune_memory(conn, apply=False)
        assert stats["turns"] == 2  # node 1 与 3 命中
        assert conn.execute(
            "SELECT COUNT(*) FROM turn_nodes").fetchone()[0] == 3
        assert conn.execute(
            "SELECT COUNT(*) FROM edges").fetchone()[0] == 3
    finally:
        conn.close()


def test_prune_memory_apply_removes_nodes_and_incident_face(tmp_path):
    conn = _make_memory_db(tmp_path)
    try:
        stats = prune_memory(conn, apply=True)
        assert stats["turns"] == 2
        assert stats["hubs"] == 1  # created_event=3 的 hub
        # 账目节点消失，正常节点保留
        remaining = [r[0] for r in conn.execute(
            "SELECT node_id FROM turn_nodes").fetchall()]
        assert remaining == [2]
        # 关联边全部消失（含 hub 的 membership 边与 2→hub 边），2→3 被删
        # （target=3）；剩余边数为 0
        assert conn.execute(
            "SELECT COUNT(*) FROM edges").fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM hub_nodes").fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM memory_usage").fetchone()[0] == 0
    finally:
        conn.close()


def test_prune_events_dry_run_then_apply(tmp_path):
    store = _make_events(tmp_path)
    stats = prune_events(store._conn, apply=False)
    assert stats["events"] == 2
    assert len(_events_rows(store)) == 4

    stats = prune_events(store._conn, apply=True)
    assert stats["events"] == 2
    rows = _events_rows(store)
    assert [r[2] for r in rows] == ["今晚吃什么", "火锅不错"]


def test_tool_main_dry_run_is_default(tmp_path, capsys):
    _make_memory_db(tmp_path)
    rc = tool_main([
        "--memory-db", str(tmp_path / "memory.db"),
        "--events-db", str(tmp_path / "missing.db"),
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "mode=DRY-RUN" in out
    conn = sqlite3.connect(tmp_path / "memory.db")
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM turn_nodes").fetchone()[0] == 3
    finally:
        conn.close()
