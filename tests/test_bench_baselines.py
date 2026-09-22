"""night18-baselines：五行策略选择器与基线管线离线测试（fake provider）。

全部离线：选择器行为断言 + 五行管线 fake 冒烟 + 产出 schema 校验。
真实触网跑法归 owner/夜间自动化受控执行，不进 pytest。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.memory.engine import MemoryEngine
from agent.memory.model import MemoryConfig
from agent.memory.store import MemoryStore
from tools import bench_baselines, bench_qa

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
COMPANION_PATH = BENCH_DIR / "companion-zh.json"


def _make_engine(tmp_path: Path, name: str):
    store = MemoryStore(tmp_path / name)
    engine = MemoryEngine(store, bench_qa.FakeBenchEmbedder(), MemoryConfig())
    return engine


@pytest.fixture()
def c1_engine(tmp_path):
    """c1 persona 语料 ingest 后的引擎（两场对话、噪声+目标结构）。"""

    bench = bench_qa.load_bench(COMPANION_PATH)
    engine = _make_engine(tmp_path, "c1.db")
    bench_qa.ingest_persona(engine, bench["personas"]["c1"])
    return engine


# ── 策略选择器行为 ───────────────────────────────────────────────


def test_no_mem_returns_empty(c1_engine):
    assert bench_baselines.context_no_mem(c1_engine, "我哥生日订了什么") == ""


def test_truncated_returns_recent_window(c1_engine):
    lines = bench_baselines.context_truncated(c1_engine, "任意问题").splitlines()
    assert 0 < len(lines) <= bench_baselines.TRUNCATED_TURNS * 2
    # 尾部保留：最后一行应属于最后一场对话（快递）
    assert any("驿站" in line for line in lines)


def test_naive_rag_ranks_by_cosine(c1_engine):
    """同 embedding 纯 top-k：与查询共享字词的回合排前（不经图扩散）。"""

    context = bench_baselines.context_naive_rag(c1_engine, "快递取件码丢了")
    assert "快递" in context
    # 目标回合在 context 里，且 top-k 窗口有界
    assert 0 < len(context.splitlines()) <= bench_baselines.NAIVE_RAG_K * 2


def test_full_hist_truncates_with_marker(tmp_path):
    """超长历史尾部截断并打标注（成本口径如实）。"""

    bench = bench_qa.load_bench(COMPANION_PATH)
    engine = _make_engine(tmp_path, "c1.db")
    bench_qa.ingest_persona(engine, bench["personas"]["c1"])
    context = bench_baselines.context_full_hist(engine, "任意")
    assert context  # c1 语料小于上限，不截断也非空

    small = bench_baselines.HIST_MAX_CHARS
    lines = [f"user: 字{'字' * small}" for _ in range(3)]
    truncated = bench_baselines._tail_truncate(lines, small)
    assert truncated.startswith("（历史过长")


def test_isla_uses_engine_context_block(c1_engine):
    context = bench_baselines.context_isla(c1_engine, "我哥生日订了什么")
    assert context.startswith("# Memory now=")


def test_strategy_registry_complete():
    assert set(bench_baselines.STRATEGIES) == set(bench_baselines.STRATEGY_IDS)


# ── 五行管线 fake 冒烟 ───────────────────────────────────────────


def test_fake_pipeline_five_strategies(tmp_path, capsys):
    """companion 全量 × 五行 fake：逐策略独立库，行带 strategy/score，
    聚合出五行 × 能力对照，产出通过 schema 校验。"""

    rc = bench_baselines.main([
        "--mode", "fake", "--bench", str(COMPANION_PATH),
        "--out", str(tmp_path / "baseline-z.json"),
    ])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["ok"] is True
    # 全量结果从落盘文件读取（stdout 只带 meta+聚合）
    out = json.loads(
        (tmp_path / "baseline-z.json").read_text(encoding="utf-8")
    )
    assert out["ok"] is True
    assert set(out["strategies"]) == set(bench_baselines.STRATEGY_IDS)
    # no_mem 行上下文恒空；其余策略至少一行有上下文
    by_strategy = {}
    for row in out["rows"]:
        by_strategy.setdefault(row["strategy"], []).append(row)
        assert 0 <= row["score"] <= 5
    assert all(row["context_chars"] == 0 for row in by_strategy["no_mem"])
    for sid in ("truncated", "naive_rag", "full_hist", "isla"):
        assert any(row["context_chars"] > 0 for row in by_strategy[sid]), sid
    # 产出文件与 schema 回环
    written = json.loads(
        (tmp_path / "baseline-z.json").read_text(encoding="utf-8")
    )
    bench_baselines.validate_baseline_output(written)


def test_validate_baseline_output_rejects_missing_strategy():
    bad = {
        "schema_version": "baseline-z-v1",
        "strategies": {sid: {"abilities": {}, "overall": 0.0}
                       for sid in ("no_mem", "truncated")},
        "rows": [],
        "meta": {"fingerprints": [{"x": 1}]},
    }
    with pytest.raises(ValueError):
        bench_baselines.validate_baseline_output(bad)


def test_real_mode_requires_credentials(tmp_path, capsys):
    """real 模式无凭据 fail-loud（触网路径不进 pytest）。"""

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "provider": "openai_compatible", "model": "test-model",
        "api_key": "", "embedding_api_key": "",
    }), encoding="utf-8")
    rc = bench_baselines.main([
        "--mode", "real", "--bench", str(COMPANION_PATH), "--limit", "1",
        "--config", str(config_path),
        "--out", str(tmp_path / "baseline-z.json"),
    ])
    assert rc == 1
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["ok"] is False and "api_key" in out["error"]
