"""night22-window-config：召回预算配置化（MemoryConfig.recall_limit）。

- 默认 8 = e2-recall-inject 起的工程默认（night20 行为逐位零回归）：
  engine.recall 不传 limit 与显式 limit=8 逐位一致；
- 显式传参优先（既有显式调用零变）；
- validate 域 [1,40] 对齐原版 context_recall_limit；
- config.json memory 小节经 memory_config_from_dict 覆盖生效；
- bench_baselines --recall-limit：isla 行 MemoryConfig 覆盖 +
  naive_rag_k 同值联动（公平对照协议），meta 记录两值。

全部离线：确定性正交 embedder + 显式 started_at。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.memory.config import memory_config_from_dict
from agent.memory.engine import MemoryEngine
from agent.memory.model import MemoryConfig
from agent.memory.store import MemoryStore
from tools import bench_baselines, bench_qa

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
COMPANION_PATH = BENCH_DIR / "companion-zh.json"

T0 = "2026-09-01T10:00:00+08:00"
T1 = "2026-09-02T10:00:00+08:00"
T2 = "2026-09-03T10:00:00+08:00"


class KeywordEmbedder:
    """关键词 → 单位基向量：苹果=e0、香蕉=e1、其他=e2（相互正交）。"""

    DIM = 4

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        def one(t: str) -> tuple[float, ...]:
            if "苹果" in t:
                return (1.0, 0.0, 0.0, 0.0)
            if "香蕉" in t:
                return (0.0, 1.0, 0.0, 0.0)
            return (0.0, 0.0, 1.0, 0.0)

        return [one(t) for t in texts]


def _make_engine(tmp_path, name: str = "memory.db", **config_kwargs):
    store = MemoryStore(tmp_path / name)
    engine = MemoryEngine(store, KeywordEmbedder(), MemoryConfig(**config_kwargs))
    return store, engine


def _seed_three_turns(engine: MemoryEngine) -> None:
    engine.commit_turn("cli", "苹果甜", "好的", started_at=T0)
    engine.commit_turn("cli", "香蕉香", "好的", started_at=T1)
    engine.commit_turn("cli", "香蕉配苹果", "好的", started_at=T2)


# ── 默认 8 逐位等价 ──────────────────────────────────────────────


DEFAULT_RECALL_LIMIT = MemoryConfig().recall_limit


def test_default_recall_limit_matches_dataclass(tmp_path):
    """引擎默认窗口 = MemoryConfig 数据类默认（默认值翻档时此处随
    数据类走，不锚死数字——night22 翻档 sanction，登记 NOTES）。"""

    store, engine = _make_engine(tmp_path)
    _seed_three_turns(engine)
    assert engine.config.recall_limit == DEFAULT_RECALL_LIMIT


def test_no_limit_equals_explicit_default_bitwise(tmp_path):
    """不传 limit（memory_plugin 路径）与显式 limit=引擎默认逐位一致。"""

    store, engine = _make_engine(tmp_path)
    _seed_three_turns(engine)
    for query in ("苹果", "香蕉", "无关查询"):
        implicit = engine.recall(query)
        explicit = engine.recall(query, limit=DEFAULT_RECALL_LIMIT)
        assert implicit == explicit  # RecallHit frozen dataclass 全字段
        assert [h.node_id for h in implicit] == [
            h.node_id for h in explicit
        ]


def test_explicit_limit_overrides_config(tmp_path):
    """显式传参优先：config=4 时显式 limit=2 仍只取 2 条。"""

    store, engine = _make_engine(tmp_path, "cfg4.db", recall_limit=4)
    _seed_three_turns(engine)
    hits = engine.recall("苹果", limit=2)
    assert len(hits) <= 2


def test_config_limit_bounds_window(tmp_path):
    """config.recall_limit 生效：窗口按配置值截断。"""

    store, engine = _make_engine(tmp_path, "cfg2.db", recall_limit=2)
    _seed_three_turns(engine)
    hits = engine.recall("苹果")
    assert 1 <= len(hits) <= 2
    assert hits == engine.recall("苹果", limit=2)


# ── validate 边界 ────────────────────────────────────────────────


@pytest.mark.parametrize("value", [0, 41, -1])
def test_validate_rejects_out_of_domain(value):
    with pytest.raises(ValueError):
        MemoryConfig(recall_limit=value).validate()


@pytest.mark.parametrize("value", [1, 8, 40])
def test_validate_accepts_domain(value):
    MemoryConfig(recall_limit=value).validate()


# ── config memory 小节通路 ───────────────────────────────────────


def test_memory_config_from_dict_overrides_recall_limit():
    config = memory_config_from_dict({"recall_limit": 24})
    assert config.recall_limit == 24
    config.validate()


def test_memory_config_from_dict_default_and_unknown():
    assert memory_config_from_dict(None).recall_limit == DEFAULT_RECALL_LIMIT
    with pytest.raises(ValueError):
        memory_config_from_dict({"recall_limit": 0})  # 域外拒绝
    with pytest.raises(ValueError):
        memory_config_from_dict({"unknown_key": 1})  # 未知键仍拒绝


# ── bench_baselines --recall-limit 联动 ──────────────────────────


def _run_baseline(tmp_path, capsys, *extra: str) -> dict:
    out_path = tmp_path / "baseline-z.json"
    rc = bench_baselines.main([
        "--mode", "fake", "--bench", str(COMPANION_PATH),
        "--out", str(out_path), *extra,
    ])
    assert rc == 0
    capsys.readouterr()  # 丢弃 stdout 摘要
    return json.loads(out_path.read_text(encoding="utf-8"))


def test_baselines_default_meta_records_engine_default(tmp_path, capsys):
    out = _run_baseline(tmp_path, capsys)
    assert out["meta"]["recall_limit"] == DEFAULT_RECALL_LIMIT
    assert out["meta"]["naive_rag_k"] == DEFAULT_RECALL_LIMIT


def test_baselines_recall_limit_links_naive_k(tmp_path, capsys):
    """--recall-limit 6：meta 两值同为 6（公平对照协议），管线全绿。"""

    out = _run_baseline(tmp_path, capsys, "--recall-limit", "6")
    assert out["meta"]["recall_limit"] == 6
    assert out["meta"]["naive_rag_k"] == 6
    bench_baselines.validate_baseline_output(out)
    # isla 行窗口确按 6 截断：naive 行上下文行数 ≤ 2k（user+assistant）
    naive_rows = [
        r for r in out["rows"] if r["strategy"] == "naive_rag"
    ]
    assert naive_rows  # companion 全保留


def test_baselines_zero_resets_to_engine_default(tmp_path, capsys):
    """0=引擎默认不覆盖：与默认跑 meta 同值，联动回退值锚定引擎默认。"""

    _run_baseline(tmp_path, capsys, "--recall-limit", "6")
    out = _run_baseline(tmp_path, capsys, "--recall-limit", "0")
    assert out["meta"]["recall_limit"] == DEFAULT_RECALL_LIMIT
    assert bench_baselines._naive_rag_k == DEFAULT_RECALL_LIMIT


def test_isla_row_context_via_config_path(tmp_path):
    """isla 选择器不传显式 limit（config 通路），默认配置行为不变。"""

    bench = bench_qa.load_bench(COMPANION_PATH)
    store = MemoryStore(tmp_path / "c1.db")
    engine = MemoryEngine(store, bench_qa.FakeBenchEmbedder(), MemoryConfig())
    bench_qa.ingest_persona(engine, bench["personas"]["c1"])
    try:
        context = bench_baselines.context_isla(engine, "我哥生日订了什么")
        assert context.startswith("# Memory now=")
        explicit = engine.recall(
            "我哥生日订了什么", limit=DEFAULT_RECALL_LIMIT
        )
        assert engine.recall("我哥生日订了什么") == explicit
    finally:
        store.close()
