"""night24 mem0 harness 离线测试：判分面公平的机械保证。

核心断言：
- 冻结常量（rubric/作答 prompt/重试语义）与 tools/bench_qa 逐字节一致
  ——副本漂移即判分面不公平，测试直接红；
- ingest 对话语面与 tools/bench_qa.ingest_persona 的 commit 序列逐位
  一致（同语料公平）；
- _parse_judge 同行为（裁判解析面一致）；
- fake 端到端（FakeMemory → 行/聚合/schema baseline-mem0-v1 校验）、
  real 无凭据 fail-loud（临时空 config，绝不碰真实 config.json）、
  --force 不覆盖语义、断点标记跳过逻辑、修复轮语义。

全部离线；真实触网只归 CLI 受控执行（--mode real，不进 pytest）。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from agent.memory.engine import MemoryEngine
from agent.memory.model import MemoryConfig
from agent.memory.store import MemoryStore
from harness_mem0 import bench_mem0_harness as hb
from tools import bench_qa

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
ESMEM_PATH = BENCH_DIR / "esmem-zh.json"
COMPANION_PATH = BENCH_DIR / "companion-zh.json"


def _run(tmp_path: Path, extra_args: list) -> tuple:
    """跑 CLI main 并回读产物（返回 (rc, out_path 或 None)）。"""
    out = tmp_path / "out.json"
    rc = hb.main([
        "--mode", "fake",
        "--bench", str(ESMEM_PATH),
        "--bench", str(COMPANION_PATH),
        "--workdir", str(tmp_path / "workdir"),
        "--out", str(out),
        *extra_args,
    ])
    return rc, (out if out.exists() else None)


# ── 判分面公平的机械保证（冻结常量/解析/语料面）──────────────────


def test_frozen_judge_constants_byte_identical():
    """冻结判分面常量与 tools/bench_qa 逐字节一致（副本漂移即红）。"""
    assert hb.ANSWER_SYSTEM_PROMPT == bench_qa.ANSWER_SYSTEM_PROMPT
    assert hb.JUDGE_SYSTEM_PROMPT == bench_qa.JUDGE_SYSTEM_PROMPT
    assert hb.JUDGE_PROMPT_VERSION == bench_qa.JUDGE_PROMPT_VERSION
    assert hb.ANSWER_MAX_RETRIES == bench_qa.ANSWER_MAX_RETRIES
    assert hb.JUDGE_PARSE_RETRIES == bench_qa.JUDGE_PARSE_RETRIES
    assert hb.RETRY_BACKOFF_BASE_SECONDS == bench_qa.RETRY_BACKOFF_BASE_SECONDS
    assert hb.ANSWER_SYSTEM_VERSION == "bench-qa-answer-v1"
    # 作答/裁判 max_tokens 与 bench_qa.answer_with_context 调用点同值
    assert hb.ANSWER_MAX_TOKENS == 2048
    assert hb.JUDGE_MAX_TOKENS == 1024


@pytest.mark.parametrize("raw,expected", [
    ('{"score": 4, "rationale": "完整"}', (4, "完整")),
    ('```json\n{"score": 2, "rationale": "x"}\n```', (2, "x")),
    ('裁判输出：{"score": 3, "rationale": "y"} 完毕', (3, "y")),
    ('{"score": "5", "rationale": "z"}', (5, "z")),
    ('{"score": 4.6, "rationale": "w"}', (4, "w")),
    ('{"score": 1, "rationale": "含 } 花括号"}', (1, "含 } 花括号")),
    ("not json", (0, "裁判输出解析失败: not json")),
    ("", (0, "裁判输出解析失败: ")),
])
def test_parse_judge_parity_with_bench_qa(raw, expected):
    assert hb._parse_judge(raw) == expected
    assert hb._parse_judge(raw) == bench_qa._parse_judge(raw)


@pytest.mark.parametrize("persona_id,bench_path", [
    ("c1", COMPANION_PATH),
    ("p1", ESMEM_PATH),
])
def test_persona_pairs_matches_ingest_persona_commits(tmp_path, persona_id,
                                                      bench_path):
    """harness 语料配对面 == Isla ingest_persona 的 commit 序列（逐位）。"""
    bench = bench_qa.load_bench(bench_path)
    persona = bench["personas"][persona_id]
    store = MemoryStore(tmp_path / f"{persona_id}.db")
    engine = MemoryEngine(store, bench_qa.FakeBenchEmbedder(), MemoryConfig())
    try:
        bench_qa.ingest_persona(engine, persona)
        committed = [
            (turn.user_text, turn.assistant_text)
            for turn in sorted(engine.store.load_turns(),
                               key=lambda t: t.node_id)
        ]
    finally:
        store.close()
    assert hb.persona_pairs(persona) == committed


# ── fake 端到端（离线管线冒烟）──────────────────────────────────


def test_fake_end_to_end_schema_and_rows(tmp_path):
    rc, out_path = _run(tmp_path, ["--persona", "c1", "--sample", "0",
                                   "--seed", "20260922"])
    assert rc == 0
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert doc["ok"] is True
    assert doc["schema_version"] == "baseline-mem0-v1"
    assert set(doc["strategies"]) == {"mem0"}
    agg = doc["strategies"]["mem0"]
    assert set(agg) == {"abilities", "overall"}
    meta = doc["meta"]
    assert meta["strategy"] == "mem0"
    assert meta["judge_prompt_version"] == "bench-qa-rubric-v1"
    assert meta["answer_system_version"] == "bench-qa-answer-v1"
    assert len(meta["fingerprints"]) == 2
    assert meta["items"] == len(doc["rows"]) == 1  # c1 是 companion 单题 persona
    row = doc["rows"][0]
    for key in ("id", "persona", "ability", "question", "reference", "answer",
                "context_chars", "judge", "answer_attempts", "judge_attempts",
                "strategy", "score", "retrieved_count"):
        assert key in row, f"行缺字段 {key}"
    assert row["strategy"] == "mem0"
    assert row["judge"]["score"] == row["score"] == 4  # fake 裁判恒 4
    assert isinstance(row["retrieved_count"], int)
    # 成本留痕：1 作答 + 1 裁判调用（fake 每调用 20 tokens）
    assert meta["usage"]["total_tokens"] == 40
    # ingest 统计：c1 全部配对已 add，token 口径为估算并如实登记
    ing = meta["ingestion"]
    assert ing["pairs_added"] == ing["add_requests"] > 0
    assert ing["skipped_personas"] == []
    assert ing["usage_estimated"]["input_tokens_est"] >= 0
    assert "非精确计数" in ing["usage_estimated"]["method"]


def test_aggregate_overall_matches_rows(tmp_path):
    rc, out_path = _run(tmp_path, ["--persona", "c1", "--sample", "0"])
    assert rc == 0
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    scores = [row["score"] for row in doc["rows"]]
    agg = doc["strategies"]["mem0"]
    assert agg["overall"] == sum(scores) / len(scores)
    by_ability = {}
    for row in doc["rows"]:
        by_ability.setdefault(row["ability"], []).append(row["score"])
    assert agg["abilities"] == {
        ability: sum(per) / len(per)
        for ability, per in sorted(by_ability.items())
    }


# ── 不覆盖语义 / 断点续跑 ────────────────────────────────────────


def test_out_exists_requires_force(tmp_path):
    rc, out_path = _run(tmp_path, ["--persona", "c1", "--sample", "0"])
    assert rc == 0
    first = json.loads(out_path.read_text(encoding="utf-8"))
    # 无 --force：拒绝执行且原文件零改动
    rc2, _ = _run(tmp_path, ["--persona", "c1", "--sample", "0"])
    assert rc2 == 1
    assert json.loads(out_path.read_text(encoding="utf-8")) == first
    # 显式 --force：允许覆盖
    rc3, _ = _run(tmp_path, ["--persona", "c1", "--sample", "0", "--force"])
    assert rc3 == 0


def test_resume_marker_skips_ingest(tmp_path):
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    (workdir / "ingested-c1.json").write_text(
        json.dumps({"persona": "c1", "pairs": 999}), encoding="utf-8"
    )
    rc, out_path = _run(tmp_path, ["--persona", "c1", "--sample", "0"])
    assert rc == 0
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    ing = doc["meta"]["ingestion"]
    assert ing["skipped_personas"] == ["c1"]
    assert ing["add_requests"] == 0
    # 跳过 ingest 不影响 QA 面照常产出（fake 空记忆 → 判分管线仍完整）
    assert len(doc["rows"]) == 1


# ── real 模式 fail-loud（不碰真实 config.json）──────────────────


def test_real_missing_credentials_fail_loud(tmp_path, capsys):
    empty_config = tmp_path / "empty-config.json"
    empty_config.write_text("{}", encoding="utf-8")
    rc = hb.main([
        "--mode", "real",
        "--config", str(empty_config),
        "--bench", str(COMPANION_PATH),
        "--persona", "c1", "--sample", "0",
        "--workdir", str(tmp_path / "workdir"),
        "--out", str(tmp_path / "out.json"),
    ])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["ok"] is False
    assert "api_key" in payload["error"]
    assert not (tmp_path / "out.json").exists()  # fail 在 ingest 前，零产物


def test_mem0_memory_fail_loud_without_mem0(tmp_path):
    """未装配 mem0ai 的环境（主仓 venv）里 Mem0Memory 必须 fail-loud。"""
    if importlib.util.find_spec("mem0") is not None:
        pytest.skip("mem0ai 已装配，fail-loud 路径不适用")
    memory = hb.Mem0Memory("c1", tmp_path / "workdir",
                           llm_cfg={"model": "m", "api_key": "k",
                                    "base_url": "http://localhost/v1",
                                    "timeout": 1},
                           embedder_cfg={"model": "e", "api_key": "k",
                                         "base_url": "http://localhost/v1",
                                         "dims": 8})
    with pytest.raises(RuntimeError, match="README"):
        memory._ensure()


# ── 修复轮（同 baseline-z 修复语义）─────────────────────────────


def test_repair_rejudges_and_reanswers(tmp_path):
    rc, out_path = _run(tmp_path, ["--persona", "c1", "--sample", "0"])
    assert rc == 0
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(doc["rows"]) == 1
    # 人造两类残缺：裁判解析失败（作答非空）+ 空作答
    doc["rows"][0]["judge"] = {"score": 0,
                               "rationale": "裁判输出解析失败: 截断..."}
    doc["rows"][0]["answer"] = ""
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    # 该行同时命中两类时按语义归重跑类（作答为空优先整行重跑）
    rc2 = hb.main([
        "--mode", "fake",
        "--bench", str(ESMEM_PATH),
        "--bench", str(COMPANION_PATH),
        "--workdir", str(tmp_path / "workdir"),
        "--out", str(out_path),
        "--repair",
    ])
    assert rc2 == 0
    repaired = json.loads(out_path.read_text(encoding="utf-8"))
    row = repaired["rows"][0]
    assert row["repair"] == {"reanswered": True, "row": row["id"]}
    assert row["answer"].strip()  # 重跑后作答非空（fake provider 恒非空）
    assert row["judge"]["score"] == row["score"] == 4
    assert repaired["meta"]["repair"]["reanswered"] == 1
    assert repaired["meta"]["repair"]["rejudged"] == 0
    assert Path(repaired["meta"]["repair"]["backup"]).exists()
    # 聚合按修复后全量重算
    scores = [r["score"] for r in repaired["rows"]]
    assert repaired["strategies"]["mem0"]["overall"] == sum(scores) / len(scores)


def test_repair_rejudge_only_keeps_answer(tmp_path):
    """裁判解析失败且作答非空 → 仅重判，作答原文不动。"""
    rc, out_path = _run(tmp_path, ["--persona", "c1", "--sample", "0"])
    assert rc == 0
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    original_answer = doc["rows"][0]["answer"] + "（人工附加）"
    doc["rows"][0]["answer"] = original_answer
    doc["rows"][0]["judge"] = {"score": 0,
                               "rationale": "裁判输出解析失败: x"}
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    rc2 = hb.main([
        "--mode", "fake",
        "--bench", str(ESMEM_PATH),
        "--bench", str(COMPANION_PATH),
        "--workdir", str(tmp_path / "workdir"),
        "--out", str(out_path),
        "--repair",
    ])
    assert rc2 == 0
    repaired = json.loads(out_path.read_text(encoding="utf-8"))
    row = repaired["rows"][0]
    assert row["answer"] == original_answer  # 作答原文不动
    assert row["repair"] == {"rejudged": True}
    assert repaired["meta"]["repair"]["rejudged"] == 1
    assert repaired["meta"]["repair"]["reanswered"] == 0


# ── 产出校验（schema baseline-mem0-v1）──────────────────────────


def test_validate_mem0_output_rejects_bad_shapes(tmp_path):
    rc, out_path = _run(tmp_path, ["--persona", "c1", "--sample", "0"])
    assert rc == 0
    good = json.loads(out_path.read_text(encoding="utf-8"))

    def broken(mutate):
        import copy

        doc = copy.deepcopy(good)
        mutate(doc)
        return doc

    with pytest.raises(ValueError):
        hb.validate_mem0_output(broken(
            lambda d: d.update(schema_version="baseline-z-v1")))
    with pytest.raises(ValueError):
        hb.validate_mem0_output(broken(
            lambda d: d["rows"][0].update(strategy="isla")))
    with pytest.raises(ValueError):
        hb.validate_mem0_output(broken(
            lambda d: d["rows"][0].pop("retrieved_count")))
    with pytest.raises(ValueError):
        hb.validate_mem0_output(broken(
            lambda d: d["rows"].clear()))
    with pytest.raises(ValueError):
        hb.validate_mem0_output(broken(
            lambda d: d["meta"].update(items=999)))
    hb.validate_mem0_output(good)  # 原产物必须通过


def test_build_context_joins_lines():
    assert hb.build_context(["事实一", "事实二"]) == "事实一\n事实二"
    assert hb.build_context([]) == ""
