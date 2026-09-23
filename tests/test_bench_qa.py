"""night18-zh-bench：基准层题库校验与 QA CLI 离线冒烟测试。

全部离线：fake 模式（假 embedder/provider）端到端走通管线；real 模式
只测无凭据报错路径（触网执行归 owner/夜间自动化，不进 pytest——全离
线纪律）。题库资产（benchmarks/esmem-zh.json + companion-zh.json）随
仓库提交，加载器校验 schema 版本与来源指纹。
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from tools import bench_qa

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
ESMEM_PATH = BENCH_DIR / "esmem-zh.json"
COMPANION_PATH = BENCH_DIR / "companion-zh.json"


def _last_json(capsys) -> dict:
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


# ── 题库资产与加载器 ─────────────────────────────────────────────


@pytest.mark.skipif(not ESMEM_PATH.exists(), reason="esmem-zh 未生成")
def test_esmem_zh_asset_shape_and_fingerprint():
    """esmem-zh：schema 版本、来源指纹完整（sha256/种子/翻译模型）、
    五能力题均有 question/reference/evidence 且 persona 引用合法。"""

    bench = bench_qa.load_bench(ESMEM_PATH)
    assert bench["schema_version"] == "esmem-zh-v1"
    fingerprint = bench["source_fingerprint"]
    assert len(str(fingerprint["source_file_sha256"])) == 64
    assert fingerprint["sampling_seed"] == 20260922
    assert fingerprint["translation_model"]
    assert fingerprint["source_commit"]
    assert fingerprint["translation_prompt_version"] == "bench-translate-v1"
    assert len(bench["items"]) >= 100
    abilities = {item["ability"] for item in bench["items"]}
    assert abilities <= bench_qa.ESMEM_ABILITIES
    for item in bench["items"]:
        assert item["question"] and item["reference"]
        assert item["persona"] in bench["personas"]
        assert isinstance(item["evidence"], list)


def test_companion_zh_asset_shape():
    """companion-zh：四类自出题（抗噪/重逢/组合/拒答）各≥1，拒答/组合
    题带判据，persona 引用合法。"""

    bench = bench_qa.load_bench(COMPANION_PATH)
    assert bench["schema_version"] == "companion-zh-v1"
    assert bench["source_fingerprint"]["author"]
    abilities = {item["ability"] for item in bench["items"]}
    assert abilities == bench_qa.COMPANION_ABILITIES
    for item in bench["items"]:
        assert item["persona"] in bench["personas"]
        assert item["question"] and item["reference"]
    for item in bench["items"]:
        if item["ability"] in ("combination", "abstention"):
            assert item.get("criteria"), f"{item['id']} 须带判据"


@pytest.mark.skipif(not ESMEM_PATH.exists(), reason="esmem-zh 未生成")
def test_loader_rejects_bad_schema(tmp_path):
    """加载器负路径：schema 版本不认识、指纹缺字段、sha256 非法均拒绝。"""

    good = json.loads(ESMEM_PATH.read_text(encoding="utf-8"))

    bad = dict(good, schema_version="esmem-zh-v999")
    p1 = tmp_path / "bad-schema.json"
    p1.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError):
        bench_qa.load_bench(p1)

    bad = json.loads(json.dumps(good))
    del bad["source_fingerprint"]["sampling_seed"]
    p2 = tmp_path / "bad-fp.json"
    p2.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError):
        bench_qa.load_bench(p2)

    bad = json.loads(json.dumps(good))
    bad["source_fingerprint"]["source_file_sha256"] = "xyz"
    p3 = tmp_path / "bad-sha.json"
    p3.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError):
        bench_qa.load_bench(p3)


# ── fake 管线端到端（离线）───────────────────────────────────────


def test_fake_pipeline_companion_end_to_end(tmp_path, capsys, monkeypatch):
    """companion 全量 fake：建独立空库 → ingest → 逐题召回/作答/裁判
    → 能力分轴 + token 成本；meta 记录库位置（绝不触线上 data/memory.db）。"""

    rc = bench_qa.main([
        "--mode", "fake", "--bench", str(COMPANION_PATH),
    ])
    assert rc == 0
    out = _last_json(capsys)
    assert out["ok"] is True
    meta = out["meta"]
    assert meta["mode"] == "fake" and meta["strategy"] == "isla"
    # night22-bench-hardening 扩样：companion 8→12 题（c9~c12）
    assert meta["items"] == 12 and meta["personas"] == 12
    assert meta["ingested_turns"] > 0
    assert "data" not in meta["workdir"] or "bench" in meta["workdir"]
    assert meta["usage"]["total_tokens"] > 0
    assert set(out["abilities"]) == bench_qa.COMPANION_ABILITIES
    for row in out["results"]:
        assert 0 <= row["judge"]["score"] <= 5
        assert row["answer"]
        assert row["context_chars"] >= 0


def test_fake_pipeline_esmem_subset(tmp_path, capsys):
    """esmem-zh 最小 persona × 2 题 fake 冒烟：单 persona 分库 ingest，
    逐题判分（大语料下引擎召回秒级，用最小 persona 控制测试体量）。"""

    if not ESMEM_PATH.exists():
        pytest.skip("esmem-zh 未生成")
    bench = bench_qa.load_bench(ESMEM_PATH)
    sizes = {
        pid: sum(len(c["turns"]) for c in p["convs"])
        for pid, p in bench["personas"].items()
    }
    smallest = min(sizes, key=sizes.get)
    rc = bench_qa.main([
        "--mode", "fake", "--bench", str(ESMEM_PATH),
        "--persona", smallest, "--limit", "2",
    ])
    assert rc == 0
    out = _last_json(capsys)
    assert out["ok"] is True
    assert out["meta"]["items"] == 2
    assert len(out["results"]) == 2
    abilities = {row["ability"] for row in out["results"]}
    assert abilities <= bench_qa.ESMEM_ABILITIES


def test_real_mode_requires_credentials(tmp_path, capsys):
    """real 模式无凭据 fail-loud（触网路径不进 pytest）：config 存在但
    api_key/embedding_api_key 均为空。"""

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "provider": "openai_compatible", "model": "test-model",
        "api_key": "", "embedding_api_key": "",
    }), encoding="utf-8")
    rc = bench_qa.main([
        "--mode", "real", "--bench", str(COMPANION_PATH), "--limit", "1",
        "--config", str(config_path),
    ])
    assert rc == 1
    out = _last_json(capsys)
    assert out["ok"] is False and "api_key" in out["error"]


# ── 内联重试加固（night22-bench-hardening）───────────────────────


class _Response:
    def __init__(self, content: str):
        self.content = content
        self.usage = {"prompt_tokens": 10, "completion_tokens": 5,
                      "total_tokens": 15}
        self.finish_reason = "stop"


class FlakyProvider:
    """作答前 2 次空回复第 3 次成功；裁判首次输出非 JSON 第二次成功。"""

    def __init__(self) -> None:
        self.answer_calls = 0
        self.judge_calls = 0

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   **_kwargs):
        if "裁判" in (system or ""):
            self.judge_calls += 1
            if self.judge_calls == 1:
                return _Response("抱歉，我无法输出 JSON。")
            return _Response(json.dumps(
                {"score": 4, "rationale": "重判成功"}, ensure_ascii=False))
        self.answer_calls += 1
        if self.answer_calls <= 2:
            return _Response("   ")
        return _Response("（重试后）记得蛋糕。")


class AlwaysEmptyProvider:
    def __init__(self) -> None:
        self.answer_calls = 0

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   **_kwargs):
        if "裁判" not in (system or ""):
            self.answer_calls += 1
        return _Response("")


def _qa_args():
    class _Args:
        timeout = 5.0
    return _Args()


def _item():
    return {"id": "t::1", "persona": "t", "ability": "noise",
            "question": "我哥生日订了什么？", "reference": "蛋糕",
            "evidence": ["c"]}


def test_answer_retry_then_success_and_judge_reparse(monkeypatch):
    """前 2 次空作答第 3 次成功 + 裁判首次解析失败重判一次成功；
    attempts 与 usage 全额留痕（成本口径）。"""

    monkeypatch.setattr(bench_qa, "RETRY_BACKOFF_BASE_SECONDS", 0.0)
    provider = FlakyProvider()
    row = asyncio.run(bench_qa.answer_with_context(
        _item(), "记忆上下文", provider, "fake-model", _qa_args(),
        deadline=time.monotonic() + 60,
    ))
    assert provider.answer_calls == 3
    assert provider.judge_calls == 2
    assert row["answer_attempts"] == 3
    assert row["judge_attempts"] == 2
    assert row["judge"]["score"] == 4
    assert "（重试后）记得蛋糕。" == row["answer"]
    # 成本留痕：usage 为全部 attempt 之和（作答 3 次 + 裁判 2 次）
    assert row["answer_usage"]["total_tokens"] == 45
    assert row["judge_usage"]["total_tokens"] == 30


def test_answer_retry_exhausts_at_three_retries(monkeypatch):
    """空作答重试耗尽：1+3 次尝试封顶，空答案如实入行。"""

    monkeypatch.setattr(bench_qa, "RETRY_BACKOFF_BASE_SECONDS", 0.0)
    provider = AlwaysEmptyProvider()
    row = asyncio.run(bench_qa.answer_with_context(
        _item(), "", provider, "fake-model", _qa_args(),
        deadline=time.monotonic() + 60,
    ))
    assert provider.answer_calls == 4  # 初次 + 3 次重试
    assert row["answer_attempts"] == 4
    assert row["answer"] == ""


# ── ingest 确定性 ────────────────────────────────────────────────


def test_ingest_persona_deterministic_counts():
    """同库重建 ingest 回合数逐位一致（时间序合成 started_at 确定性）。"""

    from agent.memory.engine import MemoryEngine
    from agent.memory.model import MemoryConfig
    from agent.memory.store import MemoryStore

    bench = bench_qa.load_bench(COMPANION_PATH)
    counts = []
    for attempt in range(2):
        store = MemoryStore(Path(tmp_dir()) / f"ingest-{attempt}.db")
        try:
            engine = MemoryEngine(
                store, bench_qa.FakeBenchEmbedder(), MemoryConfig()
            )
            counts.append(bench_qa.ingest_persona(
                engine, bench["personas"]["c1"]
            ))
        finally:
            store.close()
    assert counts[0] == counts[1] > 0


def tmp_dir() -> str:
    import tempfile

    return tempfile.mkdtemp(prefix="isla-bench-test-")
