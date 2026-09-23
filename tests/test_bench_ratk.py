"""night20-ratk-diagnosis：R@k 检索级诊断管线的离线测试。

覆盖：node→(conv,idx) 映射自证（与 bench_qa.ingest_persona 同序同语
义）、证据指针解析规则（turn 级 / conv 级 / dangling / bare_event /
no_evidence）、R@k 判分、护栏（budget/timeout/产物不覆盖）、产物
schema。全部离线（FakeBenchEmbedder，tmp fixture 题库；真实题库
esmem-zh/companion-zh 以 fake 模式做结构冒烟，零触网）。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.bench_qa import FakeBenchEmbedder, ingest_persona
from tools.bench_ratk import (
    build_pointer_index,
    ingest_persona_mapped,
    main,
    resolve_evidence,
    run_ratk,
)
from agent.memory.engine import MemoryEngine
from agent.memory.model import MemoryConfig
from agent.memory.store import MemoryStore

ESMEM_FINGERPRINT = {
    "source_commit": "test",
    "sampling_seed": 1,
    "translation_model": "fake",
    "source_file_sha256": "0" * 64,
    "translation_prompt_version": "bench-translate-v1",
}


def _fixture_bench() -> dict:
    """小 persona：两场对话（各两对回合）+ 四类指针题。"""

    return {
        "schema_version": "esmem-zh-v1",
        "generated_at": "2026-09-23T00:00:00+08:00",
        "source_fingerprint": ESMEM_FINGERPRINT,
        "personas": {"t1": {
            "name_en": "t1", "name_zh": "测试者",
            "convs": [
                {"id": "t1_conv_1", "timestamp": "2024-01-01",
                 "topic": "daily", "turns": [
                     {"idx": 1, "role": "seeker",
                      "content": "我上周开始养了一只叫豆豆的猫"},
                     {"idx": 2, "role": "supporter", "content": "豆豆真可爱"},
                     {"idx": 3, "role": "seeker",
                      "content": "我明天要去上海出差"},
                     {"idx": 4, "role": "supporter", "content": "出差顺利"},
                 ]},
                {"id": "t1_conv_2", "timestamp": "2024-03-01",
                 "topic": "daily", "turns": [
                     {"idx": 1, "role": "seeker",
                      "content": "还记得我家的动物吗"},
                     {"idx": 2, "role": "supporter", "content": "当然记得"},
                 ]},
            ],
        }},
        "items": [
            {"id": "t1::t1_conv_2::1", "persona": "t1",
             "ability": "information_extraction",
             "question": "我的猫叫什么名字？", "reference": "豆豆",
             "evidence": ["t1_conv_1:1"]},
            {"id": "t1::t1_conv_2::2", "persona": "t1",
             "ability": "temporal_reasoning",
             "question": "养猫和出差哪件事先发生？", "reference": "养猫先",
             "evidence": ["t1_conv_1:1", "t1_conv_1:3"]},
            {"id": "t1::t1_conv_2::3", "persona": "t1",
             "ability": "abstention",
             "question": "我有几个孩子？", "reference": "未知",
             "evidence": []},
            {"id": "t1::t1_conv_2::4", "persona": "t1",
             "ability": "conflict_detection",
             "question": "这事和哪次出行有关？", "reference": "上海",
             "evidence": ["t1_event_9"]},  # 裸事件指针 → bare_event
        ],
    }


def _write_bench(tmp_path: Path, bench: dict) -> Path:
    path = tmp_path / "bench.json"
    path.write_text(json.dumps(bench, ensure_ascii=False), encoding="utf-8")
    return path


# ── 映射自证（同序同语义 + 覆盖唯一性）──────────────────────────


def test_ingest_mapped_matches_bench_qa_semantics(tmp_path):
    """ingest_persona_mapped 与 bench_qa.ingest_persona 逐回合同文本、
    同 started_at（同序同语义的自证）。"""

    bench = _fixture_bench()
    persona = bench["personas"]["t1"]

    store_a = MemoryStore(tmp_path / "a.db")
    engine_a = MemoryEngine(store_a, FakeBenchEmbedder(), MemoryConfig())
    count_a = ingest_persona(engine_a, persona)

    store_b = MemoryStore(tmp_path / "b.db")
    engine_b = MemoryEngine(store_b, FakeBenchEmbedder(), MemoryConfig())
    count_b, mapping = ingest_persona_mapped(engine_b, persona)

    assert count_a == count_b == 3  # 三对 seeker+supporter 各合一节点
    turns_a = store_a.load_turns()
    turns_b = store_b.load_turns()
    assert [(t.user_text, t.assistant_text, t.started_at) for t in turns_a] == [
        (t.user_text, t.assistant_text, t.started_at) for t in turns_b
    ]
    # 映射面：三节点各覆盖一对 (seeker idx, supporter idx)
    assert mapping[0] == (("t1_conv_1", 1), ("t1_conv_1", 2))
    assert mapping[1] == (("t1_conv_1", 3), ("t1_conv_1", 4))
    assert mapping[2] == (("t1_conv_2", 1), ("t1_conv_2", 2))
    store_a.close()
    store_b.close()


def test_pointer_index_conflict_fails_loud(tmp_path):
    """同一 (conv, idx) 被两个节点覆盖 → 映射覆盖率断言 fail-loud。"""

    bad = {
        0: (("c1", 1), None),
        1: (("c1", 1), ("c1", 2)),
    }
    try:
        build_pointer_index(bad)
        raised = False
    except RuntimeError:
        raised = True
    assert raised


# ── 证据指针解析规则 ─────────────────────────────────────────────


def _resolve_inputs():
    mapping = {
        0: (("t1_conv_1", 1), ("t1_conv_1", 2)),
        1: (("t1_conv_1", 3), ("t1_conv_1", 4)),
    }
    index = build_pointer_index(mapping)
    conv_nodes = {"t1_conv_1": {0, 1}, "t1_conv_2": {2}}
    return index, conv_nodes


def test_resolve_evidence_pointer_rules():
    index, conv_nodes = _resolve_inputs()

    resolved, unresolved = resolve_evidence(
        {"evidence": ["t1_conv_1:1", "t1_conv_1:3"]}, index, conv_nodes
    )
    assert resolved["t1_conv_1:1"] == frozenset({0})
    assert resolved["t1_conv_1:3"] == frozenset({1})
    assert unresolved == []

    # conv 级指针（companion 形态）→ 整场节点集
    resolved, _ = resolve_evidence({"evidence": ["t1_conv_1"]}, index, conv_nodes)
    assert resolved["t1_conv_1"] == frozenset({0, 1})

    # 悬空 turn 指针 / 裸事件指针
    resolved, unresolved = resolve_evidence(
        {"evidence": ["t1_conv_9:2", "t1_event_9"]}, index, conv_nodes
    )
    assert resolved == {}
    assert sorted(unresolved) == [("t1_conv_9:2", "dangling"),
                                  ("t1_event_9", "bare_event")]

    # 空证据（abstention 预期）
    resolved, unresolved = resolve_evidence({"evidence": []}, index, conv_nodes)
    assert resolved == {} and unresolved == []


# ── 端到端（fake 模式，fixture 题库）────────────────────────────


def _ratk_args(**overrides):
    from tools.bench_ratk import build_parser
    defaults = {
        "bench": ["benchmarks/esmem-zh.json"], "mode": "fake",
        "config": "config.json", "persona": None, "sample": 0,
        "recall_limit": 8,
        "timeout": 240.0, "budget_minutes": 120.0, "out": "",
        "force": False,
    }
    defaults.update(overrides)
    args = build_parser().parse_args([])
    for key, value in defaults.items():
        setattr(args, key, value)
    return args


def test_run_ratk_fake_end_to_end(tmp_path):
    """fake 全链：schema/结构/R@k 判分/护栏字段/逐题行形状。"""

    bench_path = _write_bench(tmp_path, _fixture_bench())
    args = _ratk_args(bench=[str(bench_path)])
    out = run_ratk(args)

    assert out["ok"] and out["schema_version"] == "ratk-v2"
    meta = out["meta"]
    assert meta["mode"] == "fake" and meta["personas"] == 1
    assert meta["items"] == 4 and meta["ingested_turns"] == 3
    assert meta["budget_exhausted"] is False
    assert meta["recall_limit"] == 8
    assert meta["ks"] == [1, 3, 5, 8]  # 网格 = 全网格 ∩ ≤limit

    # abstention 题不入分母；裸事件指针计 unresolved
    assert out["overall"]["items"] == 4
    assert out["overall"]["no_evidence_items"] == 1
    assert out["overall"]["unresolved_pointers"] == 1
    assert out["abilities"]["information_extraction"]["resolvable_items"] == 1

    # 检索面：两个 turn 级证据题的期望节点均应进窗口（R@8 可达）
    extraction = out["abilities"]["information_extraction"]["engine"]
    assert extraction["any@8"] == 1.0
    temporal = out["abilities"]["temporal_reasoning"]
    assert temporal["engine"]["any@8"] == 1.0

    rows = {r["id"]: r for r in out["results"]}
    ev_row = rows["t1::t1_conv_2::1"]
    assert ev_row["resolved_pointers"] == 1
    assert ev_row["engine_ranks"]["t1_conv_1:1"] is not None
    assert ev_row["naive_ranks"]["t1_conv_1:1"] is not None
    # abstention 行无排序面
    assert rows["t1::t1_conv_2::3"]["engine_ranks"] is None
    # 裸事件指针行：不可解析 → 无排序面、unresolved 留痕
    bare_row = rows["t1::t1_conv_2::4"]
    assert bare_row["engine_ranks"] is None
    assert bare_row["unresolved"] == [("t1_event_9", "bare_event")]


def test_run_ratk_recall_limit_extends_grid(tmp_path):
    """--recall-limit 参数化：k 网格 = [1,3,5,8,12,16,24,40] ∩ ≤limit；
    大窗下 @k 键扩展且 8 档数字与默认档逐位一致（同一排序前缀）。"""

    bench_path = _write_bench(tmp_path, _fixture_bench())
    base = run_ratk(_ratk_args(bench=[str(bench_path)]))
    out = run_ratk(_ratk_args(bench=[str(bench_path)], recall_limit=40))
    assert out["meta"]["ks"] == [1, 3, 5, 8, 12, 16, 24, 40]
    for k in (1, 3, 5, 8):
        for side in ("engine", "naive"):
            for metric in (f"any@{k}", f"all@{k}"):
                assert out["overall"][side][metric] == \
                    base["overall"][side][metric]
    assert "any@16" in out["overall"]["engine"]
    assert "all@40" in out["overall"]["engine"]

    twelve = run_ratk(_ratk_args(bench=[str(bench_path)], recall_limit=12))
    assert twelve["meta"]["ks"] == [1, 3, 5, 8, 12]
    assert "any@16" not in twelve["overall"]["engine"]


def test_run_ratk_recall_limit_domain_guard(tmp_path):
    """域守卫：0 / 41 / 负数 → fail-loud ValueError（对齐 config 域）。"""

    bench_path = _write_bench(tmp_path, _fixture_bench())
    for bad in (0, 41, -3):
        with pytest.raises(ValueError):
            run_ratk(_ratk_args(bench=[str(bench_path)], recall_limit=bad))


def test_run_ratk_budget_guard_zero(tmp_path):
    """预算护栏：budget-minutes=0 → 立即停、零结果、exhausted 置位。"""

    bench_path = _write_bench(tmp_path, _fixture_bench())
    args = _ratk_args(bench=[str(bench_path)], budget_minutes=0.0)
    out = run_ratk(args)
    assert out["meta"]["budget_exhausted"] is True
    assert out["meta"]["items"] == 0
    assert out["overall"]["resolvable_items"] == 0


def test_cli_writes_out_and_refuses_overwrite(tmp_path, capsys):
    """CLI：产物落盘带 schema 版本；已存在不覆盖（--force 才放行）。"""

    bench_path = _write_bench(tmp_path, _fixture_bench())
    out_path = tmp_path / "ratk.json"
    rc = main(["--bench", str(bench_path), "--mode", "fake",
               "--out", str(out_path)])
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "ratk-v2"

    rc = main(["--bench", str(bench_path), "--mode", "fake",
               "--out", str(out_path)])
    assert rc == 1  # 拒绝覆盖既有资产
    first = json.loads(out_path.read_text(encoding="utf-8"))
    assert json.loads(out_path.read_text(encoding="utf-8")) == first

    rc = main(["--bench", str(bench_path), "--mode", "fake",
               "--out", str(out_path), "--force"])
    assert rc == 0


def test_cli_real_mode_without_key_fails_loud(tmp_path, capsys):
    """real 模式缺 key：fail-loud JSON，不抛栈。"""

    bench_path = _write_bench(tmp_path, _fixture_bench())
    missing = tmp_path / "no-key-config.json"
    missing.write_text(json.dumps({
        "provider": "qwen", "model": "fake-model", "api_key": "",
        "system_prompt": "test", "embedding_api_key": "",
    }, ensure_ascii=False), encoding="utf-8")
    rc = main(["--bench", str(bench_path), "--mode", "real",
               "--config", str(missing),
               "--out", str(tmp_path / "x.json")])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and "embedding_api_key" in out["error"]


# ── 真实题库 fake 冒烟（零触网；指针解析计数对账）────────────────


def test_esmem_pointer_accounting():
    """全库指针对账（纯 JSON，不触引擎）：200 题 507 条证据 = 446
    colon（turn 级）+ 61 bare（事件级）；colon 中 2 条悬空不可解析
    （1 条 turn 缺失 + 1 条跨 persona）。"""

    data = json.loads(
        Path("benchmarks/esmem-zh.json").read_text(encoding="utf-8")
    )
    pointers = [
        str(p) for item in data["items"] for p in (item.get("evidence") or [])
    ]
    colon = [p for p in pointers
             if ":" in p and p.partition(":")[2].isdigit()]
    bare = [p for p in pointers if p not in colon]
    assert (len(pointers), len(colon), len(bare)) == (507, 446, 61)

    conv_idx = {
        (conv["id"], t["idx"])
        for persona in data["personas"].values()
        for conv in persona["convs"]
        for t in conv["turns"]
    }
    dangling = [p for p in colon
                if (p.rsplit(":", 1)[0], int(p.rsplit(":", 1)[1]))
                not in conv_idx]
    assert len(dangling) == 2


def test_real_esmem_fake_smoke_smallest_persona():
    """esmem-zh 真实题库 + fake embedder：最小 persona（p7）全链冒烟；
    colon 指针只可能 resolved 或 dangling（不会误判 bare_event）。"""

    out = run_ratk(_ratk_args(bench=["benchmarks/esmem-zh.json"],
                               persona=["p7"]))
    assert out["meta"]["items"] == 5
    assert out["meta"]["ingested_turns"] > 0
    for row in out["results"]:
        for pointer, reason in row["unresolved"]:
            assert reason in ("dangling", "bare_event")
            if ":" in pointer and pointer.partition(":")[2].isdigit():
                assert reason == "dangling"


def test_real_companion_conv_level_pointers():
    """companion-zh conv 级指针：全部可解析（conv 集合命中面）。
    night22 扩样后 12 persona / 12 题（c9~c12 各 1 条组合题，conv 级
    双证据指针 resolvable），unresolved 仍为 0。"""

    out = run_ratk(_ratk_args(bench=["benchmarks/companion-zh.json"]))
    assert out["meta"]["items"] == 12
    assert out["overall"]["unresolved_pointers"] == 0
    assert out["overall"]["no_evidence_items"] == 2  # c7/c8 abstention
    rows = {r["id"]: r for r in out["results"]}
    combo = rows["companion::c5::combination::1"]
    assert combo["resolved_pointers"] == 2  # c5_yoga + c5_trip
    assert all(
        ranks is not None and len(ranks) == 2
        for ranks in (combo["engine_ranks"], combo["naive_ranks"])
    )
    # night22 新增 4 条组合题：双 conv 指针全部 resolvable
    new_combo_ids = [
        f"companion::c{p}::combination::1" for p in (9, 10, 11, 12)
    ]
    for combo_id in new_combo_ids:
        row = rows[combo_id]
        assert row["resolved_pointers"] == 2, combo_id
        assert row["unresolved"] == []
        assert row["engine_ranks"] is not None
        abilities = {row["ability"] for row in rows.values()}
    assert abilities == {"noise", "reunion", "combination", "abstention"}
