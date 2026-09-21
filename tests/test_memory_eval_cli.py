"""night16-eval-cli：memory_eval CLI 与 memory_audit hitrate 离线测试。

全部离线：fake 模式（TopicEmbedder）端到端 + fail-loud 路径 + hitrate
纯 SQL。real 模式只测无 api_key 的报错路径（触网测量归 owner 手动，
不进 pytest——全离线纪律）。
"""
from __future__ import annotations

import json
from pathlib import Path

from agent.memory import evalset
from agent.memory.store import MemoryStore
from tools import memory_audit, memory_eval


def _fresh_db(path: Path) -> Path:
    """构造存在且为空的评测库（MemoryStore 建表后立即关闭）。"""
    MemoryStore(path).close()
    return path


def _last_json(capsys) -> dict:
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


# ── memory_eval CLI ──────────────────────────────────────────────


def test_fake_mode_end_to_end(tmp_path, capsys):
    """fake 模式端到端：建库 → 评测 → JSON 指标与 meta 结构。"""
    db = _fresh_db(tmp_path / "eval.db")

    rc = memory_eval.main(["--db", str(db), "--embedder", "fake"])

    assert rc == 0
    out = _last_json(capsys)
    assert out["hit_at_1"] == 1.0
    assert out["hit_at_3"] == 1.0
    assert out["mean_rank"] <= 2.0
    assert out["queries"] == 14 and out["turns"] == 12 and out["limit"] == 8
    assert len(out["per_query"]) == 14
    assert out["meta"]["mode"] == "fake"
    assert out["meta"]["db"] == str(db)
    assert out["meta"]["timestamp"]  # ISO 时间戳存在


def test_fake_mode_deterministic_rerun(tmp_path, capsys):
    """同参数重跑（各全新库）输出指标一致（确定性）。"""
    out1 = out2 = None
    for name, sink in (("a.db", lambda: out1), ("b.db", lambda: out2)):
        rc = memory_eval.main([
            "--db", str(_fresh_db(tmp_path / name)), "--embedder", "fake",
        ])
        assert rc == 0
        if name == "a.db":
            out1 = _last_json(capsys)
        else:
            out2 = _last_json(capsys)
    out1.pop("meta"), out2.pop("meta")  # meta 含时间戳，不比对
    assert out1 == out2


def test_missing_db_fail_loud(tmp_path, capsys):
    """--db 不存在：报错退出非零，不静默建库。"""
    missing = tmp_path / "nope.db"

    rc = memory_eval.main(["--db", str(missing), "--embedder", "fake"])

    assert rc == 1
    out = _last_json(capsys)
    assert out["ok"] is False and "不存在" in out["error"]
    assert not missing.exists()  # 未被静默创建


def test_nonempty_db_fail_loud(tmp_path, capsys):
    """目标库已有 turn：拒绝评测（重复语料会破坏期望映射）。"""
    db = tmp_path / "used.db"
    store = MemoryStore(db)
    evalset.build_engine(store)
    store.close()

    rc = memory_eval.main(["--db", str(db), "--embedder", "fake"])

    assert rc == 1
    out = _last_json(capsys)
    assert out["ok"] is False and "turn" in out["error"]


def test_real_mode_without_api_key_fail_loud(tmp_path, capsys):
    """real 模式缺 embedding_api_key：报错不挂起（不触网）。"""
    config_path = tmp_path / "config.json"
    config_path.write_text(
        '{"provider": "qwen", "model": "m", "api_key": "k"}',
        encoding="utf-8",
    )
    db = _fresh_db(tmp_path / "eval.db")

    rc = memory_eval.main([
        "--db", str(db), "--embedder", "real", "--config", str(config_path),
    ])

    assert rc == 1
    out = _last_json(capsys)
    assert out["ok"] is False and "embedding_api_key" in out["error"]


# ── memory_audit hitrate ─────────────────────────────────────────


def test_hitrate_conversion_rate(tmp_path, capsys):
    """构造 recall/cited 事件：总量、去重节点、转化率、零引用节点。"""
    db = tmp_path / "usage.db"
    store = MemoryStore(db)
    # recall 节点 1/2/3，cited 节点 1/2（节点 2 引用两次不虚增）
    for node in (1, 2, 3):
        store.record_usage("recall", node, channel="qqbot", turn_id=f"t{node}")
    store.record_usage("cited", 1, channel="qqbot", turn_id="t1")
    store.record_usage("cited", 2, channel="qqbot", turn_id="t2")
    store.record_usage("cited", 2, channel="qqbot", turn_id="t2")
    store.close()

    rc = memory_audit.main(["--db", str(db), "hitrate", "--limit", "10"])

    assert rc == 0
    out = _last_json(capsys)
    assert out["ok"] is True and out["command"] == "hitrate"
    assert out["recall_events"] == 3 and out["cited_events"] == 3
    assert out["recall_nodes"] == 3 and out["cited_nodes"] == 2
    assert abs(out["conversion_rate"] - 2 / 3) < 1e-9
    assert out["zero_cited_nodes"] == 1  # 节点 3 被召回未被引用
    assert len(out["recent"]) == 6


def test_hitrate_empty_events_null_rate(tmp_path, capsys):
    """空 usage 表：转化率为 null（非 0，区分"无数据"与"全零"）。"""
    db = _fresh_db(tmp_path / "empty.db")

    rc = memory_audit.main(["--db", str(db), "hitrate"])

    assert rc == 0
    out = _last_json(capsys)
    assert out["recall_events"] == 0 and out["cited_events"] == 0
    assert out["conversion_rate"] is None
    assert out["zero_cited_nodes"] == 0


def test_hitrate_missing_db_fail_loud(tmp_path, capsys):
    """hitrate 于不存在的库：报错退出非零。"""
    rc = memory_audit.main(["--db", str(tmp_path / "nope.db"), "hitrate"])
    assert rc == 1
    out = _last_json(capsys)
    assert out["ok"] is False and "不存在" in out["error"]
