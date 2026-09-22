"""基线矩阵 CLI（night18-baselines）：五行记忆策略 × 中文基准 → 基线 Z。

五行策略（PLAN-night18 第 2⑤；统一作答模型/统一裁判/统一预算口径，
token 成本同列）：
- no_mem      ：不给任何记忆（裸答）；
- truncated   ：最近 N 个回合（尾部截断，N=TRUNCATED_TURNS）；
- naive_rag   ：同 embedding 纯 top-k 余弦（不经图扩散，调优层对照方
  的基准层镜像）；
- full_hist   ：全部历史拼入，超长尾部截断并保留成本记录；
- isla        ：现行引擎（T1 后召回 + context_block）。
静态图对照（扩散冻结权重）在调优层做，不占基准层五行。Mem0 独立
venv harness 为 stretch 可选（不进本 CLI，不进 requirements）。

独立 bench 库（每策略每 persona 新库，绝不触线上 data/memory.db）；
fake 模式离线走通五行管线（pytest）；real 模式触网受控执行（超时+
预算护栏）。产出 benchmarks/baseline-z.json（schema baseline-z-v1）。

用法示例：
  python tools/bench_baselines.py --mode fake --bench benchmarks/companion-zh.json
  python tools/bench_baselines.py --mode real --timeout 120 --budget-minutes 180
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import bench_qa  # noqa: E402

SCHEMA_VERSION = "baseline-z-v1"
STRATEGY_IDS = ("no_mem", "truncated", "naive_rag", "full_hist", "isla")
TRUNCATED_TURNS = 8          # truncated 策略的最近回合数
NAIVE_RAG_K = bench_qa.RECALL_LIMIT
HIST_MAX_CHARS = 12_000      # full_hist 尾部截断（与 INJECT_MAX_CHARS 同款口径）


def _store_turn_lines(engine, count: int | None = None) -> list[str]:
    """已提交 turns → 对话行（时间正序；count=None 全部）。"""

    turns = sorted(engine.store.load_turns(), key=lambda t: t.node_id)
    if count is not None:
        turns = turns[-count:]
    lines = []
    for turn in turns:
        if turn.user_text:
            lines.append(f"user: {turn.user_text}")
        if turn.assistant_text:
            lines.append(f"assistant: {turn.assistant_text}")
    return lines


def _tail_truncate(lines: list[str], max_chars: int) -> str:
    """尾部保留（最近优先）的截断；发生截断时打头标注。"""

    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text
    kept = text[-max_chars:]
    return f"（历史过长，仅保留最近约 {max_chars} 字）\n{kept}"


# ── 五行策略选择器（engine 的 embedder 为共享语义空间）──────────


def context_no_mem(engine, question: str) -> str:
    return ""


def context_truncated(engine, question: str) -> str:
    return "\n".join(_store_turn_lines(engine, count=TRUNCATED_TURNS))


def context_naive_rag(engine, question: str) -> str:
    """同 embedding 纯 top-k 余弦（与调优层 naive_topk 同源打分）。"""

    from agent.memory.engine import _dot

    query = engine.embedder.embed(question)
    scored = []
    for turn in engine.store.load_turns():
        values = [
            _dot(query, vector)
            for vector in (turn.user_dense, turn.assistant_dense)
            if vector is not None
        ]
        value = max(values) if values else 0.0
        if value > 0.0:
            scored.append((value, turn))
    scored.sort(key=lambda pair: (-pair[0], pair[1].node_id))
    lines = []
    for _score, turn in scored[:NAIVE_RAG_K]:
        if turn.user_text:
            lines.append(f"user: {turn.user_text}")
        if turn.assistant_text:
            lines.append(f"assistant: {turn.assistant_text}")
    return "\n".join(lines)


def context_full_hist(engine, question: str) -> str:
    return _tail_truncate(_store_turn_lines(engine), HIST_MAX_CHARS)


def context_isla(engine, question: str) -> str:
    hits = engine.recall(question, limit=bench_qa.RECALL_LIMIT)
    return engine.context_block(hits)


STRATEGIES = {
    "no_mem": context_no_mem,
    "truncated": context_truncated,
    "naive_rag": context_naive_rag,
    "full_hist": context_full_hist,
    "isla": context_isla,
}


# ── 产出校验（baseline-z-v1）─────────────────────────────────────


def validate_baseline_output(raw: dict) -> None:
    """校验 baseline-z 形状：五行齐备、逐行有分数与成本、指纹在案。"""

    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"不支持的 schema 版本: {raw.get('schema_version')!r}")
    strategies = raw.get("strategies")
    if not isinstance(strategies, dict) or set(strategies) != set(STRATEGY_IDS):
        raise ValueError(f"五行不齐备: {sorted(strategies)}")
    for sid, agg in strategies.items():
        if "abilities" not in agg or "overall" not in agg:
            raise ValueError(f"策略 {sid} 聚合缺 abilities/overall")
    rows = raw.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows 为空")
    for row in rows:
        if row.get("strategy") not in STRATEGY_IDS:
            raise ValueError(f"非法策略行: {row.get('strategy')!r}")
        if "score" not in row or "context_chars" not in row:
            raise ValueError(f"行 {row.get('id')} 缺 score/context_chars")
    meta = raw.get("meta") or {}
    if not meta.get("fingerprints"):
        raise ValueError("缺题库指纹（meta.fingerprints）")


# ── 主流程 ───────────────────────────────────────────────────────


def run_baselines(args) -> dict:
    """五行 × 题库全集：每策略每 persona 独立空库 → 选择器 → 作答/裁判。"""

    started = time.monotonic()
    benches = [bench_qa.load_bench(path) for path in args.bench]
    items_all = [item for bench in benches for item in bench["items"]]
    if args.persona:
        items_all = [
            item for item in items_all if item["persona"] in set(args.persona)
        ]
    if args.limit:
        items_all = items_all[:args.limit]
    personas = {
        pid: persona
        for bench in benches
        for pid, persona in bench["personas"].items()
    }
    persona_ids = sorted({item["persona"] for item in items_all})

    if args.mode == "fake":
        provider = bench_qa.FakeBenchProvider()
        answer_model = args.model or "fake-model"
    else:
        from agent.config import Config
        from agent.provider import LLMProvider

        config = Config.load(Path(args.config))
        if not config.api_key or not config.embedding_api_key:
            raise ValueError(
                "real 模式需要 config 的 api_key 与 embedding_api_key"
                "（触网受控执行，不进 pytest）"
            )
        provider = LLMProvider(api_key=config.api_key, base_url=config.base_url)
        answer_model = args.model or config.model
    deadline = time.monotonic() + args.budget_minutes * 60.0

    workdir = Path(tempfile.mkdtemp(prefix="isla-baseline-"))
    rows: list[dict] = []
    ingested_turns = 0

    async def _flow():
        nonlocal ingested_turns
        out_rows: list[dict] = []
        for pid in persona_ids:
            for strategy in STRATEGY_IDS:
                store = bench_qa.MemoryStore(
                    Path(workdir) / f"bench-{pid}-{strategy}.db"
                )
                engine = _build_engine(args, store)
                ingested_turns += bench_qa.ingest_persona(
                    engine, personas[pid]
                )
                try:
                    for item in items_all:
                        if item["persona"] != pid:
                            continue
                        context = STRATEGIES[strategy](engine, item["question"])
                        row = await bench_qa.answer_with_context(
                            item, context, provider, answer_model,
                            args, deadline,
                        )
                        row["strategy"] = strategy
                        row["score"] = row["judge"]["score"]
                        out_rows.append(row)
                finally:
                    store.close()
        return out_rows

    rows = asyncio.run(_flow())

    # 聚合：五行 × 能力 + 总分 + 成本
    aggregate: dict[str, dict] = {}
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0,
                   "total_tokens": 0}
    for row in rows:
        for part in ("answer_usage", "judge_usage"):
            usage = row.pop(part) or {}
            for key in usage_total:
                usage_total[key] += int(usage.get(key) or 0)
        sid = row["strategy"]
        bucket = aggregate.setdefault(sid, {})
        bucket.setdefault(row["ability"], []).append(row["score"])
    strategies_out = {}
    for sid in STRATEGY_IDS:
        bucket = aggregate.get(sid, {})
        scores = [s for per in bucket.values() for s in per]
        strategies_out[sid] = {
            "abilities": {
                ability: sum(per) / len(per)
                for ability, per in sorted(bucket.items())
            },
            "overall": sum(scores) / len(scores) if scores else 0.0,
        }
    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "mode": args.mode,
            "model": answer_model,
            "judge_prompt_version": bench_qa.JUDGE_PROMPT_VERSION,
            "answer_system_version": "bench-qa-answer-v1",
            "truncated_turns": TRUNCATED_TURNS,
            "naive_rag_k": NAIVE_RAG_K,
            "hist_max_chars": HIST_MAX_CHARS,
            "recall_limit": bench_qa.RECALL_LIMIT,
            "bench_schemas": [bench["schema_version"] for bench in benches],
            "fingerprints": [bench["source_fingerprint"] for bench in benches],
            "personas": len(persona_ids),
            "items_per_strategy": len(rows) // len(STRATEGY_IDS)
            if rows else 0,
            "ingested_turns": ingested_turns,
            "workdir": str(workdir),
            "elapsed_seconds": round(time.monotonic() - started, 1),
            "usage": usage_total,
        },
        "strategies": strategies_out,
        "rows": rows,
    }


def _build_engine(args, store):
    """fake/real 两种模式下的引擎构造（ingest 由调用方执行）。"""

    from agent.memory.engine import MemoryEngine
    from agent.memory.model import MemoryConfig

    if args.mode == "fake":
        return MemoryEngine(store, bench_qa.FakeBenchEmbedder(), MemoryConfig())
    from agent.config import Config
    from agent.memory.embedder import (
        CachedEmbedder, EmbeddingClient, bind_embedding_space,
    )

    config = Config.load(Path(args.config))
    client = EmbeddingClient(
        base_url=config.embedding_base_url,
        api_key=config.embedding_api_key,
        model=config.embedding_model,
        dimensions=config.embedding_dimensions,
    )
    bind_embedding_space(store, client.identity)
    return MemoryEngine(
        store,
        CachedEmbedder(client, store, model=config.embedding_model),
        MemoryConfig(),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="基线矩阵：五行记忆策略 × 中文基准 → 基线 Z（JSON）")
    parser.add_argument(
        "--bench", action="append", default=None,
        help="题库路径（可重复；默认 esmem-zh + companion-zh）")
    parser.add_argument("--mode", choices=["fake", "real"], default="fake",
                        help="fake=离线冒烟；real=触网受控执行")
    parser.add_argument("--model", default="",
                        help="作答与裁判模型（默认取 config.model；冻结协议记 NOTES）")
    parser.add_argument("--config", default="config.json",
                        help="Isla 配置路径（real 模式；不打印内容）")
    parser.add_argument("--out", default="benchmarks/baseline-z.json",
                        help="产出路径（baseline-z-v1）")
    parser.add_argument("--limit", type=int, default=0,
                        help="只跑前 N 题 × 五策略（试跑；0=全量）")
    parser.add_argument("--persona", action="append", default=None,
                        help="只跑指定 persona（可重复；大语料分批跑用）")
    parser.add_argument("--timeout", type=float, default=120.0,
                        help="单次 LLM 请求超时秒数（护栏）")
    parser.add_argument("--budget-minutes", type=float, default=300.0,
                        help="总预算分钟数（护栏，默认 300）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.bench:
        args.bench = ["benchmarks/esmem-zh.json", "benchmarks/companion-zh.json"]
    try:
        out = run_baselines(args)
        out["meta"]["out"] = args.out
        validate_baseline_output(out)
    except Exception as exc:  # noqa: BLE001 —— CLI 边界统一 fail-loud JSON
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
