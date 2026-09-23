"""R@k 检索级诊断 CLI（night20-ratk-diagnosis）。

诊断问题：「答案在不在窗口里」——把基准题的证据指针映射到引擎节点，
量 R@1/3/5/8（engine.recall 图扩散 vs naive_topk 纯余弦对照），为
「检索受限（R@8 低）vs 利用受限（R@8 高而基线得分低）」提供归因分
解。协议边界（NOTES/benchmark-assumptions 第 4 节）：本工具是诊断
CLI——不改判分协议、不入基线五行、产物自带 schema 版本号且不覆盖
任何既有资产（--out 已存在须显式 --force）。

node→(conv,idx) 映射规则（ingest 与 tools/bench_qa.ingest_persona
同序同语义：conv 按 (timestamp,id) 排序、场内按 turn idx 升序、
seeker/支持者合并——pending seeker 落库为 user_text、支持者回复为
assistant_text、无配对支持者的 seeker 以「（倾听中）」收尾）：
- 节点的 user_text 覆盖其来源 seeker/supporter turn 的 (conv, idx)；
  assistant_text 覆盖其来源支持者 turn 的 (conv, idx)；「（倾听中）」
  填充不覆盖任何 turn。构造上每个 (conv, idx) 至多被一个节点覆盖
  （ingest 后自证唯一性 = 映射覆盖率断言，冲突 fail-loud）。

证据指针解析规则（解析不了的不入 R@k 分母，逐类计数留痕）：
- "convId:idx"（esmem turn 级指针）→ 覆盖该 (conv, idx) 的唯一节点；
  悬空/跨 persona 不可解析 → 计 dangling；
- "pX_event_N"（esmem 裸事件指针）无 turn 级映射 → 计 bare_event；
- "cN_key"（companion 整场指针）= conv 级证据 → 该 conv 全部节点
  的集合（窗口含集合中任一节点即该指针满足）；
- evidence 为空（abstention 类）属预期 → no_evidence 类，不入分母。

指标：逐指针 rank = 其节点集在排序中的最小位次（miss=None）；
satisfied@k = rank<=k；any@k = ≥1 指针满足；all@k = 全部可解析指针
满足（「信息齐在窗口」）。engine 与 naive 双通道同表。

night22-ratk-preview 升级（schema ratk-v2）：--recall-limit（默认 8=
night20 口径）参数化召回窗口，同时传入 engine.recall 与 naive_topk
（同预算公平对照）；k 网格自动 = [1,3,5,8,12,16,24,40] ∩ ≤limit
（meta.ks 记实际网格）。一次全量运行即得 k≤limit 全曲线（排序一
份、多 k 只是同一排序的前缀截断）。ratk-v1 产物（ratk-n20.json）
原样保留不覆盖。

用法示例：
  python tools/bench_ratk.py --mode fake
  python tools/bench_ratk.py --mode real --timeout 240 --budget-minutes 120
  python tools/bench_ratk.py --mode real --persona p1 --persona p2
  python tools/bench_ratk.py --mode fake --bench benchmarks/esmem-zh.json
  python tools/bench_ratk.py --mode real --recall-limit 40 --out benchmarks/ratk-limit-preview-n22.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.config import Config  # noqa: E402
from agent.memory.embedder import (  # noqa: E402
    CachedEmbedder,
    EmbeddingClient,
    bind_embedding_space,
)
from agent.memory.engine import MemoryEngine  # noqa: E402
from agent.memory.model import MemoryConfig  # noqa: E402
from agent.memory.store import MemoryStore  # noqa: E402
from agent.memory.evalset2 import naive_topk  # noqa: E402
from tools.bench_qa import FakeBenchEmbedder, load_bench  # noqa: E402

SCHEMA_VERSION = "ratk-v2"
KS = (1, 3, 5, 8, 12, 16, 24, 40)
RECALL_LIMIT = 8  # 默认窗口（night20 QA 管线口径）；--recall-limit 可调


def _conv_sort_key(conv: dict) -> tuple:
    return (str(conv.get("timestamp") or ""), str(conv.get("id") or ""))


def ingest_persona_mapped(
    engine: MemoryEngine,
    persona: dict,
    *,
    channel: str = "bench",
) -> tuple[int, dict[int, tuple[tuple[str, int] | None, tuple[str, int] | None]]]:
    """bench_qa.ingest_persona 的同序同语义版本，附 node→(conv,idx) 映射。

    返回（commit 回合数, {node_id: (user_turn, assistant_turn)}）；
    user_turn/assistant_turn 为来源 (conv_id, turn_idx) 或 None。
    映射规则见模块 docstring。"""

    mapping: dict[
        int, tuple[tuple[str, int] | None, tuple[str, int] | None]
    ] = {}
    count = 0

    def _commit(user_text: str, assistant_text: str,
                base: datetime, user_turn, assistant_turn) -> None:
        nonlocal count
        started_at = (base + timedelta(seconds=45 * count)).isoformat()
        engine.commit_turn(channel, user_text, assistant_text,
                           started_at=started_at)
        mapping[count] = (user_turn, assistant_turn)
        count += 1

    for conv in sorted(persona["convs"], key=_conv_sort_key):
        date = str(conv.get("timestamp") or "2024-01-01")
        try:
            base = datetime.fromisoformat(date).replace(
                hour=10, minute=0, second=0, tzinfo=timezone.utc
            )
        except ValueError:
            base = datetime(2024, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
        pending_user: str | None = None
        pending_turn: tuple[str, int] | None = None
        for turn in sorted(conv["turns"], key=lambda t: int(t["idx"])):
            content = str(turn["content"]).strip()
            here = (str(conv["id"]), int(turn["idx"]))
            if turn.get("role") == "seeker" or pending_user is None:
                if pending_user is not None:
                    _commit(pending_user, "（倾听中）", base,
                            pending_turn, None)
                pending_user = content
                pending_turn = here
            else:
                _commit(pending_user, content, base, pending_turn, here)
                pending_user = None
                pending_turn = None
        if pending_user is not None:
            _commit(pending_user, "（倾听中）", base, pending_turn, None)
    return count, mapping


def build_pointer_index(
    mapping: dict[int, tuple[tuple[str, int] | None, tuple[str, int] | None]],
) -> dict[tuple[str, int], int]:
    """(conv, idx) → 唯一覆盖节点；构造上至多一个覆盖者，冲突即
    fail-loud（映射覆盖率断言）。"""

    index: dict[tuple[str, int], int] = {}
    for node_id, (user_turn, assistant_turn) in mapping.items():
        for turn in (user_turn, assistant_turn):
            if turn is None:
                continue
            if turn in index:
                raise RuntimeError(
                    f"映射覆盖率断言失败：{turn} 被节点 "
                    f"{index[turn]} 与 {node_id} 同时覆盖"
                )
            index[turn] = node_id
    return index


def resolve_evidence(
    item: dict,
    pointer_index: dict[tuple[str, int], int],
    conv_nodes: dict[str, set[int]],
) -> tuple[dict[str, frozenset[int]], list[tuple[str, str]]]:
    """证据指针 → {pointer: 节点集} + 不可解析清单 [(pointer, 原因)]。

    解析规则见模块 docstring（turn 级 / conv 级 / dangling /
    bare_event）。"""

    resolved: dict[str, frozenset[int]] = {}
    unresolved: list[tuple[str, str]] = []
    for pointer in item.get("evidence") or []:
        text = str(pointer).strip()
        head, sep, tail = text.partition(":")
        if sep and tail.isdigit():
            turn = (head, int(tail))
            if turn in pointer_index:
                resolved[text] = frozenset({pointer_index[turn]})
            else:
                unresolved.append((text, "dangling"))
        elif text in conv_nodes:
            resolved[text] = frozenset(conv_nodes[text])
        else:
            unresolved.append((text, "bare_event"))
    return resolved, unresolved


def _pointer_rates(
    ranks_list: list[dict[str, int | None]], ks: list[int]
) -> dict[str, float]:
    """any@k / all@k 聚合（分母 = 传入题数；rank=None = miss）。"""

    out: dict[str, float] = {}
    for k in ks:
        any_hit = all_hit = 0
        for ranks in ranks_list:
            values = list(ranks.values())
            ok = [v is not None and v <= k for v in values]
            if any(ok):
                any_hit += 1
            if all(ok):
                all_hit += 1
        n = len(ranks_list)
        out[f"any@{k}"] = round(any_hit / n, 4) if n else 0.0
        out[f"all@{k}"] = round(all_hit / n, 4) if n else 0.0
    return out


def run_ratk(args) -> dict:
    """主流程：逐 persona 独立空库 → 映射 ingest → 逐题 R@k 诊断。"""

    started = time.monotonic()
    recall_limit = int(getattr(args, "recall_limit", RECALL_LIMIT))
    if not 1 <= recall_limit <= 40:
        raise ValueError(
            f"recall_limit 必须在 [1, 40]（对齐 MemoryConfig 域）: {recall_limit}"
        )
    ks = [k for k in KS if k <= recall_limit]
    benches = [load_bench(path) for path in args.bench]
    personas = {
        pid: persona
        for bench in benches
        for pid, persona in bench["personas"].items()
    }
    items = [
        item for bench in benches
        for item in bench["items"]
        if str(item["persona"]) in bench["personas"]
    ]
    if args.persona:
        keep = set(args.persona)
        items = [i for i in items if i["persona"] in keep]
    if args.sample:
        items = items[: args.sample]
    persona_ids = sorted({str(i["persona"]) for i in items})

    embedder = None
    config = None
    if args.mode == "fake":
        embedder = FakeBenchEmbedder()
    else:
        config = Config.load(Path(args.config))
        if not config.embedding_api_key:
            raise ValueError(
                "real 模式需要 config 的 embedding_api_key"
                "（触网受控执行，不进 pytest）"
            )
    deadline = time.monotonic() + args.budget_minutes * 60.0

    workdir = Path(tempfile.mkdtemp(prefix="isla-ratk-"))
    results: list[dict] = []
    ingested_turns = 0
    budget_exhausted = False
    persona_timeout_hit = False

    for pid in persona_ids:
        if time.monotonic() > deadline:
            budget_exhausted = True
            break
        persona_deadline = time.monotonic() + args.timeout
        store = MemoryStore(workdir / f"ratk-{pid}.db")
        if args.mode == "fake":
            engine = MemoryEngine(store, embedder, MemoryConfig())
        else:
            client = EmbeddingClient(
                base_url=config.embedding_base_url,
                api_key=config.embedding_api_key,
                model=config.embedding_model,
                dimensions=config.embedding_dimensions,
            )
            bind_embedding_space(store, client.identity)
            engine = MemoryEngine(
                store,
                CachedEmbedder(client, store, model=config.embedding_model),
                MemoryConfig(),
            )
        try:
            persona = personas[pid]
            count, mapping = ingest_persona_mapped(engine, persona)
            ingested_turns += count
            pointer_index = build_pointer_index(mapping)
            conv_nodes: dict[str, set[int]] = {}
            for node_id, (user_turn, _assistant) in mapping.items():
                if user_turn is not None:
                    conv_nodes.setdefault(user_turn[0], set()).add(node_id)
            for item in items:
                if str(item["persona"]) != pid:
                    continue
                if time.monotonic() > deadline:
                    budget_exhausted = True
                    break
                if time.monotonic() > persona_deadline:
                    persona_timeout_hit = True
                    break
                resolved, unresolved = resolve_evidence(
                    item, pointer_index, conv_nodes
                )
                row = {
                    "id": item["id"],
                    "ability": item["ability"],
                    "question": item["question"],
                    "evidence": [str(p) for p in item.get("evidence") or []],
                    "resolved_pointers": len(resolved),
                    "unresolved": unresolved,
                    "evidence_nodes": sorted(
                        node for s in resolved.values() for node in s
                    ),
                    "engine_ranks": None,
                    "naive_ranks": None,
                }
                if resolved:
                    engine_order = [
                        h.node_id
                        for h in engine.recall(item["question"],
                                               limit=recall_limit)
                    ]
                    naive_order = [
                        node for node, _ in naive_topk(
                            engine, item["question"], recall_limit
                        )
                    ]

                    def ranks_of(order, sets=resolved):
                        return {
                            pointer: min(
                                (order.index(n) + 1 for n in nodes
                                 if n in order),
                                default=None,
                            )
                            for pointer, nodes in sets.items()
                        }

                    row["engine_ranks"] = ranks_of(engine_order)
                    row["naive_ranks"] = ranks_of(naive_order)
                results.append(row)
        finally:
            store.close()

    # ── 聚合：overall + 分能力（engine / naive 双通道）───────────
    def aggregate(selector) -> dict:
        rows = [r for r in results if selector(r) and r["resolved_pointers"]]
        return {
            "resolvable_items": len(rows),
            "engine": _pointer_rates([r["engine_ranks"] for r in rows], ks),
            "naive": _pointer_rates([r["naive_ranks"] for r in rows], ks),
        }

    abilities: dict[str, dict] = {}
    for ability in sorted({r["ability"] for r in results}):
        rows = [r for r in results if r["ability"] == ability]
        abilities[ability] = {
            "items": len(rows),
            "no_evidence_items": sum(1 for r in rows if not r["evidence"]),
            "unresolved_pointers": sum(len(r["unresolved"]) for r in rows),
            **aggregate(lambda r, a=ability: r["ability"] == a),
        }
    overall = aggregate(lambda r: True)
    overall.update({
        "items": len(results),
        "no_evidence_items": sum(1 for r in results if not r["evidence"]),
        "unresolved_pointers": sum(len(r["unresolved"]) for r in results),
    })

    usage = None
    if args.mode == "real":
        # 成本口径：embedding 走 CachedEmbedder（缓存按库、逐 persona
        # 独立库，库随跑随建）——网络 embed 文本 ≈ 2×ingested + items
        usage = {
            "networked_texts_estimate": 2 * ingested_turns + len(results),
            "note": "embedding-only 运行无 LLM tokens；成本以请求数与耗时计",
        }
    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "mode": args.mode,
            "bench": [str(p) for p in args.bench],
            "fingerprints": [b["source_fingerprint"] for b in benches],
            "bench_schemas": [b["schema_version"] for b in benches],
            "personas": len(persona_ids),
            "items": len(results),
            "ingested_turns": ingested_turns,
            "recall_limit": recall_limit,
            "ks": ks,
            "timeout_seconds": args.timeout,
            "budget_minutes": args.budget_minutes,
            "budget_exhausted": budget_exhausted,
            "persona_timeout_hit": persona_timeout_hit,
            "workdir": str(workdir),
            "elapsed_seconds": round(time.monotonic() - started, 1),
            "usage": usage,
        },
        "overall": overall,
        "abilities": abilities,
        "results": results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="R@k 检索级诊断（证据指针 → R@1/3/5/8；诊断 CLI，"
                    "不入基线五行，协议边界见 NOTES/benchmark-assumptions §4）")
    parser.add_argument(
        "--bench", action="append", default=None,
        help="题库路径（可重复；默认 esmem-zh + companion-zh 全量；"
             "companion 证据为 conv 级指针）")
    parser.add_argument("--mode", choices=["fake", "real"], default="fake",
                        help="fake=离线管线冒烟；real=触网受控执行")
    parser.add_argument("--config", default="config.json",
                        help="Isla 配置路径（real 模式；不打印内容）")
    parser.add_argument("--persona", action="append", default=None,
                        help="只跑指定 persona（可重复；分批跑用）")
    parser.add_argument("--sample", type=int, default=0,
                        help="只跑前 N 题（0=全量；确定性截断）")
    parser.add_argument("--recall-limit", type=int, default=RECALL_LIMIT,
                        help="召回窗口（night22 参数化；默认 8=night20 "
                             "口径；k 网格自动 = [1,3,5,8,12,16,24,40] "
                             "∩ ≤limit）")
    parser.add_argument("--timeout", type=float, default=240.0,
                        help="单 persona ingest+召回阶段超时秒数（护栏）")
    parser.add_argument("--budget-minutes", type=float, default=120.0,
                        help="总预算分钟数（护栏，超时即停并出部分结果）")
    parser.add_argument("--out", default="benchmarks/ratk-n22.json",
                        help="产物路径（已存在须 --force，不覆盖既有资产；"
                             "默认 n22 命名，ratk-n20 等旧资产零风险）")
    parser.add_argument("--force", action="store_true",
                        help="允许覆盖 --out 路径")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.bench:
        args.bench = ["benchmarks/esmem-zh.json",
                      "benchmarks/companion-zh.json"]
    out_path = Path(args.out)
    if out_path.exists() and not args.force:
        print(json.dumps({
            "ok": False,
            "error": f"产物已存在（不覆盖既有资产）：{out_path}"
                     "（确认覆盖请加 --force）",
        }, ensure_ascii=False))
        return 1
    try:
        out = run_ratk(args)
    except Exception as exc:  # noqa: BLE001 —— CLI 边界统一 fail-loud JSON
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    out_path.write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
