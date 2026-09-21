"""golden 评测集命中率测量 CLI（night16-eval-cli）。

评测基线三件之一：用 agent/memory/evalset.py 的语料与查询，在指定
记忆库上建评测引擎并测量命中率，JSON 输出。两种模式：
- --embedder fake：TopicEmbedder 离线冒烟（与 pytest 回归门同构，
  不触网）；
- --embedder real：真实语义测量（embedding_* 配置构建 embedder，
  装配链与 main.build_agent 一致：EmbeddingClient → CachedEmbedder →
  bind_embedding_space）——触网，owner 手动执行；night17 算法保真
  轮的真实基线对照组 X 即本模式输出。

fail-loud 约定：--db 不存在报错退出非零（sqlite 建空库掩盖错误）；
目标库已有 turn 拒绝评测（评测语料恰好 12 turn，非新库重跑会产生
重复语料、破坏 TOPIC_NODE 期望映射与确定性）；real 模式缺
embedding_api_key 报错不挂起。

用法示例：
  python tools/memory_eval.py --embedder fake --db data/memory-eval.db
  python tools/memory_eval.py --embedder real          # 触网，owner 手动
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# 直接脚本运行（python tools/memory_eval.py）时补 repo 根到 path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.memory import evalset  # noqa: E402
from agent.memory.embedder import (  # noqa: E402
    CachedEmbedder,
    EmbeddingClient,
    bind_embedding_space,
)
from agent.memory.model import MEMORY_DB_PATH  # noqa: E402
from agent.memory.store import MemoryStore  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="golden 评测集命中率测量（JSON 输出）")
    parser.add_argument("--config", default="config.json",
                        help="Isla 配置路径（real 模式读 embedding_* 键）")
    parser.add_argument("--db", default=MEMORY_DB_PATH,
                        help=f"评测记忆库路径（默认 {MEMORY_DB_PATH}；评测"
                             f"会写入 12 条语料 turn，须为全新空库）")
    parser.add_argument("--embedder", choices=["fake", "real"], default="fake",
                        help="fake=TopicEmbedder 离线冒烟；real=真实语义"
                             "测量（触网，owner 手动执行）")
    parser.add_argument("--limit", type=int, default=evalset.EVAL_LIMIT,
                        help=f"召回窗口（默认 {evalset.EVAL_LIMIT}，与管线一致）")
    return parser


def _build_embedder(args, store: MemoryStore):
    """fake → TopicEmbedder；real → 与 main.build_agent 相同的装配链。"""

    if args.embedder == "fake":
        return evalset.TopicEmbedder()
    from agent.config import Config  # 延迟导入：fake 离线路径不碰配置

    config = Config.load(Path(args.config))
    if not config.embedding_api_key:
        raise ValueError(
            "real 模式需要 config 的 embedding_api_key"
            "（真实语义测量触网，由 owner 手动执行）"
        )
    client = EmbeddingClient(
        base_url=config.embedding_base_url,
        api_key=config.embedding_api_key,
        model=config.embedding_model,
        dimensions=config.embedding_dimensions,
    )
    bind_embedding_space(store, client.identity)
    return CachedEmbedder(client, store, model=config.embedding_model)


def run_eval_cli(args) -> dict:
    """按参数构建评测引擎并测量；JSON 化结果（meta 含 mode/db/时间戳）。"""

    db_path = Path(args.db)
    if not db_path.exists():
        raise FileNotFoundError(
            f"评测记忆库不存在: {args.db}（评测须全新空库，先删除或显式传 --db）"
        )
    store = MemoryStore(db_path)
    try:
        existing = store.turn_count()
        if existing:
            raise ValueError(
                f"目标库已有 {existing} 个 turn，评测须全新空库"
                f"（删除 {args.db} 后重跑或换 --db，避免重复语料破坏期望映射）"
            )
        embedder = _build_embedder(args, store)
        engine = evalset.build_engine(store, embedder=embedder)
        result = evalset.run_eval(engine, limit=args.limit)
        result["meta"] = {
            "mode": args.embedder,
            "db": str(db_path),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        return result
    finally:
        store.close()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        out = run_eval_cli(args)
    except Exception as e:  # noqa: BLE001 —— CLI 边界统一 fail-loud JSON
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))
        return 1
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
