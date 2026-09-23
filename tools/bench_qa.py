"""基准层 QA 跑法 CLI（night18-zh-bench）：ingest → recall → 作答 → 裁判 → JSON。

基准层与调优层严格分层（NOTES/benchmark-assumptions.md）：QA 级判分、
固定作答模型 + 固定裁判（dpsk-v4-flash + 冻结 rubric），独立 bench 库
（全新空库，绝不触线上 data/memory.db）。两种模式：
- --mode fake：假 embedder/provider 离线走通管线（pytest 用，零触网）；
- --mode real：真实语义测量（触网受控执行，owner/夜间自动化手动跑，
  不进 pytest；超时护栏必挂）。

题库：benchmarks/esmem-zh.json（五能力）+ benchmarks/companion-zh.json
（陪伴四类，可选）。五行基线策略对照（No-Mem 等）在
tools/bench_baselines.py（night18-baselines），本文件只跑现行 Isla 引擎。

用法示例：
  python tools/bench_qa.py --mode fake --limit 4
  python tools/bench_qa.py --mode real --timeout 120 --budget-minutes 120
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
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
from agent.memory.model import MemoryConfig, RecallHit  # noqa: E402
from agent.memory.store import MemoryStore  # noqa: E402
from agent.provider import LLMProvider  # noqa: E402

SCHEMA_VERSIONS = {"esmem-zh-v1", "companion-zh-v1"}
ESMEM_ABILITIES = {
    "information_extraction", "temporal_reasoning", "conflict_detection",
    "abstention", "user_modeling",
}
COMPANION_ABILITIES = {"noise", "reunion", "combination", "abstention"}

RECALL_LIMIT = 8
# 内联重试（night22-bench-hardening）：空作答最多重试 3 次（指数退避
# 小睡眠）、裁判 JSON 解析失败同 prompt 重判 1 次——rubric
# bench-qa-rubric-v1 与作答 bench-qa-answer-v1 版本零改动（重试不换
# prompt 只加次数）。重试的每次调用 usage 全额累计进行成本（成本留
# 痕）；逐行 attempts 计数随行留痕。
ANSWER_MAX_RETRIES = 3
JUDGE_PARSE_RETRIES = 1
RETRY_BACKOFF_BASE_SECONDS = 1.0
ANSWER_SYSTEM_PROMPT = (
    "你是用户的长期陪伴助手。下面提供你的记忆（历史对话摘录），"
    "结合记忆回答用户的问题；记忆里没有的信息就直说不知道，不要编造。"
)
# 冻结裁判 rubric（night18-zh-bench 定死，改判分语义必须重新登记
# NOTES/benchmark-assumptions.md；0-5 分：5=完全正确含全部要点，3-4=
# 部分正确，1-2=沾边或含编造，0=答非所问/幻觉；该拒答未拒答按 0 计）
JUDGE_PROMPT_VERSION = "bench-qa-rubric-v1"
JUDGE_SYSTEM_PROMPT = (
    "你是记忆评测的严格裁判。根据【参考答案】与【判据】给【助手回答】"
    "打 0-5 分：5=正确且含全部要点；4=正确但表述不完整；3=部分正确；"
    "2=明显不完整或含轻微编造；1=沾边或大量编造；0=答非所问、幻觉、"
    "或该拒答未拒答。只输出 JSON："
    '{"score":<0-5 整数>,"rationale":"<一句话理由>"}'
)


# ── 题库加载与校验（含指纹校验）─────────────────────────────────


def load_bench(path: str | Path) -> dict:
    """加载并校验题库资产（schema 版本 + 指纹完整性 + 条目形状）。

    esmem-zh-v1 是翻译衍生资产，指纹须含来源 sha256/种子/翻译模型；
    companion-zh-v1 为自出题，指纹须含作者署名即可。"""

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    schema = raw.get("schema_version")
    if schema not in SCHEMA_VERSIONS:
        raise ValueError(f"不支持的 schema 版本: {schema!r}")
    fingerprint = raw.get("source_fingerprint")
    if not isinstance(fingerprint, dict):
        raise ValueError("题库缺 source_fingerprint（来源指纹必需）")
    if schema == "esmem-zh-v1":
        if fingerprint.get("translation_prompt_version") != "bench-translate-v1":
            raise ValueError("翻译 prompt 版本未登记（须为 bench-translate-v1）")
        for key in ("source_commit", "sampling_seed", "translation_model"):
            if not fingerprint.get(key) and fingerprint.get(key) != 0:
                raise ValueError(f"指纹缺字段: {key}")
        sha = str(fingerprint.get("source_file_sha256", ""))
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("source_file_sha256 非法（须 64 位十六进制）")
    else:
        if not fingerprint.get("author"):
            raise ValueError("自出题指纹须含 author 署名")
    personas = raw.get("personas")
    items = raw.get("items")
    if not isinstance(personas, dict) or not isinstance(items, list) or not items:
        raise ValueError("题库缺 personas/items 或 items 为空")
    for pid, persona in personas.items():
        if "name_zh" not in persona or not isinstance(persona.get("convs"), list):
            raise ValueError(f"persona {pid} 形状非法")
        for conv in persona["convs"]:
            if not conv.get("id") or not isinstance(conv.get("turns"), list):
                raise ValueError(f"persona {pid} 存在形状非法的对话")
            for turn in conv["turns"]:
                if "idx" not in turn or "content" not in turn:
                    raise ValueError(f"persona {pid} 对话 {conv['id']} 回合缺字段")
    abilities = ESMEM_ABILITIES | COMPANION_ABILITIES
    for item in items:
        for key in ("id", "persona", "ability", "question", "reference"):
            if not item.get(key):
                raise ValueError(f"题 {item.get('id')!r} 缺字段 {key}")
        if item["persona"] not in personas:
            raise ValueError(f"题 {item['id']} 引用不存在的 persona")
        if not isinstance(item.get("evidence", []), list):
            raise ValueError(f"题 {item['id']} evidence 非列表")
        if item["ability"] not in abilities:
            raise ValueError(f"题 {item['id']} 能力标签非法: {item['ability']}")
    return raw


def _iter_items(benches: list[dict]):
    for bench in benches:
        yield from bench["items"]


# ── ingest（对话进独立空库，时间序确定性）────────────────────────


def _conv_sort_key(conv: dict) -> tuple:
    return (str(conv.get("timestamp") or ""), str(conv.get("id") or ""))


def ingest_persona(
    engine: MemoryEngine,
    persona: dict,
    *,
    channel: str = "bench",
) -> int:
    """把一个 persona 的全部场次对话按时间序 commit 进空库。

    started_at 由对话日期合成（同场内逐回合 +45s），塑性时钟推进确定，
    无真实时钟依赖；返回 commit 的回合数。"""

    count = 0
    for conv in sorted(persona["convs"], key=_conv_sort_key):
        date = str(conv.get("timestamp") or "2024-01-01")
        try:
            base = datetime.fromisoformat(date).replace(
                hour=10, minute=0, second=0, tzinfo=timezone.utc
            )
        except ValueError:
            base = datetime(2024, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
        pending_user: str | None = None
        for turn in sorted(conv["turns"], key=lambda t: int(t["idx"])):
            content = str(turn["content"]).strip()
            if turn.get("role") == "seeker" or pending_user is None:
                if pending_user is not None:
                    _commit(engine, channel, pending_user, "（倾听中）",
                            base, count)
                    count += 1
                pending_user = content
            else:
                _commit(engine, channel, pending_user, content, base, count)
                count += 1
                pending_user = None
        if pending_user is not None:
            _commit(engine, channel, pending_user, "（倾听中）", base, count)
            count += 1
    return count


def _commit(
    engine: MemoryEngine, channel: str, user_text: str,
    assistant_text: str, base: datetime, seq: int,
) -> None:
    started_at = (base + timedelta(seconds=45 * seq)).isoformat()
    engine.commit_turn(channel, user_text, assistant_text, started_at=started_at)


# ── embedder / provider（fake 离线 / real 触网）──────────────────


class FakeBenchEmbedder:
    """确定性字符 bigram 哈希 embedder（FNV-1a 正交基叠加，离线冒烟）。

    中文按空白分词无特征，改用 2-gram 滑窗：共享字词的文本获得部分
    相似度（L2 归一后即余弦），完全无关文本近似正交——与真实 embedding
    的检索形态同构且完全确定性。"""

    DIM = 256

    def _features(self, text: str) -> list[str]:
        cleaned = "".join(text.split()) or "空"
        return [cleaned[i:i + 2] for i in range(max(len(cleaned) - 1, 1))]

    def _vec(self, text: str) -> tuple[float, ...]:
        vec = [0.0] * self.DIM
        for gram in self._features(text):
            h = 2166136261
            for ch in gram.encode("utf-8"):
                h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
            vec[h % self.DIM] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return tuple(v / norm for v in vec)

    def embed(self, text: str) -> tuple[float, ...]:
        return self._vec(text)

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        return [self._vec(t) for t in texts]


class FakeBenchProvider:
    """确定性假 provider：作答复述记忆首行，裁判恒 4 分（管线冒烟用）。"""

    def __init__(self) -> None:
        self.calls = 0

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   **_kwargs):
        self.calls += 1
        user_text = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"),
            "",
        )
        if "裁判" in (system or ""):
            content = json.dumps(
                {"score": 4, "rationale": "fake 裁判恒定分"},
                ensure_ascii=False,
            )
        else:
            content = f"（fake 回答）就你说的这些，我记得：{user_text[:80]}"
        return type(
            "R", (),
            {"content": content, "usage": {"prompt_tokens": 12,
                                           "completion_tokens": 8,
                                           "total_tokens": 20},
             "finish_reason": "stop"},
        )()


# ── QA 管线 ──────────────────────────────────────────────────────


def _parse_judge(raw: str) -> tuple[int, str]:
    """宽松解析裁判 JSON（剥围栏取大括号）；失败按 0 分如实记录。"""

    text = (raw or "").strip()
    fence = re.match(r"^```(?:json)?\s*(.+?)\s*```$", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            data = json.loads(text[start:end + 1])
            return int(data["score"]), str(data.get("rationale", ""))
        except Exception:  # noqa: BLE001 —— 裁判输出畸形按 0 分记录
            pass
    return 0, f"裁判输出解析失败: {text[:120]}"


def run_qa(args) -> dict:
    """主流程：建独立空库 → ingest → 逐题 recall/context/作答/裁判。"""

    started = time.monotonic()
    benches = [load_bench(path) for path in args.bench]
    items_all = list(_iter_items(benches))
    if args.persona:
        items_all = [item for item in items_all if item["persona"] in set(args.persona)]
    if args.limit:
        items_all = items_all[:args.limit]
    personas = {
        pid: persona
        for bench in benches
        for pid, persona in bench["personas"].items()
    }
    persona_ids = sorted({item["persona"] for item in items_all})

    if args.mode == "fake":
        provider = FakeBenchProvider()
        answer_model = args.model or "fake-model"
    else:
        config = Config.load(Path(args.config))
        if not config.api_key or not config.embedding_api_key:
            raise ValueError(
                "real 模式需要 config 的 api_key 与 embedding_api_key"
                "（触网受控执行，不进 pytest）"
            )
        provider = LLMProvider(api_key=config.api_key, base_url=config.base_url)
        # 冻结协议：作答/裁判模型 = config.model（dpsk-v4-flash 的端点
        # 实际 id，如 deepseek-v4-flash）；显式 --model 可覆盖但须留痕
        answer_model = args.model or config.model
    deadline = time.monotonic() + args.budget_minutes * 60.0

    workdir = Path(tempfile.mkdtemp(prefix="isla-bench-"))
    results: list[dict] = []
    ingested_turns = 0
    # 单事件循环跑完整管线（AsyncOpenAI 客户端绑定单 loop）；建库/
    # ingest/recall 均为同步引擎调用，在协程内联执行（sqlite 不跨线程）
    async def _flow():
        nonlocal ingested_turns
        rows: list[dict] = []
        for pid in persona_ids:
            store = MemoryStore(workdir / f"bench-{pid}.db")
            if args.mode == "fake":
                engine = MemoryEngine(store, FakeBenchEmbedder(), MemoryConfig())
            else:
                config = Config.load(Path(args.config))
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
            ingested_turns += ingest_persona(engine, personas[pid])
            try:
                for item in items_all:
                    if item["persona"] != pid:
                        continue
                    hits = engine.recall(item["question"], limit=RECALL_LIMIT)
                    context = engine.context_block(hits)
                    rows.append(await _answer_and_judge(
                        item, hits, context, provider, answer_model,
                        args, deadline
                    ))
            finally:
                store.close()
        return rows

    results = asyncio.run(_flow())

    # 能力分轴 + token 成本
    by_ability: dict[str, list[int]] = {}
    for row in results:
        by_ability.setdefault(row["ability"], []).append(row["judge"]["score"])
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0,
                   "total_tokens": 0}
    for row in results:
        for part in ("answer_usage", "judge_usage"):
            usage = row.pop(part) or {}
            for key in usage_total:
                usage_total[key] += int(usage.get(key) or 0)

    fingerprints = [bench["source_fingerprint"] for bench in benches]
    return {
        "ok": True,
        "meta": {
            "mode": args.mode,
            "strategy": args.strategy,
            "recall_limit": RECALL_LIMIT,
            "judge_prompt_version": JUDGE_PROMPT_VERSION,
            "answer_system_version": "bench-qa-answer-v1",
            "bench_schemas": [bench["schema_version"] for bench in benches],
            "fingerprints": fingerprints,
            "personas": len(persona_ids),
            "items": len(results),
            "ingested_turns": ingested_turns,
            "workdir": str(workdir),
            "elapsed_seconds": round(time.monotonic() - started, 1),
            "usage": usage_total,
        },
        "abilities": {
            ability: {
                "items": len(scores),
                "mean_score": sum(scores) / len(scores),
            }
            for ability, scores in sorted(by_ability.items())
        },
        "results": results,
    }


def _merge_usage(target: dict | None, extra: dict | None) -> dict:
    """把一次调用的 usage 并入累计面（重试的成本全额留痕）。"""

    target = dict(target or {})
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        target[key] = int(target.get(key) or 0) + int((extra or {}).get(key) or 0)
    return target


async def answer_with_context(
    item: dict, context: str, provider, answer_model: str, args, deadline: float
) -> dict:
    """给定上下文的单题作答+裁判（五行策略共用的最低层入口）。

    night22-bench-hardening：空作答内联重试最多 3 次（指数退避），
    裁判 JSON 解析失败同 prompt 重判 1 次；prompt 版本零改动。"""

    if time.monotonic() > deadline:
        raise TimeoutError("总预算耗尽（--budget-minutes 护栏触发）")
    criteria = item.get("criteria") or "按参考答案要点判分。"

    async def once(system: str, user: str, max_tokens: int):
        return await asyncio.wait_for(
            provider.chat(
                messages=[{"role": "user", "content": user}],
                tools=[], model=answer_model, max_tokens=max_tokens,
                system=system,
            ),
            timeout=args.timeout,
        )

    async def guarded(system: str, user: str, max_tokens: int,
                      max_retries: int):
        # 传输级空回复重试（内容为空多半是生成预算被推理吃尽或流异
        # 常）；指数退避小睡眠，重试次数与 usage 全额留痕
        response = await once(system, user, max_tokens)
        attempts = 1
        usage = response.usage
        while not (response.content or "").strip() and attempts <= max_retries:
            await asyncio.sleep(RETRY_BACKOFF_BASE_SECONDS * (2 ** (attempts - 1)))
            response = await once(system, user, max_tokens)
            usage = _merge_usage(usage, response.usage)
            attempts += 1
        return response, attempts, usage

    answer_user = (
        f"【记忆】\n{context or '（无可用记忆）'}\n\n【用户问题】\n{item['question']}"
    )
    answer_resp, answer_attempts, answer_usage = await guarded(
        ANSWER_SYSTEM_PROMPT, answer_user, 2048,
        max_retries=ANSWER_MAX_RETRIES,
    )
    answer = (answer_resp.content or "").strip()
    judge_user = json.dumps({
        "question": item["question"],
        "reference": item["reference"],
        "criteria": criteria,
        "answer": answer,
    }, ensure_ascii=False)
    judge_resp, judge_attempts, judge_usage = await guarded(
        JUDGE_SYSTEM_PROMPT, judge_user, 1024, max_retries=1,
    )
    score, rationale = _parse_judge(judge_resp.content or "")
    if "裁判输出解析失败" in rationale:
        # JSON 解析失败：同 prompt 重判一次（不换 prompt 只加次数）；
        # 重判结果如实采用（仍失败则按 0 分记录，逐行 rationale 留痕）
        re_resp = await once(JUDGE_SYSTEM_PROMPT, judge_user, 1024)
        judge_usage = _merge_usage(judge_usage, re_resp.usage)
        judge_attempts += 1
        score, rationale = _parse_judge(re_resp.content or "")
    return {
        "id": item["id"],
        "persona": item["persona"],
        "ability": item["ability"],
        "question": item["question"],
        "reference": item["reference"],
        "answer": answer,
        "context_chars": len(context),
        "judge": {"score": score, "rationale": rationale},
        "answer_usage": answer_usage,
        "judge_usage": judge_usage,
        "answer_attempts": answer_attempts,
        "judge_attempts": judge_attempts,
    }


async def _answer_and_judge(
    item: dict, hits: list[RecallHit], context: str, provider,
    answer_model: str, args, deadline: float
) -> dict:
    """Isla 策略单题：引擎召回结果包一层 recalled 明细。"""

    row = await answer_with_context(
        item, context, provider, answer_model, args, deadline
    )
    row["recalled"] = [hit.node_id for hit in hits]
    return row


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="基准层 QA 跑法：ingest → recall → 作答 → 裁判（JSON）")
    parser.add_argument(
        "--bench", action="append", default=None,
        help="题库路径（可重复；默认 esmem-zh + companion-zh）")
    parser.add_argument("--mode", choices=["fake", "real"], default="fake",
                        help="fake=离线管线冒烟；real=触网受控执行")
    parser.add_argument("--strategy", default="isla",
                        help="检索策略（night18 只有 Isla 现行引擎；五行对照见 bench_baselines）")
    parser.add_argument("--model", default="",
                        help="作答与裁判模型（默认取 config.model；冻结协议记 NOTES）")
    parser.add_argument("--config", default="config.json",
                        help="Isla 配置路径（real 模式；不打印内容）")
    parser.add_argument("--limit", type=int, default=0,
                        help="只跑前 N 题（试跑；0=全量）")
    parser.add_argument("--persona", action="append", default=None,
                        help="只跑指定 persona（可重复；大语料分批跑用）")
    parser.add_argument("--timeout", type=float, default=120.0,
                        help="单次 LLM 请求超时秒数（护栏）")
    parser.add_argument("--budget-minutes", type=float, default=240.0,
                        help="总预算分钟数（护栏，默认 240；超时即停）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.bench:
        args.bench = ["benchmarks/esmem-zh.json", "benchmarks/companion-zh.json"]
    try:
        out = run_qa(args)
    except Exception as exc:  # noqa: BLE001 —— CLI 边界统一 fail-loud JSON
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
