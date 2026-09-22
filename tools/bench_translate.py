"""ES-MemEval 子集翻译流水线：英文心理咨询语料 → 全中文基准层题库（night18-zh-bench）。

版权边界：ES-MemEval 原仓库无 license——原文与中间产物不提交、不二次
分发，仓库只进翻译衍生资产（benchmarks/esmem-zh.json）+ 来源指纹（源
仓库 commit、源文件 sha256、抽取种子、翻译模型与 prompt 版本）。

流程（全确定性抽样，LLM 调用带超时护栏）：
1. 源加载：.tmp-esmemeval/data/evo_emo.json（缺失可用
   --clone 浅克隆 https://github.com/slptongji/ES-MemEval，触网受控）；
2. 分层抽样：五能力（information extraction / temporal reasoning /
   conflict detection / abstention / user modeling）各抽 --per-ability
   题（random.Random(seed)，确定性可复现），证据指针回溯所需场次对话；
3. 翻译：逐场对话 + 分批问题/参考答案，经 config.json 的 LLM 配置调
   provider（不 cat/不打印凭据）；人名轻本地化（固定音译表）；心理咨
   询语境忠实翻译不改写；证据指针保留原结构（事件 id 与 conv:idx 不变）；
4. 产出 benchmarks/esmem-zh.json（schema esmem-zh-v1）+ 指纹写
   NOTES/benchmark-assumptions.md（由执行者登记）。

用法示例：
  python tools/bench_translate.py --dry-run            # 只看抽样量
  python tools/bench_translate.py --limit 6            # 小样试跑
  python tools/bench_translate.py                      # 全量 ~200 题
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.config import Config  # noqa: E402
from agent.provider import LLMProvider  # noqa: E402

SCHEMA_VERSION = "esmem-zh-v1"
TRANSLATION_PROMPT_VERSION = "bench-translate-v1"
SOURCE_REPO = "https://github.com/slptongji/ES-MemEval"
DEFAULT_SOURCE = Path(r".tmp-esmemeval/data/evo_emo.json")
DEFAULT_OUT = Path("benchmarks/esmem-zh.json")

# 五能力（源标签 → 基准层 schema id，内容全中文、能力 id 为 schema 标识）
ABILITY_IDS: tuple[str, ...] = (
    "information_extraction",
    "temporal_reasoning",
    "conflict_detection",
    "abstention",
    "user_modeling",
)
ABILITY_TO_ID = {
    "information extraction": "information_extraction",
    "temporal reasoning": "temporal_reasoning",
    "conflict detection": "conflict_detection",
    "abstention": "abstention",
    "user modeling": "user_modeling",
}

# 人名轻本地化（固定音译表，18 persona 全覆盖；进 prompt 与指纹语义）
NAME_MAP_ZH = {
    "Sarah": "莎拉", "Taylor": "泰勒", "Nick": "尼克",
    "Alex Williams": "亚历克斯", "Charles Smith": "查尔斯",
    "Jane Doe": "简", "Jessica": "杰西卡", "Jimmy": "吉米",
    "Michael": "迈克尔", "Emily Johnson": "艾米丽", "Anna Li": "安娜",
    "Charlotte Thompson": "夏洛特", "Linda": "琳达", "Jamie": "杰米",
    "Kelly": "凯莉", "Amanda Brown": "阿曼达", "Andrew": "安德鲁",
    "John Doe": "约翰",
}

CONV_SYSTEM_PROMPT = (
    "你是专业的心理咨询对话翻译员。把英文心理咨询对话忠实翻译成中文："
    "保留咨询语境与语气，不改写、不总结、不增删内容；口语照口语。"
    "人名用给定中文译名。只输出 JSON，格式："
    '{"turns":[{"idx":<原 idx>,"content":"<中文翻译>"}]}，'
    "idx 顺序与输入一致，不得增删回合。"
)

QA_SYSTEM_PROMPT = (
    "你是专业的心理评测语料翻译员。把英文的心理学记忆评测问题与参考答案"
    "忠实翻译成中文：问题就是问题、答案就是答案，不改写不扩充；人名用给"
    "定中文译名。只输出 JSON，格式："
    '{"items":[{"qid":"<原 qid>","question":"<中文问题>","reference":"<中文参考答案>"}]}，'
    "items 顺序与输入一致，不得增删条目。"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ES-MemEval 子集 → 全中文基准层题库（翻译衍生资产）")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE),
                        help="源数据 evo_emo.json 路径")
    parser.add_argument("--out", default=str(DEFAULT_OUT),
                        help="输出 benchmarks/esmem-zh.json")
    parser.add_argument("--per-ability", type=int, default=40,
                        help="每能力抽样题数（默认 40，5 能力共 200）")
    parser.add_argument("--seed", type=int, default=20260922,
                        help="抽样随机种子（默认 20260922，指纹成分）")
    parser.add_argument("--limit", type=int, default=0,
                        help="只翻译抽样前 N 题（试跑；0=全量）")
    parser.add_argument("--config", default="config.json",
                        help="Isla 配置路径（读 LLM 配置，不打印内容）")
    parser.add_argument("--timeout", type=float, default=180.0,
                        help="单次 LLM 请求超时秒数（护栏，默认 180）")
    parser.add_argument("--budget-minutes", type=float, default=300.0,
                        help="总预算分钟数（护栏，默认 300；超时即停）")
    parser.add_argument("--dry-run", action="store_true",
                        help="只做抽样与体积统计，不调 LLM 不写文件")
    parser.add_argument("--clone", action="store_true",
                        help="源缺失时浅克隆源仓库（触网受控）")
    return parser


def ensure_source(path: Path, clone: bool) -> Path:
    """源数据存在性保障；缺失且 --clone 时浅克隆源仓库（触网受控）。"""

    if path.exists():
        return path
    if not clone:
        raise FileNotFoundError(
            f"源数据不存在: {path}（可 --clone 浅克隆 {SOURCE_REPO}）"
        )
    repo_dir = path.parents[1]
    if not repo_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", SOURCE_REPO, str(repo_dir)],
            check=True, timeout=600,
        )
    if not path.exists():
        raise FileNotFoundError(f"克隆后仍缺源数据: {path}")
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_commit(repo_dir: Path) -> str:
    """源仓库 commit（浅克隆可取 HEAD；无 .git 如实记 untracked）。"""

    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir,
            capture_output=True, text=True, timeout=30,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:  # noqa: BLE001 —— 指纹尽力而为，失败如实标注
        pass
    return "untracked-local-copy"


def flat_items(source: list[dict]) -> list[tuple[dict, str, dict]]:
    """拍平 (persona, group_id, question) 全集（保持源顺序，抽样的基础）。"""

    return [
        (persona, group["id"], question)
        for persona in source
        for group in persona["questions"]
        for question in group["questions"]
    ]


def stratified_sample(
    source: list[dict], per_ability: int, seed: int
) -> list[tuple[dict, str, dict]]:
    """五能力分层抽样（random.Random(seed)，逐能力样本可复现）。"""

    by_ability: dict[str, list[tuple[dict, str, dict]]] = {}
    for persona, group_id, question in flat_items(source):
        by_ability.setdefault(question["capability"], []).append(
            (persona, group_id, question)
        )
    rng = random.Random(seed)
    sampled: list[tuple[dict, str, dict]] = []
    for ability in sorted(by_ability):
        sampled.extend(rng.sample(by_ability[ability], per_ability))
    return sampled


def evidence_convs(persona: dict, group_id: str, question: dict) -> set[str]:
    """证据指针 → 所需场次对话 id 集合（事件 id 回溯到其 conv）。

    无证据指针的题（多为 abstention「未提及」类）以题组 id 为出题场次
    （组 id 即对话 id；timeline 组除外）。"""

    convs: set[str] = set()
    for pointer in question.get("evidence", []):
        if ":" in str(pointer):
            convs.add(str(pointer).split(":")[0])
        else:
            for event in persona["event_experience"]:
                if event["id"] == pointer:
                    convs.add(event["conv_id"])
                    break
    if not convs and group_id != "timeline":
        convs.add(group_id)
    return convs


def persona_convs(
    source: list[dict], sampled: list[tuple[dict, str, dict]]
) -> dict[str, dict[str, dict]]:
    """personas → 所需对话 id → 对话原体（去重；保持源内顺序由后续排序决定）。"""

    needed: dict[str, set[str]] = {}
    for persona, group_id, question in sampled:
        needed.setdefault(persona["id"], set()).update(
            evidence_convs(persona, group_id, question)
        )
    picked: dict[str, dict[str, dict]] = {}
    for persona in source:
        pid = persona["id"]
        if pid not in needed:
            continue
        picked[pid] = {
            conv["id"]: conv
            for conv in persona["dialog_history"]
            if conv["id"] in needed[pid]
        }
    return picked


def parse_json_block(text: str) -> dict:
    """宽松解析模型输出（剥代码围栏，截取首尾大括号）。"""

    text = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.+?)\s*```$", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"模型输出不含 JSON 对象: {text[:200]}")
    return json.loads(text[start:end + 1])


class BudgetExhausted(RuntimeError):
    """总预算护栏触发（--budget-minutes）。"""


async def translate_all(
    source: list[dict],
    sampled: list[tuple[dict, str, dict]],
    convs: dict[str, dict[str, dict]],
    *,
    config_path: str,
    timeout: float,
    budget_minutes: float,
) -> tuple[dict, dict, dict]:
    """单事件循环内顺序完成全部翻译（AsyncOpenAI 客户端绑定单 loop）。

    返回 (personas_out, qa_map, meta)。每请求 wait_for 超时护栏 + 全局
    预算护栏；用量逐请求累计（成本留痕），凭据零打印。"""

    config = Config.load(Path(config_path))
    if not config.api_key:
        raise ValueError(
            "翻译需要 config 的 api_key（真实 LLM 调用触网，"
            "执行环境与成本逐次留痕）"
        )
    provider = LLMProvider(api_key=config.api_key, base_url=config.base_url)
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0,
                   "total_tokens": 0, "requests": 0}
    deadline = time.monotonic() + budget_minutes * 60.0

    async def chat_json(system: str, payload: str, max_tokens: int) -> dict:
        if time.monotonic() > deadline:
            raise BudgetExhausted("总预算耗尽（--budget-minutes 护栏触发）")
        response = await asyncio.wait_for(
            provider.chat(
                messages=[{"role": "user", "content": payload}],
                tools=[], model=config.model, max_tokens=max_tokens,
                system=system,
            ),
            timeout=timeout,
        )
        usage = response.usage or {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage_total[key] += int(usage.get(key) or 0)
        usage_total["requests"] += 1
        return parse_json_block(response.content or "")

    async def translate_conv_turns(turns: list[dict]) -> list[dict]:
        payload = json.dumps({"name_map": NAME_MAP_ZH, "turns": turns},
                             ensure_ascii=False)
        data = await chat_json(CONV_SYSTEM_PROMPT, payload, max_tokens=8000)
        translated = {
            int(item["idx"]): str(item["content"]).strip()
            for item in data["turns"]
        }
        missing = [t["idx"] for t in turns if t["idx"] not in translated]
        if missing:
            raise ValueError(f"对话翻译缺回合 idx={missing[:5]}（共 {len(missing)}）")
        return [
            {"idx": turn["idx"], "role": turn["role"],
             "content": translated[turn["idx"]]}
            for turn in turns
        ]

    async def translate_question_batch(
        batch: list[tuple[str, dict]],
    ) -> dict[str, tuple[str, str]]:
        payload = json.dumps({
            "name_map": NAME_MAP_ZH,
            "items": [
                {"qid": qid, "question": question["question"],
                 "reference": question["answer"]}
                for qid, question in batch
            ],
        }, ensure_ascii=False)
        data = await chat_json(QA_SYSTEM_PROMPT, payload, max_tokens=8000)
        out: dict[str, tuple[str, str]] = {}
        for item in data["items"]:
            out[str(item["qid"])] = (
                str(item["question"]).strip(), str(item["reference"]).strip()
            )
        missing = [qid for qid, _q in batch if qid not in out]
        if missing:
            raise ValueError(f"问题翻译缺 qid={missing[:5]}（共 {len(missing)}）")
        return out

    # 1) 逐场对话翻译（单场 >50 回合拆块）
    personas_out: dict[str, dict] = {}
    for pid in sorted(convs):
        convs_out = []
        for conv_id in sorted(convs[pid]):
            conv = convs[pid][conv_id]
            turns = [
                {"idx": turn["idx"], "role": turn["role"],
                 "content": turn["content"]}
                for turn in conv["dialogue"]
            ]
            translated: list[dict] = []
            for start in range(0, len(turns), 50):
                translated.extend(await translate_conv_turns(
                    turns[start:start + 50]
                ))
            convs_out.append({
                "id": conv["id"],
                "timestamp": conv["timestamp"],
                "topic": conv.get("topic", ""),
                "turns": translated,
            })
        name_en = next(
            p["basic_info"]["name"] for p in source if p["id"] == pid
        )
        personas_out[pid] = {
            "name_en": name_en,
            "name_zh": NAME_MAP_ZH.get(name_en, name_en),
            "convs": convs_out,
        }

    # 2) 问题/参考答案分批翻译（10 题一批）；qid 含 group id 防撞号
    qid_seq = [
        (f'{persona["id"]}::{group_id}::{question["idx"]}', question)
        for persona, group_id, question in sampled
    ]
    qa_map: dict[str, tuple[str, str]] = {}
    for start in range(0, len(qid_seq), 10):
        qa_map.update(await translate_question_batch(
            qid_seq[start:start + 10]
        ))

    meta = {"translation_model": config.model, "usage": usage_total}
    return personas_out, qa_map, qid_seq, meta


def run_translate(args) -> dict:
    """主流程：抽样 → 体积统计（或翻译）→ 组装资产；返回 meta 供 CLI 汇报。"""

    source_path = ensure_source(Path(args.source), args.clone)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    sampled = stratified_sample(source, args.per_ability, args.seed)
    if args.limit:
        sampled = sampled[:args.limit]
    convs = persona_convs(source, sampled)

    conv_count = sum(len(v) for v in convs.values())
    turn_count = sum(
        len(conv["dialogue"])
        for by_id in convs.values()
        for conv in by_id.values()
    )
    meta = {
        "sampled_items": len(sampled),
        "personas": len(convs),
        "convs": conv_count,
        "turns": turn_count,
        "source_commit": source_commit(source_path.parents[1]),
        "source_file_sha256": sha256_file(source_path),
    }
    if args.dry_run:
        meta["dry_run"] = True
        return meta

    started = time.monotonic()
    personas_out, qa_map, qid_seq, translate_meta = asyncio.run(
        translate_all(
            source, sampled, convs,
            config_path=args.config,
            timeout=args.timeout,
            budget_minutes=args.budget_minutes,
        )
    )

    items_out = []
    for qid, question in qid_seq:
        question_zh, reference_zh = qa_map[qid]
        items_out.append({
            "id": qid,
            "persona": qid.split("::")[0],
            "ability": ABILITY_TO_ID[question["capability"]],
            "question": question_zh,
            "reference": reference_zh,
            "evidence": [str(p) for p in question.get("evidence", [])],
        })

    asset = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_fingerprint": {
            "source_repo": SOURCE_REPO,
            "source_commit": meta["source_commit"],
            "source_file_sha256": meta["source_file_sha256"],
            "sampling_seed": args.seed,
            "per_ability": args.per_ability,
            "translation_model": translate_meta["translation_model"],
            "translation_prompt_version": TRANSLATION_PROMPT_VERSION,
            "execution_env": (
                f"local {platform.system()} {platform.release()} "
                f"python {platform.python_version()}"
            ),
        },
        "personas": personas_out,
        "items": items_out,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(asset, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    meta.update({
        "translation_model": translate_meta["translation_model"],
        "usage": translate_meta["usage"],
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "out": str(out_path),
        "output_bytes": out_path.stat().st_size,
    })
    return meta


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        meta = run_translate(args)
    except Exception as exc:  # noqa: BLE001 —— CLI 边界统一 fail-loud JSON
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps({"ok": True, **meta}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
