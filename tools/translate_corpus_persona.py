"""离线人格转译工具：用 Gemini API（默认 gemini-4-neon）将外部网友评论转译为
Isla/Veda 原生口语范本，输出到待初筛语料库供工作台人工终筛。

设计目标（一箭三雕）：
1. 保留原评论的「切入角度、断句节奏与情绪落点」（6 大表达分类）；
2. 洗掉外部网友人设与人类亲历幻觉，对齐 VEDA.md + Isla 真实历史对话声线；
3. 结合原帖 topic_hint 补齐前情背景，将 30 字短跟评自然扩展为 70–130 字完整随手聊。

凭据纪律：API Key 仅从环境变量 GEMINI_API_KEY 读取，绝不写入代码、日志或产物文件。

用法：
  $env:GEMINI_API_KEY="..."
  python tools/translate_corpus_persona.py --per-category 8 --out data/expression_corpus_veda.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

WORKSPACE = Path(__file__).resolve().parent.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from tools import corpus_collector as cc  # noqa: E402

logger = logging.getLogger("translate_corpus_persona")

DEFAULT_MODEL = "gemini-4-neon"
DEFAULT_SRC = WORKSPACE / "data" / "expression_corpus.json"
DEFAULT_OUT = WORKSPACE / "data" / "expression_corpus_veda.json"
VEDA_PROMPT_PATH = WORKSPACE / "prompts" / "VEDA.md"

# 纯人格模式：不注入任何带客服腔的历史样例，完全由 prompts/VEDA.md 驱动 Isla 语调


def _detect_proxy() -> str | None:
    for env_key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            return val
    sys_proxies = urllib.request.getproxies()
    return sys_proxies.get("https") or sys_proxies.get("http") or None


def build_translation_system(veda_text: str) -> str:
    return (
        f"{veda_text.strip()}\n\n"
        "下面会给你一条别人在网上随口说的话（以及它在聊的事）。\n"
        "请你完全按你自己的人格和语调，自然地说出类似的感觉，就像你平时随口发给熟人的一条消息。\n"
        "不要照搬原话里别人的亲身经历当成自己干过的事，也不要刻意凑字数或强行收尾提问。只输出你要说的那句话本身。"
    )


def build_translation_user_prompt(example: dict[str, Any], cat_meta: dict[str, str]) -> str:
    topic = str(example.get("topic_hint") or "").strip()
    head = f"（在聊的事：{topic}）\n" if topic else ""
    return f"{head}别人的原话：{example.get('text', '')}"


def call_gemini_generate(
    *,
    api_key: str,
    model: str,
    system_text: str,
    user_text: str,
    proxy: str | None = None,
    timeout: float = 60.0,
) -> str:
    """调用 Gemini REST API generateContent（API key 走请求头，零 URL 日志泄露）。"""
    import httpx  # noqa: PLC0415

    model_id = model if model.startswith("models/") else f"models/{model}"
    url = f"https://generativelanguage.googleapis.com/v1beta/{model_id}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": system_text}]},
        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
        "generationConfig": {
            "temperature": 0.85,
            "maxOutputTokens": 4096,
            "thinkingConfig": {"thinkingBudget": 512},
        },
    }
    client_kwargs: dict[str, Any] = {
        "timeout": timeout,
        "headers": {"x-goog-api-key": api_key, "Content-Type": "application/json"},
    }
    if proxy:
        client_kwargs["proxy"] = proxy
    with httpx.Client(**client_kwargs) as client:
        for attempt in range(3):
            resp = client.post(url, json=payload)
            if resp.status_code == 429 and attempt < 2:
                wait_s = 15 * (attempt + 1)
                logger.info("Hit 429 RPM limit, sleeping %ds before retry...", wait_s)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            data = resp.json()
            break

    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {str(data)[:200]}")
    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    texts = [str(p.get("text") or "") for p in parts if not p.get("thought")]
    out = "".join(texts).strip()
    if not out:
        out = "".join(str(p.get("text") or "") for p in parts).strip()
    return cc.clean_comment(out)


def select_balanced_sources(corpus: dict, *, per_category: int = 8) -> list[tuple[str, dict]]:
    """按 6 个分类均衡挑选待转译原评（优先平台多样性与带原帖标题的条目）。"""
    selected: list[tuple[str, dict]] = []
    cats = corpus.get("categories") or {}
    for cat in cc.CATEGORY_ORDER:
        exs = [
            ex for ex in ((cats.get(cat) or {}).get("examples") or [])
            if isinstance(ex, dict) and ex.get("approved", True) and str(ex.get("text") or "").strip()
        ]
        # 优先有 topic_hint、平台分散（降低 bilibili 权重）、赞数高
        plat_weight = {"zhihu": 3, "xhs": 3, "tieba": 2, "hupu": 2, "bilibili": 1}

        def _rank(ex: dict) -> tuple[int, int, int]:
            has_topic = 1 if str(ex.get("topic_hint") or "").strip() else 0
            pw = plat_weight.get(str(ex.get("platform") or ""), 1)
            likes = int(ex.get("likes") or 0)
            return (has_topic, pw, likes)

        by_plat: dict[str, list[dict]] = {}
        for ex in sorted(exs, key=_rank, reverse=True):
            by_plat.setdefault(str(ex.get("platform") or "other"), []).append(ex)

        # 按 zhihu -> xhs -> tieba -> hupu -> bilibili 轮询，保证非 B站占主导
        plat_order = [p for p in ("zhihu", "xhs", "tieba", "hupu", "bilibili") if p in by_plat]
        plat_order += [p for p in by_plat if p not in plat_order]

        picked: list[dict] = []
        while len(picked) < per_category and plat_order:
            next_order: list[str] = []
            for p in plat_order:
                if len(picked) >= per_category:
                    break
                q = by_plat[p]
                if q:
                    picked.append(q.pop(0))
                if q:
                    next_order.append(p)
            plat_order = next_order

        for ex in picked:
            selected.append((cat, ex))
    return selected


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="用 Gemini API 将外部评论语料转译为 Veda/Isla 原生范本")
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC, help="源语料库路径")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="转译产物语料库路径（进 staging 待人工终筛）")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini 模型名（默认 {DEFAULT_MODEL}）")
    parser.add_argument("--per-category", type=int, default=8, help="每个分类转译条数（默认 8；传 0 表示全量）")
    parser.add_argument("--workers", type=int, default=4, help="并发线程数（默认 4）")
    parser.add_argument("--delay", type=float, default=0.2, help="每任务起始间隔秒数（默认 0.2）")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        print("错误：请先通过环境变量 GEMINI_API_KEY 提供密钥。", file=sys.stderr)
        return 1

    veda_text = VEDA_PROMPT_PATH.read_text(encoding="utf-8") if VEDA_PROMPT_PATH.exists() else ""
    system_text = build_translation_system(veda_text)
    proxy = _detect_proxy()
    logger.info("model=%s, proxy=%s", args.model, "configured" if proxy else "direct")

    src_corpus = cc.load_corpus_file(args.src)
    out_corpus = cc.load_corpus_file(args.out) if args.out.exists() else cc.empty_corpus()

    # 已转译过的 source_id 跳过（支持断点续跑）
    done_source_ids: set[str] = set()
    for it in out_corpus.get("staging") or []:
        if it.get("source_id"):
            done_source_ids.add(str(it["source_id"]))
    for cat in cc.CATEGORY_ORDER:
        for it in (out_corpus["categories"][cat].get("examples") or []):
            if it.get("source_id"):
                done_source_ids.add(str(it["source_id"]))

    if args.per_category <= 0:
        targets = [
            (cat, ex)
            for cat in cc.CATEGORY_ORDER
            for ex in (src_corpus["categories"][cat].get("examples") or [])
            if ex.get("approved", True)
        ]
    else:
        targets = select_balanced_sources(src_corpus, per_category=args.per_category)

    pending = [(idx, cat, ex) for idx, (cat, ex) in enumerate(targets, 1) if str(ex.get("id") or "") not in done_source_ids]
    skipped = len(targets) - len(pending)
    added = 0
    failed = 0
    save_lock = threading.Lock()

    def _work(task: tuple[int, str, dict]) -> tuple[int, str, dict, str | None, str | None]:
        idx, cat, ex = task
        user_text = build_translation_user_prompt(ex, cc.EXPRESSION_CATEGORIES[cat])
        try:
            translated = call_gemini_generate(
                api_key=api_key,
                model=args.model,
                system_text=system_text,
                user_text=user_text,
                proxy=proxy,
            )
            return idx, cat, ex, translated, None
        except Exception as exc:
            return idx, cat, ex, None, str(exc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        futures = []
        for task in pending:
            futures.append(pool.submit(_work, task))
            if args.delay > 0:
                time.sleep(args.delay)
        for fut in concurrent.futures.as_completed(futures):
            idx, cat, ex, translated, err = fut.result()
            src_id = str(ex.get("id") or "")
            if err:
                failed += 1
                logger.warning("[%d/%d] FAIL %s: %s", idx, len(targets), src_id, err)
                continue
            if not translated or len(translated) < 25:
                failed += 1
                logger.warning("[%d/%d] %s returned too short text (%r), skipped", idx, len(targets), src_id, (translated or "")[:30])
                continue
            fp = cc.text_fingerprint(translated)
            item = {
                "id": f"veda_{cat}_{fp}",
                "source_id": src_id,
                "text": translated,
                "category": cat,
                "rhythm_note": cc.EXPRESSION_CATEGORIES[cat]["rhythm_note"],
                "platform": f"veda←{ex.get('platform', 'raw')}",
                "likes": int(ex.get("likes") or 0),
                "topic_hint": f"原评：{str(ex.get('text') or '')[:55]} | 原帖：{ex.get('topic_hint') or ''}",
                "source_url": str(ex.get("source_url") or ""),
                "search_topic": f"gemini:{args.model}",
                "approved": False,
            }
            with save_lock:
                out_corpus["staging"].append(item)
                done_source_ids.add(src_id)
                added += 1
                cc.save_corpus_file(out_corpus, args.out)
            logger.info("[%d/%d] OK %s (%d字) <- %s", idx, len(targets), cat, len(translated), ex.get("platform"))

    print(f"\n=== TRANSLATION DONE ===")
    print(f"Target={len(targets)} | Added={added} | Skipped={skipped} | Failed={failed}")
    print(f"Output saved to: {args.out} (staging={len(out_corpus['staging'])}, approved={out_corpus['total_examples']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
