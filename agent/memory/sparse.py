"""BM25 稀疏通道（night19-sparse-bm25）：常规设计词项通道的 stdlib 变体。

语义照搬 isla-core plugins/memory/domain/features.py（只读参照）：
- bm25_scores（L135-166）：idf=log1p((N−df+0.5)/(df+0.5))、saturation=
  tf·2.2/(tf+1.2·(0.25+0.75·len/avg))（k1=1.2、b=0.75）、查询词频归一
  Σ=1 后逐词累加；
- tail_surprisal（L750-755 _tail_surprisal）：每元素 −ln(#严格更大/N)，
  全零（或空）输入返回全零——排名对比面，最小值恒 0。

唯一变体（偏离登记 docs/memory.md #7）：jieba 分词 →
字符 2-gram（主仓禁第三方依赖）。分块与原文 encoding.TOKEN_CHUNKS
同款正则（[A-Za-z0-9_]+ 或 CJK 连续块，标点/空白只作分界不进词），
块内滑窗取 2-gram、单字符块即单字词。无倒排表：toy 规模逐文档直算，
确定性（词项按字典序累加，浮点求和顺序与构造顺序无关）。
"""
from __future__ import annotations

import bisect
import math
import re
from collections import Counter

TOKEN_CHUNKS = re.compile(r"[A-Za-z0-9_]+|[\u3400-\u9fff]+")


def tokenize(text: str) -> dict[str, int]:
    """字符 2-gram 词频：lowercase → 正则分块 → 块内滑窗（≥1 字符成词）。"""

    terms: Counter[str] = Counter()
    for chunk in TOKEN_CHUNKS.findall(text.lower()):
        if len(chunk) == 1:
            terms[chunk] += 1
        else:
            for index in range(len(chunk) - 1):
                terms[chunk[index:index + 2]] += 1
    return dict(terms)


def turn_terms(user_text: str, assistant_text: str) -> dict[str, int]:
    """单条 turn 的文档词频 = user + assistant 合并计数（照搬
    features._combined_terms 的 user_terms+assistant_terms 合并语义）。"""

    combined: Counter[str] = Counter()
    combined.update(tokenize(user_text))
    combined.update(tokenize(assistant_text))
    return dict(combined)


def _normalize_pairs(values: dict[str, float]) -> dict[str, float]:
    """查询词频归一 Σ=1（照搬 features._normalize_pairs；全零返回空）。"""

    total = math.fsum(float(value) for value in values.values())
    if total == 0.0:
        return {}
    return {term: float(value) / total for term, value in values.items()}


def bm25_scores(
    documents: list[dict[str, int]],
    query_terms: dict[str, float] | dict[str, int],
) -> list[float]:
    """逐文档 BM25 打分（照搬 features.bm25_scores 的公式与参数；
    toy 规模直算免倒排表）。documents = 各 turn 的 turn_terms 词频；
    query_terms 原始词频（内部归一 Σ=1）。"""

    total_docs = len(documents)
    scores: list[float] = [0.0] * total_docs
    normalized = _normalize_pairs(dict(query_terms))
    if not normalized or total_docs == 0:
        return scores
    lengths = [math.fsum(float(v) for v in doc.values()) for doc in documents]
    average_length = math.fsum(lengths) / total_docs
    if average_length == 0.0:
        return scores
    # 词项按字典序累加：浮点求和顺序确定性（原版按 term_order 排序同语义）
    for term in sorted(normalized):
        df = sum(1 for doc in documents if term in doc)
        if df == 0:
            continue
        idf = math.log1p((total_docs - df + 0.5) / (df + 0.5))
        for index, doc in enumerate(documents):
            tf = doc.get(term, 0)
            if not tf:
                continue
            saturation = (
                tf * 2.2
                / (tf + 1.2 * (0.25 + 0.75 * lengths[index] / average_length))
            )
            scores[index] += normalized[term] * idf * saturation
    return scores


def normalize_terms(terms: dict[str, int] | dict[str, float]) -> dict[str, float]:
    """词频归一 Σ=1（照搬 features._normalize_pairs 语义；全零返回空）。
    burst 上下文的 per-turn 词项面与查询面共用。"""

    return _normalize_pairs(dict(terms))


def bm25_document_score(
    documents: list[dict[str, int]],
    query_terms: dict[str, float] | dict[str, int],
    document_terms: dict[str, float],
) -> float:
    """context_terms 作为一份文档对 query_terms 的 BM25 分（照搬
    features.bm25_document_score L197-220：idf 用全库 df、饱和长度用
    context 文档总长；common 词项按字典序累加保确定性）。"""

    total_docs = len(documents)
    normalized = _normalize_pairs(dict(query_terms))
    if not normalized or total_docs == 0:
        return 0.0
    lengths = [math.fsum(float(v) for v in doc.values()) for doc in documents]
    average_length = math.fsum(lengths) / total_docs
    length = math.fsum(float(value) for value in document_terms.values())
    parts: list[float] = []
    for term in sorted(normalized.keys() & set(document_terms)):
        df = sum(1 for doc in documents if term in doc)
        if df == 0:
            continue
        idf = math.log1p((total_docs - df + 0.5) / (df + 0.5))
        tf = float(document_terms[term])
        saturation = (
            tf * 2.2
            / (tf + 1.2 * (0.25 + 0.75 * length / average_length))
        )
        parts.append(normalized[term] * idf * saturation)
    return math.fsum(parts)


def tail_surprisal(scores: list[float]) -> list[float]:
    """排名对比面（照搬 features._tail_surprisal）：每元素
    −ln(#严格更大/N)；空/全零输入返回全零。"""

    size = len(scores)
    if size == 0 or not any(value != 0.0 for value in scores):
        return [0.0] * size
    ordered = sorted(scores)
    surprisal: list[float] = []
    for value in scores:
        # 严格更大的元素个数（np.searchsorted left == bisect_left）
        counts = size - bisect.bisect_left(ordered, value)
        surprisal.append(-math.log(counts / size))
    return surprisal
