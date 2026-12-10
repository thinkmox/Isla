"""BM25 稀疏通道与中英混合文本的检索分词。

语义照搬 isla-core plugins/memory/domain/features.py（只读参照）：
- bm25_scores（L135-166）：idf=log1p((N−df+0.5)/(df+0.5))、saturation=
  tf·2.2/(tf+1.2·(0.25+0.75·len/avg))（k1=1.2、b=0.75）、查询词频归一
  Σ=1 后逐词累加；
- tail_surprisal（L750-755 _tail_surprisal）：每元素 −ln(#严格更大/N)，
  全零（或空）输入返回全零——排名对比面，最小值恒 0。

中文查询用 Jieba 精确模式，文档用搜索模式扩展子词。英文、数字和
下划线组成的连续块作为完整词项。
文档词频按原文计算，词项按字典序累加以保证浮点求和顺序确定。
"""
from __future__ import annotations

import bisect
import math
import re
from collections import Counter
from functools import lru_cache

import jieba

TOKEN_CHUNKS = re.compile(r"[A-Za-z0-9_]+|[\u3400-\u9fff]+")
_TOKENIZER = jieba.Tokenizer()


def _chinese_terms(chunk: str, search_mode: bool) -> tuple[str, ...]:
    cut = _TOKENIZER.cut_for_search if search_mode else _TOKENIZER.cut
    # 词典分词避免查询和文档对未登录词做出不同的推断。
    words = tuple(word for word in cut(chunk, HMM=False) if len(word) > 1)
    # 避免单字重合造成误命中，同时保留无法切出词的完整原文块。
    return words or (chunk,)


_cached_chinese_terms = lru_cache(maxsize=4096)(_chinese_terms)


def tokenize(text: str, *, search_mode: bool = False) -> dict[str, int]:
    """计算词频；文档可用搜索模式扩展长词的子词。"""

    terms: Counter[str] = Counter()
    for chunk in TOKEN_CHUNKS.findall(text.lower()):
        if chunk.isascii() or len(chunk) == 1:
            terms[chunk] += 1
            continue
        # 召回和续接反复处理同一批原文，只缓存较短的中文块。
        segment = _cached_chinese_terms if len(chunk) <= 256 else _chinese_terms
        terms.update(segment(chunk, search_mode))
    return dict(terms)


def turn_terms(user_text: str, assistant_text: str) -> dict[str, int]:
    """单条 turn 的文档词频 = user + assistant 合并计数（照搬
    features._combined_terms 的 user_terms+assistant_terms 合并语义）。"""

    combined: Counter[str] = Counter()
    combined.update(tokenize(user_text, search_mode=True))
    combined.update(tokenize(assistant_text, search_mode=True))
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
