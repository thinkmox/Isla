"""night16 golden 评测集：离线回归门与真实语义测量共用的评测资产。

评测基线三件之一（另两件：tools/memory_eval.py 真实测量 CLI、
provider usage 面）。资产放 agent 包——tests 与 CLI 两边 import 同
一份，tools 不倒挂 tests。

设计（PLAN-night16 第 0.4 条，确定性可重跑）：
- 12 个主题语料，同主题恰一个语料 turn（期望节点无歧义），user_text
  内嵌主题词、互不携带他主题词；assistant 文案恒定中性（不含任何
  主题词，避免污染 dense 种子）；
- build_engine 按显式递增 started_at 序列 commit 全语料（塑性时钟
  推进确定，无真实时钟依赖）；恒定间隔下复发模型零观测，
  retention≡1，排序只由图结构与 dense 种子决定；
- TopicEmbedder 为固定维度正交单位向量：首匹配主题词（TOPICS 顺序）
  决定向量，未匹配落正交 filler 向量——离线评测完全确定性；
- run_eval 输出 hit@1 / hit@3 / mean_rank / per_query 明细（expected、
  rank、direct 标记）。rank 按引擎召回返回序（即管线注入序）计。

组合查询语义：查询向量取 TOPICS 顺序较前的主题（首匹配），其期望
节点走左脑直答 lane；另一期望节点靠时间边图扩散到达（右脑 lane，
direct=False）——两节点均须进 top-3。语料把两组组合主题放在序列
尾部相邻位置（9,10 与 10,11），保证扩散节点在 lane 时间降序中靠前。

阈值纪律：tests/test_memory_eval.py 断言 hit@3 == 1.0、mean_rank ≤ 2
是排序/管线回归硬门，后续轮次只能收紧不能放松（放宽须 NOTES 记录
sanction）。night17（entmax15/continuation/surprise 移植）以本文件的
语料与查询为对照组：先用 tools/memory_eval.py --embedder real 取
真实基线，改动力学后重测对比。
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from .embedder import Embedder
from .engine import MemoryEngine
from .model import MemoryConfig
from .store import MemoryStore

# ── 语料（12 主题，(topic, user_text)，同主题恰一个语料 turn）─────

GOLDEN_TURNS: list[tuple[str, str]] = [
    ("天气", "明天出门要带伞吗，帮我看看天气情况"),
    ("美食", "周末想学做一道家常菜，有什么美食推荐"),
    ("旅行", "国庆假期打算去外地旅行，帮忙想想行程"),
    ("音乐", "工作的时候喜欢听什么类型的音乐"),
    ("电影", "周五晚上想看一部科幻电影，推荐几部"),
    ("健身", "办了健身卡之后应该怎么安排训练计划"),
    ("读书", "睡前读书总是犯困，有什么办法保持专注"),
    ("游戏", "新买的游戏手柄延迟很高，怎么调校"),
    ("猫咪", "家里的猫咪最近不爱吃猫粮了怎么办"),
    ("编程", "想入门编程，先学哪门语言比较合适"),
    ("摄影", "入门摄影需要买什么镜头和机身"),
    ("种花", "阳台种花应该怎么浇水和施肥"),
]

# 语料 assistant 文案：恒定中性，不含任何主题词（dense 种子不受污染）
ASSISTANT_TEXT = "嗯嗯，记住了，随时问我。"

# 主题词表 = 语料主题本身（TopicEmbedder 的首匹配顺序即本列表顺序）
TOPICS: tuple[str, ...] = tuple(topic for topic, _ in GOLDEN_TURNS)

# 主题 → 语料节点号（commit 顺序即列表顺序；组合查询的期望节点靠它）
TOPIC_NODE: dict[str, int] = {
    topic: index for index, (topic, _) in enumerate(GOLDEN_TURNS)
}

# ── 查询（14 条：12 直答 + 2 双主题组合）────────────────────────
# expected 为 str（直答）或 (str, str)（组合，两个期望节点均须进
# top-3）；组合查询的查询向量取 TOPICS 顺序较前的主题（首匹配语义）。

GOLDEN_QUERIES: list[tuple[str, object]] = [
    ("今天天气怎么样，需要带伞吗", "天气"),
    ("有什么简单好吃的美食可以做", "美食"),
    ("下次出去旅行要准备哪些东西", "旅行"),
    ("你平时喜欢听什么音乐", "音乐"),
    ("推荐一部好看的电影呗", "电影"),
    ("健身之后肌肉酸痛怎么办", "健身"),
    ("读书的时候怎么做到专注", "读书"),
    ("最近有什么好玩的游戏", "游戏"),
    ("猫咪呕吐了要不要去看医生", "猫咪"),
    ("教我一些编程的入门知识", "编程"),
    ("摄影新手买什么相机比较好", "摄影"),
    ("种花要用什么肥料比较好", "种花"),
    ("之前聊的摄影和种花，帮我一起想想安排", ("摄影", "种花")),
    ("编程学入门之后想拍点摄影作品记录生活", ("编程", "摄影")),
]

# ── 评测构建常量（确定性：固定基准时刻 + 恒定间隔推进）──────────

EVAL_CHANNEL = "eval"
EVAL_STEP_SECONDS = 6 * 3600
EVAL_BASE_TIME = datetime(2026, 9, 1, 10, 0, 0, tzinfo=timezone.utc)
EVAL_LIMIT = 8  # 与管线召回窗口一致


class TopicEmbedder:
    """确定性主题 embedder：正交单位向量，维度 = 主题数 + filler。

    首匹配（TOPICS 列表顺序）主题词决定向量；未匹配落正交 filler
    向量。语料 user_text 只含自身主题词 → 查询 dense 种子无歧义。
    """

    def __init__(self, topics: tuple[str, ...] = TOPICS) -> None:
        self._topics = tuple(topics)
        self.dim = len(self._topics) + 1

    def _unit(self, index: int) -> tuple[float, ...]:
        vec = [0.0] * self.dim
        vec[index] = 1.0
        return tuple(vec)

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        out: list[tuple[float, ...]] = []
        for text in texts:
            index = next(
                (i for i, topic in enumerate(self._topics) if topic in text),
                None,
            )
            # 未匹配 → filler 正交向量（末维）
            out.append(self._unit(self.dim - 1 if index is None else index))
        return out


def build_engine(
    store: MemoryStore,
    *,
    embedder: Embedder | None = None,
    config: MemoryConfig | None = None,
) -> MemoryEngine:
    """按显式递增 started_at 序列把全语料 commit 成记忆（确定性）。"""

    engine = MemoryEngine(store, embedder or TopicEmbedder(), config or MemoryConfig())
    for index, (_topic, user_text) in enumerate(GOLDEN_TURNS):
        started_at = (
            EVAL_BASE_TIME + timedelta(seconds=EVAL_STEP_SECONDS * index)
        ).isoformat()
        engine.commit_turn(
            EVAL_CHANNEL, user_text, ASSISTANT_TEXT, started_at=started_at,
        )
    return engine


def _normalize_topics(expected: object) -> tuple[str, ...]:
    """直答 expected 归一为单元素元组，组合保持二元组。"""

    if isinstance(expected, str):
        return (expected,)
    return tuple(expected)  # type: ignore[arg-type]


def run_eval(engine: MemoryEngine, *, limit: int = EVAL_LIMIT) -> dict:
    """跑 golden 查询全集，返回 JSON 化指标与 per_query 明细。

    rank 按引擎召回返回序（管线注入序）1 起计；未进窗口记 limit+1
    （miss 惩罚）。hit@1 = 首期望节点恰在第 1 位；hit@3 = 全部期望
    节点均进 top-3；direct 标记 = 期望节点命中项的 seed>0 语义（左脑
    直答通道）。
    """

    per_query: list[dict] = []
    all_ranks: list[int] = []
    hit1_count = 0
    hit3_count = 0
    for query, expected in GOLDEN_QUERIES:
        topics = _normalize_topics(expected)
        hits = engine.recall(query, limit=limit)
        by_node = {hit.node_id: hit for hit in hits}
        ranks: dict[str, int | None] = {}
        direct_flags: dict[str, bool | None] = {}
        for topic in topics:
            hit = by_node.get(TOPIC_NODE[topic])
            if hit is None:
                ranks[topic] = None
                direct_flags[topic] = None
                all_ranks.append(limit + 1)
            else:
                position = hits.index(hit) + 1
                ranks[topic] = position
                direct_flags[topic] = hit.direct
                all_ranks.append(position)
        first_rank = ranks[topics[0]]
        query_hit1 = first_rank == 1
        query_hit3 = all(
            rank is not None and rank <= 3 for rank in ranks.values()
        )
        hit1_count += 1 if query_hit1 else 0
        hit3_count += 1 if query_hit3 else 0
        per_query.append({
            "query": query,
            "expected": list(topics),
            "ranks": ranks,
            "direct": direct_flags,
            "hit_at_1": query_hit1,
            "hit_at_3": query_hit3,
        })
    query_total = len(GOLDEN_QUERIES)
    return {
        "queries": query_total,
        "turns": len(GOLDEN_TURNS),
        "limit": limit,
        "hit_at_1": hit1_count / query_total,
        "hit_at_3": hit3_count / query_total,
        "mean_rank": (sum(all_ranks) / len(all_ranks)) if all_ranks else 0.0,
        "per_query": per_query,
    }
