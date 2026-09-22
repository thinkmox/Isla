"""night18 调优层评测集 v2：引擎级/全离线/机械判分的夜夜跑仪表盘。

调优层与基准层（QA 级、固定模型固定裁判，benchmarks/ 资产）严格分
层（PLAN-night18 第 0 节），本文件只做调优层：给定引擎，出各轴
hit@k / mean_rank / per_query 明细，并与内置对照方 naive_topk（同
embedding 纯 top-k 余弦、同窗口、不经图扩散）对比——图结构（时间/
成员边 + residual_push 扩散）的检索增量由此单变量隔离。

资产纪律：
- evalset v1 冻结（X→Y 历史可比性根基）：只 import 复用其语料/查询/
  构建器/TopicEmbedder，不复制不修改；
- 全离线确定性：确定性正交 embedder + 显式递增 started_at（塑性时钟
  推进确定，无真实时钟/网络），轴内新语料用独立临时库随建随删；
- run_tuning(engine) 的 engine 是 v1 语料构建的引擎（基础抽取轴被测
  对象）；其余轴的辅助引擎继承同一 MemoryConfig——T1/遗忘等配置改
  动经 config 传导到全部轴（灵敏度校准的技术前提）。

轴即考纲（night18 五轴，本文件随步骤补全）：基础抽取（v1 题并入）/
间接联想 / 干扰竞争 / 等预算 / 动力学锚点。"已知改动会让分数动"
（灵敏度校准矩阵）是每轴有调优价值的前提，指针不动的轴修题或记无效。
"""
from __future__ import annotations

import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import evalset
from .engine import MemoryEngine, _dot
from .model import MemoryConfig
from .store import MemoryStore

TUNING_VERSION = "v2.0"
TUNING_CHANNEL = "eval2"
# 与 v1 同款确定性时钟：固定基准时刻 + 恒定 6h 间隔推进
TUNING_BASE_TIME = datetime(2026, 9, 15, 10, 0, 0, tzinfo=timezone.utc)
TUNING_STEP_SECONDS = evalset.EVAL_STEP_SECONDS
# 调优层与管线召回窗口一致
TUNING_LIMIT = evalset.EVAL_LIMIT


# ── 对照方 naive_topk（同 embedding 纯 top-k 余弦，不经图扩散）────


def naive_topk(engine: MemoryEngine, query_text: str, limit: int) -> list[tuple[int, float]]:
    """对照方检索：query 与各 turn user/assistant dense 的最大点积
    （与 engine._dense_seeds 同源打分），纯分数排序取 top-k。

    与 engine.recall 的唯一差异 = 无 residual_push 图扩散、无双 lane
    结构——两条检索路径的差值即"图结构的检索增量"。"""
    query = engine.embedder.embed(query_text)
    scored: list[tuple[int, float]] = []
    for turn in engine.store.load_turns():
        values = [
            _dot(query, vector)
            for vector in (turn.user_dense, turn.assistant_dense)
            if vector is not None
        ]
        value = max(values) if values else 0.0
        if value > 0.0:
            scored.append((turn.node_id, value))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:limit]


# ── 机械判分（hit@k / mean_rank，miss 记 limit+1，与 v1 同语义）──


def _score_rows(rows: list[dict], limit: int) -> dict:
    """per_query 行（ranks: topic→rank|None + hit_at_1/hit_at_3）→ 汇总指标。"""

    all_ranks = [
        rank if rank is not None else limit + 1
        for row in rows
        for rank in row["ranks"].values()
    ]
    return {
        "hit_at_1": (
            sum(1 for row in rows if row["hit_at_1"]) / len(rows) if rows else 0.0
        ),
        "hit_at_3": (
            sum(1 for row in rows if row["hit_at_3"]) / len(rows) if rows else 0.0
        ),
        "mean_rank": (sum(all_ranks) / len(all_ranks)) if all_ranks else 0.0,
        "per_query": rows,
    }


def _rank_of(order: list[int], node_id: int) -> int | None:
    return order.index(node_id) + 1 if node_id in order else None


# ── 轴 1 · 基础抽取轴（v1 题并入，import 复用不复制）─────────────


def run_basic_axis(engine: MemoryEngine, *, limit: int = TUNING_LIMIT) -> dict:
    """基础抽取轴：v1 语料 + v1 查询原样重跑（引擎侧）+ naive_topk 对照。

    引擎侧直接复用 evalset.run_eval 的 per_query 行（同口径同语义），
    对照方补同构行——v1 golden 门在调优层视角下继续生效。"""
    engine_result = evalset.run_eval(engine, limit=limit)
    naive_rows: list[dict] = []
    for query, expected in evalset.GOLDEN_QUERIES:
        topics = evalset._normalize_topics(expected)
        order = [node for node, _ in naive_topk(engine, query, limit)]
        ranks = {
            topic: _rank_of(order, evalset.TOPIC_NODE[topic]) for topic in topics
        }
        naive_rows.append({
            "query": query,
            "expected": list(topics),
            "ranks": ranks,
            "hit_at_1": ranks[topics[0]] == 1,
            "hit_at_3": all(
                rank is not None and rank <= 3 for rank in ranks.values()
            ),
        })
    return {
        "queries": engine_result["queries"],
        "turns": engine_result["turns"],
        "engine": _score_rows(engine_result["per_query"], limit),
        "naive_topk": _score_rows(naive_rows, limit),
    }


# ── 轴 2 · 间接联想轴（新中文语料：桥接记忆搭桥可达）─────────────
# 场景族（陪伴助手记忆语义）：cue → bridge → target 三 turn 相邻提交，
# 时间/成员图边串成链；查询只含 cue 主题词，与 target 记忆无词语重叠
# （确定性正交 embedder 下余弦恒 0）——naive_topk 结构性拿不到 target，
# 只有经图扩散（S→B→T 前向边 + hub 成员边）才可达。该黄金性质写进
# tests/test_memory_evalset2.py。桥接靠图边而非向量相似：bridge 文本
# 与查询亦无主题词重叠（不被直接播种，纯靠时间邻接承接扩散）。

ASSOC_TOPICS: tuple[str, ...] = (
    "考纲", "图书馆", "闹钟",        # 链 1：复习安排 → 图书馆占座 → 闹钟拨早
    "体检", "挂号", "报告",          # 链 2：体检预约 → 挂号 → 报告打印
    "乔迁", "家具", "甲醛",          # 链 3：乔迁打包 → 家具尺寸 → 甲醛检测
    "瑜伽", "理财", "邮轮",          # 链间填充（正交干扰，非任何查询目标）
)

# 提交序 = 列表序：cue/bridge/target 相邻 + 链间一个填充 turn
# （target 落偶数 node 位；assistant 文案恒定中性不含主题词）
ASSOC_TURNS: list[tuple[str, str]] = [
    ("考纲", "这学期要考纲梳理，复习进度有点慢"),
    ("图书馆", "上午去图书馆刷题，座位要趁早抢"),
    ("闹钟", "干脆把闹钟拨早一个小时，早上不赶时间"),
    ("瑜伽", "晚上练半小时瑜伽放松肩颈"),
    ("体检", "年度体检快到期了，想预约个时间"),
    ("挂号", "医院公众号上挂号，早上的号源最充足"),
    ("报告", "报告出来后记得去一楼机器上打印"),
    ("理财", "顺手把工资的一部分转到理财账户"),
    ("乔迁", "下个月乔迁新居，要开始打包东西"),
    ("家具", "新家先量好尺寸再下单家具"),
    ("甲醛", "入住前记得测一下甲醛浓度"),
    ("邮轮", "攒个年假计划坐邮轮出海"),
]

ASSISTANT2_TEXT = "好的，这些我都记下了。"

# 查询（只含 cue 主题词）→ 期望 target 主题；target node = 提交序位置
ASSOC_QUERIES: list[tuple[str, str]] = [
    ("考纲复习怎么安排更高效", "闹钟"),
    ("体检预约要提前多久", "报告"),
    ("乔迁打包从哪开始", "甲醛"),
]

ASSOC_NODE: dict[str, int] = {
    topic: index for index, (topic, _) in enumerate(ASSOC_TURNS)
}


def build_assoc_engine(
    store: MemoryStore,
    *,
    embedder=None,
    config: MemoryConfig | None = None,
) -> MemoryEngine:
    """间接联想轴语料按显式递增 started_at 序列 commit（确定性）。"""

    engine = MemoryEngine(
        store,
        embedder or evalset.TopicEmbedder(ASSOC_TOPICS),
        config or MemoryConfig(),
    )
    for index, (_topic, user_text) in enumerate(ASSOC_TURNS):
        started_at = (
            TUNING_BASE_TIME + timedelta(seconds=TUNING_STEP_SECONDS * index)
        ).isoformat()
        engine.commit_turn(
            TUNING_CHANNEL, user_text, ASSISTANT2_TEXT, started_at=started_at,
        )
    return engine


def run_indirect_axis(
    engine: MemoryEngine | None = None,
    *,
    config: MemoryConfig | None = None,
    limit: int = TUNING_LIMIT,
) -> dict:
    """间接联想轴：独立临时库建轴语料引擎（config 继承被测引擎）。"""

    effective_config = config or (engine.config if engine else None) or MemoryConfig()
    engine_rows: list[dict] = []
    naive_rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="isla-tuning-") as tmp:
        store = MemoryStore(Path(tmp) / "assoc.db")
        try:
            axis_engine = build_assoc_engine(store, config=effective_config)
            for query, target_topic in ASSOC_QUERIES:
                target_node = ASSOC_NODE[target_topic]
                hits = axis_engine.recall(query, limit=limit)
                order = [hit.node_id for hit in hits]
                engine_rank = _rank_of(order, target_node)
                engine_rows.append({
                    "query": query,
                    "expected": [target_topic],
                    "ranks": {target_topic: engine_rank},
                    "hit_at_1": engine_rank == 1,
                    "hit_at_3": engine_rank is not None and engine_rank <= 3,
                })
                naive_order = [
                    node for node, _ in naive_topk(axis_engine, query, limit)
                ]
                naive_rank = _rank_of(naive_order, target_node)
                naive_rows.append({
                    "query": query,
                    "expected": [target_topic],
                    "ranks": {target_topic: naive_rank},
                    "hit_at_1": naive_rank == 1,
                    "hit_at_3": naive_rank is not None and naive_rank <= 3,
                })
        finally:
            store.close()
    return {
        "queries": len(ASSOC_QUERIES),
        "turns": len(ASSOC_TURNS),
        "engine": _score_rows(engine_rows, limit),
        "naive_topk": _score_rows(naive_rows, limit),
    }


# ── 统一入口 ─────────────────────────────────────────────────────


def run_tuning(engine: MemoryEngine, *, limit: int = TUNING_LIMIT) -> dict:
    """调优层统一入口：各轴 hit@k / mean_rank / per_query + 对照方对比。

    engine 为 v1 语料构建的引擎（基础抽取轴被测对象）；其余轴的辅助
    引擎继承 engine.config（灵敏度校准四配置经此传导到全部轴）。"""

    return {
        "version": TUNING_VERSION,
        "limit": limit,
        "axes": {
            "basic_extraction": run_basic_axis(engine, limit=limit),
            "indirect_association": run_indirect_axis(
                config=engine.config, limit=limit
            ),
        },
    }
