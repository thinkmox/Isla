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

import math
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import evalset
from .engine import MemoryEngine, _dot
from .model import TEMPORAL_FORWARD, MemoryConfig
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
# 只有经图扩散（S→B→T 前向边 + hub 成员边）才可达。桥接靠图边而非向
# 量相似：bridge 文本与查询亦无主题词重叠（不被直接播种，纯靠时间邻
# 接承接扩散）。
#
# night18-t1-ranking 修题（原 12-turn 单库版弃用原因）：引擎 hub 节点
# id = turn_count+event 与奇数位 turn id 撞号，单库多链时奇数位桥接/
# 填充 turn 吸收邻接种子区的 hub 质量（实测污染位质量 ~0.13 对比目标
# 纯质量 ~0.03），读路径排序无法修复——每链改独立 3-turn 库（turn id
# 0..2，hub id 恒 ≥3，结构上无撞号）。每链双测量：fresh（新链，够达
# 性黄金性质）与 aged（+30d 中性 turn + 学小时级复发尺度：遗忘开时
# 久置链不可达、关时可达——遗忘开关的指针轴）。

ASSOC_CHAINS: tuple[tuple[str, str, str], ...] = (
    # (cue, bridge, target)：复习安排 → 图书馆占座 → 闹钟拨早 …
    ("考纲", "图书馆", "闹钟"),
    ("体检", "挂号", "报告"),
    ("乔迁", "家具", "甲醛"),
)

ASSOC_CHAIN_TURNS: dict[str, str] = {
    "考纲": "这学期要考纲梳理，复习进度有点慢",
    "图书馆": "上午去图书馆刷题，座位要趁早抢",
    "闹钟": "干脆把闹钟拨早一个小时，早上不赶时间",
    "体检": "年度体检快到期了，想预约个时间",
    "挂号": "医院公众号上挂号，早上的号源最充足",
    "报告": "报告出来后记得去一楼机器上打印",
    "乔迁": "下个月乔迁新居，要开始打包东西",
    "家具": "新家先量好尺寸再下单家具",
    "甲醛": "入住前记得测一下甲醛浓度",
}

ASSISTANT2_TEXT = "好的，这些我都记下了。"
# 久置测量用中性收尾 turn（不含任何主题词 → filler 向量，无直接播种）
ASSOC_AGING_TEXT = "今天就先聊到这里，改天再继续"
ASSOC_AGING_DAYS = 30
ASSOC_RECURRENCE_LEARNED: tuple[float, ...] = (3600.0, 7200.0)

# 查询（只含 cue 主题词）→ 期望 target 主题
ASSOC_QUERIES: list[tuple[str, str]] = [
    ("考纲复习怎么安排更高效", "闹钟"),
    ("体检预约要提前多久", "报告"),
    ("乔迁打包从哪开始", "甲醛"),
]


def build_assoc_engine(
    store: MemoryStore,
    chain: tuple[str, str, str],
    *,
    aged: bool = False,
    config: MemoryConfig | None = None,
) -> MemoryEngine:
    """单链语料按显式递增 started_at 序列 commit（确定性）。

    aged=True 时在 +30d 提交中性收尾 turn（把链上全部边老化 30d）并
    学小时级复发尺度（prepare_retrieval 语义的离线等价，与 v1 retention
    测试同手法）——遗忘开启时久置链不可达。"""

    engine = MemoryEngine(
        store,
        evalset.TopicEmbedder(tuple(topic for topic in chain if topic)),
        config or MemoryConfig(),
    )
    elapsed = 0.0
    for topic in chain:
        engine.commit_turn(
            TUNING_CHANNEL,
            ASSOC_CHAIN_TURNS[topic],
            ASSISTANT2_TEXT,
            started_at=(TUNING_BASE_TIME + timedelta(seconds=elapsed)).isoformat(),
        )
        elapsed += TUNING_STEP_SECONDS
    if aged:
        started_at = (
            TUNING_BASE_TIME
            + timedelta(seconds=elapsed + ASSOC_AGING_DAYS * 86400.0)
        ).isoformat()
        engine.commit_turn(
            TUNING_CHANNEL, ASSOC_AGING_TEXT, ASSISTANT2_TEXT, started_at=started_at,
        )
        for gap in ASSOC_RECURRENCE_LEARNED:
            engine._observe_recurrence(gap, credit=1.0)
    return engine


def _measure_assoc_side(engine: MemoryEngine, query: str, target_node: int,
                        naive: bool, limit: int) -> dict:
    """单链单侧判分行（naive=True 走对照方，否则走引擎召回）。"""

    if naive:
        order = [node for node, _ in naive_topk(engine, query, limit)]
    else:
        order = [hit.node_id for hit in engine.recall(query, limit=limit)]
    rank = _rank_of(order, target_node)
    return {
        "query": query,
        "expected": ["target"],
        "ranks": {"target": rank},
        "hit_at_1": rank == 1,
        "hit_at_3": rank is not None and rank <= 3,
    }


def run_indirect_axis(
    engine: MemoryEngine | None = None,
    *,
    config: MemoryConfig | None = None,
    limit: int = TUNING_LIMIT,
) -> dict:
    """间接联想轴：每链 fresh/aged 双测量（config 继承被测引擎）。"""

    effective_config = config or (engine.config if engine else None) or MemoryConfig()
    sides: dict[str, dict[str, list[dict]]] = {
        "fresh": {"engine": [], "naive_topk": []},
        "aged": {"engine": [], "naive_topk": []},
    }
    with tempfile.TemporaryDirectory(prefix="isla-tuning-") as tmp:
        for index, (query, target_topic) in enumerate(ASSOC_QUERIES):
            chain = ASSOC_CHAINS[index]
            target_node = 2  # 单链库内 S=0, B=1, T=2
            for aged in (False, True):
                side = "aged" if aged else "fresh"
                store = MemoryStore(Path(tmp) / f"assoc-{index}-{side}.db")
                try:
                    chain_engine = build_assoc_engine(
                        store, chain, aged=aged, config=effective_config
                    )
                    for naive in (False, True):
                        sides[side]["naive_topk" if naive else "engine"].append(
                            _measure_assoc_side(
                                chain_engine, query, target_node, naive, limit
                            )
                        )
                finally:
                    store.close()
    return {
        "queries": len(ASSOC_QUERIES),
        "turns_per_chain": len(ASSOC_CHAINS[0]),
        "aging_days": ASSOC_AGING_DAYS,
        "recurrence_learned": list(ASSOC_RECURRENCE_LEARNED),
        "fresh": {
            "engine": _score_rows(sides["fresh"]["engine"], limit),
            "naive_topk": _score_rows(sides["fresh"]["naive_topk"], limit),
        },
        "aged": {
            "engine": _score_rows(sides["aged"]["engine"], limit),
            "naive_topk": _score_rows(sides["aged"]["naive_topk"], limit),
        },
    }


# ── 轴 3 · 干扰竞争轴（同域近似干扰，0/N/K 档位排名衰减曲线）──────
# 场景族：目标记忆在前，K 条同域近似干扰在后；干扰向量 = α·e_target +
# β·e_i（受控相似度，确定性）——干扰与查询同域但指向不同内容。机械
# 判分：目标排名随干扰档位的衰减曲线（engine vs naive 同列）。

INTERFERE_TARGET_TOPIC = "项目验收"
INTERFERE_DISTRACTOR_TOPICS: tuple[str, ...] = (
    "项目章程", "项目预算", "项目复盘", "项目排期", "项目风险",
)
INTERFERE_TIERS: tuple[int, ...] = (0, 2, 5)
INTERFERE_QUERY = "上次项目验收的结论是什么"
INTERFERE_TARGET_TEXT = "项目验收通过了，客户当场签了字"
INTERFERE_ASSISTANT = "嗯，这条也记下了。"


class InterfereEmbedder:
    """干扰轴确定性 embedder：干扰向量与查询共享受控相似度 α。

    语料/查询文本 → 正交基或受控混合向量：目标词 → e_0；干扰词 i →
    α·e_0 + β·e_i（α²+β²=1 已单位化，L2 下即余弦）；未匹配 → filler。"""

    ALPHA = 0.8
    BETA = 0.6

    def __init__(self, distractors: tuple[str, ...]) -> None:
        self._distractors = tuple(distractors)
        self.dim = 2 + len(self._distractors)

    def _unit(self, index: int) -> tuple[float, ...]:
        vec = [0.0] * self.dim
        vec[index] = 1.0
        return tuple(vec)

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        alpha, beta = self.ALPHA, self.BETA
        norm = math.sqrt(alpha * alpha + beta * beta)
        out: list[tuple[float, ...]] = []
        for text in texts:
            index = next(
                (i for i, d in enumerate(self._distractors) if d in text), None
            )
            if index is not None:
                vec = [0.0] * self.dim
                vec[0] = alpha / norm
                vec[2 + index] = beta / norm
                out.append(tuple(vec))
            elif INTERFERE_TARGET_TOPIC in text:
                out.append(self._unit(0))
            else:
                out.append(self._unit(1))
        return out


def build_interfere_engine(
    store: MemoryStore,
    distractor_count: int,
    *,
    config: MemoryConfig | None = None,
) -> MemoryEngine:
    """干扰轴语料：目标记忆在前 + N 条同域近似干扰在后（确定性 commit）。"""

    distractors = INTERFERE_DISTRACTOR_TOPICS[:distractor_count]
    engine = MemoryEngine(store, InterfereEmbedder(distractors), config or MemoryConfig())
    turns = [(INTERFERE_TARGET_TOPIC, INTERFERE_TARGET_TEXT)] + [
        (topic, f"{topic}的文档我先归档到共享盘了") for topic in distractors
    ]
    for index, (_topic, user_text) in enumerate(turns):
        started_at = (
            TUNING_BASE_TIME + timedelta(seconds=TUNING_STEP_SECONDS * index)
        ).isoformat()
        engine.commit_turn(
            TUNING_CHANNEL, user_text, INTERFERE_ASSISTANT, started_at=started_at,
        )
    return engine


def run_interference_axis(
    engine: MemoryEngine | None = None,
    *,
    config: MemoryConfig | None = None,
    limit: int = TUNING_LIMIT,
) -> dict:
    """干扰竞争轴：0/N/K 干扰档位下目标排名衰减曲线（engine vs naive）。"""

    effective_config = config or (engine.config if engine else None) or MemoryConfig()
    per_tier: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="isla-tuning-") as tmp:
        for tier in INTERFERE_TIERS:
            store = MemoryStore(Path(tmp) / f"interfere-{tier}.db")
            try:
                tier_engine = build_interfere_engine(
                    store, tier, config=effective_config
                )
                hits = tier_engine.recall(INTERFERE_QUERY, limit=limit)
                engine_rank = _rank_of(
                    [hit.node_id for hit in hits], 0
                )
                naive_order = [
                    node for node, _ in naive_topk(tier_engine, INTERFERE_QUERY, limit)
                ]
                naive_rank = _rank_of(naive_order, 0)
                per_tier.append({
                    "tier": tier,
                    "turns": 1 + tier,
                    "engine_rank": engine_rank,
                    "naive_rank": naive_rank,
                })
            finally:
                store.close()
    return {
        "query": INTERFERE_QUERY,
        "target_topic": INTERFERE_TARGET_TOPIC,
        "tiers": list(INTERFERE_TIERS),
        "alpha": InterfereEmbedder.ALPHA,
        "engine_ranks": [row["engine_rank"] for row in per_tier],
        "naive_ranks": [row["naive_rank"] for row in per_tier],
        "per_tier": per_tier,
    }


# ── 轴 4 · 等预算轴（给定字符预算的上下文选择命中率）─────────────
# 场景族：相关目标记忆在前（旧），无关近期填充在后（新、长）。机械判
# 分：同一字符预算下，引擎序选择器（直答/权重优先，即 context_block
# 注入序）vs 尾部截断（最近优先）的目标命中率。

BUDGET_TARGET_TOPIC = "复查"
BUDGET_TARGET_TEXT = "复查约在下周三上午，记得空腹去抽血"
BUDGET_FILLER_TOPICS: tuple[str, ...] = (
    "聚会", "理发", "快递", "充电", "菜单", "路由",
)
BUDGET_FILLER_TEXTS: dict[str, str] = {
    "聚会": "周末聚会定在朋友新家，大家商量着每人带一道菜，饭后还有桌游环节，估计要玩到半夜才散场",
    "理发": "理发店办卡后每次都要提前两天预约，周六上午人多最好避开，常去的老师只在一三五值班",
    "快递": "快递柜放满了会转到代收点，取件码别删，大件包裹直接放前台签收，晚上回去顺手带上楼",
    "充电": "充电宝在客厅抽屉第二个格子里，阅读器的线在书房架子上，出行前一夜记得全部充满电",
    "菜单": "菜单定了六菜一汤，冷菜提前两小时备好，硬菜最后出锅，记得给不吃香菜的人单独留一份",
    "路由": "路由器重启后要等三分钟再连，访客网络的密码是门牌号后四位，信号差就把信道换到十一",
}
BUDGET_QUERY = "复查要做什么准备"
BUDGET_ASSISTANT = "好，这条记下了。"
BUDGET_FILLER_TIERS: tuple[int, ...] = (2, 4, 6)


def _turn_cost(user_text: str, assistant_text: str) -> int:
    """等预算口径：一条 turn 的上下文字符成本（user + assistant 全文）。"""
    return len(user_text) + len(assistant_text)


def build_budget_engine(
    store: MemoryStore,
    filler_count: int,
    *,
    config: MemoryConfig | None = None,
) -> MemoryEngine:
    """等预算轴语料：目标在前（旧）+ filler_count 条近期长填充在后。"""

    topics = (BUDGET_TARGET_TOPIC,) + BUDGET_FILLER_TOPICS[:filler_count]
    engine = MemoryEngine(
        store, evalset.TopicEmbedder(topics), config or MemoryConfig()
    )
    turns = [(BUDGET_TARGET_TOPIC, BUDGET_TARGET_TEXT)] + [
        (topic, BUDGET_FILLER_TEXTS[topic])
        for topic in BUDGET_FILLER_TOPICS[:filler_count]
    ]
    for index, (_topic, user_text) in enumerate(turns):
        started_at = (
            TUNING_BASE_TIME + timedelta(seconds=TUNING_STEP_SECONDS * index)
        ).isoformat()
        engine.commit_turn(
            TUNING_CHANNEL, user_text, BUDGET_ASSISTANT, started_at=started_at,
        )
    return engine


def _select_under_budget(
    ordered_texts: list[tuple[int, str, str]], budget: int
) -> list[int]:
    """按给定顺序装入预算（整体超预算的条目跳过，不截断单条）。"""

    used = 0
    selected: list[int] = []
    for node_id, user_text, assistant_text in ordered_texts:
        cost = _turn_cost(user_text, assistant_text)
        if used + cost <= budget:
            selected.append(node_id)
            used += cost
    return selected


def run_budget_axis(
    engine: MemoryEngine | None = None,
    *,
    config: MemoryConfig | None = None,
    limit: int = TUNING_LIMIT,
) -> dict:
    """等预算轴：预算内引擎序选择器 vs 尾部截断的目标命中率。"""

    effective_config = config or (engine.config if engine else None) or MemoryConfig()
    per_scenario: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="isla-tuning-") as tmp:
        for filler_count in BUDGET_FILLER_TIERS:
            store = MemoryStore(Path(tmp) / f"budget-{filler_count}.db")
            try:
                scen_engine = build_budget_engine(
                    store, filler_count, config=effective_config
                )
                turns = {
                    turn.node_id: turn for turn in scen_engine.store.load_turns()
                }
                filler_costs = [
                    _turn_cost(
                        turns[node].user_text, turns[node].assistant_text
                    )
                    for node in range(1, filler_count + 1)
                ]
                budget = sum(filler_costs)  # 预算=全部近期填充成本之和
                hits = scen_engine.recall(BUDGET_QUERY, limit=limit)
                engine_order = [
                    (hit.node_id, turns[hit.node_id].user_text,
                     turns[hit.node_id].assistant_text)
                    for hit in hits
                ]
                tail_order = [
                    (node, turns[node].user_text, turns[node].assistant_text)
                    for node in sorted(turns, key=lambda n: turns[n].started_at,
                                       reverse=True)
                ]
                engine_selected = _select_under_budget(engine_order, budget)
                tail_selected = _select_under_budget(tail_order, budget)
                engine_included = 0 in engine_selected
                tail_included = 0 in tail_selected
                per_scenario.append({
                    "fillers": filler_count,
                    "budget_chars": budget,
                    "engine_included": engine_included,
                    "tail_included": tail_included,
                })
            finally:
                store.close()
    total = len(per_scenario)
    return {
        "query": BUDGET_QUERY,
        "target_topic": BUDGET_TARGET_TOPIC,
        "filler_tiers": list(BUDGET_FILLER_TIERS),
        "engine_included_rate": (
            sum(1 for row in per_scenario if row["engine_included"]) / total
        ),
        "tail_truncation_included_rate": (
            sum(1 for row in per_scenario if row["tail_included"]) / total
        ),
        "per_scenario": per_scenario,
    }


# ── 轴 5 · 动力学锚点轴（行为断言指标化：pass/fail + 数值）────────
# 三个锚点直测写路径动力学（读路径之外的调优前提）：
# - 遗忘锚：retention 生存函数对 age 单调不增；久置边可及性 < 1
#   （forgetting_enabled=False 时恒 1，锚点如实记 fail——开关归因）。
# - 复固锚：重逢（新 turn 携带两端外部种子）后边权重回升、
#   last_support 推进（renewal 部分再固化）。
# - 门控锚：被历史完全预测的 cue（surprise 残差 0 → write_gain<=0）
#   不写新印迹（无新时间边/无新 hub），既有边只适应。

ANCHOR_FORGETTING_TOPICS: tuple[str, ...] = ("晨跑", "拉伸")
ANCHOR_RECONS_TOPICS: tuple[str, ...] = ("健身", "饮食")
ANCHOR_GATING_TOPICS: tuple[str, ...] = ("橘子", "香蕉")
ANCHOR_ASSISTANT = "嗯嗯，先记着。"


def _commit_series(
    engine: MemoryEngine, texts: list[str], gaps_seconds: list[float]
) -> None:
    """按给定间隔序列 commit 文本列表（显式 started_at，确定性）。"""

    elapsed = 0.0
    for index, text in enumerate(texts):
        if index > 0:
            elapsed += gaps_seconds[index - 1]
        started_at = (
            TUNING_BASE_TIME + timedelta(seconds=elapsed)
        ).isoformat()
        engine.commit_turn(TUNING_CHANNEL, text, ANCHOR_ASSISTANT, started_at=started_at)


def _forward_edge(engine: MemoryEngine, source: int, target: int):
    edge_id = engine._lookup.get((TEMPORAL_FORWARD, source, target))
    return engine._edges[edge_id] if edge_id is not None else None


def _run_forgetting_anchor(config: MemoryConfig) -> dict:
    ages = (0.0, 86400.0, 7 * 86400.0, 30 * 86400.0, 180 * 86400.0)
    with tempfile.TemporaryDirectory(prefix="isla-tuning-") as tmp:
        store = MemoryStore(Path(tmp) / "anchor-forget.db")
        try:
            engine = MemoryEngine(
                store,
                evalset.TopicEmbedder(ANCHOR_FORGETTING_TOPICS),
                config,
            )
            _commit_series(
                engine,
                ["晨跑五公里的配速怎么提", "拉伸要在运动后做还是运动前做", "换季衣物收纳有什么窍门"],
                [6 * 3600.0, 30 * 86400.0],
            )
            # 学到小时级复发尺度（prepare_retrieval 语义的离线等价）
            engine._observe_recurrence(3600.0, credit=1.0)
            engine._observe_recurrence(7200.0, credit=1.0)
            survivals = [engine.recurrence_survival(age) for age in ages]
            monotone = all(
                before >= after for before, after in zip(survivals, survivals[1:])
            )
            edge = _forward_edge(engine, 0, 1)
            retention = engine.retention_factor(edge) if edge else None
            return {
                "pass": bool(monotone and retention is not None and retention < 1.0),
                "survival_ages_seconds": list(ages),
                "survival_values": survivals,
                "monotone_nonincreasing": monotone,
                "old_edge_retention": retention,
                "forgetting_enabled": config.forgetting_enabled,
            }
        finally:
            store.close()


def _run_reconsolidation_anchor(config: MemoryConfig) -> dict:
    with tempfile.TemporaryDirectory(prefix="isla-tuning-") as tmp:
        store = MemoryStore(Path(tmp) / "anchor-recons.db")
        try:
            engine = MemoryEngine(
                store,
                evalset.TopicEmbedder(ANCHOR_RECONS_TOPICS),
                config,
            )
            _commit_series(
                engine,
                ["健身后补充蛋白质的效果最好", "饮食里碳水比例怎么安排合理", "今晚想早点休息"],
                [6 * 3600.0, 6 * 3600.0],
            )
            edge = _forward_edge(engine, 0, 1)
            weight_before = edge.weight
            support_before = edge.last_support_seconds
            # 重逢：新 turn 的 pre-turn 召回同时命中两端（外部种子语义）
            gap = 86400.0
            started_at = (
                TUNING_BASE_TIME + timedelta(seconds=12 * 3600.0 + gap)
            ).isoformat()
            engine.commit_turn(
                TUNING_CHANNEL,
                "今晚想早点休息",
                ANCHOR_ASSISTANT,
                started_at=started_at,
                evidence={0: 1.0, 1: 1.0},
            )
            return {
                "pass": bool(
                    edge.weight > weight_before
                    and edge.last_support_seconds > support_before
                ),
                "weight_before": weight_before,
                "weight_after": edge.weight,
                "last_support_before": support_before,
                "last_support_after": edge.last_support_seconds,
            }
        finally:
            store.close()


def _run_gating_anchor(config: MemoryConfig) -> dict:
    with tempfile.TemporaryDirectory(prefix="isla-tuning-") as tmp:
        store = MemoryStore(Path(tmp) / "anchor-gate.db")
        try:
            engine = MemoryEngine(
                store,
                evalset.TopicEmbedder(ANCHOR_GATING_TOPICS),
                config,
            )
            repeat_text = "橘子买多了放冰箱能存多久"
            _commit_series(
                engine,
                [repeat_text, "香蕉皮放黑了还能不能吃", repeat_text],
                [6 * 3600.0, 6 * 3600.0],
            )
            cue = engine.embedder.embed(repeat_text)
            write_gain = engine._query_surprise(
                engine.store.load_turns()[:2], cue
            )
            new_engram_edges = sum(
                1 for edge in engine._edges.values() if edge.created_event == 2
            )
            prior_engram_edges = sum(
                1 for edge in engine._edges.values() if edge.created_event == 1
            )
            gated_hubs = sum(
                1 for hub in engine.hubs.values() if hub.created_event == 2
            )
            return {
                "pass": bool(
                    write_gain == 0.0
                    and new_engram_edges == 0
                    and gated_hubs == 0
                    and prior_engram_edges > 0
                ),
                "write_gain": write_gain,
                "new_engram_edges": new_engram_edges,
                "gated_hubs": gated_hubs,
                "prior_engram_edges": prior_engram_edges,
            }
        finally:
            store.close()


def run_anchors_axis(
    engine: MemoryEngine | None = None,
    *,
    config: MemoryConfig | None = None,
) -> dict:
    """动力学锚点轴：遗忘/复固/门控三锚的行为断言指标化。"""

    effective_config = config or (engine.config if engine else None) or MemoryConfig()
    return {
        "forgetting": _run_forgetting_anchor(effective_config),
        "reconsolidation": _run_reconsolidation_anchor(effective_config),
        "gating": _run_gating_anchor(effective_config),
    }


# ── 统一入口 ─────────────────────────────────────────────────────


def run_tuning(engine: MemoryEngine, *, limit: int = TUNING_LIMIT) -> dict:
    """调优层统一入口：五轴 hit@k / mean_rank / per_query + 对照方对比。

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
            "interference": run_interference_axis(
                config=engine.config, limit=limit
            ),
            "budget": run_budget_axis(config=engine.config, limit=limit),
            "dynamic_anchors": run_anchors_axis(config=engine.config),
        },
    }
