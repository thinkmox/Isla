"""图记忆引擎：写路径（turn 提交 + 时间边 + 边级塑性学习）。

参照 isla-core plugins/memory/domain/graph.py 移植（保真简化，无 numpy）：
- 三态（weight/resource/plasticity_threshold）在边级；每次学习刺激走
  _stimulate_edge：resource·=exp(−activity)、threshold←threshold+(1−threshold)·(−expm1(−activity²))；
- 资格因子 eligibility=resource·(−expm1(−drive))、drive=activity·max(activity−threshold,0)；
- commit 按真实间隔推进 plasticity_clock.elapsed_seconds 并 _recover_plasticity
  （resource_tau=exp((short+long)/2)、threshold_tau=exp(long)，由对数间隔在线导出）；
- retention = 在线双对数正态复发生存函数 recurrence_survival(age)（forgetting 开关）；
- 出边权重按预算归一：前向 recurrent_budget，反向 reverse_temporal_ratio×recurrent_budget。

Isla 简化（转记 docs/memory.md）：
- support 集对齐原版 entmax15 自适应稀疏投影（night17 移植，stdlib
  二分实现，_integrated/_support_set 同源；activity^activation_power
  ×log1p(活跃数) 后投影）；
- 事件活动场 = 当前节点 1.0 + 邻居按 effective_weight 峰值归一 max 融合
  （时间边学习后构造）；时间边写路径上一 turn 延续值由 continuation
  belief 在线估计（night17 dense-only 移植，首 turn 回退 0.5）；
- 无扩散/召回（e2-recall-inject 引入）；
- 负间隔钳制为 0（常规设计 raise；Isla 单进程写路径选择钳制）；
- 读路径零突变：全部学习只发生在 commit_turn 内。
"""
from __future__ import annotations

import heapq
import json
import logging
import math
import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime

from .embedder import Embedder
from .model import (
    MEMBERSHIP,
    TEMPORAL_BACKWARD,
    TEMPORAL_FORWARD,
    DiffusionOutcome,
    Edge,
    HubRecord,
    MemoryConfig,
    PlasticityClock,
    RecallDiagnostics,
    RecallHit,
    Turn,
)
from . import sparse
from .store import MemoryStore

# 首 turn 延续回退值（night17 起 CONTINUATION_ACTIVITY 退役为回退值：
# 非首 turn 由 _continuation_belief 在线估计；与原版无 cue 回退
# SeedEvidence((),{},0.5,0.5,1.0) 的 0.5 同语义）
CONTINUATION_ACTIVITY = 0.5
# 新颖度回退值（night17 起 SURPRISE_GAIN 退役为首 turn 回退值：非首
# turn 由 _query_surprise 在线估计；与原版"无可用通道返回 1.0"一致）
SURPRISE_GAIN = 1.0
# 注入预算：context block 超长截断（照搬 MemoryConfig.inject_max_chars）
INJECT_MAX_CHARS = 12_000
# 外部种子持久化键（metadata 表，JSON）
EXTERNAL_SEED_STATE_KEY = "external_seed_state"
# burst 边界阈值（night19-burst-context，Isla 规则）：相邻 turn 对的
# dense-only continuation 低于此值即截断 burst 成员向前扩展
# （原版 burst 推理含 context_dependence 全套，Isla 只取连续区间截断
# ——完整推理留 night20 评估，偏离记 docs/memory.md #11）
BURST_CONTINUATION_THRESHOLD = 0.5
# hub 序号空间墙（night19-hub-id）：turn 节点 id 连续递增自 [0,1e6)，
# hub 一律分配在 [1e6,∞) 且按 max(现有 hub)+1 单调续接——新分配的 hub
# id 与存量/后续 turn id 结构性无撞（常规设计 turn_count+event + 增长时
# 重映射 hub id；Isla 持久库不重映射，改用 id 空间分段）。存量老 hub
# id 原样保留不迁移（迁移工具留 night20 评估）。
HUB_NODE_BASE = 1_000_000

# ── 扩散预算面（recall-freeze-remediation 阶段1）────────────────
# 时间检查节拍：每 N 次 pop 或每 M 次 push 查一次 monotonic（每 pop
# 查一次的 syscall 成本在小图上占比可观；256/4096 档下预算过冲上限
# = 一档的耗时，远小于预算量级）。residual_mass 的低频 fsum 校准挂
# 同一节拍——禁止每 pop 全量 fsum（O(S)/pop 冻结成因之一）。
_DIFFUSION_TIME_CHECK_POPS = 256
_DIFFUSION_TIME_CHECK_PUSHES = 4096

# 优化版扩散（diffusion_impl="optimized"，方案A批量回注）参数：每 N
# 次 pop 把累积的 scalar 回注池向当前残差 top-K 种子按 π 比例结算一次
# （近似——动力学偏离与对拍证据记 docs/memory.md）。
_OPTIMIZED_RESEED_BATCH_POPS = 64
_OPTIMIZED_RESEED_TOP_K = 16

logger = logging.getLogger(__name__)


def _parse_time(value: str) -> datetime:
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    return datetime.fromisoformat(text)


def _format_event_time(timestamp: datetime, now: datetime) -> str:
    """night32-time-memory：hit/事件卡 t= 三档时刻格式化（绝对 + 相对）。

    Δ<48h → 「%m-%d %H:%M（N小时前）」；Δ<60 天 → 「%m-%d（N天前）」；
    更老（典型=跨年）→ 「%Y-%m-%d（N天前）」——60 天内跨年仍属「近」
    段按第二档（顺序判定，行为确定）。N 取 floor；时刻晚于 now（时钟
    偏差）按 0 计。naive/aware 混排以 now 的时区补齐（存量库两种都
    有，本地语义）。"""
    ts = (timestamp if timestamp.tzinfo is not None
          else timestamp.replace(tzinfo=now.tzinfo))
    delta_s = max(0.0, (now - ts).total_seconds())
    if delta_s < 48 * 3600:
        return f"{ts:%m-%d %H:%M}（{int(delta_s // 3600)}小时前）"
    if delta_s < 60 * 86400:
        return f"{ts:%m-%d}（{int(delta_s // 86400)}天前）"
    return f"{ts:%Y-%m-%d}（{int(delta_s // 86400)}天前）"


def _query_type(text: str) -> str:
    """查询长度分型（recall-freeze 阶段5.1 诊断维度）：empty/short/
    medium/long——长 wake 查询与短消息的压力画像可区分。"""

    n = len(text.strip())
    if n == 0:
        return "empty"
    if n < 32:
        return "short"
    if n < 128:
        return "medium"
    return "long"


def _conversation_turn(turn: Turn) -> bool:
    """Exclude legacy task instructions without deleting their graph history."""
    prefixes = ("【定时播报任务】", "【后台探索任务】", "定时时间到了")
    return not any(line.strip().startswith(prefixes)
                   for line in turn.user_text.splitlines()[:3])


def _unit(vector: tuple[float, ...]) -> tuple[float, ...] | None:
    """L2 归一；零向量返回 None（Isla 防御，对应原版 has_dense 检查）。"""

    norm = math.sqrt(math.fsum(x * x for x in vector))
    if norm == 0.0:
        return None
    return tuple(x / norm for x in vector)


def _dense_scores(
    turns: list[Turn], cue: tuple[float, ...]
) -> list[float]:
    """当前 cue 对全部历史 turn 的 user/assistant dense 最大点积分布
    （照搬 features.py dense_scores 的单史映射，与 recall._dense_seeds
    同源打分）。无向量的 turn 记 0.0（原版 mask 语义）。"""

    scores: list[float] = []
    for turn in turns:
        available = [
            _dot(cue, vector)
            for vector in (turn.user_dense, turn.assistant_dense)
            if vector is not None
        ]
        scores.append(max(available) if available else 0.0)
    return scores


def _time_prior(turns: list[Turn], gap: float | None) -> float:
    """照搬 features.py time_prior：已提交间隔经验分布的平滑 CDF。

    time_prior=(#{g≥gap}+0.5)/(n+1)，g=历史 inter_gap_seconds 序列
    （首 turn 无间隔不计）；首 turn/无 gap/无历史间隔 → 0.5。
    """

    if gap is None:
        return 0.5
    observed = [
        turn.inter_gap_seconds
        for turn in turns
        if turn.inter_gap_seconds is not None
    ]
    if not observed:
        return 0.5
    count = sum(1 for value in observed if value >= gap)
    return (count + 0.5) / (len(observed) + 1.0)


def _log_evidence(observed: float, background: list[float]) -> float:
    """照搬 features.py _log_evidence：观测值超越历史分布的经验 p 值
    经 (1−ln p)/2 变换为对数证据（自然对数）。"""

    probability = (
        sum(1 for value in background if value >= observed) + 1.0
    ) / (len(background) + 1.0)
    return math.log((1.0 - math.log(probability)) / 2.0)


def _sigmoid(value: float) -> float:
    """照搬 features.py _sigmoid（数值稳定形式）。"""

    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    inverse = math.exp(value)
    return inverse / (1.0 + inverse)


def _dense_only_continuation(
    turns: list[Turn],
    gap: float | None,
    cue_dense: tuple[float, ...],
) -> float:
    """night17 dense-only continuation 公式（time_prior + dense 证据
    → sigmoid）。burst 边界判定与 burst_context_enabled=False 分支共
    用（单史映射 context=unit(上一 turn user_dense)，原文语义面）。"""

    if not turns:
        return CONTINUATION_ACTIVITY
    prior = _time_prior(turns, gap)
    evidence = 0.0
    background = _dense_scores(turns, cue_dense)
    last = turns[-1]
    context = (
        _unit(last.user_dense) if last.user_dense is not None else None
    )
    if context is not None and background:
        observed = _dot(cue_dense, context)
        evidence = _log_evidence(observed, background)
    return _sigmoid(math.log(prior / (1.0 - prior)) + evidence)


def _entmax15(values: list[float]) -> tuple[tuple[int, float], ...]:
    """照搬 graph.py _entmax15（纯 stdlib 改写）：投影到自适应稀疏单纯形。

    α=1.5、exponent=1/(α−1)=2.0；固定 80 次二分求阈值（无容差循环，
    确定性）；终值 max(0.5·(x−upper),0)**2 后和归一；支持集 = 严格 >0
    的项（含 ~1e-32 量级数值残差，与原实现一致，不是 bug）。空/全零
    输入返回 ()（Isla 防御；原版 numpy 输入下全零会得到均匀分布，
    Isla 写路径不投影空场，偏离记录 docs/memory.md #6）。
    """

    if not values or all(value == 0.0 for value in values):
        return ()
    alpha = 1.5
    exponent = 1.0 / (alpha - 1.0)
    lower = min(values) - exponent
    upper = max(values)
    for _ in range(80):
        threshold = (lower + upper) / 2.0
        total = math.fsum(
            max((alpha - 1.0) * (value - threshold), 0.0) ** exponent
            for value in values
        )
        if total > 1.0:
            lower = threshold
        else:
            upper = threshold
    projected = [
        max((alpha - 1.0) * (value - upper), 0.0) ** exponent
        for value in values
    ]
    total = math.fsum(projected)
    return tuple(
        (index, value / total)
        for index, value in enumerate(projected)
        if value > 0.0
    )


class MemoryEngine:
    """把提交的 turn 写成时间边图，并在边级做有界塑性学习。"""

    def __init__(
        self,
        store: MemoryStore,
        embedder: Embedder,
        config: MemoryConfig,
    ) -> None:
        config.validate()
        self.store = store
        self.embedder = embedder
        self.config = config
        self.clock: PlasticityClock = store.get_or_init_clock()
        self._edges: dict[int, Edge] = {}
        self._lookup: dict[tuple[int, int, int], int] = {}
        self._adjacency: dict[int, list[int]] = {}
        for edge in store.load_edges():
            if edge.edge_id is None:
                continue
            self._edges[edge.edge_id] = edge
            self._lookup[(edge.kind, edge.source, edge.target)] = edge.edge_id
            self._adjacency.setdefault(edge.source, []).append(edge.edge_id)
            if edge.kind == MEMBERSHIP:
                self._adjacency.setdefault(edge.target, []).append(edge.edge_id)
        # 查询方持有的外部种子（query-owned evidence）；召回接入后由
        # pre-turn 查询填充，commit 学习用它写 independent 信用
        self.current_external: dict[int, float] = {}
        self.current_event: int | None = None
        # opt9-memory-batch：commit_turn 内的边级更新先收集，收尾一次
        # update_edges 批量落盘（语义零变：边终态与落盘时机无关）
        self._pending_edge_updates: list[Edge] = []
        self.last_external_seed_seconds: dict[int, float] = {}
        raw_state = store.get_metadata(EXTERNAL_SEED_STATE_KEY)
        if raw_state:
            self.last_external_seed_seconds = {
                int(node): float(seconds)
                for node, seconds in json.loads(raw_state)
            }
        self.hubs: dict[int, HubRecord] = {
            hub.node_id: hub for hub in store.load_hubs()
        }
        # night22-turns-cache：引擎内增量 turns 缓存（__init__ 首次全量
        # 读库建缓存，commit_turn 原地追加——修 commit_turn 每次
        # load_turns 全量读库的 O(N²) ingest；单进程契约（#9，无并发
        # 写）下缓存与 store 一致。等价性：缓存内容 = store.load_turns()
        # 返回内容（同库同值），node_id 分配/gap/continuation/burst/
        # surprise 消费点逐位不变。store.load_turns 公共 API 零改动
        # （bench/audit/CLI/迁移工具继续全量语义）；重启续接由 __init__
        # 重建缓存保证。
        self._turns: list[Turn] = store.load_turns()
        # recall-freeze 诊断留据（阶段1/5.1）：最近一次扩散与召回的结
        # 算面，供 MemoryBreaker 慢调用计数与观测消费（引擎不认识
        # breaker，只产出事实）
        self.last_diffusion: DiffusionOutcome | None = None
        self.last_recall: RecallDiagnostics | None = None
        self._last_seed_count_before = 0

    # ── 写路径 ────────────────────────────────────────────────────

    def commit_turn(
        self,
        channel: str,
        user_text: str,
        assistant_text: str,
        started_at: str | None = None,
        evidence: dict[int, float] | None = None,
        reserve: dict[int, float] | None = None,
    ) -> Turn:
        """提交一个回合：embed → turn 节点 → 时钟推进 → 时间边学习 → hub。

        evidence 为 pre-turn 召回的直接命中分（RetrievalTicket 语义的
        内存简化）：作为查询方外部种子驱动本轮学习与信用记账。
        reserve 为 pre-turn 召回的扩散回稳分布（night19-query-diffusion，
        原版 learn() 的 DiffusionResult.reserve 语义）：峰值归一后 max
        融合进事件活动场与 hub 活动场（照搬 graph.py _event_activity
        的 diffusion 段）；缺省 None 时与无 reserve 行为逐位一致
        （零回归基线）。外部种子信用记账（evidence）语义不变；reserve
        节点不进 observed 集（原版 observed = event ∪ seed 节点，
        扩散到达节点走 recurrent 信用）。"""

        # turns 消费点（previous/gap/node_id/continuation/burst/
        # surprise）走引擎内缓存（night22-turns-cache，与全量读库逐位
        # 等价——见 __init__ 注记）
        turns = self._turns
        previous = turns[-1] if turns else None
        start_dt = _parse_time(started_at) if started_at else datetime.now().astimezone()
        gap: float | None = None
        if previous is not None:
            gap = max(0.0, (start_dt - _parse_time(previous.started_at)).total_seconds())

        # embed 批量完成（缓存由注入的 embedder 负责）
        vectors = self.embedder.embed_batch([user_text, assistant_text])
        if len(vectors) != 2:
            raise RuntimeError("embedding 返回数量与输入不一致")

        # continuation/surprise（night17 移植）：在写当前 turn 前计算
        # （只读已提交状态）；首 turn 回退 0.5 / 1.0。night19：burst
        # 开（默认）时 continuation 携带查询词项（BM25 证据项）
        continuation = self._continuation_belief(
            turns,
            gap,
            vectors[0],
            cue_terms=(
                sparse.tokenize(user_text)
                if self.config.burst_context_enabled
                else None
            ),
        )
        write_gain = self._query_surprise(turns, vectors[0])

        node_id = previous.node_id + 1 if previous is not None else 0
        committed_at = datetime.now().astimezone().isoformat()
        turn = Turn(
            node_id=node_id,
            turn_id=f"turn-{node_id}",
            channel=channel,
            user_text=user_text,
            assistant_text=assistant_text,
            user_dense=vectors[0],
            assistant_dense=vectors[1],
            started_at=started_at or committed_at,
            committed_at=committed_at,
            inter_gap_seconds=gap,
        )
        self.store.upsert_turn(turn)
        # 落库成功即入缓存（与"下次 commit 前全量重读"语义逐位等价：
        # 若后续学习步抛错，store 与缓存都已含本 turn，重试/续跑的
        # node_id 分配不漂移）
        self._turns.append(turn)

        # 事件活动场：当前 1.0 + 上一 turn 延续（公式值）+ 查询方种子融合
        activity: dict[int, float] = {}
        if previous is not None:
            activity[previous.node_id] = continuation
        activity[node_id] = 1.0
        for seed_node, seed_value in (evidence or {}).items():
            if seed_value > 0.0:
                activity[seed_node] = max(
                    activity.get(seed_node, 0.0), min(1.0, seed_value)
                )
        observed = set(activity)
        # 查询期扩散 reserve 融合（night19-query-diffusion，照搬原版
        # _event_activity 的 diffusion 段：峰值归一后 max 融合；observed
        # 不含 reserve-only 节点——信用走 recurrent 面）
        self._fuse_reserve(activity, reserve)

        # 1. 按真实间隔推进塑性时钟
        self.clock.elapsed_seconds += gap or 0.0
        self._observe_gap(gap or 0.0)
        self.store.save_clock(self.clock)
        self.current_event = node_id

        # 2. 登记外部种子并在线学习复发间隔（prepare_retrieval 语义）
        self._prepare_event(node_id, evidence)

        # 3. 适应已暴露的时间边（活动节点的既有出边，Oja/LTD + 刺激）
        self._adapt_temporal_relations(node_id, activity, observed)

        # 4. 写当前事件的时间边（过去→当前 前向/反向）
        integrated = self._integrated(activity)
        self._update_temporal(
            node_id,
            integrated,
            observed,
            continuation=continuation if previous is not None else 0.0,
            write_gain=write_gain,
        )

        # 5. 时间边学习后：事件印迹 hub（成员边共适应 + 新 hub 写入）
        self._learn_episodic_hub(
            node_id, observed, write_gain=write_gain, reserve=reserve
        )
        # 6. 批量落盘本轮全部边级更新（单事务；opt9-memory-batch）
        self.store.update_edges(self._pending_edge_updates)
        self._pending_edge_updates.clear()
        return turn

    def _queue_edge_update(self, edge: Edge) -> None:
        """就地收集边级更新，commit_turn 收尾一次批量落盘。"""
        self._pending_edge_updates.append(edge)

    def _prepare_event(
        self, event: int, evidence: dict[int, float] | None
    ) -> None:
        """照搬 prepare_retrieval：只把查询方种子记为独立复发证据。"""

        direct = {
            node: value
            for node, value in (evidence or {}).items()
            if value > 0.0
        }
        self.current_external = dict(direct)
        self.current_external[event] = 1.0
        for node_id, credit in self.current_external.items():
            if node_id == event:
                continue
            previous = self.last_external_seed_seconds.get(node_id)
            if previous is not None:
                self._observe_recurrence(
                    self.clock.elapsed_seconds - previous, credit
                )
            self.last_external_seed_seconds[node_id] = self.clock.elapsed_seconds
        self.store.set_metadata(
            EXTERNAL_SEED_STATE_KEY,
            json.dumps(sorted(self.last_external_seed_seconds.items())),
        )

    def _continuation_belief(
        self,
        turns: list[Turn],
        gap: float | None,
        cue_dense: tuple[float, ...],
        cue_terms: dict[str, int] | None = None,
    ) -> float:
        """continuation_belief 移植（features.py L176-196）。

        burst_context_enabled=False（关）：night17 dense-only 单史映射
        原样——context=unit(上一 turn user_dense)，无 BM25 证据项
        （与 night17/18 逐位一致）。True（开，默认）：上下文升级为
        burst 成员加权融合（dense=unit(Σwᵢ·user_denseᵢ)、词项面
        Σwᵢ·termsᵢ，照原版 build_context；边界与权重规则为 Isla 决
        定，偏离记 docs/memory.md #11），log_evidence 在
        dense 项外补 bm25_document_score(query_terms, context_terms)
        项（照原版 L193，背景分布 = 全库 per-turn bm25_scores）。
        空历史回退 0.5（原版无 cue 回退同语义）。只读已提交状态。"""

        if not turns:
            return CONTINUATION_ACTIVITY
        if not self.config.burst_context_enabled:
            return _dense_only_continuation(turns, gap, cue_dense)
        time_prior = _time_prior(turns, gap)
        log_evidence = 0.0
        background = _dense_scores(turns, cue_dense)
        context_dense, context_terms = self._burst_context(turns)
        if context_dense is not None and background:
            observed = _dot(cue_dense, context_dense)
            log_evidence = _log_evidence(observed, background)
        if cue_terms and context_terms:
            documents = [
                sparse.turn_terms(turn.user_text, turn.assistant_text)
                for turn in turns
            ]
            bm25_background = sparse.bm25_scores(documents, cue_terms)
            observed = sparse.bm25_document_score(
                documents, cue_terms, context_terms
            )
            log_evidence += _log_evidence(observed, bm25_background)
        odds = math.log(time_prior / (1.0 - time_prior)) + log_evidence
        return _sigmoid(odds)

    def _burst_members(self, turns: list[Turn]) -> list[int]:
        """burst 成员边界（Isla 规则，偏离记 #11）：自末 turn 起向前
        连续扩展；相邻 turn 对（i 对 i-1）的 dense-only continuation
        （时间先验 + dense 证据，原 night17 公式）低于
        BURST_CONTINUATION_THRESHOLD 即截断。确定性、只读已提交状态、
        与查询 cue 无关（上下文侧边界）。"""

        if not turns:
            return []
        members = [len(turns) - 1]
        index = len(turns) - 1
        while index > 0:
            if (
                turns[index].user_dense is None
                or turns[index - 1].user_dense is None
            ):
                break  # 无 dense 面不可判延续——保守截断
            belief = _dense_only_continuation(
                turns[:index],
                turns[index].inter_gap_seconds,
                turns[index].user_dense,
            )
            if belief < BURST_CONTINUATION_THRESHOLD:
                break
            members.append(index - 1)
            index -= 1
        return members

    def _burst_context(
        self, turns: list[Turn]
    ) -> tuple[tuple[float, ...] | None, dict[str, float]]:
        """burst 成员加权融合上下文（照搬 features.build_context 语义）：
        成员等权（wᵢ=1/k 后 Σ=1 归一）、dense=unit(Σwᵢ·user_denseᵢ)、
        词项面=Σwᵢ·normalized_termsᵢ。无成员/无 dense 回退 (None, {})。
        """

        members = self._burst_members(turns)
        if not members:
            return None, {}
        weight = 1.0 / float(len(members))
        dense: list[float] = []
        has_dense = False
        lexical: dict[str, float] = {}
        for member in sorted(members):
            turn = turns[member]
            if turn.user_dense is not None:
                if not has_dense:
                    dense = [weight * x for x in turn.user_dense]
                    has_dense = True
                else:
                    dense = [
                        acc + weight * x
                        for acc, x in zip(dense, turn.user_dense)
                    ]
            for term, value in sparse.normalize_terms(
                sparse.turn_terms(turn.user_text, turn.assistant_text)
            ).items():
                lexical[term] = lexical.get(term, 0.0) + weight * value
        context_terms = {
            term: value for term, value in lexical.items() if value > 0.0
        }
        return (_unit(tuple(dense)) if has_dense else None), context_terms

    def _query_surprise(
        self, turns: list[Turn], cue_dense: tuple[float, ...]
    ) -> float:
        """query_surprise dense-only 移植（night17，features.py L88-122）。

        dense_prediction=min(1,max(0,max(dense_scores)))（背景分布与
        continuation 同源），residual=1−dense_prediction；单通道
        RMS=残差本身（BM25 残差项无，残余偏离记
        docs/memory.md #11）。无历史/无 dense → 1.0
        （原版"无可用通道返回 1.0"一致）。语义：cue 被旧记忆完全预测
        （residual=0）时写增益归零，原版 write_gain<=0 守卫随之不写
        新印迹（离线正交语料不触发）。只读已提交状态。
        """

        background = _dense_scores(turns, cue_dense)
        if not turns or not any(
            turn.user_dense is not None for turn in turns
        ):
            return SURPRISE_GAIN
        prediction = min(1.0, max(0.0, max(background)))
        residuals = [1.0 - prediction]
        return math.sqrt(
            math.fsum(value * value for value in residuals)
            / len(residuals)
        )

    def _integrated(
        self, activity: dict[int, float]
    ) -> tuple[tuple[int, float], ...]:
        """活动场幂化 ×log1p(活跃数) 后 entmax15 投影（night17 对齐原版
        _integrated_members：自适应稀疏支持集，替代幂化+和归一）。"""

        ordered = [
            (node, value ** self.config.activation_power)
            for node, value in sorted(activity.items())
            if value > 0.0
        ]
        if not ordered:
            return ()
        scale = math.log1p(len(ordered))
        projected = _entmax15([weight * scale for _, weight in ordered])
        return tuple((ordered[index][0], weight) for index, weight in projected)

    def _update_temporal(
        self,
        event: int,
        integrated: tuple[tuple[int, float], ...],
        observed: set[int],
        *,
        continuation: float,
        write_gain: float,
    ) -> float:
        """对支持集中的历史节点写/更新 过去→当前 前向边与反向边。"""

        past = tuple((node, w) for node, w in integrated if node != event)
        total = math.fsum(weight for _, weight in past)
        # write_gain<=0：cue 被旧记忆完全预测（surprise 残差 0），原版
        # 语义下不写新时间印迹
        if total == 0.0 or write_gain <= 0.0 or continuation <= 0.0:
            return 0.0
        written = 0.0
        affected: set[tuple[int, int]] = set()
        for node_id, weight in past:
            forward = continuation * write_gain * weight / total
            reverse = self.config.reverse_temporal_ratio * forward
            written += self._upsert_temporal(
                TEMPORAL_FORWARD, node_id, event, forward, observed
            )
            written += self._upsert_temporal(
                TEMPORAL_BACKWARD, event, node_id, reverse, observed
            )
            affected.add((node_id, TEMPORAL_FORWARD))
            affected.add((event, TEMPORAL_BACKWARD))
        for source, kind in sorted(affected):
            self._normalize_temporal_source(source, kind)
        return written

    def _upsert_temporal(
        self,
        kind: int,
        source: int,
        target: int,
        signal: float,
        observed: set[int],
    ) -> float:
        key = (kind, source, target)
        edge_id = self._lookup.get(key)
        if edge_id is None:
            edge = Edge(
                source=source,
                target=target,
                kind=kind,
                weight=max(0.0, signal),
                resource=math.exp(-max(0.0, signal)),
                plasticity_threshold=-math.expm1(-(signal * signal)),
                observed_credit=signal if source in observed and target in observed else 0.0,
                recurrent_credit=0.0 if source in observed and target in observed else signal,
                support_credit=max(0.0, signal),
                independent_credit=math.sqrt(
                    self.current_external.get(source, 0.0)
                    * self.current_external.get(target, 0.0)
                ),
                last_support_seconds=self.clock.elapsed_seconds,
                last_stimulated_seconds=self.clock.elapsed_seconds,
                created_event=target,
                last_updated=target,
            )
            edge.edge_id = self.store.upsert_edge(edge)
            self._edges[edge.edge_id] = edge
            self._lookup[key] = edge.edge_id
            self._adjacency.setdefault(source, []).append(edge.edge_id)
            return signal
        edge = self._edges[edge_id]
        # 学习刺激：先经 _stimulate_edge 消耗塑性资源，再按 Oja/Hebbian 权重更新
        self._stimulate_edge(edge, signal)
        old = edge.weight
        updated = min(1.0, old + self.config.learning_rate * signal * (1.0 - old))
        edge.weight = updated
        edge.last_updated = target
        is_observed = source in observed and target in observed
        if is_observed:
            edge.observed_credit += signal
        else:
            edge.recurrent_credit += signal
        self._support_edge(
            edge,
            signal,
            math.sqrt(
                self.current_external.get(source, 0.0)
                * self.current_external.get(target, 0.0)
            ),
        )
        self._queue_edge_update(edge)
        return edge.weight - old

    def _adapt_temporal_relations(
        self,
        event: int,
        activity: dict[int, float],
        observed: set[int],
    ) -> None:
        """对活动节点的既有时间边做方向性 Hebbian 预测与源侧 LTD。"""

        selected = sorted(
            {
                edge_id
                for node, value in activity.items()
                if value > 0.0
                for edge_id in self._adjacency.get(node, [])
                if self._edges[edge_id].kind != MEMBERSHIP
            }
        )
        for edge_id in selected:
            edge = self._edges[edge_id]
            source_activity = activity.get(edge.source, 0.0)
            if source_activity == 0.0:
                continue
            old = edge.weight
            target_activity = activity.get(edge.target, 0.0)
            eligibility, _ = self._stimulate_edge(edge, source_activity)
            delta = (
                self.config.learning_rate
                * eligibility
                * source_activity
                * (target_activity - source_activity * old)
            )
            updated = max(0.0, old + delta)
            edge.weight = updated
            edge.last_updated = event
            credit = source_activity * target_activity
            if edge.source in observed and edge.target in observed:
                edge.observed_credit += credit
            else:
                edge.recurrent_credit += credit
            independent = math.sqrt(
                self.current_external.get(edge.source, 0.0)
                * self.current_external.get(edge.target, 0.0)
            )
            self._support_edge(
                edge,
                math.sqrt(source_activity * target_activity),
                independent,
            )
            self._queue_edge_update(edge)
            self._normalize_temporal_source(edge.source, edge.kind)

    # ── 边级塑性原语（照搬 graph.py）─────────────────────────────

    @property
    def resource_tau_seconds(self) -> float:
        """在线学习的短-长间隔边界（resource 恢复尺度）。"""

        if self.clock.short_log_gap is None:
            return 1.0
        if self.clock.long_log_gap is None:
            return math.exp(self.clock.short_log_gap)
        return math.exp((self.clock.short_log_gap + self.clock.long_log_gap) / 2.0)

    @property
    def threshold_tau_seconds(self) -> float:
        """在线学习的长活动尺度（threshold 恢复尺度）。"""

        if self.clock.long_log_gap is not None:
            return math.exp(self.clock.long_log_gap)
        if self.clock.short_log_gap is not None:
            return math.exp(self.clock.short_log_gap)
        return 1.0

    def _recover_plasticity(
        self,
        resource: float,
        threshold: float,
        last_stimulated: float,
    ) -> tuple[float, float]:
        if not math.isfinite(last_stimulated):
            return resource, threshold
        elapsed = self.clock.elapsed_seconds - last_stimulated
        if elapsed < 0.0:
            raise ValueError("plasticity state cannot move backwards in time")
        recovered = 1.0 - (1.0 - resource) * math.exp(
            -elapsed / self.resource_tau_seconds
        )
        lowered = threshold * math.exp(-elapsed / self.threshold_tau_seconds)
        return recovered, lowered

    def _stimulate_edge(self, edge: Edge, activity: float) -> tuple[float, float]:
        """消耗一次塑性资源并抬升阈值，返回资源门控的资格因子。"""

        resource, threshold = self._recover_plasticity(
            edge.resource,
            edge.plasticity_threshold,
            edge.last_stimulated_seconds,
        )
        eligibility = self._eligibility(resource, threshold, activity)
        edge.resource = resource * math.exp(-activity)
        edge.plasticity_threshold = self._raised_threshold(threshold, activity)
        edge.last_stimulated_seconds = self.clock.elapsed_seconds
        return eligibility, threshold

    @staticmethod
    def _eligibility(resource: float, threshold: float, activity: float) -> float:
        drive = activity * max(activity - threshold, 0.0)
        return resource * -math.expm1(-drive)

    @staticmethod
    def _raised_threshold(threshold: float, activity: float) -> float:
        return threshold + (1.0 - threshold) * -math.expm1(-(activity * activity))

    def _support_edge(
        self,
        edge: Edge,
        credit: float,
        independent_credit: float,
    ) -> None:
        """连续共活动对边的部分再固化（renewal 语义推进 last_support）。"""

        if credit <= 0.0:
            return
        previous = edge.last_support_seconds
        spacing = self.clock.elapsed_seconds - previous
        if spacing < 0.0:
            raise ValueError("relation support cannot move backwards in time")
        renewal = -math.expm1(-credit)
        edge.last_support_seconds = previous + renewal * spacing
        edge.support_credit += credit
        edge.independent_credit += independent_credit

    def _observe_gap(self, gap_seconds: float) -> None:
        """按对数距离分桶的增量均值维护两个几何间隔尺度。"""

        if gap_seconds <= 0.0:
            return
        value = math.log(gap_seconds)
        if self.clock.short_log_gap is None:
            self.clock.short_log_gap = value
            self.clock.short_gap_count = 1
            return
        if self.clock.long_log_gap is None:
            if value < self.clock.short_log_gap:
                self.clock.long_log_gap = self.clock.short_log_gap
                self.clock.long_gap_count = self.clock.short_gap_count
                self.clock.short_log_gap = value
                self.clock.short_gap_count = 1
            else:
                self.clock.long_log_gap = value
                self.clock.long_gap_count = 1
            return
        short_distance = abs(value - self.clock.short_log_gap)
        long_distance = abs(value - self.clock.long_log_gap)
        if short_distance <= long_distance:
            self.clock.short_gap_count += 1
            self.clock.short_log_gap += (
                value - self.clock.short_log_gap
            ) / self.clock.short_gap_count
        else:
            self.clock.long_gap_count += 1
            self.clock.long_log_gap += (
                value - self.clock.long_log_gap
            ) / self.clock.long_gap_count
        if self.clock.short_log_gap > self.clock.long_log_gap:
            self.clock.short_log_gap, self.clock.long_log_gap = (
                self.clock.long_log_gap,
                self.clock.short_log_gap,
            )
            self.clock.short_gap_count, self.clock.long_gap_count = (
                self.clock.long_gap_count,
                self.clock.short_gap_count,
            )

    def _observe_recurrence(self, gap_seconds: float, credit: float) -> None:
        """以信用加权的在线双对数正态复发模型更新。"""

        if gap_seconds <= 0.0 or credit <= 0.0:
            return
        value = math.log(gap_seconds)
        clock = self.clock

        if clock.recurrence_log_mean is None:
            clock.recurrence_log_mean = value
            clock.recurrence_weight = credit
        else:
            total = clock.recurrence_weight + credit
            delta = value - clock.recurrence_log_mean
            clock.recurrence_log_mean += credit * delta / total
            clock.recurrence_log_m2 += (
                credit * delta * (value - clock.recurrence_log_mean)
            )
            clock.recurrence_weight = total

        if clock.short_recurrence_log_gap is None:
            clock.short_recurrence_log_gap = value
            clock.short_recurrence_weight = credit
            return
        if clock.long_recurrence_log_gap is None:
            if value < clock.short_recurrence_log_gap:
                clock.long_recurrence_log_gap = clock.short_recurrence_log_gap
                clock.long_recurrence_log_m2 = clock.short_recurrence_log_m2
                clock.long_recurrence_weight = clock.short_recurrence_weight
                clock.short_recurrence_log_gap = value
                clock.short_recurrence_log_m2 = 0.0
                clock.short_recurrence_weight = credit
            else:
                clock.long_recurrence_log_gap = value
                clock.long_recurrence_weight = credit
            return

        short_distance = abs(value - clock.short_recurrence_log_gap)
        long_distance = abs(value - clock.long_recurrence_log_gap)
        if short_distance <= long_distance:
            total = clock.short_recurrence_weight + credit
            delta = value - clock.short_recurrence_log_gap
            clock.short_recurrence_log_gap += credit * delta / total
            clock.short_recurrence_log_m2 += (
                credit * delta * (value - clock.short_recurrence_log_gap)
            )
            clock.short_recurrence_weight = total
        else:
            total = clock.long_recurrence_weight + credit
            delta = value - clock.long_recurrence_log_gap
            clock.long_recurrence_log_gap += credit * delta / total
            clock.long_recurrence_log_m2 += (
                credit * delta * (value - clock.long_recurrence_log_gap)
            )
            clock.long_recurrence_weight = total
        if clock.short_recurrence_log_gap > clock.long_recurrence_log_gap:
            (
                clock.short_recurrence_log_gap,
                clock.long_recurrence_log_gap,
            ) = (
                clock.long_recurrence_log_gap,
                clock.short_recurrence_log_gap,
            )
            (
                clock.short_recurrence_log_m2,
                clock.long_recurrence_log_m2,
            ) = (
                clock.long_recurrence_log_m2,
                clock.short_recurrence_log_m2,
            )
            (
                clock.short_recurrence_weight,
                clock.long_recurrence_weight,
            ) = (
                clock.long_recurrence_weight,
                clock.short_recurrence_weight,
            )

    # ── retention 与预算归一 ──────────────────────────────────────

    def recurrence_survival(self, age_seconds: float) -> float:
        """在线双对数正态复发生存函数（retention 的形状）。"""

        if age_seconds <= 0.0 or self.clock.recurrence_log_m2 == 0.0:
            return 1.0
        total = self.clock.short_recurrence_weight + self.clock.long_recurrence_weight
        if total == 0.0:
            return 1.0
        log_age = math.log(age_seconds)
        survival = 0.0
        components = (
            (
                self.clock.short_recurrence_log_gap,
                self.clock.short_recurrence_log_m2,
                self.clock.short_recurrence_weight,
            ),
            (
                self.clock.long_recurrence_log_gap,
                self.clock.long_recurrence_log_m2,
                self.clock.long_recurrence_weight,
            ),
        )
        pooled_sigma = math.sqrt(
            self.clock.recurrence_log_m2 / self.clock.recurrence_weight
        )
        for mean, m2, weight in components:
            if mean is None or weight == 0.0:
                continue
            sigma = math.sqrt(m2 / weight) if m2 > 0.0 else pooled_sigma
            if sigma == 0.0:
                component = float(log_age < mean)
            else:
                z_score = (log_age - mean) / (math.sqrt(2.0) * sigma)
                component = 0.5 * math.erfc(z_score)
            survival += weight * component / total
        return survival

    def retention_factor(self, edge: Edge) -> float:
        """当前可及性 = 学到的复发生存函数（forgetting 关闭时恒 1）。"""

        if not self.config.forgetting_enabled:
            return 1.0
        age = self.clock.elapsed_seconds - edge.last_support_seconds
        if age < 0.0:
            raise ValueError("retention state cannot move backwards in time")
        return self.recurrence_survival(age)

    def effective_weight(self, edge: Edge) -> float:
        """原始强度 × 当前可及性。"""

        return edge.weight * self.retention_factor(edge)

    def _normalize_temporal_source(self, source: int, kind: int) -> float:
        """单一源节点同向出边权重和按预算归一。"""

        edges = [
            self._edges[edge_id]
            for edge_id in self._adjacency.get(source, [])
            if self._edges[edge_id].kind == kind
            and self._edges[edge_id].source == source
        ]
        total = math.fsum(edge.weight for edge in edges)
        budget = (
            self.config.recurrent_budget
            if kind == TEMPORAL_FORWARD
            else self.config.reverse_temporal_ratio * self.config.recurrent_budget
        )
        if total <= budget:
            return 0.0
        scale = budget / total
        inhibited = 0.0
        for edge in edges:
            old = edge.weight
            edge.weight = old * scale
            inhibited += old - edge.weight
            self._queue_edge_update(edge)
        return inhibited

    # ── 情景印迹 hub（照搬 graph.py 的 _create_hub/_adapt_exposed_hubs/
    #    _event_activity；支持集 night17 起用同一 entmax15 投影）──────────

    @staticmethod
    def _fuse_reserve(
        activity: dict[int, float],
        reserve: dict[int, float] | None,
    ) -> None:
        """查询期扩散 reserve 融合（照搬 graph.py _event_activity 的
        diffusion 段）：峰值归一后逐节点 max 融合，就地改写 activity。
        空/None/全非正 reserve 为无操作（与无 reserve 逐位一致）。"""

        if not reserve:
            return
        peak = max((value for value in reserve.values() if value > 0.0),
                   default=0.0)
        if peak <= 0.0:
            return
        for node, value in reserve.items():
            if value > 0.0:
                activity[node] = max(
                    activity.get(node, 0.0), value / peak
                )

    def _learn_episodic_hub(
        self,
        event: int,
        observed: set[int],
        *,
        write_gain: float,
        reserve: dict[int, float] | None = None,
    ) -> int | None:
        """时间边学习后：构造事件活动场 → 成员边共适应 → 支持集≥2 建 hub。

        读路径零突变：本方法只在 commit 内运行，学习不发生在检索路径。
        write_gain<=0（cue 被旧记忆完全预测）时只共适应不建新 hub
        （原版 learn() 的 write_gain=evidence.surprise 语义）。
        """

        activity = self._event_activity(event, reserve=reserve)
        # 已暴露 hub 的成员边 Oja 共适应（先适应，再写新 hub）
        self._adapt_exposed_hubs(event, activity, observed)
        support = self._support_set(activity)
        if len(support) < 2:
            return None
        return self._create_hub(
            event,
            support,
            activity,
            observed,
            threshold=self._modification_threshold(activity),
            write_gain=write_gain,
        )

    def _event_activity(
        self,
        event: int,
        reserve: dict[int, float] | None = None,
    ) -> dict[int, float]:
        """当前事件活动场：当前节点 1.0，邻居按 effective_weight
        （weight×retention）峰值归一后取 max 融合，再融合查询方种子与
        查询期扩散 reserve（night19-query-diffusion；peak 归一 max 融
        合照搬原版 diffusion 段，None 时与现行为逐位一致）。"""

        activity = {event: 1.0}
        masses: list[tuple[int, float]] = []
        for edge_id in self._adjacency.get(event, []):
            edge = self._edges[edge_id]
            mass = self.effective_weight(edge)
            if mass <= 0.0:
                continue
            if edge.kind == MEMBERSHIP:
                neighbor = edge.target if edge.source == event else edge.source
            else:
                if edge.source != event:
                    continue
                neighbor = edge.target
            masses.append((neighbor, mass))
        if masses:
            peak = max(mass for _, mass in masses)
            for neighbor, mass in masses:
                activity[neighbor] = max(
                    activity.get(neighbor, 0.0), mass / peak
                )
        for node, value in self.current_external.items():
            if value > 0.0:
                activity[node] = max(activity.get(node, 0.0), min(1.0, value))
        self._fuse_reserve(activity, reserve)
        return activity

    def _support_set(
        self, activity: dict[int, float]
    ) -> tuple[tuple[int, float], ...]:
        """hub 支持集 = 同一 entmax15 整合投影（与 _integrated 同源，
        对齐原版 learn() 的单一整合结构）。"""

        return self._integrated(activity)

    @staticmethod
    def _modification_threshold(activity: dict[int, float]) -> float:
        """dot(v, v)/sum(v)：本轮活动场的可塑性阈值快照。"""

        values = [v for v in activity.values() if v > 0.0]
        total = math.fsum(values)
        if total <= 0.0:
            return 0.0
        return math.fsum(v * v for v in values) / total

    def _adapt_exposed_hubs(
        self,
        event: int,
        activity: dict[int, float],
        observed: set[int],
    ) -> None:
        """共活动强化成员边、抑制失去支持成员（Oja 共适应）。"""

        exposed = sorted(
            {
                self._edges[edge_id].target
                for node, value in activity.items()
                if value > 0.0
                for edge_id in self._adjacency.get(node, [])
                if self._edges[edge_id].kind == MEMBERSHIP
            }
        )
        affected_members: set[int] = set()
        for hub_node in exposed:
            hub = self.hubs.get(hub_node)
            if hub is None:
                continue
            edges = hub.member_edge_ids
            hub_activity = math.fsum(
                self.effective_weight(self._edges[edge_id])
                * activity.get(self._edges[edge_id].source, 0.0)
                for edge_id in edges
            )
            if hub_activity == 0.0:
                continue
            external_total = math.fsum(
                self.current_external.get(self._edges[edge_id].source, 0.0)
                for edge_id in edges
            )
            for edge_id in edges:
                edge = self._edges[edge_id]
                old = edge.weight
                member = edge.source
                member_activity = activity.get(member, 0.0)
                eligibility, _ = self._stimulate_edge(edge, hub_activity)
                delta = (
                    self.config.learning_rate
                    * eligibility
                    * hub_activity
                    * (member_activity - hub_activity * old)
                )
                updated = max(0.0, old + delta)
                edge.weight = updated
                edge.last_updated = event
                if member_activity > 0.0:
                    if member in observed:
                        edge.observed_credit += member_activity
                    else:
                        edge.recurrent_credit += member_activity
                member_external = self.current_external.get(member, 0.0)
                independent = math.sqrt(
                    member_external * max(0.0, external_total - member_external)
                )
                self._support_edge(
                    edge,
                    math.sqrt(member_activity * hub_activity),
                    independent,
                )
                self._queue_edge_update(edge)
                affected_members.add(member)
            self._normalize_hub(hub_node)
        for member in sorted(affected_members):
            self._normalize_membership_source(member)

    def _create_hub(
        self,
        event: int,
        support: tuple[tuple[int, float], ...],
        activity: dict[int, float],
        observed: set[int],
        *,
        threshold: float,
        write_gain: float,
    ) -> int | None:
        """为当前事件写一个印迹 hub 与成员 membership 边（初始权重按
        整合权重×write_gain 尺度后预算归一，对齐原版 _create_hub）。"""

        # write_gain<=0：cue 被旧记忆完全预测（surprise 残差 0），原版
        # 语义下不写新事件印迹 hub
        if len(support) < 2 or write_gain <= 0.0:
            return None
        raw = [(node, weight * write_gain) for node, weight in support]
        total = math.fsum(weight for _, weight in raw)
        scale = min(1.0, self.config.recurrent_budget / total)
        # night19-hub-id：hub id 从 [HUB_NODE_BASE,∞) 按 max(现有 hub)+1
        # 单调续接（确定性、重启续接：只依赖 store 内已存 hub 集合），
        # 与 turn id 空间 [0,HUB_NODE_BASE) 结构性无撞；原式
        # turn_count+event 会把 hub id 落进后续 turn 的连续 id 轨道
        # （night18 调优层实测奇数位撞号污染种子扩散区）
        hub_node = max(max(self.hubs, default=-1) + 1, HUB_NODE_BASE)
        support_by_node = dict(support)
        external_total = math.fsum(
            self.current_external.get(node, 0.0) for node, _ in raw
        )
        member_edges: list[int] = []
        for node, weighted_raw in raw:
            weighted = weighted_raw * scale
            member_activity = support_by_node[node]
            member_external = self.current_external.get(node, 0.0)
            independent = write_gain * math.sqrt(
                member_external * max(0.0, external_total - member_external)
            )
            support_credit = write_gain * math.sqrt(
                member_activity * max(0.0, 1.0 - member_activity)
            )
            edge = Edge(
                source=node,
                target=hub_node,
                kind=MEMBERSHIP,
                weight=weighted,
                resource=math.exp(-max(0.0, weighted)),
                plasticity_threshold=-math.expm1(-(weighted * weighted)),
                observed_credit=weighted if node in observed else 0.0,
                recurrent_credit=0.0 if node in observed else weighted,
                support_credit=support_credit,
                independent_credit=independent,
                last_support_seconds=self.clock.elapsed_seconds,
                last_stimulated_seconds=self.clock.elapsed_seconds,
                created_event=event,
                last_updated=event,
            )
            edge.edge_id = self.store.upsert_edge(edge)
            self._edges[edge.edge_id] = edge
            self._lookup[(edge.kind, edge.source, edge.target)] = edge.edge_id
            self._adjacency.setdefault(edge.source, []).append(edge.edge_id)
            self._adjacency.setdefault(edge.target, []).append(edge.edge_id)
            member_edges.append(edge.edge_id)
        for node, _ in raw:
            self._normalize_membership_source(node)
        hub = HubRecord(
            node_id=hub_node,
            created_event=event,
            threshold=threshold,
            innovation_mass=math.fsum(
                self._edges[edge_id].weight for edge_id in member_edges
            ),
            member_edge_ids=tuple(member_edges),
        )
        self.store.upsert_hub(hub)
        self.hubs[hub_node] = hub
        return hub_node

    def _normalize_hub(self, hub_node: int) -> float:
        """单一 hub 的成员边权重和按 recurrent_budget 归一。"""

        hub = self.hubs.get(hub_node)
        if hub is None:
            return 0.0
        edges = [self._edges[edge_id] for edge_id in hub.member_edge_ids]
        total = math.fsum(edge.weight for edge in edges)
        budget = self.config.recurrent_budget
        if total <= budget:
            return 0.0
        scale = budget / total
        inhibited = 0.0
        for edge in edges:
            old = edge.weight
            edge.weight = old * scale
            inhibited += old - edge.weight
            self._queue_edge_update(edge)
        return inhibited

    def _normalize_membership_source(self, source: int) -> float:
        """单个成员的全部 membership 出边权重和按预算归一。"""

        edges = [
            self._edges[edge_id]
            for edge_id in self._adjacency.get(source, [])
            if self._edges[edge_id].kind == MEMBERSHIP
            and self._edges[edge_id].source == source
        ]
        total = math.fsum(edge.weight for edge in edges)
        budget = self.config.recurrent_budget
        if total <= budget:
            return 0.0
        scale = budget / total
        inhibited = 0.0
        for edge in edges:
            old = edge.weight
            edge.weight = old * scale
            inhibited += old - edge.weight
            self._queue_edge_update(edge)
        return inhibited

    def hub_members(self, hub_node: int) -> tuple[int, ...]:
        """hub 成员节点（容错：未知/无 hub 时返回空）。"""

        hub = self.hubs.get(hub_node)
        if hub is None:
            return ()
        return tuple(
            self._edges[edge_id].source
            for edge_id in hub.member_edge_ids
            if edge_id in self._edges
        )

    def reinforce_citations(
        self,
        node_ids: list[int],
        boost: float | None = None,
    ) -> None:
        """T2 引用强化（night20-citation-loop，照搬 graph.py
        reinforce_feedback_nodes L342-383）：强化被引用记忆在其 own
        episode（hub.created_event == 节点自己的印迹）中的成员隶属。

        boost 缺省取 config.citation_boost（原版 marker 默认 3.0）；
        开关关或 boost<=1.0（gain=1）整体 no-op。逐项对齐原版公式：
        gain=boost**learning_rate、credit=log(gain)、成员边
        weight=min(1, w·gain) + last_updated=当前事件 +
        _support_edge(credit, credit)（renewal 推进 last_support），
        随后受影响 hub 与成员源预算重归一。Isla 偏离：无
        _transition_cache（#16 挂账）无需失效；own hub 内成员边数
        ≠1 时跳过该节点（原版 raise RuntimeError；引用路径容错不
        拖回合）。边更新批量落盘（update_edges 单事务）。"""

        if not self.config.citation_reinforce_enabled:
            return
        if boost is None:
            boost = self.config.citation_boost
        if boost <= 1.0:
            return
        own_hubs = {
            hub.created_event: hub
            for hub in self.hubs.values()
            if hub.created_event in node_ids
        }
        if not own_hubs:
            return
        gain = boost ** self.config.learning_rate
        credit = math.log(gain)
        affected_hubs: set[int] = set()
        affected_sources: set[int] = set()
        stamp = self.current_event
        if stamp is None:
            turns = self.store.load_turns()
            stamp = turns[-1].node_id if turns else 0
        for node_id in sorted(node_ids):
            own_hub = own_hubs.get(node_id)
            if own_hub is None:
                continue
            target_edges = [
                self._edges[edge_id]
                for edge_id in own_hub.member_edge_ids
                if edge_id in self._edges
                and self._edges[edge_id].source == node_id
            ]
            if len(target_edges) != 1:
                logger.warning(
                    f"cited 节点 {node_id} 的 own hub 成员边数异常"
                    f"（{len(target_edges)}），跳过强化"
                )
                continue
            edge = target_edges[0]
            edge.weight = min(1.0, edge.weight * gain)
            edge.last_updated = stamp
            self._support_edge(edge, credit, credit)
            affected_hubs.add(edge.target)
            affected_sources.add(node_id)
            self._queue_edge_update(edge)
        for hub_node in sorted(affected_hubs):
            self._normalize_hub(hub_node)
        for source in sorted(affected_sources):
            self._normalize_membership_source(source)
        # 引用强化独立于 commit 回合（插件在 after_turn 调用），就地
        # 批量落盘本轮全部边级更新（复用 commit_turn 的批量语义）
        if self._pending_edge_updates:
            self.store.update_edges(self._pending_edge_updates)
            self._pending_edge_updates.clear()

    # ── 召回（residual_push 扩散 + retention 遗忘）与注入 ─────────

    @contextmanager
    def _read_frame(self):
        """读路径零突变：帧内时钟与外部种子状态在退出时回滚。"""

        clock_snapshot = replace(self.clock)
        external_snapshot = dict(self.current_external)
        seeds_snapshot = dict(self.last_external_seed_seconds)
        try:
            yield
        finally:
            self.clock = clock_snapshot
            self.current_external = external_snapshot
            self.last_external_seed_seconds = seeds_snapshot

    def recall(
        self,
        query_text: str,
        limit: int | None = None,
        *,
        source: str = "conversation",
        direct_only: bool = False,
    ) -> list[RecallHit]:
        """召回：种子（dense+词项融合）→ top-K 截断 → residual_push
        扩散（预算熔断）→ 单通道取 limit 条。

        limit 缺省 None 时取 config.recall_limit（night22-window-config：
        召回预算配置化；显式传参优先，既有显式调用零变）。只读不写库
        （可回滚帧内运行）；直接命中（seed>0）进左脑精确通道，仅靠图
        扩散到达的进右脑联想通道。night18 T1：lane 内排序融合动力学
        （dynamics_rank_weight>0 时按排序分 (1−λ)·时间秩 + λ·动力学秩
        排列，动力学秩由 D = reserve mass × 有效权重峰值派生），lane
        归属与 direct 语义不变。night19：种子构造升级为 dense+BM25 双
        通道融合面（sparse_weight，0 时与 night18 逐位一致）。

        recall-freeze-remediation 安全面：recall_enabled=False 时直接
        返回空 hits（stop_reason=disabled，只影响 recall，不影响
        commit/会话记录，wake/exploration 读端共用同一开关）；扩散超
        预算返回已收集的有限 reserve（不抛异常、不写库，last_recall
        带 truncated/stop_reason，不把截断误判为成功召回）；内部异常
        记 last_recall(stop_reason=error) 后照旧上抛——交
        MemoryBreaker 计数（embedder 故障熔断语义保持），回合安全由
        插件层 except 兜底。source 标注召回来源（conversation/wake/
        exploration）进诊断日志。"""

        query_type = _query_type(query_text)
        if limit is None:
            limit = self.config.recall_limit
        if not self.config.recall_enabled:
            self.last_recall = RecallDiagnostics(
                source=source, query_type=query_type,
                seed_count_before=0, seed_count_after=0,
                pops=0, pushes=0, peak_heap=0, elapsed_ms=0.0,
                truncated=False, stop_reason="disabled", hit_count=0,
                disabled=True,
            )
            logger.info(
                "recall disabled source=%s query_type=%s"
                "（recall_enabled=false，跳过召回）", source, query_type)
            return []
        started = time.monotonic()
        try:
            with self._read_frame():
                hits = self._recall_inner(query_text, limit, source=source,
                                          direct_only=direct_only)
        except Exception as exc:
            elapsed_ms = (time.monotonic() - started) * 1000.0
            self.last_recall = RecallDiagnostics(
                source=source, query_type=query_type,
                seed_count_before=0, seed_count_after=0,
                pops=0, pushes=0, peak_heap=0, elapsed_ms=elapsed_ms,
                truncated=False, stop_reason="error", hit_count=0,
                error=str(exc),
            )
            logger.warning(
                "recall error source=%s query_type=%s elapsed=%.1fms: %s",
                source, query_type, elapsed_ms, exc, exc_info=True)
            raise
        return hits

    def recall_direct(self, query_text: str) -> list[RecallHit]:
        """Cheap recovery path during graph cooldown; still obey the recall switch."""
        return self.recall(query_text, direct_only=True)

    def _peak_effective_weight(self, node_id: int) -> float:
        """节点最强键有效权重（T1 排序信号）：全部邻接边
        effective_weight（weight×retention）峰值，无边记 0。只读。"""

        peak = 0.0
        for edge_id in self._adjacency.get(node_id, []):
            weight = self.effective_weight(self._edges[edge_id])
            if weight > peak:
                peak = weight
        return peak

    def _recall_inner(
        self, query_text: str, limit: int, *, source: str = "conversation",
        direct_only: bool = False,
    ) -> list[RecallHit]:
        started = time.monotonic()
        text = query_text.strip()
        if not text or limit <= 0:
            self.last_recall = RecallDiagnostics(
                source=source, query_type=_query_type(text),
                seed_count_before=0, seed_count_after=0,
                pops=0, pushes=0, peak_heap=0, elapsed_ms=0.0,
                truncated=False, stop_reason="empty_query", hit_count=0,
            )
            return []
        query = self.embedder.embed(text)
        seeds = self._recall_seeds(text, query)
        seed_count_before = self._last_seed_count_before
        # Preserve direct evidence independently of graph accessibility/forgetting.
        dense = self._dense_seeds(query)
        dense_order = sorted(dense, key=lambda n: (-dense[n], n))[:5]
        fused_order = sorted(seeds, key=lambda n: (-seeds[n], n))[:5]
        ranks = {}
        for order in (dense_order, fused_order):
            for rank, node in enumerate(order, 1):
                ranks[node] = ranks.get(node, 0.0) + 1.0 / (60 + rank)
        protected = sorted(ranks, key=lambda n: (-ranks[n], n))[:limit]
        reserve = {} if direct_only else self._residual_push(seeds)
        outcome = None if direct_only else self.last_diffusion
        turns = {turn.node_id: turn for turn in self.store.load_turns()
                 if _conversation_turn(turn)}
        candidates: list[RecallHit] = []
        for node, mass in reserve.items():
            turn = turns.get(node)
            if turn is None or mass <= 0.0:
                continue
            seed_value = seeds.get(node, 0.0)
            candidates.append(
                RecallHit(
                    node_id=node,
                    turn_id=turn.turn_id,
                    user_text=turn.user_text,
                    assistant_text=turn.assistant_text,
                    started_at=turn.started_at,
                    score=mass,
                    seed=seed_value,
                    direct=seed_value > 0.0,
                )
            )
        # 单 limit（偏离：原版 dense min(5,limit) + completion 40 双层）
        candidates.sort(key=lambda hit: (-hit.score, hit.node_id))
        picked = candidates[:limit]
        by_time = lambda hit: _parse_time(hit.started_at)  # noqa: E731
        dynamics_weight = self.config.dynamics_rank_weight
        if dynamics_weight <= 0.0:
            # T1 关（λ=0）：night17 语义原样——双 lane 各按时间降序
            # （稳定排序同 sorted(reverse=True)：同时间戳保持 (-score,
            # node_id) 既有次序，切 lane 后 lane 内次序不变）
            picked.sort(key=lambda hit: -by_time(hit).timestamp())
        else:
            # night18 T1：lane 内排序融合动力学权重。排序分 = (1−λ)·时间秩
            # + λ·动力学秩（秩小者优先，同分回落时间降序）；动力学秩按
            # D = (reserve mass, 有效权重峰值) 词典序派生——mass 是扩散回
            # 稳质量（转移质量本身由 weight×retention 组成），有效权重峰
            # 值作 mass 持平时的次级键。lane 归属与 direct 语义不变，读路
            # 径零突变（_read_frame 照旧回滚）。
            dynamics_order = sorted(
                picked,
                key=lambda hit: (
                    -hit.score,
                    -self._peak_effective_weight(hit.node_id),
                    hit.node_id,
                ),
            )
            dynamics_rank = {
                hit.node_id: position
                for position, hit in enumerate(dynamics_order, start=1)
            }
            time_rank = {
                hit.node_id: position
                for position, hit in enumerate(
                    sorted(picked, key=by_time, reverse=True), start=1
                )
            }
            picked.sort(
                key=lambda hit: (
                    (1.0 - dynamics_weight) * time_rank[hit.node_id]
                    + dynamics_weight * dynamics_rank[hit.node_id],
                    -by_time(hit).timestamp(),
                    hit.node_id,
                )
            )
        direct_lane = [hit for hit in picked if hit.direct]
        graph_lane = [hit for hit in picked if not hit.direct]
        by_node = {hit.node_id: hit for hit in candidates}
        direct_evidence = []
        for node in protected:
            turn = turns[node]
            direct_evidence.append(replace(
                by_node.get(node, RecallHit(
                    node, turn.turn_id, turn.user_text, turn.assistant_text,
                    turn.started_at, reserve.get(node, 0.0))),
                seed=seeds.get(node, dense.get(node, 0.0)), direct=True,
                protected=True))
        protected_set = set(protected)
        hits = direct_evidence + [h for h in direct_lane + graph_lane
                                  if h.node_id not in protected_set][:max(0, limit-len(direct_evidence))]
        self._last_query_seeds = dict(seeds)
        # 诊断留据（recall-freeze 阶段5.1）：截断/超预算升 INFO，正常
        # DEBUG（采样与级别可控——普通消息不产生过量日志）
        elapsed_ms = (time.monotonic() - started) * 1000.0
        over_budget = elapsed_ms > self.config.recall_budget_ms
        truncated = bool(outcome.truncated) if outcome else False
        stop_reason = outcome.stop_reason if outcome else (
            "direct_only" if direct_only else "no_seeds")
        self.last_recall = RecallDiagnostics(
            source=source, query_type=_query_type(text),
            seed_count_before=seed_count_before,
            seed_count_after=len(seeds),
            pops=outcome.pops if outcome else 0,
            pushes=outcome.pushes if outcome else 0,
            peak_heap=outcome.peak_heap if outcome else 0,
            elapsed_ms=elapsed_ms,
            truncated=truncated,
            stop_reason=stop_reason,
            hit_count=len(hits),
            over_budget=over_budget,
        )
        log_fn = logger.info if (truncated or over_budget) else logger.debug
        log_fn(
            "recall source=%s query=%s seeds=%d->%d pops=%d pushes=%d"
            " peak_heap=%d elapsed=%.1fms truncated=%s stop=%s hits=%d",
            source, _query_type(text), seed_count_before, len(seeds),
            self.last_recall.pops, self.last_recall.pushes,
            self.last_recall.peak_heap, elapsed_ms, truncated,
            stop_reason, len(hits),
        )
        return hits

    def _dense_seeds(self, query: tuple[float, ...]) -> dict[int, float]:
        """各 turn 的 user/assistant 向量与 query 的最大点积（L2 下即余弦）。"""

        seeds: dict[int, float] = {}
        for turn in self.store.load_turns():
            if not _conversation_turn(turn):
                continue
            scores = [
                _dot(query, vector)
                for vector in (turn.user_dense, turn.assistant_dense)
                if vector is not None
            ]
            if scores and max(scores) > 0.0:
                seeds[turn.node_id] = max(scores)
        return seeds

    def _recall_seeds(
        self, query_text: str, query: tuple[float, ...]
    ) -> dict[int, float]:
        """种子构造出口（recall-freeze-remediation 阶段2）：融合面完成后
        统一执行 top-K 截断——dense/sparse 两通道语义一致（截断只在
        _recall_seeds_fused 的唯一出口之后、进扩散之前，不在通道内各自
        截断）。按 seed value 降序、node_id 稳定次序取前 K；被截种子的
        direct 判定按截断后种子集（seed>0 规则不变）。原始/截断后
        seed_count 记 self._last_seed_count_before 与诊断日志；K 非法
        （<1）fail-loud（MemoryConfig.validate 已挡，此处双保险）。"""

        seeds = self._recall_seeds_fused(query_text, query)
        before = len(seeds)
        self._last_seed_count_before = before
        k = self.config.recall_seed_top_k
        if k < 1:
            raise ValueError(
                f"recall_seed_top_k must be >= 1, got {k}")
        if before <= k:
            return seeds
        ordered = sorted(seeds.items(), key=lambda kv: (-kv[1], kv[0]))
        truncated = dict(ordered[:k])
        logger.info(
            "recall seeds top-K 截断：%d -> %d（K=%d，值降序 node_id 稳定）",
            before, len(truncated), k,
        )
        return truncated

    def _recall_seeds_fused(
        self, query_text: str, query: tuple[float, ...]
    ) -> dict[int, float]:
        """种子融合面（night19-sparse-bm25）：dense 通道 + 词项通道的
        融合计算（原 _recall_seeds 主体，top-K 截断移驻出口包装层）。

        sparse_weight=0（关）：seed = _dense_seeds 原始余弦，与 night18
        逐位一致（零回归基线）。sparse_weight>0（开，默认）：seed =
        tail_surprisal(dense) + sparse_weight·tail_surprisal(bm25)——
        原版 readout._evidence_fields 的 current = current_dense +
        current_bm25 双通道相加语义（tail_surprisal 校准面），通道配比
        sparse_weight 为 Isla 追加系数（原版恒 1:1）。Isla 追加回退
        （偏离记 docs/memory.md #7）：融合面全零（单文档
        无对比/全语料同分的退化均匀语料，tail_surprisal 恒零）时回退
        _dense_seeds——原版种子空缺由 basin/completion 结构兜底，Isla
        种子是唯一检索驱动，不允许退化语料空召回。direct 语义
        （seed>0）不变；T1 排序/_read_frame/_residual_push/
        _dense_seeds 数值面零突变。"""

        if self.config.sparse_weight <= 0.0:
            return self._dense_seeds(query)
        turns = [turn for turn in self.store.load_turns() if _conversation_turn(turn)]
        from agent.memory_gate import strip_turn_anchors

        documents = [
            sparse.turn_terms(strip_turn_anchors(turn.user_text), turn.assistant_text)
            for turn in turns
        ]
        dense = sparse.tail_surprisal(_dense_scores(turns, query))
        lexical = sparse.tail_surprisal(
            sparse.bm25_scores(documents, sparse.tokenize(strip_turn_anchors(query_text)))
        )
        weight = self.config.sparse_weight
        seeds: dict[int, float] = {}
        for index, turn in enumerate(turns):
            value = dense[index] + weight * lexical[index]
            if value > 0.0:
                seeds[turn.node_id] = value
        if seeds:
            return seeds
        return self._dense_seeds(query)

    def _transitions(
        self, node_id: int
    ) -> tuple[tuple[tuple[int, float], ...], float]:
        """归一化出边转移质量（effective_weight；无转移时留 unspread）。"""

        weighted: list[tuple[int, float]] = []
        for edge_id in self._adjacency.get(node_id, []):
            edge = self._edges[edge_id]
            weight = self.effective_weight(edge)
            if weight <= 0.0:
                continue
            target: int | None = None
            if edge.kind == MEMBERSHIP:
                target = edge.target if edge.source == node_id else edge.source
            elif edge.source == node_id:
                target = edge.target
            if target is not None:
                weighted.append((target, weight))
        total = math.fsum(weight for _, weight in weighted)
        if total == 0.0:
            return (), 1.0
        spread = -math.expm1(-total)
        return (
            tuple(
                (target, spread * weight / total)
                for target, weight in weighted
            ),
            1.0 - spread,
        )

    def _residual_push(
        self,
        seed: dict[int, float],
        *,
        restart: float | None = None,
        tolerance: float | None = None,
    ) -> dict[int, float]:
        """残差推送（照搬 domain/diffusion.py，indexed max-heap 简化为
        heapq 惰性删除）：restart 留在原地，其余沿转移质量扩散至收敛。

        回注分布用种子的归一化副本（初始残差仍按原始余弦强度），
        保证每轮 settle 的出质量恰为 (1-restart)·v，步进收缩必收敛。

        recall-freeze-remediation 预算面（阶段1，协作式熔断）：
        - monotonic 起算，每 _DIFFUSION_TIME_CHECK_POPS 次 pop 或
          _DIFFUSION_TIME_CHECK_PUSHES 次 push 查一次 wall-clock，超
          recall_budget_ms 即停（stop_reason=budget_timeout）；
        - 有效 pop 上限 recall_max_pops（stop_reason=pop_limit，取代
          旧 100_000 防御常数——同一熔断面，无第二条无限 heap 路径）；
        - 每次 heappush 前查 recall_max_heap_items，触顶即停止本 pop
          后续传播（不把 addition 继续写入 residual 积压），被截断的
          传播质量记 discarded_mass（stop_reason=heap_limit）；
        - 残差总量收敛判据改增量 residual_mass（O(1)），低频 fsum 校
          准挂时间检查节拍 + 收敛域内一次精确复核——禁止每 pop 全量
          fsum（O(S)/pop 冻结成因之一）；
        - 达到任一预算：停扩散、返回已有 reserve、记结构化 outcome
          （self.last_diffusion），不抛异常不写库；recall 层照常按
          score 取有限 hits。

        diffusion_impl="optimized"（阶段3方案A近似）：回注不再逐 pop
        遍历全部种子，累积 scalar 回注池、每 _OPTIMIZED_RESEED_BATCH_POPS
        次 pop 向当前残差 top-K 种子按 π 比例批量结算一次（动力学近似
        偏离与对拍证据记 docs/memory.md；默认 "legacy"
        逐位同旧）。"""

        restart = self.config.restart if restart is None else restart
        tolerance = self.config.tolerance if tolerance is None else tolerance
        if not seed:
            self.last_diffusion = DiffusionOutcome(
                seed_count=0, pops=0, pushes=0, peak_heap=0,
                elapsed_ms=0.0, truncated=False, stop_reason="empty_seeds",
            )
            return {}
        started = time.monotonic()
        budget_ms = self.config.recall_budget_ms
        max_pops = self.config.recall_max_pops
        max_heap_items = self.config.recall_max_heap_items
        impl_optimized = self.config.diffusion_impl == "optimized"
        total_seed = math.fsum(seed.values())
        reseed = (
            {node: value / total_seed for node, value in seed.items()}
            if total_seed > 0.0
            else {}
        )
        residual = dict(seed)
        # 增量残差总量（禁止每 pop 全量 fsum；低频校准防漂移）
        residual_mass = total_seed
        reserve: dict[int, float] = {}
        heap = [(-value, node) for node, value in seed.items()]
        heapq.heapify(heap)
        peak_heap = len(heap)
        pops = pushes = 0
        since_time_check = 0
        since_push_check = 0
        discarded = 0.0
        reseed_pool = 0.0  # optimized：待批量结算的 scalar 回注池
        pops_since_flush = 0
        truncated = False
        stop_reason = "heap_exhausted"
        while heap:
            if residual_mass <= tolerance:
                # 收敛域内精确复核：增量判据触发后以 fsum 定夺（防漂移
                # 提前收敛）；复核通过即收敛退出
                exact_mass = math.fsum(residual.values())
                residual_mass = exact_mass
                if exact_mass <= tolerance:
                    stop_reason = "converged"
                    break
            if (
                since_time_check >= _DIFFUSION_TIME_CHECK_POPS
                or since_push_check >= _DIFFUSION_TIME_CHECK_PUSHES
            ):
                if time.monotonic() - started >= budget_ms / 1000.0:
                    stop_reason, truncated = "budget_timeout", True
                    break
                since_time_check = 0
                since_push_check = 0
                # 低频校准：重同步增量残差总量（浮点误差可接受范围）
                residual_mass = math.fsum(residual.values())
            if pops >= max_pops:
                stop_reason, truncated = "pop_limit", True
                break
            _neg, node = heapq.heappop(heap)
            pops += 1
            since_time_check += 1
            value = residual.pop(node, 0.0)
            residual_mass -= value
            if value <= 0.0:
                continue  # 陈旧堆项（已被更大残差取代）
            reserve[node] = reserve.get(node, 0.0) + restart * value
            propagated = (1.0 - restart) * value
            transitions, unspread = self._transitions(node)
            # 沿边传播：每次 heappush 前查堆上限，触顶即停本 pop 传播
            spread_mass = 0.0
            heap_breached = len(heap) >= max_heap_items
            for target, probability in transitions:
                if heap_breached:
                    break
                addition = propagated * probability
                if addition != 0.0:
                    residual[target] = residual.get(target, 0.0) + addition
                    residual_mass += addition
                    spread_mass += addition
                    heapq.heappush(heap, (-residual[target], target))
                    pushes += 1
                    since_push_check += 1
                    if len(heap) > peak_heap:
                        peak_heap = len(heap)
                    heap_breached = len(heap) >= max_heap_items
            if heap_breached:
                stop_reason, truncated = "heap_limit", True
                discarded += propagated - spread_mass
                break
            if impl_optimized:
                # 方案A：累积 scalar 回注池，批量向当前残差 top-K 种子
                # 按 π 比例结算（近似——记录在案，非等价优化）
                reseed_pool += propagated * unspread
                pops_since_flush += 1
                if pops_since_flush >= _OPTIMIZED_RESEED_BATCH_POPS:
                    if reseed_pool > 0.0:
                        flush_total = reseed_pool
                        reseed_pool = 0.0
                        selected = sorted(
                            reseed,
                            key=lambda n: (-residual.get(n, 0.0), n),
                        )[:_OPTIMIZED_RESEED_TOP_K]
                        weight = math.fsum(reseed[n] for n in selected)
                        flushed_mass = 0.0
                        flush_breached = len(heap) >= max_heap_items
                        for target in selected:
                            if flush_breached:
                                break
                            addition = flush_total * reseed[target] / weight
                            residual[target] = (
                                residual.get(target, 0.0) + addition
                            )
                            residual_mass += addition
                            flushed_mass += addition
                            heapq.heappush(heap, (-residual[target], target))
                            pushes += 1
                            since_push_check += 1
                            if len(heap) > peak_heap:
                                peak_heap = len(heap)
                            flush_breached = len(heap) >= max_heap_items
                        if flush_breached:
                            stop_reason, truncated = "heap_limit", True
                            discarded += flush_total - flushed_mass
                            break
                    pops_since_flush = 0
            else:
                # legacy：逐 pop 向全部种子回注（原版语义）
                reseed_mass = 0.0
                heap_breached = len(heap) >= max_heap_items
                for target, probability in reseed.items():
                    if heap_breached:
                        break
                    addition = propagated * unspread * probability
                    if addition != 0.0:
                        residual[target] = (
                            residual.get(target, 0.0) + addition
                        )
                        residual_mass += addition
                        reseed_mass += addition
                        heapq.heappush(heap, (-residual[target], target))
                        pushes += 1
                        since_push_check += 1
                        if len(heap) > peak_heap:
                            peak_heap = len(heap)
                        heap_breached = len(heap) >= max_heap_items
                if heap_breached:
                    stop_reason, truncated = "heap_limit", True
                    discarded += propagated * unspread - reseed_mass
                    break
        if reseed_pool > 0.0:
            # optimized：退出时未结算的回注池记放弃质量
            discarded += reseed_pool
        elapsed_ms = (time.monotonic() - started) * 1000.0
        if not truncated and residual_mass > tolerance:
            discarded += residual_mass  # 堆耗尽仍未结算的存量残差（同旧版静默放弃）
        self.last_diffusion = DiffusionOutcome(
            seed_count=len(seed), pops=pops, pushes=pushes,
            peak_heap=peak_heap, elapsed_ms=elapsed_ms,
            truncated=truncated, stop_reason=stop_reason,
            discarded_mass=discarded, residual_mass=residual_mass,
        )
        return reserve

    # ── 注入文案（照搬 engine._context_block 两段式）─────────────

    def context_block(
        self,
        hits: list[RecallHit],
        *,
        now: datetime | None = None,
        inject_max_chars: int = INJECT_MAX_CHARS,
    ) -> str:
        """Deliver protected originals first, then deduplicated context.

        Every rendered record has an intact citation anchor; oversized fields
        are explicitly excerpted and can be recovered through recall_history.
        event_card_enabled controls supplementary members only.
        """

        self.last_context = {"selected": [h.node_id for h in hits],
                             "injected": [], "excerpted": [], "omitted": []}
        if not hits or inject_max_chars <= 0:
            return ""
        now = now or datetime.now().astimezone()
        parts = [f"# Memory now={now:%Y-%m-%d %H:%M}"]
        footer = "（引用协议：实际使用的记忆请标注 <mem:ID>；摘录不足时使用 recall_history 查原文。）"
        seen = set()
        unique = {}
        for hit in hits:
            unique.setdefault(hit.node_id, hit)
        protected = [h for h in unique.values() if h.protected]
        primary = protected + [h for h in unique.values() if not h.protected]
        if len(parts[0]) + len(footer) + 4 > inject_max_chars:
            self.last_context["omitted"] = list(unique)
            return ""
        available = max(0, inject_max_chars - len(parts[0]) - len(footer) - 4)
        # Reserve a bounded, fair share for every protected match, independent
        # of chronology and the length of unrelated primary records.
        share = max(0, int(available * .85) // max(1, len(protected)))

        def append_record(hit, cap, full_assistant):
            if hit.node_id in seen:
                return
            suffix = f" t={_format_event_time(_parse_time(hit.started_at), now)} [mem:{hit.node_id}]"
            user = hit.user_text
            assistant = hit.assistant_text if full_assistant else _assistant_preview(hit.assistant_text)
            def render():
                return (f"- user={json.dumps(user, ensure_ascii=False)} "
                        f"assistant={json.dumps(assistant, ensure_ascii=False)}" + suffix)
            line = render()
            excerpt = False
            # Cut individual fields explicitly, never JSON syntax, anchors or
            # the whole memory block. Full events remain available by tool.
            while len(line) > cap and (user or assistant):
                excerpt = True
                excess = len(line) - cap
                if len(assistant) > 80 or not user:
                    assistant = assistant[:max(0, len(assistant)-max(excess, 1))]
                else:
                    user = user[:max(0, len(user)-max(excess, 1))]
                line = render()
            if excerpt:
                line += " [原文摘录，需完整内容请检索历史]"
            remaining = inject_max_chars - len("\n\n".join(parts)) - len(footer) - 4
            if len(line) > remaining or not (user or assistant):
                return
            parts.append(line)
            seen.add(hit.node_id)
            self.last_context["injected"].append(hit.node_id)
            if excerpt:
                self.last_context["excerpted"].append(hit.node_id)

        for hit in primary:
            remaining = inject_max_chars - len("\n\n".join(parts)) - len(footer) - 4
            cap = min(share, max(0, remaining-30)) if hit.protected else min(1800, max(0, remaining-30))
            append_record(hit, cap, hit.protected)
        if self.config.event_card_enabled:
            turns = {t.node_id: t for t in self.store.load_turns()
                     if _conversation_turn(t)}
            seeds = getattr(self, "_last_query_seeds", {})
            extras = {}
            for hit in hits:
                hub = self._own_hub_id(hit.node_id)
                if hub is None:
                    continue
                weights = {self._edges[eid].source: self.effective_weight(self._edges[eid])
                           for eid in self.hubs[hub].member_edge_ids if eid in self._edges}
                for node in self._card_members(hit.node_id, [hit.node_id], hub):
                    if node in seen or node not in turns:
                        continue
                    value = (seeds.get(node, 0.0), weights.get(node, 0.0))
                    extras[node] = max(extras.get(node, (0.0, 0.0)), value)
            for node in sorted(extras, key=lambda n: (-extras[n][0], -extras[n][1], n)):
                t = turns[node]
                append_record(RecallHit(node, t.turn_id, t.user_text, t.assistant_text,
                                        t.started_at, 0.0), 1000, False)
        parts.append(footer)
        self.last_context["omitted"] = [h.node_id for h in hits if h.node_id not in seen]
        logger.info("memory context selected=%s injected=%s excerpted=%s omitted=%s",
                    self.last_context["selected"], self.last_context["injected"],
                    self.last_context["excerpted"], self.last_context["omitted"])
        return "\n\n".join(parts)

    def _own_hub_id(self, node_id: int) -> int | None:
        """turn 节点的 own hub（hub.created_event == 该节点；与
        reinforce_citations 的 own-hub 解析同规则）。无 own hub 返回
        None（老库撞号/单成员库容错：该 hit 保持原行）；多个同
        created_event 的 hub（存量异常库）取最小 hub id，确定性。"""

        candidates = sorted(
            hub.node_id for hub in self.hubs.values()
            if hub.created_event == node_id
        )
        return candidates[0] if candidates else None

    def _card_members(
        self, primary_node: int, forced: list[int], hub_id: int
    ) -> list[int]:
        """Keep forced members, then query evidence and association weight.

        Node IDs only break ties; numerical/time proximity is not relevance.
        """

        members = list(self.hub_members(hub_id))
        for node in forced:
            if node not in members:
                members.append(node)
        cap = self.config.event_card_max_members
        if len(members) > cap:
            forced_set = set(forced)
            seeds = getattr(self, "_last_query_seeds", {})
            weights = {self._edges[eid].source: self.effective_weight(self._edges[eid])
                       for eid in self.hubs[hub_id].member_edge_ids if eid in self._edges}
            others = sorted(
                (n for n in members if n not in forced_set),
                key=lambda n: (-seeds.get(n, 0.0), -weights.get(n, 0.0), n),
            )
            members = forced + others[: max(0, cap - len(forced))]
        return sorted(members)

    def _format_hit_line(self, hit: RecallHit, now: datetime) -> str:
        timestamp = _parse_time(hit.started_at)
        return (
            f"- user={json.dumps(hit.user_text, ensure_ascii=False)} "
            f"assistant={json.dumps(_assistant_preview(hit.assistant_text), ensure_ascii=False)} "
            # night32-time-memory：三档时刻（绝对 + 相对）
            f"t={_format_event_time(timestamp, now)}"
            # 引用锚点（night15-citation）：行尾 [mem:{node_id}] 标注
            f" [mem:{hit.node_id}]"
        )

    def _format_card_lines(
        self, hub_id: int, members: list[int], turns_by_node: dict,
        now: datetime,
    ) -> list[str]:
        rows = [turns_by_node[n] for n in members if n in turns_by_node]
        if rows:
            times = [_parse_time(t.started_at) for t in rows]
            # night32-time-memory：span 行 min/max 各自三档格式化
            span = (
                f"{_format_event_time(min(times), now)}"
                f"~{_format_event_time(max(times), now)}"
            )
        else:
            span = "时间未知"
        lines = [f"- 事件卡#{hub_id}（{len(rows)} 条 · {span}）:"]
        for turn in rows:
            timestamp = _parse_time(turn.started_at)
            lines.append(
                f"  - user={json.dumps(turn.user_text, ensure_ascii=False)} "
                f"assistant={json.dumps(_assistant_preview(turn.assistant_text), ensure_ascii=False)} "
                f"t={_format_event_time(timestamp, now)} [mem:{turn.node_id}]"
            )
        return lines

    def _format_lane(
        self, title: str, hits: list[RecallHit], now: datetime
    ) -> str:
        lines = [title]
        if self.config.event_card_enabled:
            # 事件卡聚合（night22-event-cards，注入层局部）：命中 hit
            # → own hub 卡；同卡多 hit 合一（命中成员并入 forced）。
            # 卡在 lane 内保持原 hit 的位置与 lane 间排序。
            groups: dict[int, dict] = {}
            plan: list[tuple[str, object]] = []
            for hit in hits:
                hub_id = self._own_hub_id(hit.node_id)
                if hub_id is None:
                    plan.append(("line", hit))
                    continue
                group = groups.get(hub_id)
                if group is None:
                    groups[hub_id] = {
                        "primary": hit.node_id, "forced": [hit.node_id],
                    }
                    plan.append(("card", hub_id))
                elif hit.node_id not in group["forced"]:
                    group["forced"].append(hit.node_id)
            if groups:
                turns_by_node = {
                    t.node_id: t for t in self.store.load_turns()
                }
                for kind, item in plan:
                    if kind == "line":
                        lines.append(self._format_hit_line(item, now))
                    else:
                        group = groups[item]
                        members = self._card_members(
                            group["primary"], group["forced"], item
                        )
                        lines.extend(
                            self._format_card_lines(
                                item, members, turns_by_node, now)
                        )
                return "\n".join(lines)
        for hit in hits:
            lines.append(self._format_hit_line(hit, now))
        return "\n".join(lines)


def _assistant_preview(text: str) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= 50:
        return normalized
    return normalized[:50] + "..."


def _dot(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return math.fsum(x * y for x, y in zip(a, b))
