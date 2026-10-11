"""memory V2 记忆域模型（语义照搬 plugins/memory/domain/model.py，单库适配）。

Isla 偏离：无 numpy，向量以 float32 序列（tuple[float, ...]）表示，
存储层负责与 BLOB 互转；MemoryConfig 追加 memory_db_path 字段定位单库。
"""
from __future__ import annotations

from dataclasses import dataclass

# 边类型（照搬 domain/graph.py）
MEMBERSHIP = 0
TEMPORAL_FORWARD = 1
TEMPORAL_BACKWARD = 2

EDGE_KIND_NAMES = {
    MEMBERSHIP: "membership",
    TEMPORAL_FORWARD: "temporal_forward",
    TEMPORAL_BACKWARD: "temporal_backward",
}

# 默认单库路径：Isla 把常规设计三库（会话索引/记忆快照/稀疏索引）合为一库
MEMORY_DB_PATH = "data/memory.db"


@dataclass(frozen=True)
class MemoryConfig:
    """一份确定性记忆动力学契约（默认值照搬 domain/model.py）。

    dynamics_rank_weight 为 night18 T1 追加（读路径排序融合系数，非
    原版动力学）：λ=0.0 关（lane 排序保持 night17 语义：时间降序）；
    λ∈(0,1] 开（lane 排序分 = (1−λ)·时间秩 + λ·动力学秩，动力学秩由
    D = reserve mass × 有效权重峰值 派生）。默认值使 v1 golden 全绿。

    sparse_weight 为 night19 追加（读路径种子构造的词项通道配比，非
    原版动力学）：0.0 关（种子 = dense 原始余弦，night18 行为逐位）；
    >0 开（种子 = tail_surprisal(dense) + sparse_weight·tail_surprisal
    (bm25)，原版 readout 双通道相加语义，sparse_weight 为 Isla 追加的
    通道配比系数）。默认值使 v1 golden 全绿。

    burst_context_enabled 为 night19 追加（continuation 上下文的 burst
    成员加权融合 + BM25 双通道证据，非原版动力学）：False 关（单史映
    射 context=unit(上一 turn user_dense) + dense-only 证据，night17/18
    行为逐位）；True 开（burst 成员融合 build_context 语义 + 补
    bm25_document_score 证据项，照原版 features L176-196）。默认值使
    v1 golden 全绿。

    citation_reinforce_enabled / citation_boost 为 night20 追加（T2 引
    用强化闭环，语义照搬 graph.py reinforce_feedback_nodes）：False 关
    （engine.reinforce_citations no-op，night19 行为逐位）；True 开
    （<mem:N> 引用的记忆节点 own-hub 成员边 potentiate）。citation_boost
    照搬原版 remember_boost 域 [1,3]、marker 出现时的默认 3.0；
    boost<=1.0 时公式层 no-op（gain=1）。默认值使全套既有测试零改动
    通过。

    recall_limit 为 night22 追加（召回窗口预算配置化）：engine.recall
    未显式传 limit 时取本值。域 [1,40] 照搬原版 context_recall_limit。
    默认值经 night22 R@k 大窗预演 + 复测证据翻档 8→40（原版默认同
    40；all@40 0.578 达验收锚、走平点在 24 前未现；判定依据记
    NOTES/benchmark-assumptions §3.4）；翻档硬门 = 全套既有测试零改
    动通过（v1 golden 门走显式 EVAL_LIMIT=8 不受影响）。

    event_card_enabled / event_card_max_members 为 night22 追加（事件
    卡聚窗注入，非原版动力学）：False 关（context_block 渲染与
    night20 逐位一致）；True 开（命中 hit 的 own hub 全体成员聚成一
    张事件卡注入——只聚合注入层，recall 返回的 turn 级 hits 与排序
    语义不动）。cap = event_card_max_members（≥1）。默认值使全套既有
    测试零改动通过。

    recall 安全五键为 recall-freeze-remediation 追加（读路径预算面，
    非原版动力学；见 PLAN-recall-freeze-remediation.md）：
    - recall_enabled：召回总闸。False 时 engine.recall 直接返回空
      hits（日志 stop_reason=disabled），只影响 recall，不影响
      memory commit/会话记录；wake/exploration 读端共用引擎同一开
      关，不存在绕过面。
    - recall_budget_ms：单次扩散 wall-clock 预算（>0）；超时停止扩
      散返回已收集 reserve（stop_reason=budget_timeout）。
    - recall_max_pops：单次扩散有效 pop 上限（>0）；替代旧 100_000
      防御常数（同一熔断面，不再有第二条无限 heap 路径）。
    - recall_max_heap_items：堆条目硬上限（>seed_top_k）；每次
      heappush 前检查，触顶即停止后续传播，被截断传播质量记
      discarded_mass（stop_reason=heap_limit）。
    - recall_seed_top_k：种子 top-K 截断宽度（≥1），在 _recall_seeds
      出口（融合完成后、进扩散前）统一执行，direct 语义不变。
    diffusion_impl 为阶段3回滚键："legacy"（原版逐 pop 全种子回注，
    逐位同旧）|"optimized"（方案A批量回注近似，须过对拍证据才可切，
    默认 legacy）。默认值使既有测试零改动通过。"""

    restart: float = 0.25
    tolerance: float = 1e-7
    learning_rate: float = 0.5
    activation_power: float = 2.0
    recurrent_budget: float = 1.0
    reverse_temporal_ratio: float = 0.25
    forgetting_enabled: bool = True
    dynamics_rank_weight: float = 0.9
    sparse_weight: float = 1.0
    burst_context_enabled: bool = True
    citation_reinforce_enabled: bool = True
    citation_boost: float = 3.0
    recall_limit: int = 40
    event_card_enabled: bool = True
    event_card_max_members: int = 6
    recall_enabled: bool = True
    recall_budget_ms: float = 1000.0
    recall_max_pops: int = 20000
    recall_max_heap_items: int = 200000
    recall_seed_top_k: int = 64
    diffusion_impl: str = "legacy"
    memory_db_path: str = MEMORY_DB_PATH

    def validate(self) -> None:
        """在读取任何输入前拒绝非法动力学。"""

        if self.tolerance <= 0.0:
            raise ValueError("tolerance must be positive")
        if self.learning_rate <= 0.0 or self.learning_rate > 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if self.activation_power < 1.0:
            raise ValueError("activation_power must be at least 1")
        if self.recurrent_budget <= 0.0:
            raise ValueError("recurrent_budget must be positive")
        if not 0.0 < self.restart <= 1.0:
            raise ValueError("restart must be in (0, 1]")
        if not 0.0 < self.reverse_temporal_ratio < 1.0:
            raise ValueError("reverse_temporal_ratio must be in (0, 1)")
        if not 0.0 <= self.dynamics_rank_weight <= 1.0:
            raise ValueError("dynamics_rank_weight must be in [0, 1]")
        if self.sparse_weight < 0.0:
            raise ValueError("sparse_weight must be >= 0")
        if not 1.0 <= self.citation_boost <= 3.0:
            raise ValueError("citation_boost must be in [1, 3]")
        if not 1 <= self.recall_limit <= 40:
            raise ValueError("recall_limit must be in [1, 40]")
        if self.event_card_max_members < 1:
            raise ValueError("event_card_max_members must be >= 1")
        # recall 安全五键（recall-freeze-remediation 阶段0/1/2 校验面）
        if self.recall_budget_ms <= 0.0:
            raise ValueError("recall_budget_ms must be positive")
        if self.recall_max_pops < 1:
            raise ValueError("recall_max_pops must be >= 1")
        if self.recall_max_heap_items < 1:
            raise ValueError("recall_max_heap_items must be >= 1")
        if self.recall_seed_top_k < 1:
            raise ValueError("recall_seed_top_k must be >= 1")
        if self.recall_max_heap_items <= self.recall_seed_top_k:
            raise ValueError(
                "recall_max_heap_items must be > recall_seed_top_k")
        if self.diffusion_impl not in ("legacy", "optimized"):
            raise ValueError(
                "diffusion_impl must be 'legacy' or 'optimized'")
        if not self.memory_db_path:
            raise ValueError("memory_db_path cannot be empty")


@dataclass(frozen=True)
class DiffusionOutcome:
    """单次 residual_push 扩散的预算结算与诊断（recall-freeze 阶段1）。

    stop_reason：converged（残差收敛）/heap_exhausted（堆耗尽，存量残差
    同旧版静默放弃）/budget_timeout/pop_limit/heap_limit（三者截断，
    truncated=True）/empty_seeds。discarded_mass 为截断放弃的传播质量；
    residual_mass 为退出时未结算残差（converged 时 ≈0）。"""

    seed_count: int
    pops: int
    pushes: int
    peak_heap: int
    elapsed_ms: float
    truncated: bool
    stop_reason: str
    discarded_mass: float = 0.0
    residual_mass: float = 0.0


@dataclass(frozen=True)
class RecallDiagnostics:
    """单次 recall 的诊断留据（recall-freeze 阶段5.1），挂在
    engine.last_recall 供插件/breaker 消费；日志由引擎按级别输出。"""

    source: str
    query_type: str
    seed_count_before: int
    seed_count_after: int
    pops: int
    pushes: int
    peak_heap: int
    elapsed_ms: float
    truncated: bool
    stop_reason: str
    hit_count: int
    disabled: bool = False
    over_budget: bool = False
    error: str = ""


@dataclass
class Turn:
    """一条已提交的 user/assistant 回合，按全局因果序排列。"""

    node_id: int
    turn_id: str
    channel: str
    user_text: str
    assistant_text: str
    user_dense: tuple[float, ...] | None
    assistant_dense: tuple[float, ...] | None
    started_at: str
    committed_at: str
    inter_gap_seconds: float | None


@dataclass
class Edge:
    """一条关系边。三态（weight/resource/plasticity_threshold）在边级，
    不是节点级 TTL——这是 memory 的核心语义，不得简化。"""

    source: int
    target: int
    kind: int
    weight: float
    resource: float
    plasticity_threshold: float
    # 信用账本：观察/复发/支持/独立四类信用的在线累计
    observed_credit: float = 0.0
    recurrent_credit: float = 0.0
    support_credit: float = 0.0
    independent_credit: float = 0.0
    last_support_seconds: float = 0.0
    last_stimulated_seconds: float = 0.0
    created_event: int = -1
    last_updated: int = -1
    edge_id: int | None = None


@dataclass(frozen=True)
class RecallHit:
    """一条召回结果：score 为扩散回稳质量，seed 为查询直接命中分。"""

    node_id: int
    turn_id: str
    user_text: str
    assistant_text: str
    started_at: str
    score: float
    seed: float = 0.0
    direct: bool = False


@dataclass
class HubRecord:
    """一个情景印迹（event-factorized engram）。

    Isla 偏离：省略 original 的 current_turn_id（未使用）；成员边由
    membership 边（member→hub）承载，hub 记录只存聚合信息。"""

    node_id: int
    created_event: int
    threshold: float
    innovation_mass: float
    member_edge_ids: tuple[int, ...] = ()


@dataclass
class PlasticityClock:
    """塑性时钟单例：真实时间与在线学习的间隔/复发尺度统计。

    resource_tau / threshold_tau 等派生量由 short/long_log_gap 在线导出
    （见 engine），不落库；落库的是生存函数的充分统计量。"""

    elapsed_seconds: float = 0.0
    short_log_gap: float | None = None
    long_log_gap: float | None = None
    short_gap_count: int = 0
    long_gap_count: int = 0
    # 双对数正态复发生存函数（retention）的在线充分统计量
    short_recurrence_log_gap: float | None = None
    long_recurrence_log_gap: float | None = None
    short_recurrence_log_m2: float = 0.0
    long_recurrence_log_m2: float = 0.0
    short_recurrence_weight: float = 0.0
    long_recurrence_weight: float = 0.0
    recurrence_log_mean: float | None = None
    recurrence_log_m2: float = 0.0
    recurrence_weight: float = 0.0
