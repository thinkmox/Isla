"""图记忆读写闭环插件（night12 plug12-memory 自 agent/loop.py 迁入）。

召回/commit/MemoryBreaker 逐行等价迁移；recall→commit 的 evidence 交接
是本轮唯一跨钩子状态契约：before_turn 召回 hits 暂存 turn.scratch（按
插件 name 命名空间、回合结束即弃，不跨回合泄漏），after_turn 消费后
清除。熔断语义逐字段保持：开门时跳过 + debug 日志；失败不拖垮回合。
"""
from __future__ import annotations

import logging
import re
import time

from agent.plugins.base import Plugin, TurnHandle

logger = logging.getLogger(__name__)

# embedding 故障熔断常量（opt9-embedder-breaker，修 night2 假设第 21 条）
_MEMORY_BREAKER_FAILURES = 3
_MEMORY_BREAKER_COOLDOWN_S = 300.0

# 回复中的记忆引用标注（night15-citation）：<mem:12> → 12；只认非负整数
_CITED_RE = re.compile(r"<mem:(\d+)>")


class MemoryBreaker:
    """embedding 故障熔断器：连续失败达阈值 → 冷却期内跳过召回/commit，
    冷却过后放行试探（试探失败重新开门，成功清零回关闭态）。clock 可注入
    单调时钟，供离线测试逐值快进。
    """

    def __init__(
        self,
        failures: int = _MEMORY_BREAKER_FAILURES,
        cooldown_s: float = _MEMORY_BREAKER_COOLDOWN_S,
        clock=time.monotonic,
    ) -> None:
        self._threshold = failures
        self._cooldown_s = cooldown_s
        self._clock = clock
        self._failures = 0
        self._open_until = 0.0

    def record_success(self) -> None:
        self._failures = 0
        self._open_until = 0.0

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self._threshold:
            self._open_until = self._clock() + self._cooldown_s

    def allow(self) -> bool:
        """关闭态放行；开门后冷却期内拒绝；冷却已过放行试探。"""
        if self._open_until == 0.0:
            return True
        if self._clock() >= self._open_until:
            return True
        return False


# turn.scratch 中暂存 pre-turn 召回 hits 的键（recall→commit evidence
# 交接，本插件命名空间内私有）
_SCRATCH_HITS_KEY = "recall_hits"


class MemoryPlugin(Plugin):
    """记忆插件：before_turn 召回注入 ctx，after_turn 以召回证据 commit。"""

    name = "memory"

    def __init__(self, engine) -> None:
        self._engine = engine
        # 熔断器实例随插件持有（loop._memory_breaker 经兼容 property 转发，
        # 既有测试注入自定义熔断器的路径不变）
        self.breaker = MemoryBreaker()

    async def before_turn(self, turn: TurnHandle) -> None:
        if not self.breaker.allow():
            logger.debug("记忆熔断冷却期内，本轮跳过召回")
            return
        try:
            hits = self._engine.recall(turn.msg.content)
            turn.ctx["memory_block"] = self._engine.context_block(hits)
            self.breaker.record_success()
            # hits 暂存本回合 scratch，供 after_turn 构造 commit evidence
            turn.scratch[_SCRATCH_HITS_KEY] = hits
        except Exception as e:
            self.breaker.record_failure()
            logger.warning(f"记忆召回失败（本轮不注入）: {e}", exc_info=True)
            return
        # 召回审计（night15-citation）：逐 hit 记 recall 事件。追加式
        # 只写不改；失败只 warning 不拖垮回合、不计入 embedding 熔断
        # （审计与 embedding 闭环故障面分离）。
        try:
            for hit in hits:
                self._engine.store.record_usage(
                    "recall", hit.node_id,
                    channel=turn.channel, turn_id=hit.turn_id,
                )
        except Exception as e:
            logger.warning(f"recall usage 记录失败（不影响回合）: {e}")

    async def after_turn(self, turn: TurnHandle) -> None:
        hits = turn.scratch.pop(_SCRATCH_HITS_KEY, None)  # 消费后即清
        cited_nodes = self._record_cited(turn)
        if not self.breaker.allow():
            logger.debug("记忆熔断冷却期内，本轮跳过 commit")
            self._reinforce_cited(turn, cited_nodes)
            return
        try:
            self._engine.commit_turn(
                channel=turn.channel,
                user_text=turn.msg.content,
                assistant_text=turn.reply,
                evidence=(
                    {hit.node_id: hit.seed for hit in hits if hit.direct}
                    if hits
                    else None
                ),
                # night19-query-diffusion：pre-turn 召回的扩散回稳分布
                # 进写路径（注入窗口内 hit.score 即 reserve 质量；召回
                # 为空/缺省传 None=无扩散融合，既有容错面不变）
                reserve=(
                    {hit.node_id: hit.score for hit in hits if hit.score > 0.0}
                    if hits
                    else None
                ),
            )
            self.breaker.record_success()
        except Exception as e:
            # 记忆故障不拖垮对话回合（参考事件解耦的容错语义）
            self.breaker.record_failure()
            logger.error(f"记忆 commit 失败: {e}", exc_info=True)
        # T2 引用强化（night20-citation-loop）：commit 之后触发（照搬
        # 原版 learn → reinforce 次序，last_updated 盖当前事件戳）；
        # 纯本地边运算不依赖 embedding，熔断开门时照常执行
        self._reinforce_cited(turn, cited_nodes)

    def _reinforce_cited(self, turn: TurnHandle, cited_nodes: list[int]) -> None:
        """把解析出的已知引用节点交给引擎强化（night20-citation-loop）。

        duck-typed 引擎无 reinforce_citations 方法时静默跳过（既有
        FakeEngine 面零改动）；异常只 warning 不拖回合——与 usage 审计
        同一容错面。"""
        if not cited_nodes:
            return
        reinforce = getattr(self._engine, "reinforce_citations", None)
        if not callable(reinforce):
            return
        try:
            reinforce(cited_nodes)
        except Exception as e:
            logger.warning(f"引用强化失败（不影响回合）: {e}")

    def _record_cited(self, turn: TurnHandle) -> list[int]:
        """解析回复中的 <mem:N> 标注并逐个记 cited 事件（night15-citation）。

        去重保持出现序；未知节点（未 commit 过的 N）与解析/记录失败一律
        忽略 + debug/warning，绝不拖垮回合。返回已知节点的出现序列表
        （night20 起供引用强化复用）。"""
        try:
            reply = turn.reply or ""
            seen: list[int] = []
            for match in _CITED_RE.finditer(reply):
                node_id = int(match.group(1))
                if node_id not in seen:
                    seen.append(node_id)
            if not seen:
                return []
            known = {
                turn_row.node_id for turn_row in self._engine.store.load_turns()
            }
            confirmed: list[int] = []
            for node_id in seen:
                if node_id not in known:
                    logger.debug(f"cited 引用未知记忆节点 {node_id}，忽略")
                    continue
                confirmed.append(node_id)
                self._engine.store.record_usage(
                    "cited", node_id, channel=turn.channel,
                )
            return confirmed
        except Exception as e:
            logger.warning(f"cited usage 记录失败（不影响回合）: {e}")
            return []
