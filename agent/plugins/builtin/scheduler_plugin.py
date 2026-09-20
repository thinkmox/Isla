"""主动推送调度插件（night13 sched13-instant）。

时间驱动的主动推送 instant 档：v1.1 start(ctx) 钩子里建 durable
ScheduleStore 并起常驻 asyncio timer 循环；每轮 tick 取到期任务，
instant 档经治理检查（目标白名单 + 全局冷却）后经 bus 直投目标
会话并结算。治理保守起步（PLAN 总原则 4）：

- schedule_targets 默认空 = 拒发一切主动消息（创建与触发双拒绝）；
- 全局冷却默认 3600s——冷却内到期的任务延后到冷却结束（不丢）；
  Alert 类豁免在 sched13-alert 接线。

soft 档（AI 生成的定时播报）由 sched13-soft 接线：当前版本 tick 遇
mode=soft 任务结算为 skipped 并记日志（本轮不存在创建 soft 的路径，
占位仅防御）。

时钟经构造参数 clock 注入（tick(now) 为公开方法供测试直调，测试不
真 sleep、循环用注入时钟）。重启恢复：任务全在 sqlite，新实例同库
即续执行（durable）。
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Callable

from agent.outbound import OutboundMessage
from agent.plugins.base import Plugin, PluginContext
from agent.scheduler import ScheduleStore

logger = logging.getLogger(__name__)

# 循环兜底 tick 上限：即使没有近期到期任务也至少每秒推进一轮（wait
# 可被打断、时钟可被测试注入，短兜底保证响应性）
_TICK_CAP_S = 1.0


class SchedulerPlugin(Plugin):
    """instant 档调度插件：durable 任务 + 白名单/冷却治理 + timer 循环。"""

    name = "scheduler"

    def __init__(self, targets=None, cooldown_seconds: int = 3600,
                 db_path: str = "data/schedules.db",
                 clock: Callable[[], float] = time.time) -> None:
        # 目标白名单（"channel:chat_id" 列表）；空 = 拒发一切主动消息
        self._targets = [str(t) for t in (targets or [])]
        self._cooldown = max(0, int(cooldown_seconds))
        self._db_path = db_path
        self._clock = clock
        self._store: ScheduleStore | None = None
        self._ctx: PluginContext | None = None
        self._task: asyncio.Task | None = None
        # 距上次主动投递的时刻（epoch 秒）；None = 本进程从未主动投递，
        # 冷却不挡首条。Alert 豁免通道（sched13-alert）不经此记账。
        self._last_push_at: float | None = None
        self._terminated = False

    # ── 生命周期（契约 v1.1） ─────────────────────────────────────

    def initialize(self, ctx: PluginContext) -> None:
        self._ctx = ctx

    async def start(self, ctx: PluginContext) -> None:
        """常驻宿主（v1.1）：建 store + 起 timer 循环（幂等：重复
        start 不重建任务）。"""
        self._ctx = ctx
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.create_task(self._loop())

    def terminate(self) -> None:
        """同步幂等（契约）：cancel 循环任务 + 关 store。"""
        if self._terminated:
            return
        self._terminated = True
        if self._task is not None:
            self._task.cancel()
            self._task = None
        if self._store is not None:
            self._store.close()
            self._store = None

    @property
    def store(self) -> ScheduleStore:
        """惰性建 store：start 前的直调测试/工具面也持有同一实例。"""
        if self._store is None:
            self._store = ScheduleStore(self._db_path)
        return self._store

    # ── 治理 ─────────────────────────────────────────────────────

    def _target_allowed(self, channel: str, chat_id: str) -> bool:
        return f"{channel}:{chat_id}" in self._targets

    def resolve_target(self, channel: str | None,
                       chat_id: str | None) -> tuple[str, str]:
        """工具面（sched13-tools）用：缺省目标解析——白名单唯一项自动
        填充；多于一项目标且未指定 → ValueError 要求明确。"""
        if channel and chat_id:
            return channel, chat_id
        if len(self._targets) == 1:
            resolved = self._targets[0].split(":", 1)
            if len(resolved) == 2:
                return (channel or resolved[0], chat_id or resolved[1])
        raise ValueError(
            "推送目标未明确：schedule_targets 配置了 "
            f"{len(self._targets)} 个目标，请在参数中显式给出 channel 与 chat_id"
        )

    # ── 插件级任务 API（工具面 step4 直接复用，创建即过治理门） ──

    def create_job(self, *, name: str, trigger: str, payload: str,
                   channel: str, chat_id: str, mode: str = "instant",
                   at_time=None, interval_seconds=None, anchor_time=None,
                   now: float | None = None) -> dict:
        """创建任务：白名单外目标拒绝（ValueError——错误串由工具面
        返回模型），白名单内交 store 校验 trigger/参数。"""
        if now is None:
            now = self._now()
        if not self._target_allowed(channel, chat_id):
            raise ValueError(
                f"目标 {channel}:{chat_id} 未配置或不在 schedule_targets 白名单，"
                f"已拒绝创建定时任务（主动消息白名单为 {self._targets or '空'}）")
        return self.store.add_job(
            name=name, trigger=trigger, payload=payload, channel=channel,
            chat_id=chat_id, mode=mode, at_time=at_time,
            interval_seconds=interval_seconds, anchor_time=anchor_time,
            now=now)

    def list_jobs(self, enabled_only: bool = False) -> list[dict]:
        return self.store.list_jobs(enabled_only=enabled_only)

    def cancel_job(self, id_or_name: str) -> int:
        return self.store.cancel_job(id_or_name)

    # ── tick（公开方法：测试直调 + 循环体） ──────────────────────

    def _now(self) -> float:
        return float(self._clock())

    async def tick(self, now: float) -> int:
        """处理一轮到期任务，返回本 tick 实际投递条数。治理语义：

        白名单外 → 拒绝置 disabled（拒绝的推送不重试）；
        冷却内 → defer 到冷却结束（不丢）；
        instant 投递成功 → settle（every 推进 / 一次性 disabled）；
        投递异常 → 不结算，下轮宽限窗口内重试（宽限封顶重试次数）。
        """
        if self._terminated:
            return 0
        sent = 0
        for job in self.store.get_due(now):
            if job["mode"] == "soft":
                # soft 档由 sched13-soft 接线；当前版本占位防御：结算
                # skipped 防止反复到期刷日志（本轮无创建 soft 的路径）
                logger.warning(
                    "[scheduler] soft 任务 %s 到期但 soft 档未接线，跳过",
                    job["name"])
                self.store.settle(job["id"], ok=False, now=now)
                continue
            channel, chat_id = job["channel"], job["chat_id"]
            if not self._target_allowed(channel, chat_id):
                logger.warning(
                    "[scheduler] 任务 %s 目标 %s:%s 不在白名单，拒绝投递",
                    job["name"], channel, chat_id)
                self.store.reject_job(job["id"], now=now)
                continue
            if (self._last_push_at is not None
                    and now - self._last_push_at < self._cooldown):
                # 全局冷却：延后到冷却结束（不丢、不伪造投递）
                deferred_to = self._last_push_at + self._cooldown
                if deferred_to <= now:
                    deferred_to = now + _TICK_CAP_S
                self.store.defer_job(job["id"], deferred_to, now=now)
                logger.info(
                    "[scheduler] 任务 %s 命中全局冷却，延后到 %.0f", job["name"],
                    deferred_to)
                continue
            try:
                await self._ctx.bus.publish_outbound(OutboundMessage(
                    channel=channel, role="assistant", chat_id=chat_id,
                    text=job["payload"],
                ))
            except Exception as e:
                # 不结算：下轮 tick 在宽限窗口内重试，超宽限按 missed 处理
                logger.warning(
                    "[scheduler] 任务 %s 投递失败（下轮重试）: %s",
                    job["name"], e)
                continue
            self._last_push_at = now
            self.store.settle(job["id"], ok=True, now=now)
            sent += 1
        return sent

    # ── 常驻循环 ─────────────────────────────────────────────────

    def _next_delay(self, now: float) -> float:
        """睡眠至最近 next_fire（cap 1.0s 兜底 tick）。"""
        nearest = None
        for job in self.store.list_jobs(enabled_only=True):
            nf = job["next_fire"]
            if nf is None or nf <= now:
                continue
            if nearest is None or nf < nearest:
                nearest = nf
        if nearest is None:
            return _TICK_CAP_S
        return max(0.0, min(_TICK_CAP_S, nearest - now))

    async def _loop(self) -> None:
        logger.info("[scheduler] timer 循环启动（targets=%d, cooldown=%ds）",
                    len(self._targets), self._cooldown)
        try:
            while not self._terminated:
                now = self._now()
                try:
                    await self.tick(now)
                except Exception as e:
                    logger.warning("[scheduler] tick 异常（循环继续）: %s", e,
                                   exc_info=True)
                await asyncio.sleep(self._next_delay(now))
        except asyncio.CancelledError:
            logger.info("[scheduler] timer 循环停止")
            raise
