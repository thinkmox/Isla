"""主动推送共享治理（night14 wake14-governance）。

白名单 + 全局冷却记账从 SchedulerPlugin 提取为独立对象——wake 与
scheduler 共用同一实例："两次主动消息的最小间隔"是全局语义，不能
各记各的（PLAN-night14 第 0.3 条）。语义随迁自 night13
sched13-instant，等价性铁证 = night13 全部调度/场景测试零改动通过：

- targets 白名单（"channel:chat_id" 列表）；空 = 拒发一切主动消息；
- cooldown_seconds 全局冷却默认 3600s——mark_pushed 记账、
  cooldown_active 判定（冷却内到期的任务由调用方 defer 到冷却
  结束，不丢）；
- daily_cap 每日主动发送上限（owner 指示，2026-09-23；0=不设上限，
  默认 0 保持既有构造零回归）——mark_pushed 同账本按本地日期计数、
  daily_cap_active 判定（达限任务由调用方 defer 到次日零点，上限
  随日历日重置；记账纯内存，重启清零，与 last_push_at 同语义）；
- **Alert 豁免语义不变**：告警投递不经 mark_pushed 记账、不被冷却
  与每日上限挡（告警优先）——豁免由调用方（SchedulerPlugin.
  drain_alerts）保证，本类只提供记账原语；
- resolve_target 缺省目标解析：白名单唯一项自动填充；多于一项目标
  且未指定 → ValueError 要求明确；空白名单 → 明确报"未配置"。

时钟经构造参数 clock 注入（默认 time.time）；零 I/O 纯记账对象，
测试全离线。
"""
from __future__ import annotations

import time
from typing import Callable, List, Optional, Tuple


class ProactiveGovernance:
    """主动推送治理：目标白名单 + 全局冷却记账（可多消费者共享）。"""

    def __init__(self, targets=None, cooldown_seconds: int = 3600,
                 daily_cap: int = 0,
                 clock: Callable[[], float] = time.time) -> None:
        # 目标白名单（"channel:chat_id" 列表）；空 = 拒发一切主动消息
        self.targets = [str(t) for t in (targets or [])]
        self.cooldown_seconds = max(0, int(cooldown_seconds))
        # 每日主动发送上限（0 = 不设上限）；scheduler 与 wake 共享同一
        # 账本，Alert 豁免通道不经记账
        self.daily_cap = max(0, int(daily_cap))
        self.clock = clock
        # 距上次主动投递的时刻（epoch 秒）；None = 本进程从未主动投
        # 递，冷却不挡首条。Alert 豁免通道不经此记账。
        self.last_push_at: Optional[float] = None
        # 每日计数账本（本地日期 "YYYY-MM-DD" → 当日主动投递次数）；
        # 跨日惰性滚动（读/记时发现日期变化即清零）
        self._daily_counts: dict = {}
        # 表达身份去重（PLAN-proactive-authoritative-settlement §四：
        # 同一 expression_id 只入成功账一次——结算重试/重复分发不重复
        # 推进冷却与日额度；纯内存，重启清零语义不变）
        self._settled_expressions: set = set()

    # ── 白名单 ────────────────────────────────────────────────────

    def target_allowed(self, channel: str, chat_id: str) -> bool:
        return f"{channel}:{chat_id}" in self.targets

    def resolve_target(self, channel: Optional[str],
                       chat_id: Optional[str]) -> Tuple[str, str]:
        """缺省目标解析：显式指定原样返回；白名单唯一项自动填充；
        多于一项目标且未指定 → ValueError 要求明确。"""

        if channel and chat_id:
            return channel, chat_id
        if not self.targets:
            raise ValueError(
                "推送目标未配置（schedule_targets 白名单为空），"
                "已拒绝创建定时任务")
        if len(self.targets) == 1:
            resolved = self.targets[0].split(":", 1)
            if len(resolved) == 2:
                return (channel or resolved[0], chat_id or resolved[1])
        raise ValueError(
            "推送目标未明确：schedule_targets 配置了 "
            f"{len(self.targets)} 个目标，请在参数中显式给出 channel 与 chat_id"
        )

    def count_targets(self) -> int:
        return len(self.targets)

    # ── 全局冷却记账（scheduler 与 wake 共用同一实例） ────────────

    def cooldown_active(self, now: float) -> bool:
        """now 是否落在全局冷却窗内（last_push_at 起 cooldown_seconds）。"""

        return (self.last_push_at is not None
                and now - self.last_push_at < self.cooldown_seconds)

    # ── 每日主动发送上限记账（与冷却同一账本入口 mark_pushed） ────

    def _today(self, now: float) -> str:
        return time.strftime("%Y-%m-%d", time.localtime(now))

    def pushes_today(self, now: float) -> int:
        """当前本地日期已记账的主动投递次数（跨日自动清零）。"""

        return self._daily_counts.get(self._today(now), 0)

    def daily_cap_active(self, now: float) -> bool:
        """now 所在本地日是否已达每日上限（0 = 不设上限恒 False）。"""

        return 0 < self.daily_cap <= self.pushes_today(now)

    def mark_pushed(self, now: float, *,
                    expression_id: str | None = None) -> None:
        """记账一次主动投递（调度 instant/soft 与 wake 共享推进；
        Alert 豁免通道**不**调用本方法——语义由调用方保证）。

        expression_id 给出时（权威结算消费面）：同一表达只入成功账一
        次（重复结算/恢复重试零重复记账）；now 应为真实 delivered_at
        ——冷却锚与日期归属按真实投递时刻，重试/重启不搬动投递日期。"""

        if expression_id:
            key = str(expression_id)
            if key in self._settled_expressions:
                return
            self._settled_expressions.add(key)
        self.last_push_at = float(now)
        day = self._today(now)
        self._daily_counts[day] = self._daily_counts.get(day, 0) + 1
