"""主动推送共享治理（night14 wake14-governance）。

白名单 + 全局冷却记账从 SchedulerPlugin 提取为独立对象——wake 与
scheduler 共用同一实例："两次主动消息的最小间隔"是全局语义，不能
各记各的（PLAN-night14 第 0.3 条）。语义随迁自 night13
sched13-instant，等价性铁证 = night13 全部调度/场景测试零改动通过：

- targets 白名单（"channel:chat_id" 列表）；空 = 拒发一切主动消息；
- cooldown_seconds 全局冷却默认 3600s——mark_pushed 记账、
  cooldown_active 判定（冷却内到期的任务由调用方 defer 到冷却
  结束，不丢）；
- **Alert 豁免语义不变**：告警投递不经 mark_pushed 记账、不被冷却
  挡（告警优先）——豁免由调用方（SchedulerPlugin.drain_alerts）
  保证，本类只提供记账原语；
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
                 clock: Callable[[], float] = time.time) -> None:
        # 目标白名单（"channel:chat_id" 列表）；空 = 拒发一切主动消息
        self.targets = [str(t) for t in (targets or [])]
        self.cooldown_seconds = max(0, int(cooldown_seconds))
        self.clock = clock
        # 距上次主动投递的时刻（epoch 秒）；None = 本进程从未主动投
        # 递，冷却不挡首条。Alert 豁免通道不经此记账。
        self.last_push_at: Optional[float] = None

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

    def mark_pushed(self, now: float) -> None:
        """记账一次主动投递（调度 instant/soft 与 wake 共享推进；
        Alert 豁免通道**不**调用本方法——语义由调用方保证）。"""

        self.last_push_at = float(now)
