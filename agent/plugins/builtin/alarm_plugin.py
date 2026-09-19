"""自报警插件（night12 plug12-self-alarm 自 agent/loop.py 迁入）。

连续失败计数/冷却 1800s/两键非空判定/`[Isla 自警]` 文案与发布路径
逐字段保持；任一消息处理成功经 after_turn 清零计数（上次告警时间
保留，冷却照算）；未配置（空串）永不发布；发布失败只记 warning 不抛。
时钟为模块级 _monotonic（monkeypatch 可注入——test_self_alarm 与
test_night11_scenarios 的 patch 目标，instruction 明说允许适配）。
"""
from __future__ import annotations

import logging
import time

from agent.outbound import OutboundMessage
from agent.plugins.base import Plugin, PluginContext, TurnHandle

logger = logging.getLogger(__name__)

# 自报警常量（night11 r11-self-alarm）：连续失败达阈值且距上次告警
# ≥ 冷却期才发布（alarm_channel/alarm_chat_id 未配置=永不发布）
_ALARM_AFTER_CONSECUTIVE = 3
_ALARM_COOLDOWN_S = 1800.0


def _monotonic() -> float:
    """单调时钟（模块级函数：测试 monkeypatch 注入）。"""
    return time.monotonic()


class AlarmPlugin(Plugin):
    """自报警插件：连续失败达阈值告警；任一成功清零计数（冷却照算）。"""

    name = "alarm"

    def __init__(self, alarm_channel: str, alarm_chat_id: str) -> None:
        self._alarm_channel = alarm_channel
        self._alarm_chat_id = alarm_chat_id
        self._consecutive_failures = 0
        self._last_alarm_at = 0.0
        self._ctx: PluginContext | None = None

    def initialize(self, ctx: PluginContext) -> None:
        self._ctx = ctx

    async def after_turn(self, turn: TurnHandle) -> None:
        # 任一消息处理成功即失败计数清零（上次告警时间保留，冷却照算）
        self._consecutive_failures = 0

    async def on_error(self, msg, exc) -> None:
        self._consecutive_failures += 1
        if not self._alarm_channel or not self._alarm_chat_id:
            return  # 未配置：永不发布
        if self._consecutive_failures < _ALARM_AFTER_CONSECUTIVE:
            return
        now = _monotonic()
        if now - self._last_alarm_at < _ALARM_COOLDOWN_S:
            return
        self._last_alarm_at = now
        n = self._consecutive_failures
        try:
            await self._ctx.bus.publish_outbound(OutboundMessage(
                channel=self._alarm_channel,
                role="assistant",
                chat_id=self._alarm_chat_id,
                text=(f"[Isla 自警] 连续 {n} 轮消息处理失败，"
                      f"请检查 journalctl -u isla-qqbot"),
            ))
        except Exception as e:
            logger.warning(f"自报警发布失败: {e}", exc_info=True)
