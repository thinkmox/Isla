"""出站接口的结构化消息模型。

turn 的输出不是裸字符串，而是 OutboundMessage：适配器层只消费这种
结构化事件（E1 预埋，为 E5 渠道分发语义锁界）。seq 由存储层分配，
渠道内单调递增。
"""
from __future__ import annotations

from dataclasses import dataclass

SCHEDULER_DIGEST = "scheduler_digest"


@dataclass
class OutboundMessage:
    """agent 对一轮输入的结构化输出事件。"""

    channel: str                        # 目标渠道（如 "cli"）
    role: str = "assistant"             # 事件角色（user / assistant / system）
    text: str = ""                      # 完整文本内容
    seq: int | None = None              # 渠道内序号，由 SessionStore 分配
    delivery_status: str = "pending"    # 投递状态（E5 前只有 pending/delivered）
    # 显式推送目标（opt9-push-tool）：None = 渠道按串行 _reply_chat_id
    # 路由（现状零回归）；非 None = 渠道以它为目标覆盖
    chat_id: str | None = None
    # 出站媒体（night25-meme-kernel）：meme 装饰命中的本地图片路径列表。
    # None = 无媒体（默认，逐位零回归）；media 不入库（SessionStore 落
    # 库不变，同 night15 入站先例），只随 final 投递路径出站
    media: list[str] | None = None
    # 表达溯源 metadata（PLAN-subjectivity-audit-fix P1）：programmatic
    # 回合从 InboundMessage 透传的四键（expression_id/state_id/intent_id/
    # source_kind）——渠道分发按它产生统一 delivered 回执；None = 无溯
    # 源（普通回合逐位零回归；生成失败的回合不携带，不产生投递回执）
    metadata: dict | None = None
    # 事件落库时刻（night32-time-anchor）：ISO 字符串，仅 load_history
    # 读路径回填（append_event 不设——时间锚基准恢复用；None = 非读
    # 路径构造，逐位零回归）
    created_at: str | None = None
    # 事件类别与归属（PLAN-proactive-complete-remediation §3.1）：事件
    # 行上的持久分类/目标/表达关联/真实投递时刻。写路径经 append_event
    # 关键字参数落库；读路径 load_history 回填。默认 None = 旧构造形态
    # （逐位零回归）；event_id 为稳定事件主键（seq 复用后仍唯一，
    # PLAN-proactive-identity-receipt-closure 设计一——回执结算以它
    # 与 expression_id 定位，不再单独依赖可复用语义的 seq）。
    event_kind: str | None = None
    expression_id: str | None = None
    delivered_at: str | None = None
    event_id: int | None = None
