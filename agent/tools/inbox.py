"""InboxTool：内容信箱工具（night21-inbox-tool）。

模型经 function calling 读取 eventmail 未读内容清单并显式结算——
内容源从 payload 魔法约定升级为到点回合手里的能力（遵循
soft 回合带工具的 ToolGrant 设计；推送/调度四件围栏照剔，见
scheduler_plugin._SOFT_DISABLED_TOOLS）。实例由 main.build_agent 在
schedule_targets 非空块装配，与 scheduler/wake 共用同一
EventMailStore；settle 与 digest: 消费共用 unsettled/settle 语义
——先到先得，不双花。
"""
from __future__ import annotations

from typing import Any

from agent.tools.base import Tool

# 摘要截断（超长条目不淹清单）
_SUMMARY_TRUNC = 80
# list 条数上限：默认 10，夹紧 1..50
_LIMIT_DEFAULT = 10
_LIMIT_MAX = 50


class InboxTool(Tool):
    """内容信箱：action=list 读未读清单 / action=settle 显式结算。"""

    name = "inbox"
    description = (
        "内容信箱：读取 feed 等来源积累的未读条目并做消费结算。"
        "action=list 返回未读清单（编号/来源/标题/链接/mail_id/摘要）；"
        "action=settle 按 mail_ids 结算已消费条目（结算后不再出现在"
        "未读清单；与定时汇报任务共用同一信箱，先到先得）。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "settle"],
                "description": "list=未读清单（默认）；settle=结算条目",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "description": "list 返回条数上限（默认 10，最多 50）",
            },
            "mail_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "action=settle 必填：要结算的 mail_id "
                    "列表（来自 list 输出的 mail_id=…）",
            },
        },
    }

    def __init__(self, eventmail) -> None:
        self._eventmail = eventmail

    async def execute(self, **kwargs: Any) -> str:
        action = str(kwargs.get("action") or "list").strip().lower()
        if action == "list":
            return self._list(kwargs.get("limit"))
        if action == "settle":
            return self._settle(kwargs.get("mail_ids"))
        return "错误：action 必须是 list/settle 之一"

    def _list(self, limit_raw) -> str:
        try:
            limit = (int(limit_raw) if limit_raw is not None
                     else _LIMIT_DEFAULT)
        except (TypeError, ValueError):
            limit = _LIMIT_DEFAULT
        limit = max(1, min(_LIMIT_MAX, limit))
        items = self._eventmail.unsettled_content()
        if not items:
            return "信箱是空的：当前没有未读内容。"
        lines = []
        for i, item in enumerate(items[:limit], 1):
            summary = str(item.get("summary") or "")
            if len(summary) > _SUMMARY_TRUNC:
                summary = summary[:_SUMMARY_TRUNC] + "…"
            lines.append(
                f"{i}. [{item['source_id']}] {item['title']} | "
                f"{item.get('url') or '（无链接）'} | "
                f"mail_id={item['mail_id']}"
                + (f" | {summary}" if summary else ""))
        shown = min(limit, len(items))
        lines.append(
            f"共 {len(items)} 条未读"
            + (f"（本次显示 {shown} 条，结算请带上对应 mail_id）"
               if shown < len(items) else "。"))
        return "\n".join(lines)

    def _settle(self, mail_ids) -> str:
        if not isinstance(mail_ids, list):
            return "错误：action=settle 需要 mail_ids 数组（list 输出" \
                   "中的 mail_id=…）"
        ids = [str(m).strip() for m in mail_ids if str(m).strip()]
        if not ids:
            return "错误：action=settle 需要 mail_ids 数组（list 输出" \
                   "中的 mail_id=…）"
        settled, skipped = 0, 0
        for mail_id in ids:
            if self._eventmail.settle_content(
                    mail_id, settlement_ref="inbox-tool"):
                settled += 1
            else:
                skipped += 1  # 未知或已结算：幂等跳过不报错
        result = f"已结算 {settled} 条"
        if skipped:
            result += f"，未知/已结算跳过 {skipped} 个"
        return result + "。"
