"""ShareRecallTool：已投递分享检索工具（PLAN-proactive-continuity-
expression step3；REVIEW P1 权限范围修订；PLAN-proactive-complete-
remediation step3 事件权威修订；PLAN-proactive-identity-receipt-
closure 设计三：正文/标题/摘要共同生成候选，事件负责核验）。

模型经 function calling 查回自己在本会话发送的主动分享（用户引用较
早分享、或需要确认「这不是你发的吗」类归属时）。

数据权威：事件库（event_kind='share' 且 delivery_status='delivered'
且 chat_id 匹配的 events 行）——失败/在途投递永不出现。检索算法
（设计三）：
1. 固定可信 (channel, chat_id) 与结果上限；
2. 事件正文查询产生候选 expression_id；
3. 正文缓存（share_records，可有界淘汰）与持久来源表（share_sources，
   与事件同寿命）的 title/summary/content 查询产生补充候选；
4. 候选并集逐个回事件库核验：存在、目标一致、share 类别、delivered；
5. 合格的权威事件作为结果基础，缓存/来源表只补充来源字段；去重后
   按真实投递时间和稳定事件 ID 排序，最后再截断 limit。

缓存命中已删除/失败/他方目标的事件仍拒绝；事件库不可用时不得通过
缓存绕过权限或删除事实（fail-closed）。LIKE 的 %/_ 按字面子串转义。

权限范围（REVIEW P1）：由运行时经 target_provider 提供可信的当前
(channel, chat_id)——模型不得经参数自选范围；关键词与精确 ID 两路
都在工具内校验归属，其他目标/其他渠道的分享一律不可见（含存在性—
—拒绝话术与未找到一致）。无运行时目标（工具运行在会话之外）时拒绝
查询而非查全库。只读面：不写任何状态，不做投递。实例由
main.build_agent 在投递账本装配后注册（账本缺席 = 工具不注册，模型
面零暴露）。
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from agent.tools.base import Tool
from agent.share_context import (CONTEXT_FIELDS, render_share_background,
                                 SHARE_FOLLOWUP_DISCIPLINE)

# 结果截断（单条原文展示上限——检索是回忆线索不是全文导出）
_TEXT_TRUNC = 320
_LIMIT_MAX = 10
# 候选并集单源上限（核验后按真实投递时间排序、再截 limit）
_CANDIDATE_CAP = 50

# 统一拒绝话术：不泄漏其他目标分享的存在性
_NOT_FOUND = "没有找到本会话可查的已投递分享记录。"


class ShareRecallTool(Tool):
    """已投递分享检索：按关键词（标题/原文子串）或 expression_id 精
    确查回——范围恒为当前会话，身份以事件库为准。"""

    name = "recall_share"
    description = (
        "查回你之前在本会话主动发送给对方的分享记录（只有真实投递成"
        "功的），包括来源片段、当时反应与分享缘由。用户追问背景、为什么这么说、"
        "引用较早的分享、或你需要确认某段话是不是你发送"
        "的时使用：query 按关键词模糊匹配标题/原文/要点；expression_id "
        "按记录 ID 精确查询。两者都不给时返回错误。只能查当前会话的"
        "记录。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "关键词子串（匹配标题/原文/要点，"
                    "不区分大小写）；与 expression_id 二选一",
            },
            "expression_id": {
                "type": "string",
                "description": "精确 expression_id（如 wake:xxx:123、"
                    "expl:xxx:123）；给出时优先于 query",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "description": "query 模式返回条数上限（默认 5，最多 "
                    "10）",
            },
        },
    }

    def __init__(self, ledger,
                 target_provider: Optional[Callable] = None,
                 session_store=None) -> None:
        self._ledger = ledger
        # 运行时可信目标：() -> (channel, chat_id) | None。None/缺省 =
        # 无法确定会话，工具拒绝一切查询（fail-closed）。
        self._target_provider = target_provider
        # 事件库（身份权威）：非 None 时关键词/ID 查询经 events 行核
        # 验（缓存淘汰后仍可确认发送事实）；None 回退账本（兼容构造）。
        self._store = session_store

    def _scope(self):
        if self._target_provider is None:
            return None
        try:
            scope = self._target_provider()
        except Exception:
            return None
        if not scope:
            return None
        channel, chat_id = str(scope[0] or ""), str(scope[1] or "")
        if not channel or not chat_id:
            return None
        return channel, chat_id

    def _verify_event(self, event, channel: str, chat_id: str) -> bool:
        """事件行身份核验（设计三第 4 步，精确 ID 与候选并集共用）：
        存在、目标一致、share 类别、成功投递。"""
        return (event is not None
                and str(event.channel or "") == channel
                and str(event.chat_id or "") == chat_id
                and event.role == "assistant"
                and event.event_kind == "share"
                and event.delivery_status == "delivered")

    def _enrich(self, row: dict) -> dict:
        """事件行 ←→ 来源表/账本行合并：事件给身份（seq/投递时刻），
        来源表与账本给来源材料（title/summary/source_ref，可缺席——
        淘汰不阻断；来源表与事件同寿命优先）。"""
        expr_id = str(row.get("expression_id") or "")
        if self._store is not None and expr_id:
            try:
                src = self._store.get_share_source(expr_id)
            except Exception:
                src = None
            if src:
                for key in ("title", "summary", "source_ref",
                            "source_kind", *CONTEXT_FIELDS, "used_memory_ids"):
                    if not row.get(key) and src.get(key):
                        row[key] = src.get(key)
        if self._ledger is not None and expr_id:
            try:
                cached = self._ledger.get_share(expr_id)
            except Exception:
                cached = None
            if cached:
                for key in ("title", "summary", "source_ref", "stance", "doubt"):
                    if not row.get(key) and cached.get(key):
                        row[key] = cached.get(key)
        return row

    def recent(self, channel: str, chat_id: str, limit: int = 3) -> list:
        """Use delivered events as authority even when the bounded cache is gone."""
        if self._store is None:
            return (self._ledger.recent_delivered_shares(channel, chat_id, limit=limit)
                    if self._ledger is not None else [])
        rows = []
        for event in self._store.load_share_events(channel, chat_id, limit=limit):
            if self._verify_event(event, channel, chat_id):
                rows.append(self._enrich({
                    "expression_id": event.expression_id, "seq": event.seq,
                    "channel": channel, "chat_id": chat_id,
                    "content": event.text, "delivered_at": event.delivered_at}))
        return rows

    def _find_by_expression(self, channel: str, chat_id: str,
                            expr_id: str) -> Optional[dict]:
        """精确 ID 查询：与候选并集共用同一核验方法（含 share 类别校
        验——设计三）。事件库在场而事件行缺席/不合格（旧数据未回填、
        已被 /undo/清理删除、失败、他方）不回退正文缓存——已删除事件
        不得经缓存复活，旧数据可见性由 backfill 迁移恢复。仅事件库缺
        席（构造未传 store）时才回退账本行；事件库查询失败 fail-
        closed。"""
        if self._store is not None:
            try:
                event = self._store.get_event_by_expression(expr_id)
            except Exception:
                return None  # 事件库不可用：不绕缓存
            if not self._verify_event(event, channel, chat_id):
                return None
            return self._enrich({
                "expression_id": expr_id,
                "channel": channel,
                "chat_id": chat_id,
                "seq": event.seq,
                "event_id": event.event_id,
                "content": event.text,
                "delivered_at": event.delivered_at,
            })
        if self._ledger is None:
            return None
        try:
            row = self._ledger.get_share(expr_id)
        except Exception:
            return None
        if row is None or not row.get("delivered_at") \
                or str(row.get("channel") or "") != channel \
                or str(row.get("chat_id") or "") != chat_id:
            return None
        return dict(row)

    def _search(self, channel: str, chat_id: str, needle: str,
                limit: int) -> list:
        """关键词查询（设计三）：正文 + 缓存 + 持久来源共同生成候选
        expression_id，并集逐个回事件库核验；合格权威事件为结果基础，
        缓存/来源表只补来源字段；按真实投递时间和稳定 ID 排序后截断。
        事件库在场而查询/核验失败 → fail-closed 返回空（不通过缓存绕
        过权限或删除事实）。"""
        if self._store is None:
            return self._search_ledger_only(channel, chat_id, needle,
                                            limit)
        candidates: dict = {}  # expression_id → None（并集，保序去重）
        try:
            for expr_id in self._store.find_share_ids_by_body(
                    channel, chat_id, needle, _CANDIDATE_CAP):
                candidates[str(expr_id)] = None
            for expr_id in self._store.find_share_ids_by_source(
                    channel, chat_id, needle, _CANDIDATE_CAP):
                candidates.setdefault(str(expr_id), None)
        except Exception:
            return []  # 事件库不可用：不通过缓存绕过
        if self._ledger is not None:
            try:
                rows = self._ledger.search_shares(
                    needle, channel=channel, chat_id=chat_id,
                    limit=_CANDIDATE_CAP)
            except Exception:
                rows = []
            for r in rows:
                key = str(r.get("expression_id") or "")
                if key:
                    candidates.setdefault(key, None)
        hits: list = []
        for expr_id in candidates:
            try:
                event = self._store.get_event_by_expression(expr_id)
            except Exception:
                return []  # 核验中断：fail-closed
            if not self._verify_event(event, channel, chat_id):
                continue  # 已删除/失败/他方/非 share：拒绝（含存在性）
            hits.append(self._enrich({
                "expression_id": expr_id,
                "channel": channel,
                "chat_id": chat_id,
                "seq": event.seq,
                "event_id": event.event_id,
                "content": event.text,
                "delivered_at": event.delivered_at,
            }))
        # 排序：真实投递时间降序（缺失排最后），稳定事件 ID 降序破同
        # 值（多趟稳定排序：先次要键后主要键），最后再截断 limit
        hits.sort(key=lambda r: int(r.get("event_id") or 0), reverse=True)
        hits.sort(key=lambda r: str(r.get("delivered_at") or ""),
                  reverse=True)
        hits.sort(key=lambda r: r.get("delivered_at") is None)
        return hits[:limit]

    def _search_ledger_only(self, channel: str, chat_id: str, needle: str,
                            limit: int) -> list:
        """无事件库的兼容面：账本行直查（既有语义，目标过滤保留）。"""
        if self._ledger is None:
            return []
        try:
            rows = self._ledger.search_shares(
                needle, channel=channel, chat_id=chat_id, limit=limit)
        except Exception:
            return []
        ordered = sorted(
            rows,
            key=lambda r: ((r.get("delivered_at") or ""),
                           str(r.get("expression_id") or "")),
            reverse=True)
        return ordered[:limit]

    async def execute(self, **kwargs: Any) -> str:
        scope = self._scope()
        if scope is None:
            return "当前无法确定会话范围，不能查询分享记录。"
        channel, chat_id = scope
        expr_id = str(kwargs.get("expression_id") or "").strip()
        if expr_id:
            row = self._find_by_expression(channel, chat_id, expr_id)
            if row is None:
                return _NOT_FOUND
            return self._render([row])
        query = str(kwargs.get("query") or "").strip()
        if not query:
            return "错误：query 与 expression_id 至少给一个"
        try:
            limit = int(kwargs.get("limit") or 5)
        except (TypeError, ValueError):
            limit = 5
        limit = max(1, min(_LIMIT_MAX, limit))
        rows = self._search(channel, chat_id, query.casefold(), limit)
        if not rows:
            return f"没有找到匹配「{query}」的已投递分享。"
        return self._render(rows)

    @staticmethod
    def _render(rows: list) -> str:
        lines = []
        for r in rows:
            content = " ".join(str(r.get("content") or "").split())
            if len(content) > _TEXT_TRUNC:
                content = content[:_TEXT_TRUNC] + "…"
            title = " ".join(str(r.get("title") or "").split())
            lines.append(
                f"- expression_id={r.get('expression_id')}"
                f" | 投递时间 {r.get('delivered_at')}"
                f" | seq={r.get('seq')}"
                + (f" | 主题「{title}」" if title else "")
                + f"\n  原文：{content}"
                + "\n" + render_share_background(r))
        lines.append(f"共 {len(rows)} 条（均为本会话已投递记录）。")
        lines.append(SHARE_FOLLOWUP_DISCIPLINE)
        return "\n".join(lines)
