"""Capture turn telemetry through the existing plugin hooks."""

from __future__ import annotations

import asyncio
import re
from time import monotonic

from agent.observability import ObservabilityStore, utc_now
from agent.plugins.base import Plugin, TurnHandle

_MEMORY_ANCHOR = re.compile(r"\[mem:(\d+)\]")
_TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


class ObservabilityPlugin(Plugin):
    name = "observability"

    def __init__(self, store: ObservabilityStore):
        self._store = store

    async def before_turn(self, turn: TurnHandle) -> None:
        turn.scratch["started"] = monotonic()
        turn.scratch["started_at"] = utc_now()
        recalled = (
            turn.ctx.get("memory_context") or turn.ctx.get("memories")
            or turn.ctx.get("memory_block") or ""
        )
        if isinstance(recalled, str):
            anchors = set(_MEMORY_ANCHOR.findall(recalled))
            count = (len(anchors) or None) if recalled else 0
            preview = recalled
        else:
            count = len(recalled) if isinstance(recalled, (list, tuple, dict)) else None
            preview = str(recalled)
        turn.scratch["recalled_count"] = turn.ctx.get("recalled_count", count)
        turn.scratch["recalled_preview"] = preview[:240]

    async def after_turn(self, turn: TurnHandle) -> None:
        started = turn.scratch.get("started")
        usage = turn.ctx.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        tokens = {field: usage.get(field, turn.ctx.get(field)) for field in _TOKEN_FIELDS}
        await asyncio.to_thread(
            self._store.record_turn,
            session_key=turn.session_key,
            channel=turn.channel,
            chat_id=str(turn.msg.chat_id or ""),
            started_at=turn.scratch.get("started_at"),
            finished_at=utc_now(),
            latency_ms=int((monotonic() - started) * 1000) if started is not None else None,
            recalled_count=turn.scratch.get("recalled_count"),
            recalled_preview=turn.scratch.get("recalled_preview"),
            compaction_generation=turn.ctx.get("compaction_generation"),
            user_preview=turn.msg.content,
            reply_preview=turn.reply,
            **tokens,
        )

    async def on_error(self, msg, exc: BaseException) -> None:
        await asyncio.to_thread(
            self._store.record_error,
            channel=msg.channel,
            session_key=msg.session_key,
            error_type=type(exc).__name__,
            message=str(exc),
        )
