"""Build a compact request view while retaining the original session history."""
from __future__ import annotations

import json
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable
from uuid import uuid4

from agent.compaction import estimate_tokens
from agent.tools.base import Tool


def _estimate_content(content) -> int:
    if isinstance(content, list):
        return sum(
            estimate_tokens(str(part.get("text") or ""))
            if isinstance(part, dict) and part.get("type") == "text" else 256
            for part in content
        )
    return estimate_tokens(str(content or ""))


def _estimate_json(value) -> int:
    return estimate_tokens(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def estimate_rich_messages_tokens(messages: list[dict]) -> int:
    total = 0
    for message in messages:
        total += estimate_tokens(str(message.get("role") or ""))
        total += _estimate_content(message.get("content"))
        if message.get("tool_calls") is not None:
            total += _estimate_json(message["tool_calls"])
        total += estimate_tokens(str(message.get("tool_call_id") or ""))
    return total


def estimate_wire_tokens(messages: list[dict], *, system="", tools=None) -> int:
    return (estimate_rich_messages_tokens(messages) + estimate_tokens(system or "")
            + (_estimate_json(tools) if tools is not None else 0))


_ASSISTANT_FOLD = "[长回复已折叠："
_USER_FOLD = "[历史粘贴已折叠："
_TOOL_FOLD = "[历史工具输出已折叠："
_HEADING = re.compile(r"^ {0,3}#{1,4}(?:\s|$)")
_LIST_ITEM = re.compile(r"^(?:\d+[.)]|[-+*])\s+")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_TABLE_DIVIDER = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*$")


def _markdown_outline(text: str) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    lines = text.splitlines()
    outline, paragraphs = [], []
    paragraph = []
    item_count = 0

    def end_paragraph():
        if paragraph:
            paragraphs.append((paragraph[0][0], "\n".join(line for _, line in paragraph)))
            paragraph.clear()

    i = 0
    while i < len(lines):
        start = i
        line = lines[i]
        i += 1
        fence = _FENCE.match(line)
        if fence:
            end_paragraph()
            marker = fence[1]
            while i < len(lines):
                close = _FENCE.match(lines[i])
                if (close and close[1][0] == marker[0]
                        and len(close[1]) >= len(marker) and not close[2].strip()):
                    break
                i += 1
            outline.append((start, f"[代码块共 {i - start - 1} 行已略]"))
            i += 1
        elif ("|" in line and i < len(lines) and "|" in lines[i]
              and _TABLE_DIVIDER.fullmatch(lines[i])):
            end_paragraph()
            i += 1
            first_row = i
            while (i < len(lines) and "|" in lines[i] and not _FENCE.match(lines[i])
                   and not _HEADING.match(lines[i]) and not _LIST_ITEM.match(lines[i])):
                i += 1
            outline.append((start, line.strip()))
            outline.append((start, f"[表格共 {i - first_row} 行数据已略]"))
        elif _HEADING.match(line):
            end_paragraph()
            outline.append((start, line.strip()))
        elif _LIST_ITEM.match(line):
            end_paragraph()
            if item_count < 16:
                outline.append((start, line[:90].rstrip()))
                item_count += 1
        elif not line.strip():
            end_paragraph()
        elif not line.startswith(("  ", "\t")):
            paragraph.append((start, line.strip()))
    end_paragraph()
    return outline, paragraphs


def _recall_note(event_id: int | None) -> str:
    return (f"；如需某节完整原文请调 recall_history(event_id={event_id})"
            if event_id is not None else "")


def fold_assistant_skeleton(text: str, *, event_id: int | None = None,
                            min_chars: int = 800, max_chars: int = 650) -> str:
    if len(text) <= min_chars or _ASSISTANT_FOLD in text:
        return text
    note = (f"{_ASSISTANT_FOLD}原长 {len(text)} 字，已保留首尾与结构大纲"
            f"{_recall_note(event_id)}]")
    outline, paragraphs = _markdown_outline(text)
    entries = [(pos, line, False) for pos, line in outline]
    if paragraphs:
        start, opening = paragraphs[0]
        end, closing = paragraphs[-1]
        if start == end and len(opening) <= 200:
            entries.append((start, opening, False))
        else:
            entries.extend([(start, opening[:200], False), (end, closing[-180:], True)])
    entries.sort(key=lambda part: part[0])
    # Short lines keep their full allocation. Longer lines share the remaining
    # space so later headings and item numbers survive a dense outline.
    room = max_chars - len(note) - len(entries)
    if room < len(entries):
        return text
    widths = sorted(len(line) for _, line, _ in entries)
    quota = room
    for index, width in enumerate(widths):
        quota = room // (len(widths) - index)
        if width > quota:
            break
        room -= width
    parts = [line[-quota:] if keep_tail else line[:quota] for _, line, keep_tail in entries]
    folded = "\n".join([*parts, note])
    return folded if len(folded) < int(len(text) * 0.65) else text


def _head_tail(text: str, note: str, max_chars: int, head: int, tail: int) -> str:
    separator = "\n…\n"
    room = max_chars - len(note) - len(separator) - 1
    if room < 2:
        return text
    head_size = min(head, room * head // (head + tail))
    tail_size = min(tail, room - head_size)
    folded = text[:head_size] + separator + text[-tail_size:] + "\n" + note
    return folded if len(folded) < len(text) else text


def fold_user_paste(text: str, *, event_id: int | None = None,
                    min_chars: int = 1500, max_chars: int = 650) -> str:
    if len(text) <= max(1500, min_chars) or _USER_FOLD in text:
        return text
    note = f"{_USER_FOLD}原长 {len(text)} 字{_recall_note(event_id)}]"
    return _head_tail(text, note, max_chars, head=280, tail=200)


def fold_consumed_tool_output(content: str, *, max_chars: int = 320) -> str:
    if len(content) <= 400 or _TOOL_FOLD in content:
        return content
    note = f"{_TOOL_FOLD}原长 {len(content)} 字]"
    try:
        result = json.loads(content)
    except (ValueError, RecursionError):
        result = None
    if isinstance(result, dict):
        summary = {
            key: value for key in ("status", "ok", "success", "count", "total")
            if isinstance(value := result.get(key), (bool, int, float, str))
            and len(str(value)) <= 60
        }
        for key in ("items", "results", "rows", "records", "data"):
            if isinstance(result.get(key), list):
                summary[f"{key}_count"] = len(result[key])
        folded = json.dumps(summary, ensure_ascii=False) + "\n" + note
        if summary and len(folded) <= max_chars and len(folded) < len(content):
            return folded
    return _head_tail(content, note, max_chars, head=180, tail=100)


class ToolArtifactStore:
    """Bounded in-process storage for full tool outputs in a trusted target."""

    MAX_ITEMS_PER_SCOPE = 32
    MAX_PAGE_CHARS = 3000

    def __init__(self) -> None:
        self._scopes: dict[tuple[str, str], OrderedDict[str, str]] = {}

    @staticmethod
    def _valid_scope(scope: tuple[str, str] | None) -> bool:
        return (isinstance(scope, tuple) and len(scope) == 2
                and all(isinstance(part, str) and part for part in scope))

    def put(self, scope: tuple[str, str] | None, content: str) -> str | None:
        if not self._valid_scope(scope):
            return None
        artifact_id = uuid4().hex
        artifacts = self._scopes.setdefault(scope, OrderedDict())
        artifacts[artifact_id] = content
        if len(artifacts) > self.MAX_ITEMS_PER_SCOPE:
            artifacts.popitem(last=False)
        return artifact_id

    def read(self, scope: tuple[str, str] | None, artifact_id: str, *,
             offset: int = 0, limit: int = MAX_PAGE_CHARS) -> dict | None:
        if not self._valid_scope(scope) or not isinstance(artifact_id, str):
            return None
        content = self._scopes.get(scope, {}).get(artifact_id)
        if content is None:
            return None
        start = min(len(content), max(0, offset))
        end = min(len(content), start + max(1, min(self.MAX_PAGE_CHARS, limit)))
        return {
            "artifact_id": artifact_id, "content": content[start:end],
            "offset": start, "next_offset": end if end < len(content) else None,
            "total_chars": len(content),
        }

    def clear_scope(self, scope: tuple[str, str]) -> None:
        self._scopes.pop(scope, None)


class ReadToolArtifactTool(Tool):
    name = "read_tool_artifact"
    description = "分页读取当前会话外存的完整工具输出。next_offset 非空时可继续读取。"
    parameters = {
        "type": "object",
        "properties": {
            "artifact_id": {"type": "string"},
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1,
                      "maximum": ToolArtifactStore.MAX_PAGE_CHARS},
        },
        "required": ["artifact_id"],
    }

    def __init__(self, store: ToolArtifactStore, target_provider) -> None:
        self._store = store
        self._target_provider = target_provider

    async def execute(self, artifact_id: str, offset: int = 0,
                      limit: int = ToolArtifactStore.MAX_PAGE_CHARS) -> str:
        page = self._store.read(self._target_provider(), artifact_id,
                                offset=offset, limit=limit)
        return json.dumps(page if page is not None else {"error": "工具输出不可用"},
                          ensure_ascii=False)


@dataclass(frozen=True)
class DehydrationConfig:
    high_watermark_tokens: int = 14_000
    low_target_tokens: int = 6_000
    hot_turns: int = 4
    hot_max_tokens: int = 6_500
    single_msg_cap_tokens: int = 4_000
    tool_inline_max_tokens: int = 3_500


class HistoryDehydrator:
    """Pin folded bodies by message identity and only advance at a watermark."""

    def __init__(self, config: DehydrationConfig | None = None) -> None:
        self.config = config if config is not None else DehydrationConfig()
        self._pinned: dict[str, dict[tuple, str]] = {}

    def on_evict(self, session_key: str) -> None:
        self._pinned.pop(session_key, None)

    def project(
        self, history: list[dict], *, session_key: str,
        active_start: int, seqs: list[int | None] | None = None,
        resolve_event_ids: Callable[[list[int]], dict[int, int]] | None = None,
        request_overhead: int = 0, input_limit: int | None = None,
        persist: bool = True,
    ) -> list[dict]:
        """Project a view with the same indices and tool pairing as the source."""
        config = self.config
        pinned = self._pinned.get(session_key, {})
        next_pinned = {}
        view = list(history)
        keys = {}
        turns = []
        for i, message in enumerate(history[:active_start]):
            role = message.get("role")
            content = message.get("content")
            seq = seqs[i] if seqs is not None and i < len(seqs) else None
            if role == "user":
                if i == 0 and seq is None and isinstance(content, str) and content.startswith("[对话摘要]\n"):
                    continue
                turns.append(i)
            if isinstance(content, str) and role in {"user", "assistant", "tool"}:
                key = (seq, None if seq is not None else id(message), role, content)
                keys[i] = key
                if key in pinned:
                    next_pinned[key] = pinned[key]
                    view[i] = dict(message, content=pinned[key])

        costs = [estimate_rich_messages_tokens([message]) for message in view]
        hot_start = turns[-config.hot_turns:][0] if turns and config.hot_turns else active_start
        previous_start = turns[-1] if turns else active_start
        hot_tokens = sum(costs[hot_start:active_start])
        total = sum(costs)
        high = config.high_watermark_tokens
        if input_limit is not None:
            high = min(high, input_limit - request_overhead)
        low = min(config.low_target_tokens, high)
        previous_replies = [
            i for i in range(previous_start, active_start)
            if history[i].get("role") == "assistant"
        ]
        oversized = {i for i in previous_replies if costs[i] > config.single_msg_cap_tokens}

        def over_limit() -> bool:
            return total > high or hot_tokens > config.hot_max_tokens

        if over_limit() or oversized:
            locators = None

            def fold(i: int) -> None:
                nonlocal total, hot_tokens, locators
                key = keys.get(i)
                if key is None or key in next_pinned:
                    return
                seq, _, role, content = key
                if role == "tool":
                    folded = fold_consumed_tool_output(content)
                else:
                    min_chars = 800 if role == "assistant" else 1500
                    if len(content) <= min_chars:
                        return
                    if seq is not None and resolve_event_ids is not None and locators is None:
                        locators = resolve_event_ids([
                            key[0] for key in keys.values() if key[0] is not None
                        ])
                    event_id = (locators or {}).get(seq)
                    folder = fold_assistant_skeleton if role == "assistant" else fold_user_paste
                    folded = folder(content, event_id=event_id)
                if folded != content:
                    next_pinned[key] = folded
                    view[i] = dict(history[i], content=folded)
                    saving = costs[i] - estimate_rich_messages_tokens([view[i]])
                    total -= saving
                    if i >= hot_start:
                        hot_tokens -= saving

            cold_end = min(previous_start, hot_start)
            for i in range(cold_end):
                fold(i)
            for i in range(cold_end, previous_start):
                if total <= low and hot_tokens <= config.hot_max_tokens:
                    break
                fold(i)
            for i in previous_replies:
                if i in oversized or over_limit():
                    fold(i)
            # Completed tool results can dominate an otherwise short previous
            # turn, including precise recall results that stayed inline.
            for i in range(previous_start, active_start):
                if not over_limit():
                    break
                if history[i].get("role") == "tool":
                    fold(i)

        if persist and (next_pinned or session_key in self._pinned):
            self._pinned[session_key] = next_pinned
        return view
