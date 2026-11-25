"""Character offsets for whole ASCII words and literal CJK terms."""
from __future__ import annotations

import re
from typing import Iterable

WORD_CHUNKS = re.compile(r"[a-zA-Z0-9_]+|[\u3400-\u9fff]+")
_TURN_ANCHOR = re.compile(
    r"\A(?:\[今天 \d{4}-\d{2}-\d{2}\]|\[距上条消息 [^\]\r\n]+\])[ \t]*(?:\r?\n)?"
)


def strip_turn_anchors(text: str) -> str:
    while match := _TURN_ANCHOR.match(text):
        text = text[match.end():]
    return text


def history_query_terms(query: str) -> set[str]:
    terms = set()
    for word in WORD_CHUNKS.findall(query):
        if word.isascii():
            if len(word) >= 2:
                terms.add(word.lower())
        elif len(word) == 1:
            terms.add(word)
        else:
            terms.update(word[i:i + 2] for i in range(len(word) - 1))
    return terms


def term_positions(text: str, terms: Iterable[str]) -> list[int]:
    positions = []
    for term in terms:
        if term.isascii():
            match = re.search(rf"(?ai:(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_]))", text)
            if match:
                positions.append(match.start())
        else:
            position = text.find(term)
            if position >= 0:
                positions.append(position)
    return positions
