"""Select conversation evidence before it becomes model context."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import median
from typing import TYPE_CHECKING, Iterable, Literal

from agent.history_terms import WORD_CHUNKS, term_positions

if TYPE_CHECKING:
    from agent.memory.model import RecallHit
    from agent.session_store import SessionStore

_ANCHOR = re.compile(r"\A(?:\[今天 \d{4}-\d{2}-\d{2}\]|\[距上条消息 [^\]\r\n]+\])[ \t]*(?:\r?\n)?")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_QUOTE_LINE = re.compile(r"^[ \t]*>[ \t]?(.*)$")
_FUNCTION_CHARS = frozenset(
    "的了着过吗呢吧啊呀哦哈嘛是会有在和与跟同或把被给让对向往从自到于为以而但可却"
    "就都也还又再才只很太更最挺真好不没别莫非未我你他她它们这那哪谁啥怎几多少"
    "一二三四五六七八九十百千万个位条次遍下点些里上下前后左右内外出入来去说看想能要"
)
_FUNCTION_WORDS = re.compile(
    r"觉得|知道|可以|应该|可能|已经|现在|今天|刚才|之前|上次|以前|时候|东西|问题|情况|一样|比较|如果|因为|所以|但是|而且|或者|什么"
)
_BACK_REFERENCE = r"之前|以前|上次|上回|原表|原版|原来的|记得|说过|发过|提过|聊过|讨论过"
_HISTORICAL = re.compile(_BACK_REFERENCE)
_EXPLICIT = re.compile(
    rf"{_BACK_REFERENCE}|前面|原来那|(?:我的|咱们的|我们的)[ \t]*[\u3400-\u9fffa-z0-9]"
    r"|按原[\u3400-\u9fffa-z0-9]|还是那个", re.I
)
_PERSONAL = re.compile(
    r"(?:^|[^你他她它])我(?:先|还要|再吃|现在|目前|今天|需要|补充|够吗|够不够|改成|平替|"
    r"(?:还|再)?(?:能|可以)[^。！？?\n]*[吗？?])"
    r"|我[^，。！？?\n]{0,14}(?:需要|补充|再吃|够吗|够不够|改成|平替)"
    r"|我(?:是|有|用了|买了)[^。！？?\n]*(?:帮我|算一下|怎么|够)"
)
_DEICTIC = re.compile(
    r"^(?:那(?:么|我|你|这个|那个|就|还|可以|能|要|是|为)|所以|然后|这样|那样|这个|那个|这次|那次)"
    r"|(?:呢|够吗|够不够)[?？。！! ]*$|(?:还是|平替|换成|改成|接着|再来|继续)"
)
_CAUSAL = re.compile(r"为啥|为什么|为何")
_ENCYCLOPEDIC = re.compile(
    r"是谁|多少个字|区别(?:在哪|是什么|是啥)|有什么区别|是什么(?:东西|[?？。\s]*$)"
    r"|和[^。！？?]*(?:是同一个|是不是同一)|对比|相比|还是[^。！？?]+更"
)
_FIRST_PERSON = re.compile(r"我|咱|\b(?:i|me|my|we|our)\b", re.I)
_ACK = re.compile(
    r"(?:(?:好的?|好嘞|好哒|行|可以|收到|明白了?|知道了|了解了?|谢谢(?:你)?|多谢|"
    r"早安|午安|晚安|你好|您好|嗨|哈喽|嗯+|哦+|ok(?:ay)?|hi|hey|hello|thanks|thank you)"
    r"[。！!~～，, .\t]*){1,3}", re.I
)
_QUESTION_END = re.compile(r"(?:[?？吗呢]|是什么|在哪)[。！!~～\s]*$")
_STRUCTURE = re.compile(r"(?m)^ {0,3}(?:\|.+\||(?:[-+*]|\d+[.)、])\s*\S)")
_NUMBER = re.compile(
    r"(?<![a-z0-9_])\d+(?:[.,:/x×-]\d+)*(?:\s*(?:[%％°℃]|[a-z]{1,6}\b|[\u3400-\u9fff]))?"
    r"|[一二三四五六七八九十百千万两半]+\s*[个次组遍分秒天日周年月小时]", re.I
)
_STATE = re.compile(r"^\s*我(?:现在|目前|先|已经|刚|今天|打算|决定|用了|买了|改成|是|有|发现|一般)")
_UPDATE = re.compile(r"改(?:成|为|用|做|到|了)|换(?:成|为|掉|用)|调整|取消|新增|加上|去掉|替换|保持|仍然|改动|变成|只做|不再")
_CORRECTION = re.compile(r"^不是[^，。]{1,24}(?:而?是)|^我(?:指的|说的)是")
_CLAUSES = re.compile(r"[，,。；;！!？?\n]+")
_CONNECTIVE = re.compile(r"^(?:而且|并且|另外|其实|可是|但是|然后|所以|确实)\s*")
_QUESTION_CUE = re.compile(r"^(?:如果|是否|为啥|为什么|为何|怎么|能否|是不是|能不能|可以不可以|会不会)|吗$|呢$")
_REQUEST = re.compile(r"帮我|给我|告诉我|[请麻烦]你|计算一下|规划一下|分析一下")
_PERSONAL_REPLY = re.compile(r"你的|你这(?:个|套|次)|按你|你目前|你现在")
_SINGLE_HEAD = re.compile(
    r"(?:我(?:之前|以前|上次|现在|目前)?的|我们的|咱们的)\s*([\u3400-\u9fff])(?:是|呢|[？?。]|$)"
)
_TASK_PREFIXES = ("【定时播报任务】", "【后台探索任务】", "定时时间到了")
_SENTENCE_END = "。！？?；;\n"

Intent = Literal["explicit_recall", "personal_implicit", "general_unanchored"]


def strip_turn_anchors(text: str) -> str:
    while match := _ANCHOR.match(text):
        text = text[match.end():]
    return text


def _split_user_text(text: str) -> tuple[str, str, bool]:
    remark, material = [], []
    in_quote = False
    has_quote = False
    fence = ""
    for line in strip_turn_anchors(text).splitlines():
        marker = _FENCE.match(line)
        if fence:
            material.append(line)
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
        elif line.strip() == "[引用消息]":
            in_quote = True
        elif in_quote and (quote := _QUOTE_LINE.match(line)):
            material.append(quote[1])
            has_quote |= bool(quote[1].strip())
        else:
            if line.strip():
                in_quote = False
            if marker:
                fence = marker[1]
                material.append(line)
            else:
                remark.append(line)
    return "\n".join(remark).strip(), "\n".join(material).strip(), has_quote


def extract_user_remark(text: str) -> tuple[str, str]:
    """Return the user's words and the separated quote/code material."""
    remark, material, _ = _split_user_text(text)
    return remark, material


def extract_content_terms(text: str) -> set[str]:
    terms = set()
    for word in WORD_CHUNKS.findall(_FUNCTION_WORDS.sub(" ", text.lower())):
        if word.isascii():
            if len(word) >= 2:
                terms.add(word)
        else:
            terms.update(left + right for left, right in zip(word, word[1:])
                         if left not in _FUNCTION_CHARS and right not in _FUNCTION_CHARS)
    return terms


def classify_query(remark: str) -> Intent:
    if _EXPLICIT.search(remark):
        return "explicit_recall"
    personal = _PERSONAL.search(remark)
    # A first-person example inside a mechanism question is weak evidence of
    # personal intent. An independent final decision clause can still qualify.
    causal = _CAUSAL.search(remark)
    if causal:
        personal_cause = personal and remark[causal.end():].lstrip().startswith(
            ("我现在", "我目前", "我需要", "我还要")
        )
        later_decision = personal and any(
            stop in remark[causal.end():personal.start()] for stop in _SENTENCE_END
        )
        if not (personal_cause or later_decision):
            return "general_unanchored"
    compact = re.sub(r"\s+", "", remark)
    if personal or (len(compact) <= 22 and _DEICTIC.search(compact)
                    and not _ENCYCLOPEDIC.search(compact)):
        return "personal_implicit"
    return "general_unanchored"


def _is_task(text: str) -> bool:
    return any(line.strip().startswith(_TASK_PREFIXES)
               for line in strip_turn_anchors(text).splitlines()[:3])


def _is_echo_question(text: str) -> bool:
    text = strip_turn_anchors(text).strip()
    return (len(text) <= 45 and bool(_QUESTION_END.search(text))
            and not _STRUCTURE.search(text) and not _NUMBER.search(text)
            and not re.search(r"[\n。；;]", text.rstrip("。")))


def _stronger_than_background(top: float, values: Iterable[float], *, floor: float) -> bool:
    background = list(values)
    return top >= floor and (not background or top >= 1.5 * median(background) + floor)


def _history_content(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(part.get("text", "") for part in content
                            if isinstance(part, dict) and part.get("type") == "text")
    return strip_turn_anchors(content).strip() if isinstance(content, str) else ""


def _rare_terms(overlap: set[str], corpus: Iterable[str]) -> set[str]:
    counts: Counter[str] = Counter()
    remaining = set(overlap)
    for text in corpus:
        clean = _FUNCTION_WORDS.sub(" ", text.lower())
        for term in tuple(remaining):
            if term.isascii():
                found = re.search(rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])", clean)
            else:
                found = term in clean
            if found:
                counts[term] += 1
                if counts[term] > 3:
                    remaining.remove(term)
        if not remaining:
            break
    return remaining


@dataclass(frozen=True)
class _Candidate:
    hit: RecallHit
    user_overlap: frozenset[str]
    overlap: frozenset[str]
    is_echo_question: bool


@dataclass(frozen=True)
class _Source:
    event_id: int
    seq: int
    text: str
    terms: set[str]
    quality: int
    visible: bool
    update: bool


@dataclass(frozen=True)
class _Part:
    role: str
    text: str
    event_id: int | None = None

    def render(self, budget: int, query_terms: set[str]) -> str:
        body = f"{self.role}: {self.text}"
        if self.event_id is None:
            return body if len(body) <= budget else ""
        full_tag = f"[完整原文 event_id={self.event_id}，无需重复调用 recall_history 查询本条]"
        if len(body) + len(full_tag) + 1 <= budget:
            return f"{full_tag}\n{body}"

        def tag(shown: int) -> str:
            return (f"[原文摘录 {shown}/{len(self.text)}字，如需完整正文请直接调用 "
                    f"recall_history(event_id={self.event_id})，勿用模糊关键词盲搜]")

        shown = budget - len(tag(len(self.text))) - len(self.role) - 3
        if shown < 24:
            return ""
        # Keep the first relevant passage when an exact source must be clipped.
        positions = term_positions(self.text, query_terms)
        start = max(0, min(min(positions, default=0) - shown // 4, len(self.text) - shown))
        return f"{tag(shown)}\n{self.role}: {self.text[start:start + shown]}"


@dataclass(frozen=True)
class _Record:
    heading: str
    parts: tuple[_Part, ...]
    memory_id: int | None = None

    def render(self, budget: int, query_terms: set[str]) -> str:
        heading = self.heading
        if self.memory_id is not None and all(part.event_id is None for part in self.parts):
            heading += f" [完整记录 mem:{self.memory_id}]"
        remaining = budget - len(heading) - bool(heading)
        rendered = []
        # Protect short fields in full and leave the rest of each share to
        # longer fields. Unmapped fragments cannot supply a reliable locator.
        sizes = [len(part.text) + len(part.role) + 2 + (
            len(f"[完整原文 event_id={part.event_id}，无需重复调用 recall_history 查询本条]\n")
            if part.event_id is not None else 0
        ) for part in self.parts]
        for i, part in enumerate(self.parts):
            others = sizes[i + 1:]
            cap = remaining - 1 if others else remaining
            if others:
                cap -= sum(size if other.event_id is None else min(size, cap // len(self.parts))
                           for size, other in zip(others, self.parts[i + 1:]))
            piece = part.render(cap, query_terms)
            if not piece:
                return ""
            rendered.append(piece)
            remaining -= len(piece) + 1
        return "\n".join(([heading] if heading else []) + rendered)


class MemoryGate:
    def __init__(self, *, inject_max_chars: int = 4000) -> None:
        self.inject_max_chars = inject_max_chars

    @staticmethod
    def should_skip_recall(raw_text: str, history: list[dict]) -> bool:
        remark, material, has_quote = _split_user_text(raw_text)
        if has_quote and not _HISTORICAL.search(remark):
            return True
        active = history[-1].get("content") if history and history[-1].get("role") == "user" else None
        has_media = isinstance(active, list) and any(
            isinstance(part, dict) and part.get("type") != "text" for part in active
        )
        return bool(not material and not has_media and len(remark) <= 24 and _ACK.fullmatch(remark))

    def select_and_render(
        self, raw_text: str, hits: Iterable[RecallHit], history: list[dict], *,
        store: SessionStore | None = None, channel: str = "", chat_id: str = "",
        before_seq: int | None = None, corpus: Iterable[str] | None = None,
    ) -> str:
        remark, _ = extract_user_remark(raw_text)
        intent = classify_query(remark)
        if intent == "general_unanchored" and _ENCYCLOPEDIC.search(remark) and not _FIRST_PERSON.search(remark):
            return ""
        terms = extract_content_terms(remark)
        visible: dict[str, set[str]] = defaultdict(set)
        for message in history:
            visible[message.get("role", "")].add(_history_content(message))

        candidates = []
        seen = set()
        for hit in hits:
            user, assistant = (strip_turn_anchors(text).strip() for text in
                               (hit.user_text, hit.assistant_text))
            if (assistant == "（无响应）" or _is_task(user) or not (user or assistant)
                    or (user in visible["user"] and assistant in visible["assistant"])
                    or (user, assistant) in seen):
                continue
            seen.add((user, assistant))
            user_terms = extract_content_terms(extract_user_remark(user)[0])
            user_overlap = frozenset(terms & user_terms)
            overlap = user_overlap | (terms & extract_content_terms(assistant))
            candidates.append(_Candidate(hit, user_overlap, overlap, _is_echo_question(user)))

        seed_background = sorted((c.hit.seed for c in candidates), reverse=True)[1:]
        top_seed = max((c.hit.seed for c in candidates), default=0.0)
        prominent = _stronger_than_background(top_seed, seed_background, floor=0.48)
        if intent == "general_unanchored":
            if not prominent:
                return ""
            unfiltered = candidates
            candidates = [c for c in candidates if c.user_overlap and c.hit.direct and
                          _stronger_than_background(c.hit.seed, seed_background, floor=0.48)]
            single_terms = set().union(*(c.user_overlap for c in candidates if len(c.user_overlap) == 1))
            if single_terms:
                documents = corpus if corpus is not None else (
                    f"{c.hit.user_text}\n{c.hit.assistant_text}" for c in unfiltered
                )
                rare = _rare_terms(single_terms, documents)
                candidates = [c for c in candidates if len(c.user_overlap) >= 2 or c.user_overlap & rare]
            if not candidates:
                return ""

        rows = (store.recall_history_source_rows(channel, chat_id, before_seq=before_seq)
                if store is not None and channel and chat_id else [])
        source_records = (
            self._select_sources(rows, terms, visible["user"], remark)
            if intent != "general_unanchored" else []
        )
        if intent == "personal_implicit" and not source_records and not any(c.overlap for c in candidates):
            scores = sorted((c.hit.score for c in candidates), reverse=True)
            if not prominent and not (scores and _stronger_than_background(
                scores[0], scores[1:], floor=0.48
            )):
                return ""

        rank = lambda c: (c.is_echo_question, not bool(c.user_overlap), not bool(c.overlap),
                          not c.hit.protected, not c.hit.direct, -len(c.user_overlap),
                          -c.hit.seed, -c.hit.score, c.hit.node_id)
        candidates = sorted((c for c in candidates if c.hit.direct or c.hit.seed > 0
                             or c.hit.protected or c.overlap), key=rank)
        has_substance = bool(source_records or any(not c.is_echo_question for c in candidates))
        originals: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for row in rows:
            originals[row["role"], strip_turn_anchors(row["content"]).strip()].append(row)
        primary_parts = [_Part("user", row.text, row.event_id) for row in source_records]
        primary_texts = {strip_turn_anchors(part.text).strip() for part in primary_parts}
        records = [_Record("", (part,)) for part in primary_parts]
        hit_count = 0
        echo_count = 0
        for candidate in candidates:
            if hit_count >= 4:
                break
            if candidate.is_echo_question and has_substance and echo_count:
                continue
            hit = candidate.hit
            parts = []
            for role, text in (("user", hit.user_text), ("assistant", hit.assistant_text)):
                clean = strip_turn_anchors(text).strip()
                if not clean or clean in visible[role] or (role == "user" and clean in primary_texts):
                    continue
                matches = originals.get((role, clean), [])
                if len(matches) == 1:
                    parts.append(_Part(role, matches[0]["content"], matches[0]["event_id"]))
                else:
                    parts.append(_Part(role, text))
            if parts:
                records.append(_Record(f"[mem:{hit.node_id}] {hit.started_at}".rstrip(),
                                       tuple(parts), hit.node_id))
                hit_count += 1
                echo_count += candidate.is_echo_question
        return self._render(records, terms, len(primary_parts))

    @staticmethod
    def _select_sources(rows: list[dict], terms: set[str], visible: set[str],
                        remark: str) -> list[_Source]:
        heads = {head for head in _SINGLE_HEAD.findall(remark) if head not in _FUNCTION_CHARS}
        if not (terms or heads):
            return []
        replies = {}
        user_id = None
        for row in rows:
            if row["role"] == "user":
                user_id = row["event_id"]
            elif (user_id is not None and row.get("event_kind") in {None, "assistant"}
                  and _PERSONAL_REPLY.search(row["content"])):
                replies.setdefault(user_id, row["content"])
        sources = []
        for row in rows:
            if row["role"] != "user":
                continue
            text = row["content"]
            remark, _ = extract_user_remark(text)
            lines = remark.splitlines()
            structured = sum(bool(_STRUCTURE.match(line) or line.count("|") >= 2) for line in lines)
            clauses = [_CONNECTIVE.sub("", clause.strip())
                       for clause in _CLAUSES.split(remark) if clause.strip()]
            facts = [clause for clause in clauses if not (
                _QUESTION_CUE.search(clause) or _QUESTION_END.search(clause) or _REQUEST.search(clause)
                or (len(clauses) == 1 and remark.endswith(("?", "？")))
            )]
            state = any(_STATE.search(clause) for clause in facts)
            numbers = sum(len(_NUMBER.findall(clause)) for clause in facts)
            parameter_update = numbers and len(facts) == len(clauses) == 1 and len(remark) <= 45
            update = bool(state or parameter_update or any(
                _UPDATE.search(clause) or _CORRECTION.search(clause) for clause in facts
            ))
            quality = (4 if structured >= 2 else
                       3 if numbers >= 3 or len(lines) >= 3 and facts else
                       2 if numbers or update else 0)
            if not quality:
                continue
            eid = row["event_id"]
            source_terms = extract_content_terms(remark)
            # A bare one-character head needs a structural boundary in the
            # source, so matching a character inside another word cannot link it.
            source_terms.update(head for head in heads if re.search(
                rf"(?:^|[|：:\s、]){head}(?=$|[|：:\s、])"
                rf"|(?:我(?:现在|目前)?的|原来的){head}(?=[是为用改，。；])", remark, re.M
            ))
            sources.append(_Source(eid, row["seq"], text, source_terms, quality,
                                   strip_turn_anchors(text).strip() in visible, update))
        terms = terms | heads
        matched = [source for source in sources if source.terms & terms]
        if not matched:
            return []
        frequency = Counter(term for source in sources for term in source.terms & terms)

        def relevance(source: _Source) -> float:
            return sum(1 / frequency[term] for term in sorted(source.terms & terms))

        ranked = sorted(matched, key=lambda s: (
            -min(s.quality, 3), -relevance(s), -s.quality, -s.seq))
        selected = {}
        anchor = next((s for s in ranked if s.quality >= 3), None)
        if anchor is not None:
            if not anchor.visible:
                selected[anchor.event_id] = anchor
            direct = [s for s in sources if s.seq > anchor.seq
                      and not s.visible and s.update and s.terms & anchor.terms]
            direct.sort(key=lambda s: (-len(s.terms & anchor.terms), -s.quality,
                                       -relevance(s), -s.seq))
            if direct:
                selected[direct[0].event_id] = direct[0]
            # A reply can disambiguate what a later state update is about.
            # It is only a link when it names the plan and its entities.
            bridge = None
            if anchor.quality == 4:
                links = []
                for source in sources:
                    if (source.seq > anchor.seq and not source.visible and source.update
                            and not source.terms & anchor.terms and source.event_id in replies):
                        shared = extract_content_terms(replies[source.event_id]) & anchor.terms
                        if shared & terms and len(shared - terms) >= 2:
                            links.append((len(shared), source.seq, source))
                if links:
                    bridge = max(links, key=lambda link: link[:2])[2]
            for source in ([bridge] if bridge is not None else []) + direct:
                if len(selected) >= 3:
                    break
                selected[source.event_id] = source
        for source in ranked:
            if len(selected) >= 3:
                break
            if not source.visible:
                selected[source.event_id] = source
        return [selected[source.event_id] for source in sources if source.event_id in selected]

    def _render(self, records: list[_Record], terms: set[str], primary_count: int) -> str:
        heading = "# Memory"
        footer = "（实际使用的 图记忆请标注 <mem:ID>。）"
        parts = [heading]
        remaining = self.inject_max_chars - len(heading) - len(footer) - 2
        reserve = min(max(remaining // 3, 0), 400 * (len(records) - primary_count))
        primary_budget = remaining - reserve
        # Let short original updates fit in full before sharing the space left
        # between longer originals. Preserve chronological rendering order.
        limits = {}
        by_size = sorted((len(record.parts[0].text), i)
                         for i, record in enumerate(records[:primary_count]))
        for rank, (size, index) in enumerate(by_size):
            share = primary_budget // (primary_count - rank)
            limits[index] = min(size + 80, share)
            primary_budget -= limits[index]
        for index, record in enumerate(records):
            left = len(records) - index
            if index < primary_count:
                budget = limits[index]
            else:
                budget = remaining // left
            rendered = record.render(budget - 2, terms)
            if rendered:
                parts.append(rendered)
                remaining -= len(rendered) + 2
        return "\n\n".join([*parts, footer]) if len(parts) > 1 else ""
