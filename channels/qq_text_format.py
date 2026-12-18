"""受控 Markdown → 结构化纯文本排版内核（night32-md-formatter）。

night30 全转纯文本是止血不是终态（owner 实证 msg_type=2 直发 **
漏出、表格/删除线大多不渲染；qqbot md 渲染取决于平台权限，个人主体
常态无）。本模块在 night30 剥除语义之上加结构化排版——显示不出
md，但要排得像样：

- 标题 → 「【标题】」+ 空行（行内强调先剥再包）
- 无序列表 → •（嵌套按两层空格一档缩进）
- 表格 → 数据行「键：值」竖排（表头分隔行删除；无分隔行的散表行
  退回 night30 两空格拼接）
- 围栏代码块 → 保留缩进去围栏（代码语义优先，内容原样）
- 引用 → 「」（含嵌套 > >）
- 水平分隔线 → ———
- 链接/图片 → 文本（链接）；行内码内容原样
- 游离不配对 ** / __ / ~~ / ` 剥除（night30 语义保留——漏出标记符
  正是显示抱怨的主因）；单词内单 _ 与孤立单 * 不动

无 Markdown 构造的文本逐字符恒等（渠道既有逐字符断言依赖此性质）。
qqbot（channels/qqbot_utils 薄壳 re-export）与 qq（NapCat，OneBot
文本消息不渲染 md）两渠道共享本内核；TG 渠道独立 HTML 面零触碰
（opt9-tg-markdown）。
"""
from __future__ import annotations

import re

# 行级结构：水平分隔线 / 表头分隔行 / ATX 标题 / 引用 / 列表符
_HR_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_TABLE_SEP_RE = re.compile(r"^[\s|:\-]+$")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.*)$")
_QUOTE_RE = re.compile(r"^(?:\s*>)+\s?")
_BULLET_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
# 行内：图片 / 链接 / 强调（斜体要求开星不在词中——避免误伤算式）
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]*)\)")
_LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)]*)\)")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_UNDERLINE_RE = re.compile(r"__(.+?)__")
_STRIKE_RE = re.compile(r"~~(.+?)~~")
_ITALIC_RE = re.compile(r"(?<![\w*])\*([^*\s](?:[^*]*[^*\s])?)\*")
# 围栏代码块首行的语言标注（单 token，如 python / c++ / json5）
_FENCE_INFO_RE = re.compile(r"^[\w+#.\-]{1,20}$")
# QQ 原生 Markdown 清洗：宽表列数阈值、中文/标点贴星边界、游离成对标记、meme 标记
_WIDE_TABLE_MIN_COLS = 4
_WORD_OR_CJK = r"[\w\u4e00-\u9fff\u3400-\u4dbf]"
_OPEN_PUNCT = r"[「『“‘（(【《<\"'\[{]"
_CLOSE_PUNCT = r"[」』”’）)】》>\"'\]}：:，,。！!？?；;、]"
_BOLD_CJK_OPEN_RE = re.compile(
    rf"(?<={_WORD_OR_CJK})(\*\*(?={_OPEN_PUNCT}[^\n*]+?\*\*))"
)
_BOLD_CJK_CLOSE_RE = re.compile(
    rf"(\*\*[^\n*]*?{_CLOSE_PUNCT}\*\*)(?={_WORD_OR_CJK})"
)
_MEME_TAG_START_RE = re.compile(r"<meme:", re.IGNORECASE)
_BLOCK_LINE_START_RE = re.compile(
    r"^\s*(?:#|>|\||`|[-*+]\s+|[-*_+]+\s*$)"
)

_HR_DIVIDER = "———"


def markdown_to_plain(text: str) -> str:
    """受控 Markdown → 结构化纯文本（纯函数，供渠道出站与离线测试）。

    按 ``` 围栏分块：奇数块为代码块（内容原样，仅去语言标注行），
    围栏不配对时尾块也按代码块处理（开围栏后皆代码的读法）；其余块
    做块级表格排版与逐行结构排版（标题/分隔线/引用/列表符）与行内
    剥除（链接/行内码/强调）。空串返回空串。
    """
    if not text:
        return ""
    parts = text.replace("\r\n", "\n").split("```")
    out: list[str] = []
    for i, part in enumerate(parts):
        is_code = bool(i % 2) or (
            len(parts) % 2 == 0 and i == len(parts) - 1
        )
        out.append(_code_block(part) if is_code else _plain_block(part))
    return "".join(out)


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return (
        stripped.startswith("|") and stripped.endswith("|")
        and "|" in stripped[1:-1]
    )


def _consume_table(lines: list[str], start: int) -> "tuple[list[str], int]":
    """吃从 start 起的连续表格行块，返回（输出行，下一行索引）。

    带表头分隔行（|---|---|）：数据行按「键：值」竖排（分隔行删除，
    值超表头列数的尾细胞弃——确定性）；无分隔行（散表行/单行）退回
    night30 逐行两空格拼接。
    """
    rows: list[list[str]] = []
    j = start
    while j < len(lines) and _is_table_line(lines[j]):
        stripped = lines[j].strip()
        rows.append([c.strip() for c in stripped[1:-1].split("|")])
        j += 1
    if len(rows) >= 2 and all(_TABLE_SEP_RE.fullmatch(c) for c in rows[1]):
        header, data_rows = rows[0], rows[2:]
        out: list[str] = []
        for cells in data_rows:
            for k, cell in enumerate(cells[: len(header)]):
                out.append(f"{header[k]}：{cell}")
        return out, j
    return ["  ".join(r) for r in rows], j


def _code_block(part: str) -> str:
    """代码块：首行为空（无语言标注的围栏行终止符）或语言标注（单
    token，如 python/c++/json5）则去之；尾随换行是闭合围栏行的终止
    符一并去除（后续块的行首换行接续原排版）；其余行原样（代码语
    义优先，内部不剥强调/链接——`` `**x**` `` 等按字面保留）。"""
    lines = part.split("\n")
    if lines and (lines[0] == "" or _FENCE_INFO_RE.fullmatch(lines[0])):
        lines = lines[1:]
    return "\n".join(lines).removesuffix("\n")


def _plain_block(block: str) -> str:
    out: list[str] = []
    lines = block.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if _is_table_line(line):
            rows, i = _consume_table(lines, i)
            out.extend(rows)
            continue
        # 标题 → 「【标题】」+ 空行（> # x 引用后标题归标题排版；下
        # 一行已是空行/无后行则不补——不产生连续空行与尾随空行）
        m = _HEADING_RE.match(_QUOTE_RE.sub("", line))
        if m:
            out.append(f"【{_inline(m.group(1))}】")
            if i + 1 < len(lines) and lines[i + 1].strip():
                out.append("")
            i += 1
            continue
        out.append(_inline(_structure(line)))
        i += 1
    return "\n".join(out)


def _structure(line: str) -> str:
    """行级结构排版：分隔线→———、引用→「」（嵌套逐层剥后单层包）、
    列表符→•（嵌套每档缩进两格）。标题与表格已由 _plain_block 块级
    处理；此处表格分支只作防御回退（两空格拼接）。"""
    if _HR_RE.fullmatch(line):
        return _HR_DIVIDER
    if _is_table_line(line):
        stripped = line.strip()
        cells = [c.strip() for c in stripped[1:-1].split("|")]
        return "  ".join(cells)
    noquote = _QUOTE_RE.sub("", line)
    if noquote != line:
        return f"「{noquote}」"
    m = _BULLET_RE.match(line)
    if m:
        depth = len(m.group(1)) // 2
        return f"{'  ' * depth}• {m.group(2)}"
    return line


def _inline(line: str) -> str:
    """行内剥除：图片/链接 → 文本（链接）；行内码内容原样保留（不
    再做强调剥除）；其余段走强调剥除。"""
    line = _IMAGE_RE.sub(_link_repl, line)
    line = _LINK_RE.sub(_link_repl, line)
    parts = line.split("`")
    out: list[str] = []
    for i, part in enumerate(parts):
        out.append(part if i % 2 else _emphasis(part))
    return "".join(out)


def _link_repl(m: re.Match) -> str:
    """[文本](链接) / ![alt](链接) → 文本（链接）；文本空或与链接同
    文时只留链接；链接空只留文本。"""
    text, url = m.group(1).strip(), m.group(2).strip()
    if not url:
        return text
    if not text or text == url:
        return url
    return f"{text}（{url}）"


def _emphasis(part: str) -> str:
    """强调剥除：配对还原（**粗体**/__下划线__/~~删除线~~/*斜体*）
    后游离标记一并清除——不配对的 ** 正是显示漏星的主因；单 * 无
    配对不动（3 * 4 等算式语义保留）。"""
    part = _BOLD_RE.sub(r"\1", part)
    part = part.replace("**", "")
    part = _UNDERLINE_RE.sub(r"\1", part)
    part = part.replace("__", "")
    part = _STRIKE_RE.sub(r"\1", part)
    part = part.replace("~~", "")
    part = _ITALIC_RE.sub(r"\1", part)
    return part


# ── QQ 原生 Markdown 轻量清洗（保留 MD，仅修真机渲染坑）────────────


def sanitize_qq_markdown(text: str) -> str:
    """面向具备原生 Markdown 渲染能力的 QQBot 出站清洗器。

    与 markdown_to_plain（全量剥成纯文本）相反，本函数尽量保持干净
    Markdown 逐字符原样，仅修复 QQ 客户端已知的显示问题：
    1. 围栏代码块内容原样不动；
    2. 宽表格（>=4 列）在手机端会挤成单字竖条，自动降级为紧凑列表卡片；
       2-3 列短表保留原生 Markdown 表格；
    3. 行内（非行内码）修复中文/字母紧贴标点包裹的 ** 边界（CommonMark
       flanking 规则导致 QQ 漏星），并清除行内游离不配对的 ** / ~~。
    """
    if not text:
        return ""
    parts = text.replace("\r\n", "\n").split("```")
    out: list[str] = []
    for i, part in enumerate(parts):
        is_code = bool(i % 2) or (
            len(parts) % 2 == 0 and i == len(parts) - 1
        )
        out.append(part if is_code else _sanitize_md_block(part))
    return "```".join(out)


def _sanitize_md_block(block: str) -> str:
    lines = block.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if _is_table_line(line):
            tbl_lines, i = _sanitize_table(lines, i)
            out.extend(tbl_lines)
            continue
        if _HR_RE.fullmatch(line):
            out.append(line)
            i += 1
            continue
        out.append(_sanitize_md_inline(line))
        i += 1
    return "\n".join(out)


def _sanitize_table(lines: list[str], start: int) -> "tuple[list[str], int]":
    """仅把 >=4 列的宽表格转为手机端易读的列表卡片；<=3 列短表保留原样。"""
    raw_lines: list[str] = []
    rows: list[list[str]] = []
    j = start
    while j < len(lines) and _is_table_line(lines[j]):
        raw_lines.append(lines[j])
        stripped = lines[j].strip()
        rows.append([c.strip() for c in stripped[1:-1].split("|")])
        j += 1
    if (
        len(rows) >= 2
        and len(rows[0]) >= _WIDE_TABLE_MIN_COLS
        and all(_TABLE_SEP_RE.fullmatch(c) for c in rows[1])
    ):
        header, data_rows = rows[0], rows[2:]
        out: list[str] = []
        for idx, cells in enumerate(data_rows):
            if idx > 0:
                out.append("")
            first_val = _sanitize_md_inline(cells[0]) if cells else ""
            if first_val:
                out.append(f"- **{first_val}**")
                start_col = 1
            else:
                start_col = 0
            for k in range(start_col, min(len(header), len(cells))):
                val = _sanitize_md_inline(cells[k])
                if val:
                    out.append(f"  - {header[k]}：{val}")
        return out, j
    return [_sanitize_md_inline(r) for r in raw_lines], j


def _sanitize_md_inline(line: str) -> str:
    """行内码原样保留；其余段修复中文标点贴星 + 清理游离不配对 ** / ~~。"""
    if "`" not in line:
        return _sanitize_md_text_segment(line)
    parts = line.split("`")
    out: list[str] = []
    for i, part in enumerate(parts):
        out.append(part if i % 2 else _sanitize_md_text_segment(part))
    return "`".join(out)


def _strip_unpaired_marker(segment: str, marker: str) -> str:
    if segment.count(marker) % 2 == 1:
        idx = segment.rfind(marker)
        if idx != -1:
            segment = segment[:idx] + segment[idx + len(marker):]
    return segment


def _sanitize_md_text_segment(segment: str) -> str:
    segment = _strip_unpaired_marker(segment, "**")
    segment = _strip_unpaired_marker(segment, "~~")
    segment = _BOLD_CJK_OPEN_RE.sub(r" \1", segment)
    segment = _BOLD_CJK_CLOSE_RE.sub(r"\1 ", segment)
    return segment


# ── 流式预览安全前缀裁切（保证 QQ 40111001 只追加契约）──────────


def _strip_trailing_meme_candidate(text: str) -> str:
    """扣留尾部完整或半截 <meme:...> 标记，避免终帧剥标记后破坏流式前缀。"""
    m = _MEME_TAG_START_RE.search(text)
    if m is not None:
        return text[:m.start()]
    lt = text.rfind("<")
    if lt != -1 and ">" not in text[lt:]:
        tail = text[lt:].lower()
        if "<meme:".startswith(tail):
            return text[:lt]
    return text


def _find_safe_inline_cut(line: str) -> int:
    """返回单行内可安全冲刷的前缀长度，扣留未闭合行内 Markdown 构造。"""
    n = len(line)
    in_code = False
    code_start = -1
    bold_start = -1
    under_start = -1
    strike_start = -1
    italic_start = -1
    link_start = -1
    i = 0
    while i < n:
        ch = line[i]
        if ch == "`":
            if in_code:
                in_code = False
                code_start = -1
            else:
                in_code = True
                code_start = i
            i += 1
            continue
        if in_code:
            i += 1
            continue
        if line.startswith("**", i):
            bold_start = -1 if bold_start != -1 else i
            i += 2
            continue
        if line.startswith("__", i):
            under_start = -1 if under_start != -1 else i
            i += 2
            continue
        if line.startswith("~~", i):
            strike_start = -1 if strike_start != -1 else i
            i += 2
            continue
        if ch == "*":
            if italic_start != -1:
                if i > 0 and not line[i - 1].isspace():
                    italic_start = -1
            else:
                prev_ok = (i == 0) or (not line[i - 1].isalnum())
                next_ok = (i + 1 < n) and (not line[i + 1].isspace())
                if prev_ok and next_ok:
                    italic_start = i
            i += 1
            continue
        if ch == "[" and link_start == -1:
            link_start = i - 1 if (i > 0 and line[i - 1] == "!") else i
            i += 1
            continue
        if ch == "]" and link_start != -1:
            if i + 1 == n:
                # 末尾的 [文本] 可能紧跟 (url)，先扣留
                i += 1
                continue
            if line[i + 1] == "(":
                close_paren = line.find(")", i + 2)
                if close_paren == -1:
                    break
                link_start = -1
                i = close_paren + 1
                continue
            link_start = -1
            i += 1
            continue
        i += 1

    cut = n
    for pos in (code_start, bold_start, under_start, strike_start,
                italic_start, link_start):
        if pos != -1 and pos < cut:
            cut = pos
    # 若行尾落在单个游离的 * / _ / ~ / ! / \ / <（非已闭合 **/__/~~），扣留该尾字符
    if cut == n and n > 0:
        last = line[n - 1]
        if last in "!\\<":
            cut = n - 1
        elif last in "*_~" and not (n >= 2 and line[n - 2] == last):
            cut = n - 1
    return cut


def safe_stream_prefix(buffer: str, *, plain_text: bool = False) -> str:
    """从流式累积 buffer 中裁出前缀稳定段，保证后续帧/终帧转换后恒以此段为前缀。

    处理四类会改写已下发前缀的边界：
    1. 开头空白（与 extract_meme_tag().strip() 对齐）；
    2. 尾部完整或半截 <meme:...> 标记；
    3. 未闭合围栏代码块首行、未结束的 Markdown 表格块；
    4. 末尾未换行行：结构化行首（#/>/|/-/*/+/_/`）整行扣留，普通段落扣留
       未闭合行内标记（** / __ / ~~ / * / ` / [text](url)）。
    """
    raw = buffer.replace("\r\n", "\n").lstrip()
    if not raw:
        return ""
    raw = _strip_trailing_meme_candidate(raw)
    if not raw:
        return ""

    lines = raw.split("\n")
    # 判断是否处于未闭合围栏代码块内
    fence_count = sum(1 for ln in lines if ln.lstrip().startswith("```"))
    in_open_fence = (fence_count % 2 == 1)

    if in_open_fence:
        # 围栏内只冲刷到最后一个完整换行前，且若只有开围栏这一行（还在吐语言名）则先不发
        if len(lines) <= 1:
            return ""
        # 如果上一行本身就是开围栏行且 plain_text=True，至少等到代码首行完整再发
        safe_lines = lines[:-1]
        if plain_text and safe_lines and safe_lines[-1].lstrip().startswith("```"):
            safe_lines = safe_lines[:-1]
        return "\n".join(safe_lines)

    # 尾部正在输出表格（所有连续以 | 开头的行）时整块扣留，等表格后出现非表格行再冲刷
    if lines and lines[-1].lstrip().startswith("|"):
        k = len(lines) - 1
        while k >= 0 and lines[k].lstrip().startswith("|"):
            k -= 1
        return "\n".join(lines[: k + 1])

    # 若最后一行已换行结束（即 raw 以 \n 结尾，lines[-1] == ""），前面各行均已完整
    if lines[-1] == "":
        # 若紧邻空尾行之前仍是表格行，表格可能还没结束，继续扣留该表格块
        k = len(lines) - 2
        if k >= 0 and lines[k].lstrip().startswith("|"):
            while k >= 0 and lines[k].lstrip().startswith("|"):
                k -= 1
            return "\n".join(lines[: k + 1])
        return "\n".join(lines[:-1])

    # 最后一行尚未换行：结构化行首（标题/引用/列表/分隔线/表格/围栏）整行扣留
    tail = lines[-1]
    if _BLOCK_LINE_START_RE.match(tail):
        return "\n".join(lines[:-1])

    cut = _find_safe_inline_cut(tail)
    prefix_lines = lines[:-1]
    if cut > 0:
        prefix_lines.append(tail[:cut])
    return "\n".join(prefix_lines)
