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
