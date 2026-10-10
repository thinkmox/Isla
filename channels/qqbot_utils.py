"""QQBot 出站纯文本工具（night30-markdown-plain）。

LLM 回复是标准 Markdown，而官方 QQBot msg_type=2 的 markdown 渲染
真机不稳：部分客户端不渲染（** 原样漏出）、不配对标记原样显示、
表格/删除线/行内码等语法大多不支持。本模块把受控 Markdown 子集转
成干净纯文本——所有客户端显示一致，宁可无格式不可错格式（同
telegram_utils.markdown_to_html 的失败哲学，方向相反：TG 是转 HTML
求渲染，QQ 是转纯文本不求渲染）。

转换面：``` 围栏代码块（去围栏与语言标注行，代码内容原样）、行内
`code`（去反引号，内容原样）、**粗体**、*斜体*（限行首/空白/标点
后紧贴配对，2*3*4 等算式与中文紧贴单星不误伤）、__下划线__、~~删
除线~~、# 标题（须空格，#话题 不动）、> 引用、-/*/+ 列表符（→
• ）、[文本](链接)（→ 文本（链接））、![图](链接)（同链接）、水平
分隔线（→ 破折号分隔行）、表格（分隔行整行删除，数据行竖线改两空
格）。游离不配对的 ** / __ / ~~ / ` 一律剥除——显示抱怨的正是漏出
的标记符；单词内单 _ 与孤立单 * 不动（shell_safety_dir、3 * 4 等
正文语义零误伤）。无 Markdown 构造的文本逐字符恒等（渠道既有逐字
符断言依赖此性质）。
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

_HR_DIVIDER = "——————"


def markdown_to_plain(text: str) -> str:
    """受控 Markdown → 纯文本（纯函数，供渠道出站与离线测试）。

    按 ``` 围栏分块：奇数块为代码块（内容原样，仅去语言标注行），
    围栏不配对时尾块也按代码块处理（开围栏后皆代码的读法）；其余块
    逐行做结构剥离（分隔线/表格/引用/标题/列表符）与行内剥除（链接/
    行内码/强调）。空串返回空串。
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
    for line in block.split("\n"):
        out.append(_inline(_structure(line)))
    return "\n".join(out)


def _structure(line: str) -> str:
    """行级结构剥离：分隔线→破折号行、表头分隔行→整行删除、表格
    数据行→竖线改两空格、引用/标题标记剥除、列表符→•。顺序：hr
    先于表格（--- 不含竖线天然分流），引用先于标题/列表（> # x、
    > - x 嵌套逐层剥）。"""
    if _HR_RE.fullmatch(line):
        return _HR_DIVIDER
    stripped = line.strip()
    if (
        stripped.startswith("|") and stripped.endswith("|")
        and "|" in stripped[1:-1]
    ):
        cells = [c.strip() for c in stripped[1:-1].split("|")]
        if all(_TABLE_SEP_RE.fullmatch(c) for c in cells):
            return ""  # 表头分隔行（|---|---|）：整行删除
        return "  ".join(cells)
    line = _QUOTE_RE.sub("", line)
    m = _HEADING_RE.match(line)
    if m:
        line = m.group(1)
    m = _BULLET_RE.match(line)
    if m:
        line = f"{m.group(1)}• {m.group(2)}"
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
