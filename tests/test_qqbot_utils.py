"""night30-markdown-plain：QQBot 出站纯文本转换离线测试。

markdown_to_plain 纯函数断言：无 Markdown 构造逐字符恒等（渠道既有
逐字符断言依赖此性质）、强调/围栏/结构/链接/表格各构造剥除、游离
标记清除、正文语义（算式/标识符/话题标签）零误伤。
"""
from __future__ import annotations

from channels.qqbot_utils import (
    markdown_to_plain,
    safe_stream_prefix,
    sanitize_qq_markdown,
)


# ── 恒等：无 Markdown 构造的文本逐字符不变 ──────────────────────

def test_plain_text_is_identity():
    for text in (
        "你好",
        "第一行\n第二行\n第三行",
        "3 * 4 = 12",
        "a * b * c",
        "2*3*4",
        "shell_safety_dir 与 _private 单下划线不动",
        "#话题标签 不是标题",
        "https://example.com/a?b=1&c=2",
        "邮件 xx-yyyy@qq.com",
    ):
        assert markdown_to_plain(text) == text


def test_empty_string():
    assert markdown_to_plain("") == ""


# ── 强调剥除 ─────────────────────────────────────────────────────

def test_bold_pairs_stripped():
    assert markdown_to_plain("**你好**") == "你好"
    assert markdown_to_plain("这是**重点**内容") == "这是重点内容"
    assert markdown_to_plain("**a** 和 **b**") == "a 和 b"


def test_unmatched_bold_markers_stripped():
    # 显示抱怨主因：不配对 ** 原样漏出 → 一并剥除
    assert markdown_to_plain("**没配对") == "没配对"
    assert markdown_to_plain("没配对**") == "没配对"
    assert markdown_to_plain("**跨行\n粗体**") == "跨行\n粗体"


def test_italic_pairs_stripped_but_math_preserved():
    assert markdown_to_plain("*斜体*") == "斜体"
    assert markdown_to_plain("普通 *斜体* 尾") == "普通 斜体 尾"
    # 算式零误伤：星号两侧带空格 / 词中紧贴都不算斜体
    assert markdown_to_plain("3 * 4 * 5") == "3 * 4 * 5"
    assert markdown_to_plain("a*b*c") == "a*b*c"


def test_underline_and_strikethrough_stripped():
    assert markdown_to_plain("__下划线__") == "下划线"
    assert markdown_to_plain("~~删除~~") == "删除"
    assert markdown_to_plain("~~没配对") == "没配对"


def test_inline_code_backticks_stripped_content_verbatim():
    assert markdown_to_plain("用 `pip install` 装包") == "用 pip install 装包"
    # 行内码内容原样：内部不做强调剥除
    assert markdown_to_plain("`a*b*`") == "a*b*"
    # 游离反引号剥除
    assert markdown_to_plain("游离`反引号") == "游离反引号"


# ── 围栏代码块 ───────────────────────────────────────────────────

def test_fenced_code_block_drops_fence_and_language_line():
    text = "看这个：\n```python\nprint(1)\n```\n完了"
    assert markdown_to_plain(text) == "看这个：\nprint(1)\n完了"


def test_fenced_code_block_without_language_line():
    text = "```\nverbatim **text**\n```"
    assert markdown_to_plain(text) == "verbatim **text**"


def test_unclosed_fence_treated_as_code_to_end():
    text = "前言：\n```python\nx = '**原样**'"
    assert markdown_to_plain(text) == "前言：\nx = '**原样**'"


def test_code_block_content_not_emphasis_processed():
    text = "```python\nif a ** b:\n    s = '**x**'\n```"
    assert markdown_to_plain(text) == "if a ** b:\n    s = '**x**'"


# ── 行级结构 ─────────────────────────────────────────────────────

def test_headings_become_bracketed_with_blank_line():
    """night32-md-formatter：标题→【标题】（行内强调先剥再包；后随
    正文时补一空行分隔，块尾无多余空行）。"""
    assert markdown_to_plain("# 标题一") == "【标题一】"
    assert markdown_to_plain("### 三级 标题") == "【三级 标题】"
    assert markdown_to_plain("## 带粗体 **重点**") == "【带粗体 重点】"
    assert markdown_to_plain("# 标题\n\n正文") == "【标题】\n\n正文"
    assert markdown_to_plain("#话题 不受影响") == "#话题 不受影响"


def test_blockquote_becomes_corner_brackets():
    """night32-md-formatter：引用→「」（嵌套逐层剥后单层包）。"""
    assert markdown_to_plain("> 引用一句") == "「引用一句」"
    assert markdown_to_plain(">> 嵌套引用") == "「嵌套引用」"


def test_bullets_become_dot():
    assert markdown_to_plain("- 事项一\n- 事项二") == "• 事项一\n• 事项二"
    assert markdown_to_plain("* 星号列表") == "• 星号列表"
    assert markdown_to_plain("  - 子项") == "  • 子项"


def test_horizontal_rule_becomes_divider():
    """night32-md-formatter：分隔线→———。"""
    assert markdown_to_plain("上\n\n---\n\n下") == "上\n\n———\n\n下"
    assert markdown_to_plain("***") == "———"


def test_table_becomes_key_value_columns():
    """night32-md-formatter：表格→数据行「键：值」竖排（分隔行删除）。"""
    text = "| a | b |\n|---|---|\n| 1 | 2 |"
    assert markdown_to_plain(text) == "a：1\nb：2"


# ── 链接与图片 ───────────────────────────────────────────────────

def test_link_becomes_text_with_url():
    assert markdown_to_plain("[文档](https://x.com/a)") == "文档（https://x.com/a）"
    assert markdown_to_plain("[https://x.com](https://x.com)") == "https://x.com"
    assert markdown_to_plain("[裸文本]()") == "裸文本"


def test_image_becomes_alt_with_url():
    assert markdown_to_plain("![截图](https://x.com/a.png)") == "截图（https://x.com/a.png）"
    assert markdown_to_plain("![](https://x.com/a.png)") == "https://x.com/a.png"


# ── 综合真实回复 ─────────────────────────────────────────────────

def test_full_llm_reply_shape():
    text = (
        "**晨间分享**\n\n"
        "今天聊到 **强化学习的奖励错设** 问题：\n\n"
        "- 核心是 *代理目标* 偏移\n"
        "- 参考 [这篇](https://example.com/rm)\n\n"
        "```python\nreward = '**clean**'\n```\n"
        "小结：~~别慌~~ 别急。"
    )
    assert markdown_to_plain(text) == (
        "晨间分享\n\n"
        "今天聊到 强化学习的奖励错设 问题：\n\n"
        "• 核心是 代理目标 偏移\n"
        "• 参考 这篇（https://example.com/rm）\n\n"
        "reward = '**clean**'\n"
        "小结：别慌 别急。"
    )


def test_crlf_normalized():
    assert markdown_to_plain("**a**\r\n**b**") == "a\nb"


# ── QQ 原生 Markdown 轻量清洗 ─────────────────────────────────────

def test_sanitize_qq_markdown_keeps_clean_md_verbatim():
    text = (
        "### 小结\n\n"
        "这是**重点**内容，以及 `pip install` 和 [链接](https://a.b)。\n\n"
        "> 引用一句\n\n"
        "- 第一项\n"
        "- 第二项\n\n"
        "| 指标 | 数值 |\n"
        "|---|---|\n"
        "| 耗时 | 1s |\n\n"
        "```python\nx = '**原样**'\n```"
    )
    assert sanitize_qq_markdown(text) == text


def test_sanitize_qq_markdown_fixes_cjk_punct_bold_flanking_and_unpaired():
    assert sanitize_qq_markdown("这是**“重点”**测试") == "这是 **“重点”** 测试"
    assert sanitize_qq_markdown("结论：**做不到。**然后退档") == "结论：**做不到。** 然后退档"
    assert sanitize_qq_markdown("前面**配对**后面**游离") == "前面**配对**后面游离"
    assert sanitize_qq_markdown("游离~~删除线") == "游离删除线"


def test_sanitize_qq_markdown_converts_wide_table_to_mobile_list():
    wide = (
        "| 方案 | 重量 | 次数 | 备注 |\n"
        "|---|---|---|---|\n"
        "| 双进阶 | 45kg | 3x12 | 稳妥 |\n"
        "| 重轻交替 | 52.5kg | 3x5 | 练力量 |"
    )
    out = sanitize_qq_markdown(wide)
    assert "| 方案 |" not in out
    assert "- **双进阶**" in out
    assert "  - 重量：45kg" in out
    assert "- **重轻交替**" in out
    assert "  - 备注：练力量" in out


# ── 流式安全前缀单调性（含 2026-12-17 22:37 真实消息全切点回归）───

def test_safe_stream_prefix_monotonic_across_all_cut_points():
    """把真实触发 40111001 回退的消息（含列表/加粗/标题/引用/链接/表格/
    代码块/开头换行/结尾 <meme:happy>）在每一个字符切点上验证：
    safe_stream_prefix 渲染结果恒为终帧渲染结果的严格前缀。"""
    raw_reply = (
        "\n\n那 52.5×6 目前还不算真正完成3×6。\n\n"
        "### 双进阶方案\n\n"
        "- **先在 45 做到 3×8 干净，再做到 3×10**\n"
        "- **再去 52.5 试 3×5**\n"
        "- 参考 [训练指南](https://example.com/guide)\n\n"
        "> 最后 1 次微微后仰算正常，第 4 次开始借力就是超重了。\n\n"
        "| 阶段 | 重量 | 组数 | 说明 |\n"
        "|---|---|---|---|\n"
        "| 巩固 | 45kg | 3x10 | 全程干净 |\n\n"
        "```python\nvol = 52.5 * 6 * 3\n```\n\n"
        "收尾一句。<meme:happy>"
    )
    from agent.meme import extract_meme_tag

    final_clean, tag = extract_meme_tag(raw_reply)
    assert tag == "happy"

    for plain_text in (True, False):
        render = markdown_to_plain if plain_text else sanitize_qq_markdown
        final_rendered = render(final_clean)
        last_sent = ""
        for cut in range(1, len(raw_reply) + 1):
            safe_raw = safe_stream_prefix(raw_reply[:cut], plain_text=plain_text)
            preview = render(safe_raw).rstrip() if safe_raw else ""
            if not preview or preview == last_sent:
                continue
            assert preview.startswith(last_sent), (
                f"plain_text={plain_text} cut={cut}: preview broke monotonicity\n"
                f"prev={last_sent!r}\ncurr={preview!r}"
            )
            assert final_rendered.startswith(preview), (
                f"plain_text={plain_text} cut={cut}: preview not prefix of final\n"
                f"preview={preview!r}\nfinal={final_rendered!r}"
            )
            last_sent = preview
        assert last_sent, f"plain_text={plain_text} should have emitted at least one preview"
