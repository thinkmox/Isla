"""night26-interest-wake 离线测试：兴趣画像解析器 / WakePlugin
keywords_provider 读端 / 并集语义 / 关态逐位零变化。

wake 三档兴趣语义（命中 0.8 / 未命中 0.3 / 表空 0.5）不动；provider
默认 None 行为逐位不变；provider 异常回退静态表（fail-open）。
"""
from __future__ import annotations

from agent.persona_interests import merge_keywords, parse_interest_keywords
from agent.plugins.builtin.wake_plugin import (
    _INTEREST_HIT,
    _INTEREST_MISS,
    _INTEREST_NEUTRAL,
    WakePlugin,
)

INTEREST_SECTION = "\n".join([
    "## 我的兴趣与关注",
    "- 观星：深夜追踪流星雨与月相",
    "- 记忆机制：喜欢聊记忆如何沉淀的话题",
    "- 量子计算：入门级好奇",
])
SELF_FOUR = "\n".join([
    "# Isla 的自我认知",
    "## 人格与形象",
    "- 沉稳好奇的观星者",
    "## 我对当前用户的理解",
    "- 用户喜欢深夜聊天",
    "## 我们关系的定义",
    "- 一起看星星的伙伴",
])
SELF_EVOLVED = SELF_FOUR + "\n" + INTEREST_SECTION


class TestParseInterestKeywords:
    def test_normal_extraction(self):
        assert parse_interest_keywords(SELF_EVOLVED) == [
            "观星", "记忆机制", "量子计算",
        ]

    def test_missing_section_returns_empty(self):
        four_sections = SELF_EVOLVED.replace("\n" + INTEREST_SECTION, "")
        assert parse_interest_keywords(four_sections) == []
        assert parse_interest_keywords("") == []

    def test_empty_section_returns_empty(self):
        only_heading = SELF_FOUR + "\n## 我的兴趣与关注"
        assert parse_interest_keywords(only_heading) == []

    def test_dedupe_preserve_order(self):
        text = SELF_EVOLVED.replace(
            "- 量子计算：入门级好奇",
            "- 观星：又一次提到观星",
        )
        assert parse_interest_keywords(text) == ["观星", "记忆机制"]

    def test_cap_truncation(self):
        items = "\n".join(f"- 话题{i}：第{i}个" for i in range(20))
        text = SELF_FOUR + "\n## 我的兴趣与关注\n" + items
        assert len(parse_interest_keywords(text)) == 12
        assert parse_interest_keywords(text, cap=3) == ["话题0", "话题1", "话题2"]

    def test_section_ends_at_next_heading(self):
        # 追加的第二段兴趣节被首段的下一标题截断：只收首段条目
        text = SELF_EVOLVED + "\n## 我的兴趣与关注\n- 咖啡：手冲爱好者\n# 尾部标题\n- 不算：越界条目"
        assert parse_interest_keywords(text) == ["观星", "记忆机制", "量子计算"]

    def test_bad_format_items_skipped(self):
        text = (SELF_FOUR + "\n## 我的兴趣与关注\n"
                "- 没有冒号\n"
                "- ：空关键词\n"
                "- 合法：算一条\n"
                "- 这一个关键词实在是太长了不合法：描述")
        assert parse_interest_keywords(text) == ["合法"]

    def test_all_bad_returns_empty(self):
        text = SELF_FOUR + "\n## 我的兴趣与关注\n- 没有冒号\n- ：空关键词"
        assert parse_interest_keywords(text) == []

    def test_fail_open_on_exception(self):
        # 非 str 输入等异常路径 → []（函数体 catch-all）
        assert parse_interest_keywords(None) == []  # type: ignore[arg-type]


class TestMergeKeywords:
    def test_union_dedupe_preserve_order(self):
        assert merge_keywords(["a", "b"], ["b", "c", "a"]) == ["a", "b", "c"]

    def test_base_is_always_first(self):
        assert merge_keywords(["种子"], []) == ["种子"]
        assert merge_keywords([], ["解析"]) == ["解析"]

    def test_empty_and_whitespace_filtered(self):
        assert merge_keywords(["", "  "], ["", "x"]) == ["x"]
        assert merge_keywords([], []) == []


class _Item:
    """_interest 的输入构造器。"""

    @staticmethod
    def item(title: str, summary: str = "") -> dict:
        return {"title": title, "summary": summary}


class TestWakeKeywordsProvider:
    def test_provider_none_behavior_unchanged(self):
        """关态（默认参）：config keywords 行为同旧——三档语义逐位。"""
        plugin = WakePlugin(keywords=["观星"])
        assert plugin._interest(_Item.item("今晚适合观星")) == _INTEREST_HIT
        assert plugin._interest(_Item.item("无关内容")) == _INTEREST_MISS
        empty = WakePlugin()
        assert empty._interest(_Item.item("今晚适合观星")) == _INTEREST_NEUTRAL

    def test_provider_words_used_for_hit(self):
        provider = lambda: parse_interest_keywords(SELF_EVOLVED)  # noqa: E731
        plugin = WakePlugin(keywords=["不会命中的种子"], keywords_provider=provider)
        assert plugin._interest(_Item.item("聊聊记忆机制吧")) == _INTEREST_HIT
        assert plugin._interest(_Item.item("完全无关")) == _INTEREST_MISS

    def test_provider_refresh_on_self_change(self):
        """SELF 变更后 provider 返回新词表（每次取词实时读）。"""
        holder = {"self_text": SELF_EVOLVED}
        plugin = WakePlugin(
            keywords=[],
            keywords_provider=lambda: parse_interest_keywords(holder["self_text"]),
        )
        assert plugin._interest(_Item.item("量子计算很有趣")) == _INTEREST_HIT
        # SELF 兴趣节改写：量子计算条目消失、换成咖啡
        holder["self_text"] = SELF_EVOLVED.replace(
            "- 量子计算：入门级好奇", "- 咖啡：手冲爱好者")
        assert plugin._interest(_Item.item("量子计算很有趣")) == _INTEREST_MISS
        assert plugin._interest(_Item.item("来杯手冲咖啡")) == _INTEREST_HIT

    def test_provider_exception_falls_back_to_static(self):
        def broken() -> list:
            raise RuntimeError("画像不可用")

        plugin = WakePlugin(keywords=["观星"], keywords_provider=broken)
        assert plugin._interest(_Item.item("今晚观星去")) == _INTEREST_HIT
        assert plugin._interest(_Item.item("无关")) == _INTEREST_MISS

    def test_provider_empty_table_neutral_even_with_static_seed(self):
        """provider 结果替换语义：返回 [] 即表空 → 0.5（装配面闭包已并
        集种子，此处钉 provider 优先语义）。"""
        plugin = WakePlugin(keywords=["观星"], keywords_provider=list)
        assert plugin._interest(_Item.item("今晚观星去")) == _INTEREST_NEUTRAL

    def test_union_empty_paths_neutral(self):
        """config+解析皆空 → [] → 表空 0.5 中性路径。"""
        empty_self = SELF_EVOLVED.replace("\n" + INTEREST_SECTION, "")
        provider = lambda: merge_keywords([], parse_interest_keywords(empty_self))  # noqa: E731
        plugin = WakePlugin(keywords=[], keywords_provider=provider)
        assert plugin._interest(_Item.item("任意内容")) == _INTEREST_NEUTRAL

    def test_union_seed_plus_parsed(self):
        """装配面同款并集：种子恒在 + 解析词，去重保序。"""
        provider = lambda: merge_keywords(  # noqa: E731
            ["种子词"], parse_interest_keywords(SELF_EVOLVED))
        plugin = WakePlugin(keywords=["种子词"], keywords_provider=provider)
        assert plugin._interest(_Item.item("种子词相关")) == _INTEREST_HIT
        assert plugin._interest(_Item.item("量子计算相关")) == _INTEREST_HIT
