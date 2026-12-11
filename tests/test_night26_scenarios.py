"""night26 组合场景套件（收尾硬门）。

a) evolution 开态全链：seed VEDA+四节 SELF → FakeProvider 整理稿
   （五节+兴趣条目）→ apply → 五节落盘 + persona-log.jsonl 行 +
   兴趣节可被 parse_interest_keywords 提取
b) wake 读端全链：SELF 兴趣节 → keywords_provider → wake _interest
   命中（与 config 种子关键词合并；0.8/0.3/0.5 语义不变）
c) canary 全链：首跑 baseline → SELF 改写后二跑 deltas → alert 行落
   persona_drift.jsonl
d) 写入治理全链：增幅越界拒稿盘上不变 + preserved-bullets 删除拒
e) 两新开关关态逐位零变化：四节 schema / 无 provider 注入 / 无两日
   志文件 / 无 canary 调用（六旧开关抽样沿用 night25 场景 g 项不重复）
f) 契约 inspect：插件契约 v1.1 面不回归——ConsolidationPlugin/
   WakePlugin 构造签名扩展默认参兼容
g) config.example 全键终检：两新键与 Config 默认一致（机械门自动覆
   盖）+ 场景内断言 example 键在位与 NOTES night26 小节注释在位

全部离线（FakeProvider），工件 tmp 注入。
"""
from __future__ import annotations

import asyncio
import inspect
import json
from collections import deque
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.config import Config
from agent.consolidation import (
    ProfileStore,
    SELF_HEADINGS_EVOLVED,
    SELF_INTEREST_HEADING,
    build_consolidation_prompt,
    validate_self,
)
from agent.wake import CONTENT_MIN_RESIDENCE_HOURS
from agent.persona_drift import DRIFT_SYSTEM_PROMPT
from agent.persona_interests import merge_keywords, parse_interest_keywords
from agent.plugins.base import Plugin
from agent.plugins.builtin.consolidation_plugin import ConsolidationPlugin
from agent.plugins.builtin.wake_plugin import (
    _INTEREST_HIT,
    _INTEREST_MISS,
    _INTEREST_NEUTRAL,
    WakePlugin,
)
from conftest import ensure_event_loop

ensure_event_loop()

VEDA_TEXT = "\n".join([
    "# Veda",
    "你是 Isla，一位沉稳、温和、有好奇心的陪伴者。",
])
MEMORY_SEED = "\n".join([
    "# 用户长期记忆",
    "## 用户事实",
    "- 用户叫小岛",
    "## 用户偏好",
    "- 用户喜欢天文",
    "## 用户明确要求长期记住的关键内容",
    "- 记住星空灯塔的约定",
])
SELF_SEED = "\n".join([
    "# Isla 的自我认知",
    "## 人格与形象",
    "- 沉稳好奇的观星者",
    "## 我对当前用户的理解",
    "- 用户喜欢深夜聊天",
    "## 我们关系的定义",
    "- 一起看星星的伙伴",
])
SELF_EVOLVED = SELF_SEED + "\n" + SELF_INTEREST_HEADING + "\n" + "\n".join([
    "- 观星：深夜追踪流星雨与月相",
    "- 记忆机制：喜欢聊记忆如何沉淀的话题",
])


def _draft(memory: str, self_profile: str) -> str:
    return f"<MEMORY>\n{memory}\n</MEMORY>\n<SELF>\n{self_profile}\n</SELF>"


class _FakeDriftAnswers:
    """canary 答案脚本：依次返回每轮的 10 题答案 dict；整理调用返回
    预置整理稿。"""

    def __init__(self, scripts: list[dict[int, int]],
                 consolidation_reply: str = "") -> None:
        self._scripts = list(scripts)
        self.drift_calls = 0
        self.consolidation_calls = 0
        self.canary_prompts: list[str] = []
        self.consolidation_reply = consolidation_reply

    async def chat(self, *, messages, tools, model, max_tokens, system):
        if system == DRIFT_SYSTEM_PROMPT:
            self.drift_calls += 1
            self.canary_prompts.append(messages[0]["content"])
            return SimpleNamespace(
                tool_calls=None,
                content="\n".join(
                    f"{i}={score}"
                    for i, score in self._scripts.pop(0).items()
                ),
            )
        self.consolidation_calls += 1
        return SimpleNamespace(
            tool_calls=None, content=self.consolidation_reply)


def _seeded_store(tmp_path):
    store = ProfileStore(
        tmp_path / "MEMORY.md", tmp_path / "SELF.md",
        tmp_path / "backups" / "consolidation",
    )
    store.apply_draft(MEMORY_SEED, SELF_SEED)
    return store


def _build_plugin(tmp_path, *, evolved=False, watch=False,
                  drift_answers=None, consolidation_reply=None):
    store = _seeded_store(tmp_path)
    (tmp_path / "VEDA.md").write_text(VEDA_TEXT, encoding="utf-8")
    provider = _FakeDriftAnswers(
        drift_answers or [{}],
        consolidation_reply if consolidation_reply is not None
        else _draft(MEMORY_SEED, SELF_EVOLVED),
    )
    plugin = ConsolidationPlugin(
        store, every_turns=2,
        persona_evolution_enabled=evolved,
        persona_drift_watch_enabled=watch,
        veda_text_provider=lambda: (tmp_path / "VEDA.md").read_text(
            encoding="utf-8"),
    )
    plugin.initialize(SimpleNamespace(provider=provider, model="fake", max_tokens=8192))
    return plugin, store, provider


def _turns(plugin, n=1):
    plugin._recent_turns.setdefault("s", deque(maxlen=2)).append(
        ("user 文本", "assistant 文本"))
    for _ in range(n):
        asyncio.run(plugin._run_consolidation("s"))


# ── (a) evolution 开态全链 ────────────────────────────────────────

def test_scenario_a_evolution_full_chain(tmp_path):
    plugin, store, provider = _build_plugin(
        tmp_path, evolved=True, watch=True,
        drift_answers=[{i: 3 for i in range(1, 11)}],
    )
    _turns(plugin)

    # 五节落盘
    self_text = store.read_self()
    validate_self(self_text, evolved=True)
    for heading in SELF_HEADINGS_EVOLVED:
        assert heading in self_text
    assert "观星：深夜追踪流星雨与月相" in self_text

    # persona-log.jsonl 行（七字段）
    log = tmp_path / "persona-log.jsonl"
    assert log.exists()
    row = json.loads(log.read_text(encoding="utf-8").strip())
    assert set(row) == {
        "timestamp", "trigger_session", "memory_bullets", "self_bullets",
        "self_sections_changed", "self_sha256", "backup_dir",
    }
    assert row["self_sections_changed"] == [SELF_INTEREST_HEADING]

    # 兴趣节可被读端提取（canary 首跑也已完成：drift 1 次）
    assert provider.drift_calls == 1
    assert parse_interest_keywords(self_text) == ["观星", "记忆机制"]


# ── (b) wake 读端全链 ─────────────────────────────────────────────

def test_scenario_b_wake_interest_chain(tmp_path):
    plugin, store, _provider = _build_plugin(tmp_path, evolved=True)
    _turns(plugin)
    self_text = store.read_self()

    # 装配面同款并集闭包：config 种子 + SELF 兴趣节解析
    seed = ["咖啡"]
    provider = lambda: merge_keywords(seed, parse_interest_keywords(self_text))  # noqa: E731
    wake = WakePlugin(keywords=seed, keywords_provider=provider)

    assert wake._interest({"title": "来杯手冲咖啡", "summary": ""}) == _INTEREST_HIT
    assert wake._interest({"title": "聊聊记忆机制", "summary": ""}) == _INTEREST_HIT
    assert wake._interest({"title": "今天天气不错", "summary": ""}) == _INTEREST_MISS

    # 兴趣节清空 → 种子仍兜底；种子也空 → 表空 0.5 中性
    empty_self = self_text.replace(
        "\n" + SELF_INTEREST_HEADING + "\n- 观星：深夜追踪流星雨与月相"
        "\n- 记忆机制：喜欢聊记忆如何沉淀的话题", "")
    wake_seed = WakePlugin(
        keywords=seed, keywords_provider=lambda: merge_keywords(
            seed, parse_interest_keywords(empty_self)))
    assert wake_seed._interest({"title": "咖啡时光"}) == _INTEREST_HIT
    wake_empty = WakePlugin(
        keywords=[], keywords_provider=lambda: merge_keywords(
            [], parse_interest_keywords(empty_self)))
    assert wake_empty._interest({"title": "任意"}) == _INTEREST_NEUTRAL


# ── (c) canary 全链 ───────────────────────────────────────────────

def test_scenario_c_canary_full_chain(tmp_path):
    plugin, store, provider = _build_plugin(
        tmp_path, evolved=True, watch=True,
        drift_answers=[
            {i: 3 for i in range(1, 11)},          # 首跑：基线全 3
            {**{i: 3 for i in range(1, 11)}, 1: 5, 2: 5},  # 二跑：开放性 5
        ],
    )
    _turns(plugin)  # 第一次整理 + canary 基线
    log = tmp_path / "persona_drift.jsonl"
    lines = log.read_text(encoding="utf-8").strip().splitlines()
    first = json.loads(lines[0])
    assert first["baseline"] is True and first["deltas"] is None

    # SELF 改写（整理追加兴趣条目）后二跑 → deltas + alert
    provider.consolidation_reply = _draft(
        MEMORY_SEED, SELF_EVOLVED + "\n- 咖啡：手冲爱好者")
    _turns(plugin)

    lines = log.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    second = json.loads(lines[1])
    assert second["baseline"] is False
    assert second["deltas"]["开放性"] == 2.0
    assert second["alert"] is True
    assert second["self_sha256"] != first["self_sha256"]  # SELF 已改写
    # canary prompt 合成了 VEDA 与 SELF
    assert "Isla" in provider.canary_prompts[0]


# ── (d) 写入治理全链 ──────────────────────────────────────────────

def test_scenario_d_governance_chain(tmp_path):
    store = _seeded_store(tmp_path)
    before = (store.read_memory(), store.read_self())
    # 增幅越界稿须先过 validate_self（兴趣节 ≤8）：8 条兴趣恰在节上限
    # 内 + 既有节夸 1 条 → 总增 +9 > +8，由护栏拦截
    grown = (SELF_SEED.replace("- 沉稳好奇的观星者",
                               "- 沉稳好奇的观星者\n- 温和但有点较真")
             + "\n" + SELF_INTEREST_HEADING + "\n" + "\n".join(
                 f"- 话题{i}：第{i}个" for i in range(8)))
    with pytest.raises(ValueError, match="增幅越界"):
        store.apply_draft(MEMORY_SEED, grown, evolved=True)
    assert (store.read_memory(), store.read_self()) == before  # 盘上不变

    # preserved-bullets 删除拒（护栏不拦删、删除另被拒）——
    # 被删节仍留有条目（节非空，能走到 preserved 校验）
    seed_two = (SELF_SEED + "\n" + SELF_INTEREST_HEADING + "\n"
                + "- 观星：深夜追踪流星雨与月相"
                + "\n- 记忆机制：喜欢聊记忆如何沉淀的话题")
    store.apply_draft(MEMORY_SEED, seed_two, evolved=True)
    deleting = "\n".join(
        line for line in seed_two.splitlines()
        if line != "- 记忆机制：喜欢聊记忆如何沉淀的话题")
    with pytest.raises(ValueError, match="不得隐式删除"):
        store.apply_draft(MEMORY_SEED, deleting, evolved=True)
    assert "记忆机制" in store.read_self()  # 盘上不变


# ── (e) 两新开关关态逐位零变化 ─────────────────────────────────────

def test_scenario_e_both_switches_off_zero_change(tmp_path):
    plugin, store, provider = _build_plugin(
        tmp_path, evolved=False, watch=False,
        drift_answers=[{i: 3 for i in range(1, 11)}],
        consolidation_reply=_draft(
            MEMORY_SEED, SELF_SEED.replace(
                "- 用户喜欢深夜聊天", "- 用户喜欢深夜聊天\n- 用户养了一只猫")),
    )
    _turns(plugin)

    # 四节 schema（五节稿默认参被拒；落盘为四节）
    assert provider.consolidation_calls == 1
    assert provider.drift_calls == 0          # 无 canary 调用
    assert plugin.persona_evolution_enabled is False
    assert plugin.persona_drift_watch_enabled is False
    assert SELF_INTEREST_HEADING not in store.read_self()
    assert "用户养了一只猫" in store.read_self()   # 四节整理照常成功
    assert not (tmp_path / "persona-log.jsonl").exists()     # 无两日志
    assert not (tmp_path / "persona_drift.jsonl").exists()

    # 默认参四节 schema 语义：四节过、五节拒
    validate_self(SELF_SEED)
    try:
        validate_self(SELF_EVOLVED)
        raised = False
    except ValueError:
        raised = True
    assert raised

    # 无 provider 注入：WakePlugin 默认参走静态表（config 同旧）
    wake = WakePlugin(keywords=["观星"])
    assert wake._interest({"title": "今晚观星"}) == _INTEREST_HIT
    assert wake._interest({"title": "无关"}) == _INTEREST_MISS


# ── (f) 契约 inspect ──────────────────────────────────────────────

_FROZEN_HOOKS = {
    "initialize", "start", "terminate",
    "before_turn", "transform_history", "after_turn", "post_turn",
    "on_inbound", "before_tool_call", "after_tool_call",
    "before_outbound", "on_delivery_receipt",
    "on_error", "on_restore", "on_session_evicted",
    "contribute_tools", "contribute_prompt_blocks",
}


def test_scenario_f_contract_inspect():
    public = {
        name for name, value in inspect.getmembers(Plugin, inspect.isfunction)
        if not name.startswith("_")
    }
    assert public == _FROZEN_HOOKS          # 契约 v1.2 钩子集合逐项一致
    assert Plugin.rewrites_history is False

    # ConsolidationPlugin：旧位置参兼容 + 新参全带默认值
    params = list(inspect.signature(ConsolidationPlugin.__init__).parameters)
    assert params[:3] == ["self", "profile_store", "every_turns"]
    defaults = {
        name: spec.default
        for name, spec
        in inspect.signature(ConsolidationPlugin.__init__).parameters.items()
    }
    assert defaults["every_turns"] == 10
    assert defaults["persona_evolution_enabled"] is False
    assert defaults["persona_drift_watch_enabled"] is False
    assert defaults["drift_log_path"] is None
    assert defaults["veda_text_provider"] is None

    # WakePlugin：旧参序不变，keywords_provider 追加且默认 None；
    # night27-wake-anti-echo 尾部追加 serendipity_every（默认 3，
    # 0/负=关）；owner 轮后调整（2026-09-29）尾部追加 residence_hours
    # （默认 24=原常数，0/负=不滞留）；night29-wake-expression 尾部追
    # 加 expression_v2_enabled（默认 False=关态零回归）/
    # concern_readend/recall_readend（默认 None 行为逐位同旧）/
    # concern_match_threshold（默认 0.2）；night29-reaction-record 尾
    # 部追加 affect_store（默认 None=反应阶段未激活）/
    # reaction_ttl_hours（默认 72）；night29-emotion-state 尾部追加
    # affect_enabled（默认 False=affect 总闸关）；night29-pace-
    # controller 尾部追加 pace_readend（默认 None=关态逐位同旧）——
    # 构造面契约演进（尾部追加式，[1:8] 旧参序断言零放松，night29
    # sanction，NOTES 登记）
    wake_params = list(inspect.signature(WakePlugin.__init__).parameters)
    assert wake_params[1:8] == [
        "targets", "governance", "wake_state", "eventmail", "clock",
        "daily_cap", "quiet_hours",
    ]
    # subjectivity-state 轮尾部追加 self_state_store/natural_
    # expression_enabled/user_events_readend/expression_log_path
    # （默认 None/False/None/None=关态逐位同旧，sanction 同款演进）；
    # subjectivity-audit-fix 轮尾部追加 delivery_ledger（默认 None=
    # 进程内兜底账本）/self_state_stale_hours/self_state_drop_hours
    # （默认 72/168=计划窗口，计划内变更同步）
    # PLAN-proactive-continuity-expression 尾部追加 persona_readend/
    # dialogue_readend（默认 None=纯纪律 system/近况回退，关态逐位同
    # 旧，sanction 同款尾部追加演进）
    # PLAN-proactive-authoritative-settlement 尾部追加 settlement_
    # coordinator（默认 None=未注入协调器的显式兼容模式保留旧原始回
    # 执订阅面；生产 main 新模式必须注入，keyword-only 尾参演进）
    assert wake_params[8:] == ["keywords", "keywords_provider",
                               "serendipity_every", "residence_hours",
                               "expression_v2_enabled", "concern_readend",
                               "recall_readend", "concern_match_threshold",
                               "affect_store", "reaction_ttl_hours",
                               "affect_enabled", "pace_readend",
                               "self_state_store",
                               "natural_expression_enabled",
                               "user_events_readend",
                               "expression_log_path",
                               "delivery_ledger",
                               "self_state_stale_hours",
                               "self_state_drop_hours",
                               "persona_readend",
                               "dialogue_readend",
                               "settlement_coordinator"]
    assert inspect.signature(
        WakePlugin.__init__).parameters["settlement_coordinator"
                                        ].default is None
    assert inspect.signature(
        WakePlugin.__init__).parameters["keywords_provider"].default is None
    assert inspect.signature(
        WakePlugin.__init__).parameters["serendipity_every"].default == 3
    assert inspect.signature(WakePlugin.__init__).parameters[
        "residence_hours"].default == CONTENT_MIN_RESIDENCE_HOURS
    assert inspect.signature(WakePlugin.__init__).parameters[
        "expression_v2_enabled"].default is False
    assert inspect.signature(WakePlugin.__init__).parameters[
        "concern_readend"].default is None
    assert inspect.signature(WakePlugin.__init__).parameters[
        "recall_readend"].default is None
    assert inspect.signature(WakePlugin.__init__).parameters[
        "concern_match_threshold"].default == 0.2
    assert inspect.signature(WakePlugin.__init__).parameters[
        "affect_store"].default is None
    assert inspect.signature(WakePlugin.__init__).parameters[
        "reaction_ttl_hours"].default == 72
    assert inspect.signature(WakePlugin.__init__).parameters[
        "affect_enabled"].default is False
    assert inspect.signature(WakePlugin.__init__).parameters[
        "pace_readend"].default is None

    # 新模块均为纯函数/工具面，非插件
    import agent.persona_drift as pd
    import agent.persona_interests as pi
    assert not any(isinstance(obj, type) and issubclass(obj, Plugin)
                   for obj in vars(pd).values())
    assert not any(isinstance(obj, type) and issubclass(obj, Plugin)
                   for obj in vars(pi).values())


# ── (g) config.example 全键终检 ───────────────────────────────────

def test_scenario_g_config_example_and_notes_anchor():
    data = json.loads(Path("config.example.json").read_text(
        encoding="utf-8"))
    config = Config.load("config.example.json")
    for field in fields(Config):
        # base_url 例外：模板 null = 走 provider 预设（opt9 先例）
        if field.name in data and field.name != "base_url":
            assert data[field.name] == getattr(config, field.name), field.name
    assert data["base_url"] is None
    # 两新键在位且与默认一致
    assert data["persona_evolution_enabled"] is False
    assert data["persona_drift_watch_enabled"] is False

    # 「注释」面：NOTES night26 小节对两键语义有落账
    notes = Path("NOTES/veda-assumptions.md").read_text(encoding="utf-8")
    assert "## night26 小节" in notes
    assert "persona_evolution_enabled" in notes
    assert "persona_drift_watch_enabled" in notes
    assert "VEDA 红线" in notes
