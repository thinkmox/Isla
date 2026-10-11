"""night29-wake-expression：wake 候选上下文 + 主体性模板 + 禁总结体
套件（PLAN-subjectivity-audit-fix P0 同步：ConcernStack 降级为候选注
意源上下文，不再作为发送前硬闸——旧「撞心事才开口」契约删除）。

全离线（FakeProvider+注入时钟）。覆盖：候选上下文两态（关态旧模板
逐位同旧、provider 零调用——既有 wake 测试全绿零改动为硬证据）、无
候选命中仍照常表达（candidate_not_selected 日志分型，替代旧
no_concern 一刀切）、候选命中推送（含心事文本/concern_ref 留痕/P1
四键溯源/回执结算）、模板与 prompt 断言（不含「主动分享任务」/含心
事文本/禁总结体纪律行/记忆钩子仅当 recall 提供且宁缺毋造）、禁总结
体确定性重试（命中→重试→仍命中照发留痕/重试即净/一次过单调用）、
钩子缺省合法、既有语义零回归抽样（池阈值在 v2 开态仍先于表达）。
"""
from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.concern import ConcernStack
from agent.eventmail import EventMailStore
from agent.plugins.builtin.wake_plugin import (
    EXPRESSION_V2_SYSTEM,
    SUMMARY_STYLE_PATTERNS,
    WakePlugin,
    build_expression_v2_prompt,
    hits_summary_style,
)
from agent.proactive_governance import ProactiveGovernance
from agent.plugins.base import PluginContext
from agent.wake import WakeState

TARGET = "qqbot:c2c:owner"
BASE = time.mktime(time.strptime("2026-09-30 12:00:00", "%Y-%m-%d %H:%M:%S"))
OLD = BASE - 25 * 3600  # 滞留已满（residence 24h 口径与 night14 一致）

CLEAN_DRAFT = "我最近一直在想推荐算法。刚刷到一条相关的，跟我想的不太一样。"
SUMMARY_DRAFT = "这篇文章介绍了推荐算法的最新进展。"


class ScriptedProvider:
    streams_deltas = False

    def __init__(self, drafts=()) -> None:
        self.drafts = list(drafts)
        self.calls = []

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   **kwargs):
        self.calls.append({"prompt": messages[-1]["content"],
                           "system": system, "tools": tools})
        if self.drafts:
            return SimpleNamespace(tool_calls=None, content=self.drafts.pop(0))
        return SimpleNamespace(tool_calls=None, content=CLEAN_DRAFT)


class FakeBus:
    def __init__(self) -> None:
        self.inbound: list = []

    async def publish_inbound(self, msg) -> None:
        self.inbound.append(msg)

    def stop(self) -> None:
        pass


def _item(title, summary="摘要"):
    return {"title": title, "url": f"https://example.com/{title}",
            "summary": summary}


def _wake(tmp_path, *, provider=None, expression_v2_enabled=True,
          concerns=("推荐算法",), recall_readend=None, items=3,
          keywords=None, bus=None):
    """v2 形态的 wake 插件（默认 3 条 25h 龄中性条目 ≈1.29 过池阈值；
    心事栈默认带「推荐算法」关键词——与条目标题同词，命中）。"""

    mail = EventMailStore(tmp_path / "eventmail.db")
    mail_ids: list[str] = []
    for i in range(items):
        receipt = mail.submit_content("weekly", f"b{i}",
                                      [_item(f"推荐算法的新文章{i}")], now=OLD)
        mail_ids.extend(receipt["mail_ids"])
    state = WakeState(tmp_path / "wake.db")
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                              clock=lambda: BASE)
    if concerns is None:
        readend = None
    else:
        readend = lambda: ConcernStack(  # noqa: E731
            interests_readend=lambda: list(concerns),
            half_life_hours=72.0)
    plugin = WakePlugin(
        targets=[TARGET], governance=gov, wake_state=state, eventmail=mail,
        clock=lambda: BASE, daily_cap=0, keywords=keywords,
        expression_v2_enabled=expression_v2_enabled,
        concern_readend=readend, recall_readend=recall_readend)
    plugin.initialize(PluginContext(
        bus=bus or FakeBus(), provider=provider or ScriptedProvider(),
        model="fake-model", max_tokens=512))
    plugin._fixture_mail_ids = mail_ids  # 留池断言用（测试侧挂载）
    return plugin, gov, mail, state


# ── 候选注意源上下文（P0：不再作为发送前硬闸） ───────────────────

class TestCandidateContext:
    def test_gate_off_old_path_byte_stable(self, tmp_path):
        """关态（默认）：旧任务书模板逐位同旧，provider 零调用——
        既有 wake 测试全绿零改动为硬证据（本文件外零改动）。"""
        provider = ScriptedProvider()
        plugin, _gov, _mail, state = _wake(
            tmp_path, provider=provider, expression_v2_enabled=False,
            concerns=None)
        assert asyncio.run(plugin.tick(BASE)) == 1
        msg = plugin._ctx.bus.inbound[0]
        assert "【主动分享任务】" in msg.content  # 旧模板原样
        assert provider.calls == []  # 旧路径无插件内生成
        assert state.last_attempt()["outcome"] == "shared"

    def test_no_concern_hit_still_expresses(self, tmp_path, caplog):
        """P0 必须①：新模式无 ConcernStack 命中仍进入 reaction（此处
        反应阶段未激活=兼容形态直通生成）并正常表达——心事命中不再
        是必要条件；日志以 candidate_not_selected 显式分型（替代旧
        no_concern 一刀切）。"""
        plugin, _gov, _mail, state = _wake(
            tmp_path, concerns=("量子计算",))  # 与条目无交集
        with caplog.at_level(logging.INFO,
                             logger="agent.plugins.builtin.wake_plugin"):
            assert asyncio.run(plugin.tick(BASE)) == 1
        msg = plugin._ctx.bus.inbound[0]
        assert msg.content == CLEAN_DRAFT  # 照常生成推送
        assert msg.metadata["concern_ref"] == ""  # 无候选命中零硬造
        assert state.last_attempt()["outcome"] == "shared"
        assert any("candidate_not_selected" in r.message
                   for r in caplog.records)
        assert not any("no_concern" in r.message for r in caplog.records)

    def test_readend_none_still_expresses(self, tmp_path):
        """P0 必须③：读端未装配（无候选源）仍开口——沉默不再因「无
        心事」，判断力全归 reaction。"""
        plugin, _gov, _mail, state = _wake(tmp_path, concerns=None)
        assert asyncio.run(plugin.tick(BASE)) == 1
        assert state.last_attempt()["outcome"] == "shared"

    def test_readend_broken_fail_open_expresses(self, tmp_path):
        """读端异常 fail-open = 按无候选处理，仍进入生成路径。"""
        def _boom():
            raise RuntimeError("store closed")
        plugin, _gov, _mail, state = _wake(tmp_path)
        plugin._concern_readend = _boom
        assert asyncio.run(plugin.tick(BASE)) == 1
        assert state.last_attempt()["outcome"] == "shared"

    def test_concern_hit_pushes_draft(self, tmp_path):
        """候选命中：上下文照常提供（concern_ref 留痕）；P1 结算延迟
        ——tick 后治理未记账，delivered 回执后才记账。"""
        plugin, gov, _mail, state = _wake(tmp_path)
        assert asyncio.run(plugin.tick(BASE)) == 1
        msg = plugin._ctx.bus.inbound[0]
        assert msg.content == CLEAN_DRAFT  # 生成稿即推送正文
        assert msg.metadata["programmatic"] is True
        assert msg.metadata["job_id"].startswith("wake:mail_")
        assert msg.metadata["concern_ref"] == "interest_keyword:推荐算法"
        # P1 四键溯源：programmatic 消息携带 state_id/expression_id/
        # intent_id（无探索意图留空）/source_kind
        assert msg.metadata["expression_id"].startswith("wake:mail_")
        assert msg.metadata["source_kind"] == "wake"
        assert msg.metadata["state_id"] == ""
        assert "intent_id" not in msg.metadata
        # P1（PLAN-subjectivity-final-loop）兼容语义：v2 模板路径
        # （natural 关）不带 final_expression——保持旧 programmatic
        # 语义（AgentLoop 按任务书继续加工）
        assert "final_expression" not in msg.metadata
        assert state.last_attempt()["outcome"] == "shared"
        assert gov.last_push_at is None  # 入队≠投递：尚未记账
        # delivered 回执 → 治理记账（唯一结算点）
        asyncio.run(plugin._on_delivery_receipt(
            msg.metadata["expression_id"], "delivered"))
        assert gov.last_push_at == BASE
        row = plugin.ledger.get(msg.metadata["expression_id"])
        assert row["status"] == "delivered"


# ── 模板与生成纪律 ───────────────────────────────────────────────

class TestExpressionTemplate:
    def test_prompt_carries_concern_and_discipline(self, tmp_path):
        provider = ScriptedProvider()
        plugin, _gov, _mail, _state = _wake(tmp_path, provider=provider)
        asyncio.run(plugin.tick(BASE))
        call = provider.calls[0]
        assert call["system"] == EXPRESSION_V2_SYSTEM
        assert call["tools"] == []
        assert "推荐算法" in call["prompt"]  # 心事文本入注入
        assert "我最近一直在想" in call["prompt"]  # 心事开场骨架
        assert "这篇文章介绍了" in call["prompt"]  # 禁总结体纪律行
        assert "主动分享任务" not in call["prompt"]  # 非任务书
        assert "宁可没有关联" in call["prompt"]  # 无钩子硬纪律

    def test_prompt_with_real_recall_hook(self, tmp_path):
        provider = ScriptedProvider()
        plugin, _gov, _mail, _state = _wake(
            tmp_path, provider=provider,
            recall_readend=lambda q: "用户上周聊过被算法困住的经历")
        asyncio.run(plugin.tick(BASE))
        prompt = provider.calls[0]["prompt"]
        assert "被算法困住的经历" in prompt  # 真实 recall 才入注入
        assert "仅当真的相关才提" in prompt

    def test_hooks_optional_by_default(self, tmp_path):
        """钩子缺省合法：无 recall_readend 照常开口。"""
        plugin, _gov, _mail, state = _wake(tmp_path)
        assert asyncio.run(plugin.tick(BASE)) == 1
        assert state.last_attempt()["outcome"] == "shared"

    def test_recall_readend_broken_degrades_to_no_hook(self, tmp_path):
        def _boom():
            raise RuntimeError("x")
        provider = ScriptedProvider()
        plugin, _gov, _mail, _state = _wake(
            tmp_path, provider=provider, recall_readend=_boom)
        asyncio.run(plugin.tick(BASE))
        assert "宁可没有关联" in provider.calls[0]["prompt"]

    def test_template_constant_no_task_wording(self):
        from agent.plugins.builtin.wake_plugin import (
            _EXPRESSION_V2_TEMPLATE,
            _EXPRESSION_V2_MEMORY_NO_RECALL,
            _EXPRESSION_V2_MEMORY_WITH_RECALL,
            _EXPRESSION_V2_RETRY_LINE,
        )
        assert "主动分享任务" not in _EXPRESSION_V2_TEMPLATE
        assert "{concern}" in _EXPRESSION_V2_TEMPLATE
        assert "{title}" in _EXPRESSION_V2_TEMPLATE
        assert "宁可没有关联" in _EXPRESSION_V2_MEMORY_NO_RECALL
        assert "{recall}" in _EXPRESSION_V2_MEMORY_WITH_RECALL
        assert "我最近一直在想" in _EXPRESSION_V2_RETRY_LINE


# ── 禁总结体确定性重试 ───────────────────────────────────────────

class TestSummaryStyleRetry:
    def test_clean_draft_single_call(self, tmp_path):
        provider = ScriptedProvider([CLEAN_DRAFT])
        plugin, _gov, _mail, _state = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 1
        assert len(provider.calls) == 1  # 一次过
        msg = plugin._ctx.bus.inbound[0]
        assert msg.metadata["summary_style_retry"] is False

    def test_hit_then_clean_retry_once(self, tmp_path):
        provider = ScriptedProvider([SUMMARY_DRAFT, CLEAN_DRAFT])
        plugin, _gov, _mail, state = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 1
        assert len(provider.calls) == 2  # 确定性重试一次
        assert "上一稿不合格" in provider.calls[1]["prompt"]  # 更强约束
        msg = plugin._ctx.bus.inbound[0]
        assert msg.content == CLEAN_DRAFT
        assert msg.metadata["summary_style_retry"] is True

    def test_hit_twice_publishes_anyway_with_log(self, tmp_path, caplog):
        provider = ScriptedProvider([SUMMARY_DRAFT, SUMMARY_DRAFT])
        plugin, _gov, _mail, state = _wake(tmp_path, provider=provider)
        with caplog.at_level(logging.INFO,
                             logger="agent.plugins.builtin.wake_plugin"):
            assert asyncio.run(plugin.tick(BASE)) == 1
        assert len(provider.calls) == 2  # 恰重试一次，不无限循环
        msg = plugin._ctx.bus.inbound[0]
        assert msg.content == SUMMARY_DRAFT  # 仍命中照发
        assert msg.metadata["summary_style_retry"] is True
        assert state.last_attempt()["outcome"] == "shared"
        assert any("仍命中" in r.message for r in caplog.records)  # 留痕

    def test_title_prefix_counts_as_summary_style(self):
        """以条目标题开头判为总结体（纯函数级——集成路径选品序不定，
        模式子串路径见 test_hit_then_clean_retry_once）。"""
        assert hits_summary_style("推荐算法的新文章0说了一些东西",
                                  "推荐算法的新文章0")
        assert not hits_summary_style("先说心事，标题在后",
                                      "推荐算法的新文章0")

    def test_empty_draft_after_retry_fails_loud(self, tmp_path):
        provider = ScriptedProvider(["", ""])
        plugin, _gov, _mail, state = _wake(tmp_path, provider=provider)
        with pytest.raises(ValueError, match="生成稿为空"):
            asyncio.run(plugin.tick(BASE))
        assert state.last_attempt()["outcome"] == "failed"
        assert plugin._ctx.bus.inbound == []  # 失败零推送


# ── 纯函数与既有语义零回归抽样 ───────────────────────────────────

class TestPureFunctionsAndRegression:
    def test_hits_summary_style_table(self):
        assert hits_summary_style("", "标题")  # 空稿视为命中
        assert hits_summary_style("这篇文章讲了推荐算法", "标题")
        assert hits_summary_style("标题讲的事", "标题")  # 以标题开头
        assert not hits_summary_style(CLEAN_DRAFT, "标题")
        table_text = str(SUMMARY_STYLE_PATTERNS)
        assert "这篇文章" in table_text and "文章介绍了" in table_text

    def test_build_prompt_memory_lines(self):
        with_recall = build_expression_v2_prompt(
            concern="X", title="T", summary="S", recall="R")
        assert "R" in with_recall
        without = build_expression_v2_prompt(
            concern="X", title="T", summary="S", recall="")
        assert "宁可没有关联" in without

    def test_pool_threshold_still_gates_in_v2(self, tmp_path):
        """既有语义零回归抽样：v2 开态池阈值仍先于心事闸——低分少量
        新增不开口（三档打分/池阈值不动）。"""
        plugin, _gov, _mail, state = _wake(
            tmp_path, items=2, concerns=("推荐算法",), keywords=["量子计算"])
        assert asyncio.run(plugin.tick(BASE)) == 0  # 2×0.3 ≈0.44 < 1.0
        assert state.last_attempt()["outcome"] == "pool_insufficient"
        assert plugin._ctx.bus.inbound == []
