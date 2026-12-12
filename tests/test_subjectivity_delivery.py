"""表达投递结算套件（PLAN-subjectivity-audit-fix P1；全离线）。

必须覆盖场景落位：
- ⑦入队后状态不是 expressed（queued 生命周期，publish≠投递）；
- ⑧provider 或 channel 失败不标记 expressed、不增加推送计数；
- ⑨delivery receipt 只结算一次（幂等，重复回执抑制）；
- ⑩delivered 后才增加治理计数和 last_expressed_at；
- P1 四键透传：programmatic 消息携带 state_id/expression_id/intent_id/
  source_kind，AgentLoop 生成回复后透传到 OutboundMessage；
- 生成失败（空回复/占位/异常）→ generation_failed 回执且出站不携带
  溯源键；
- 渠道分发统一回执：bus.dispatch_outbound 按订阅方成败产生
  generated→delivered / delivery_failed；
- 探索侧同账本结算 + SHARE_TEMPLATE 显式回退带 fallback_reason。
"""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from agent.affect import AffectStore
from agent.exploration import (
    ExplorationStore,
    REFLECTION_SYSTEM,
    SHARE_DECISION_SYSTEM,
)
from agent.expression_delivery import (
    STATUS_DELIVERED,
    STATUS_GENERATED,
    ExpressionDeliveryLedger,
)
from agent.loop import AgentLoop
from agent.outbound import OutboundMessage as AgentOutboundMessage
from agent.plugins.base import PluginContext
from agent.plugins.builtin.exploration_plugin import (
    CYCLE_SHARED,
    ExplorationPlugin,
    NATURAL_EXPRESSION_SYSTEM,
)
from agent.plugins.builtin.wake_plugin import WakePlugin
from agent.proactive_governance import ProactiveGovernance
from agent.self_expression import NATURAL_EXPRESSION_SYSTEM as _NES
from agent.self_state import SelfStateStore
from agent.tools.registry import ToolRegistry
from agent.concern import ConcernStack
from agent.eventmail import EventMailStore
from agent.wake import WakeState
from bus.events import InboundMessage
from bus.queue import MessageBus

TARGET = "qqbot:c2c:owner"
BASE = time.mktime(time.strptime("2026-10-11 12:00:00",
                                 "%Y-%m-%d %H:%M:%S"))
OLD = BASE - 25 * 3600
HOUR = 3600.0

REACTION_SHARE = ("<entry_reaction>\n"
                  "noticed: yes\n"
                  "noticed_why: 看到个说法想了一下\n"
                  "stance: 我觉得这个结论下早了\n"
                  "doubt: 样本量不明\n"
                  "memory_link: none\n"
                  "related_memory_ids: \n"
                  "continue_thinking: yes\n"
                  "expression_motive: self_reaction\n"
                  "</entry_reaction>")
NATURAL_CLEAN = "刚看到一个结论下得太急了，样本都不给，先观望。"
SHARE_PLAIN = ("<exploration_share>\nshare: yes\naudience: user\n"
               "timeliness: now\nmotivation: self_reaction\n"
               "relation_strength: none\n"
               "opening_angle: 从判断本身说起\n"
               "confidence: high\n</exploration_share>")
REFLECTION = ("<exploration_reflection>\n"
              "initial_belief: 我原来以为只是脚本问题\n"
              "observed: 多数案例指向数据预处理\n"
              "trust_assessment: 中等\n"
              "belief_change: 判断改变：不只是脚本\n"
              "remaining_uncertainty: 样本仍少\n"
              "next_action: remember_fact\n"
              "result_kind: world_knowledge\n"
              "memory_candidate: 论文实验多与预处理相关\n"
              "persona_candidate: \n"
              "share_suggestion: \n"
              "</exploration_reflection>")


class FakeProvider:
    """按 system 分流：反应块 / 复盘 / 分享决策 / 自然表达稿。"""
    streams_deltas = False

    def __init__(self, reaction_blocks=(), reflections=(), shares=(),
                 drafts=()) -> None:
        self.reaction_blocks = list(reaction_blocks)
        self.reflections = list(reflections)
        self.shares = list(shares)
        self.drafts = list(drafts)
        self.calls = []

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   **kwargs):
        prompt = messages[-1]["content"]
        self.calls.append({"prompt": prompt, "system": system})
        if system == NATURAL_EXPRESSION_SYSTEM or system == _NES:
            content = self.drafts.pop(0) if self.drafts else NATURAL_CLEAN
        elif system and "复盘器" in str(system):
            content = (self.reflections.pop(0) if self.reflections else "")
        elif system and "分享决策器" in str(system):
            content = self.shares.pop(0) if self.shares else ""
        else:
            content = (self.reaction_blocks.pop(0) if self.reaction_blocks
                       else REACTION_SHARE)
        return SimpleNamespace(tool_calls=None, content=content)


class ReceiptBus:
    """回执能力总线：记录订阅的处理器，支持手动广播（dispatch_outbound
    的渠道侧语义由 MessageBus 真件测试覆盖，本垫片供插件结算单测）。"""

    def __init__(self) -> None:
        self.inbound: list = []
        self.handlers: list = []

    async def publish_inbound(self, msg) -> None:
        self.inbound.append(msg)

    def subscribe_receipt(self, callback) -> None:
        self.handlers.append(callback)

    async def emit_delivery_receipt(self, expression_id: str,
                                    status: str) -> None:
        for cb in list(self.handlers):
            await cb(str(expression_id), str(status))

    def stop(self) -> None:
        pass


def _item(title, summary="摘要"):
    return {"title": title, "url": f"https://example.com/{title}",
            "summary": summary}


def _wake(tmp_path, *, provider=None, daily_cap=0):
    mail = EventMailStore(tmp_path / "eventmail.db")
    for i in range(3):
        mail.submit_content("weekly", f"b{i}",
                            [_item(f"推荐算法的新文章{i}")], now=OLD)
    affect = AffectStore(tmp_path / "affect.db")
    states = SelfStateStore(tmp_path / "exploration.db")
    ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                              clock=lambda: BASE)
    plugin = WakePlugin(
        targets=[TARGET], governance=gov, wake_state=WakeState(
            tmp_path / "wake.db"),
        eventmail=mail, clock=lambda: BASE, daily_cap=daily_cap,
        expression_v2_enabled=True,
        concern_readend=lambda: ConcernStack(
            interests_readend=lambda: ["推荐算法"], half_life_hours=72.0),
        affect_store=affect, reaction_ttl_hours=72, affect_enabled=True,
        self_state_store=states, natural_expression_enabled=True,
        delivery_ledger=ledger,
        expression_log_path=tmp_path / "expr.jsonl")
    plugin.initialize(PluginContext(
        bus=ReceiptBus(), provider=provider or FakeProvider(),
        model="fake-model", max_tokens=512))
    return plugin, gov, affect, states, ledger


# ── 生命周期：入队≠投递 ──────────────────────────────────────────

class TestQueuedNotExpressed:
    def test_enqueue_leaves_state_unexpressed(self, tmp_path):
        """必须⑦：入队后状态不是 expressed（账本 queued，状态不动），
        治理/推送零记账（必须⑩的前半——delivered 之前什么都不发生）。"""
        provider = FakeProvider(reaction_blocks=[REACTION_SHARE],
                                drafts=[NATURAL_CLEAN])
        plugin, gov, affect, states, ledger = _wake(tmp_path,
                                                    provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 1
        msg = plugin._ctx.bus.inbound[0]
        expr_id = msg.metadata["expression_id"]
        row = ledger.get(expr_id)
        assert row["status"] == "queued"
        assert row["source"] == "wake"
        assert states.list_states()[0]["status"] == "simmering"
        assert states.list_states()[0]["last_expressed_at"] is None
        assert gov.last_push_at is None
        assert affect.list_pushes() == []

    def test_delivered_receipt_settles_everything(self, tmp_path):
        """必须⑩：delivered 回执后才 mark_expressed + 治理计数 + 推送
        落账 + 日计数（隔日上限隔断第二拍为计数证据）。"""
        provider = FakeProvider(reaction_blocks=[REACTION_SHARE],
                                drafts=[NATURAL_CLEAN])
        plugin, gov, affect, states, ledger = _wake(tmp_path, provider=provider,
                                                    daily_cap=1)
        assert asyncio.run(plugin.tick(BASE)) == 1
        expr_id = plugin._ctx.bus.inbound[0].metadata["expression_id"]
        asyncio.run(plugin._on_delivery_receipt(expr_id, STATUS_DELIVERED))
        assert ledger.get(expr_id)["status"] == "delivered"
        assert ledger.get(expr_id)["settled_at"] is not None
        state = states.list_states()[0]
        assert state["status"] == "expressed"
        assert state["last_expressed_at"] is not None
        assert gov.last_push_at == BASE
        assert len(affect.list_pushes(source="wake")) == 1
        # 第二拍：日上限已被结算计数占用（1/1）
        assert asyncio.run(plugin.tick(BASE + 10 * 60)) == 0

    def test_generated_receipt_only_advances_ledger(self, tmp_path):
        """generated 回执只推进账本生命周期，不结算表达。"""
        provider = FakeProvider(reaction_blocks=[REACTION_SHARE],
                                drafts=[NATURAL_CLEAN])
        plugin, gov, affect, states, ledger = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 1
        expr_id = plugin._ctx.bus.inbound[0].metadata["expression_id"]
        asyncio.run(plugin._on_delivery_receipt(expr_id, STATUS_GENERATED))
        assert ledger.get(expr_id)["status"] == "generated"
        assert states.list_states()[0]["status"] == "simmering"
        assert gov.last_push_at is None
        assert affect.list_pushes() == []

    def test_wake_natural_publishes_final_expression_with_path(
            self, tmp_path):
        """PLAN-subjectivity-final-loop：wake 自然表达发布即 final
        expression（final_expression=True + path=natural），路径随账
        本 metadata 与 jsonl 三面留痕。"""
        provider = FakeProvider(reaction_blocks=[REACTION_SHARE],
                                drafts=[NATURAL_CLEAN])
        plugin, gov, affect, states, ledger = _wake(tmp_path,
                                                    provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 1
        msg = plugin._ctx.bus.inbound[0]
        assert msg.metadata["final_expression"] is True
        assert msg.metadata["expression_path"] == "natural"
        expr_id = msg.metadata["expression_id"]
        assert ledger.get(expr_id)["metadata"]["expression_path"] == \
            "natural"
        assert ledger.get(expr_id)["metadata"]["fallback_reason"] == ""
        rows = [json.loads(line) for line in
                (tmp_path / "expr.jsonl").read_text(
                    encoding="utf-8").splitlines()]
        natural_rows = [r for r in rows
                        if r.get("expression_path") == "natural"]
        assert len(natural_rows) == 1

    def test_wake_quality_rejection_path_logged(self, tmp_path):
        """必须覆盖⑬（wake 侧）：质量拒绝 → jsonl expression_path=
        quality_rejected、零发布零账本（拒绝稿不产生投递账本）。"""
        provider = FakeProvider(
            reaction_blocks=[REACTION_SHARE,
                             REACTION_SHARE.replace("noticed: yes", "noticed: no").replace("expression_motive: self_reaction", "expression_motive: none"),
                             REACTION_SHARE.replace("noticed: yes", "noticed: no").replace("expression_motive: self_reaction", "expression_motive: none")],
            drafts=["我们之前提到的那个算法又出事了。",
                    "我们之前提到的那个算法又出事了。"])  # 无 ID 提共同经历（改写仍违规）
        plugin, gov, affect, states, ledger = _wake(tmp_path,
                                                    provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 0
        assert plugin._ctx.bus.inbound == []
        assert ledger.counts()["queued"] == 0
        rows = [json.loads(line) for line in
                (tmp_path / "expr.jsonl").read_text(
                    encoding="utf-8").splitlines()]
        rejected = [r for r in rows
                    if r.get("expression_path") == "quality_rejected"]
        assert len(rejected) == 1
        assert rejected[0]["fallback_reason"] == ""
        assert all(r.get("expression_path") != "natural" for r in rows)

    def test_tally_expression_paths_splits_fallback_and_compat(self):
        """P2 指标数据源：tally 分型计数——fallback_rate 只统计
        template_fallback；compat_template 不计入。"""
        from agent.self_expression import tally_expression_paths
        rows = [
            {"expression_path": "natural"},
            {"expression_path": "natural"},
            {"expression_path": "template_fallback"},
            {"expression_path": "compat_template"},
            {"expression_path": "quality_rejected"},
            {},  # 旧轮次日志无字段 → unknown
        ]
        tally = tally_expression_paths(rows)
        assert tally["natural"] == 2
        assert tally["template_fallback"] == 1
        assert tally["compat_template"] == 1
        assert tally["quality_rejected"] == 1
        assert tally["unknown"] == 1
        # template_fallback_rate 口径 = fallback /（自然模式表达数）；
        # compat 不进分子也不进分母（tally 键独立可查）


# ── 失败路径：不结算不计数 ───────────────────────────────────────

class TestFailureNoSettlement:
    def test_channel_failure_never_settles(self, tmp_path):
        """必须⑧（渠道侧）：delivery_failed 回执 → 账本留痕、状态不
        表达、治理/推送/日计数零增量。"""
        provider = FakeProvider(reaction_blocks=[REACTION_SHARE],
                                drafts=[NATURAL_CLEAN])
        plugin, gov, affect, states, ledger = _wake(tmp_path, provider=provider,
                                                    daily_cap=1)
        assert asyncio.run(plugin.tick(BASE)) == 1
        expr_id = plugin._ctx.bus.inbound[0].metadata["expression_id"]
        asyncio.run(plugin._on_delivery_receipt(
            expr_id, "delivery_failed"))
        assert ledger.get(expr_id)["status"] == "delivery_failed"
        assert states.list_states()[0]["status"] == "simmering"
        assert states.list_states()[0]["last_expressed_at"] is None
        assert gov.last_push_at is None
        assert affect.list_pushes() == []
        # 失败不占日上限（重试语义交还条目/状态面）
        assert asyncio.run(plugin.tick(BASE + 10 * 60)) == 0  # TTL 缓存
        # motive=none 缓存沉默——但上限未被失败占用（cap=1 仍空）
        assert plugin._push_counts.get("2026-10-11", 0) == 0

    def test_generation_failed_receipt_never_settles(self, tmp_path):
        """必须⑧（生成侧）：generation_failed 回执 → 不结算（AgentLoop
        侧产生该回执的接线由 LoopPassthrough 类覆盖）。"""
        provider = FakeProvider(reaction_blocks=[REACTION_SHARE],
                                drafts=[NATURAL_CLEAN])
        plugin, gov, affect, states, ledger = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 1
        expr_id = plugin._ctx.bus.inbound[0].metadata["expression_id"]
        asyncio.run(plugin._on_delivery_receipt(
            expr_id, "generation_failed"))
        assert ledger.get(expr_id)["status"] == "generation_failed"
        assert states.list_states()[0]["last_expressed_at"] is None
        assert gov.last_push_at is None


# ── 幂等结算 ─────────────────────────────────────────────────────

class TestReceiptIdempotency:
    def test_delivered_settles_once(self, tmp_path):
        """必须⑨：同一 expression_id 重复 delivered 回执只结算一次
        （治理计数/推送落账不翻倍）。"""
        provider = FakeProvider(reaction_blocks=[REACTION_SHARE],
                                drafts=[NATURAL_CLEAN])
        plugin, gov, affect, states, ledger = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 1
        expr_id = plugin._ctx.bus.inbound[0].metadata["expression_id"]
        asyncio.run(plugin._on_delivery_receipt(expr_id, STATUS_DELIVERED))
        asyncio.run(plugin._on_delivery_receipt(expr_id, STATUS_DELIVERED))
        asyncio.run(plugin._on_delivery_receipt(expr_id, STATUS_DELIVERED))
        assert len(affect.list_pushes(source="wake")) == 1
        assert plugin._push_counts.get("2026-10-11", 0) == 1
        # 终态后重复回执不再改变状态
        state = states.list_states()[0]
        assert state["status"] == "expressed"

    def test_ledger_prepare_idempotent_and_rejects_double_settle(
            self, tmp_path):
        ledger = ExpressionDeliveryLedger(tmp_path / "l.db")
        ledger.prepare("e1", source="wake", state_id="s1", now=BASE)
        ledger.prepare("e1", source="wake", state_id="s1", now=BASE)
        assert ledger.get("e1")["status"] == "queued"
        assert ledger.in_flight("wake") == 1
        assert ledger.in_flight("exploration") == 0
        assert ledger.mark_generated("e1", now=BASE) is True
        assert ledger.mark_generated("e1", now=BASE) is False  # 幂等
        assert ledger.settle_delivered("e1", now=BASE) is True
        assert ledger.settle_delivered("e1", now=BASE) is False
        assert ledger.settle_failed("e1", stage="delivery_failed",
                                    now=BASE) is False  # 终态拒绝
        with pytest.raises(ValueError):
            ledger.settle_failed("e2", stage="bogus", now=BASE)
        assert ledger.counts()["delivered"] == 1

    def test_foreign_source_ignored(self, tmp_path):
        """回执只结算自己 source 的行（wake 不动 exploration 的）。"""
        provider = FakeProvider(reaction_blocks=[REACTION_SHARE],
                                drafts=[NATURAL_CLEAN])
        plugin, _gov, _affect, _states, ledger = _wake(tmp_path,
                                                       provider=provider)
        ledger.prepare("expl:i1:1", source="exploration", state_id="s9",
                       now=BASE)
        asyncio.run(plugin._on_delivery_receipt("expl:i1:1",
                                                STATUS_DELIVERED))
        assert ledger.get("expl:i1:1")["status"] == "queued"  # 未被结算


# ── AgentLoop 透传与生成失败回执 ─────────────────────────────────

class _LoopProvider:
    streams_deltas = False

    def __init__(self, replies) -> None:
        self.replies = list(replies)
        self.boom = False

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   **kwargs):
        if self.boom:
            raise RuntimeError("provider down")
        return SimpleNamespace(tool_calls=None,
                               content=self.replies.pop(0))


class TestLoopPassthrough:
    def _msg(self, **meta):
        base = {"programmatic": True, "job_id": "wake:m1",
                "expression_id": "wake:m1:1", "state_id": "state_x",
                "source_kind": "wake"}
        base.update(meta)
        return InboundMessage(channel="cli", sender="wake", chat_id="c",
                              content="【主动分享任务】x", metadata=base)

    def test_expression_metadata_passthrough(self):
        """P1 要求 1/2：programmatic 回复透传四键到 OutboundMessage。"""
        receipts: list = []

        async def _rec(eid, status):
            receipts.append((eid, status))

        async def flow():
            bus = MessageBus()
            bus.subscribe_receipt(_rec)
            loop = AgentLoop(bus=bus, provider=_LoopProvider(["好的回复"]),
                             tools=ToolRegistry())
            out = await loop.handle_message(self._msg())
            bus.stop()
            return out

        out = asyncio.run(flow())
        assert out.metadata["expression_id"] == "wake:m1:1"
        assert out.metadata["state_id"] == "state_x"
        assert out.metadata["source_kind"] == "wake"
        assert "intent_id" not in out.metadata  # 缺省键不透传
        assert receipts == []  # 正常回合零回执（回执归渠道分发面）

    def test_empty_reply_emits_generation_failed(self):
        """必须⑧（loop 面）：空回复（占位归一化）→ generation_failed
        回执；出站不携带溯源键（不产生 delivered）。"""
        receipts: list = []

        async def _rec(eid, status):
            receipts.append((eid, status))

        async def flow():
            bus = MessageBus()
            bus.subscribe_receipt(_rec)
            loop = AgentLoop(bus=bus,
                             provider=_LoopProvider(["", "（无响应）"]),
                             tools=ToolRegistry())
            out = await loop.handle_message(self._msg())
            bus.stop()
            return out

        out = asyncio.run(flow())
        assert receipts == [("wake:m1:1", "generation_failed")]
        assert out.metadata is None  # 失败回合零溯源键

    def test_interrupted_reply_counts_as_failed_generation(self):
        receipts: list = []

        async def _rec(eid, status):
            receipts.append((eid, status))

        async def flow():
            bus = MessageBus()
            bus.subscribe_receipt(_rec)
            loop = AgentLoop(bus=bus,
                             provider=_LoopProvider(["说到一半（已中断）"]),
                             tools=ToolRegistry())
            out = await loop.handle_message(self._msg())
            bus.stop()
            return out

        out = asyncio.run(flow())
        assert receipts == [("wake:m1:1", "generation_failed")]
        assert out.metadata is None

    def test_provider_exception_emits_generation_failed(self):
        """provider 异常 → handle_message 上抛 + generation_failed 回执
        （表达不结算）。"""
        receipts: list = []

        async def _rec(eid, status):
            receipts.append((eid, status))

        async def flow():
            bus = MessageBus()
            bus.subscribe_receipt(_rec)
            provider = _LoopProvider([])
            provider.boom = True
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry())
            try:
                await loop.handle_message(self._msg())
            except RuntimeError:
                pass
            else:
                raise AssertionError("异常应上抛")
            bus.stop()

        asyncio.run(flow())
        assert receipts == [("wake:m1:1", "generation_failed")]

    def test_non_programmatic_untouched(self):
        """普通用户回合零回执零 metadata（逐位零回归）。"""
        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=_LoopProvider(["答"]),
                             tools=ToolRegistry())
            out = await loop.handle_message(InboundMessage(
                channel="cli", sender="u", chat_id="c", content="问"))
            bus.stop()
            return out

        out = asyncio.run(flow())
        assert out.metadata is None


# ── 渠道分发统一回执（真实 MessageBus） ──────────────────────────

class TestBusDispatchReceipts:
    def _outbound(self, expr_id="wake:m:1"):
        return AgentOutboundMessage(channel="qqbot", text="hi",
                                    metadata={"expression_id": expr_id})

    def test_success_produces_generated_then_delivered(self):
        receipts: list = []
        sent: list = []

        async def _rec(eid, status):
            receipts.append((eid, status))

        async def _channel(msg):
            sent.append(msg)

        async def flow():
            bus = MessageBus()
            bus.subscribe_receipt(_rec)
            bus.subscribe_outbound("qqbot", _channel)
            await bus.publish_outbound(self._outbound())
            task = asyncio.create_task(bus.dispatch_outbound())
            await asyncio.sleep(0.05)
            task.cancel()
            bus.stop()

        asyncio.run(flow())
        assert sent
        assert receipts == [("wake:m:1", STATUS_GENERATED),
                            ("wake:m:1", STATUS_DELIVERED)]

    def test_channel_failure_produces_delivery_failed(self):
        receipts: list = []

        async def _rec(eid, status):
            receipts.append((eid, status))

        async def _boom(msg):
            raise RuntimeError("send down")

        async def flow():
            bus = MessageBus()
            bus.subscribe_receipt(_rec)
            bus.subscribe_outbound("qqbot", _boom)
            await bus.publish_outbound(self._outbound())
            task = asyncio.create_task(bus.dispatch_outbound())
            await asyncio.sleep(0.05)
            task.cancel()
            bus.stop()

        asyncio.run(flow())
        assert receipts == [("wake:m:1", STATUS_GENERATED),
                            ("wake:m:1", "delivery_failed")]

    def test_no_subscriber_no_delivered_receipt(self):
        """无订阅方（消息无人接）→ 停在 generated，不声称 delivered。"""
        receipts: list = []

        async def _rec(eid, status):
            receipts.append((eid, status))

        async def flow():
            bus = MessageBus()
            bus.subscribe_receipt(_rec)
            await bus.publish_outbound(self._outbound())
            task = asyncio.create_task(bus.dispatch_outbound())
            await asyncio.sleep(0.05)
            task.cancel()
            bus.stop()

        asyncio.run(flow())
        assert receipts == [("wake:m:1", STATUS_GENERATED)]

    def test_plain_outbound_zero_receipts(self):
        """无 expression_id 的出站零回执（普通消息逐位零回归）。"""
        receipts: list = []

        async def _rec(eid, status):
            receipts.append((eid, status))

        async def flow():
            bus = MessageBus()
            bus.subscribe_receipt(_rec)
            await bus.publish_outbound(AgentOutboundMessage(
                channel="qqbot", text="hi"))
            task = asyncio.create_task(bus.dispatch_outbound())
            await asyncio.sleep(0.05)
            task.cancel()
            bus.stop()

        asyncio.run(flow())
        assert receipts == []


# ── 探索侧结算与模板回退留痕 ─────────────────────────────────────

class _FakeService:
    def execute_intent_search(self, query, limit=None):
        return {"ok": True, "entries": [], "errors": []}


def _exploration(tmp_path, provider, *, natural=True):
    store = ExplorationStore(tmp_path / "exploration.db")
    states = SelfStateStore(tmp_path / "exploration.db")
    ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                              clock=lambda: BASE)
    plugin = ExplorationPlugin(
        store=store, service=_FakeService(), governance=gov,
        clock=lambda: BASE, loop_interval_s=60, daily_cap=2,
        self_state_store=states, natural_expression_enabled=natural,
        delivery_ledger=ledger,
        expression_log_path=tmp_path / "expr.jsonl")
    plugin.initialize(PluginContext(
        bus=ReceiptBus(), provider=provider, model="fake-model",
        max_tokens=512))
    return plugin, store, states, ledger, gov


def _reviewing_intent(store):
    created = store.create_intent(
        track="relationship", origin="conversation", question="论文实验",
        why_now="反复提到",
        proposal={"track": "relationship", "worth_telling": "yes",
                  "initial_belief": "脚本问题", "stop_condition": "两证"},
        related_memory_ids=[], now=BASE)
    intent_id = created["intent_id"]
    store.set_intent_status(intent_id, "approved", now=BASE)
    store.claim_next_intent(now=BASE)
    for i in range(2):
        store.record_evidence(intent_id, source_id="feeds:zhihu_search",
                              title=f"文章{i}", url=f"https://e/{i}",
                              excerpt="摘录", source_kind="external",
                              now=BASE)
    store.set_intent_status(intent_id, "reviewing", now=BASE)
    return intent_id


class TestExplorationDelivery:
    def test_natural_share_defers_settlement_to_receipt(self, tmp_path):
        """探索自然表达：入队（queued）零结算；delivered 回执 →
        expressed + 治理记账。"""
        provider = FakeProvider(reflections=[REFLECTION],
                                shares=[SHARE_PLAIN])
        plugin, store, states, ledger, gov = _exploration(tmp_path, provider)
        intent_id = _reviewing_intent(store)
        assert asyncio.run(plugin.review_cycle(BASE)) == CYCLE_SHARED
        msg = plugin._ctx.bus.inbound[0]
        expr_id = msg.metadata["expression_id"]
        assert expr_id.startswith("expl:")
        assert msg.metadata["source_kind"] == "exploration"
        assert msg.metadata["intent_id"] == intent_id
        assert ledger.get(expr_id)["status"] == "queued"
        assert gov.last_push_at is None
        asyncio.run(plugin._on_delivery_receipt(expr_id, STATUS_DELIVERED))
        assert ledger.get(expr_id)["status"] == "delivered"
        assert gov.last_push_at == BASE

    def test_template_fallback_records_reason(self, tmp_path):
        """SHARE_TEMPLATE 只作显式回退（PLAN-subjectivity-final-loop
        P2 四路径分型）：生成异常 → template_fallback（不再与兼容模
        板共用 template）+ final expression 直投 + 账本入队 + 路径随
        账本 metadata 留痕。"""
        class BoomNatural(FakeProvider):
            async def chat(self, **kwargs):
                if kwargs.get("system") == NATURAL_EXPRESSION_SYSTEM:
                    raise RuntimeError("generator down")
                return await super().chat(**kwargs)

        provider = BoomNatural(reflections=[REFLECTION],
                               shares=[SHARE_PLAIN])
        plugin, store, states, ledger, gov = _exploration(tmp_path, provider)
        _reviewing_intent(store)
        assert asyncio.run(plugin.review_cycle(BASE)) == CYCLE_SHARED
        msg = plugin._ctx.bus.inbound[0]
        assert "我刚才在继续想" in msg.content
        assert msg.metadata["expression_path"] == "template_fallback"
        assert msg.metadata["fallback_reason"] == "natural_generation_error"
        assert msg.metadata["final_expression"] is True
        expr_id = msg.metadata["expression_id"]
        row = ledger.get(expr_id)
        assert row["status"] == "queued"  # 回退也入队
        assert row["metadata"]["expression_path"] == "template_fallback"
        assert row["metadata"]["fallback_reason"] == \
            "natural_generation_error"
        rows = [json.loads(line) for line in
                (tmp_path / "expr.jsonl").read_text(
                    encoding="utf-8").splitlines()]
        fallback_rows = [r for r in rows if r.get("fallback")]
        assert len(fallback_rows) == 1
        assert fallback_rows[0]["expression_path"] == "template_fallback"
        assert fallback_rows[0]["fallback_reason"] == \
            "natural_generation_error"

    def test_compat_template_path_writes_no_ledger(self, tmp_path):
        """兼容模式（natural 关）：旧模板即时结算、不写投递账本；P2
        分型：expression_path=compat_template（不再叫 template）、不
        带 final_expression（旧 programmatic 语义逐位同旧）。"""
        provider = FakeProvider(reflections=[REFLECTION],
                                shares=[SHARE_PLAIN])
        plugin, store, states, ledger, gov = _exploration(tmp_path, provider,
                                                          natural=False)
        _reviewing_intent(store)
        assert asyncio.run(plugin.review_cycle(BASE)) == CYCLE_SHARED
        msg = plugin._ctx.bus.inbound[0]
        assert msg.metadata["expression_path"] == "compat_template"
        assert msg.metadata.get("fallback_reason", "") == ""
        assert "final_expression" not in msg.metadata
        assert gov.last_push_at == BASE  # 旧即时结算语义同旧
        assert ledger.counts() == {s: 0 for s in (
            "queued", "generated", "delivered", "generation_failed",
            "delivery_failed")}  # 账本零写入

    def test_natural_share_path_distinct_from_fallback_and_compat(
            self, tmp_path):
        """必须覆盖⑬（探索侧）：natural 成功路径三面留痕分型——入站
        metadata=natural+final_expression、账本 metadata=natural、
        jsonl expression_path=natural。"""
        provider = FakeProvider(reflections=[REFLECTION],
                                shares=[SHARE_PLAIN])
        plugin, store, states, ledger, gov = _exploration(tmp_path, provider)
        _reviewing_intent(store)
        assert asyncio.run(plugin.review_cycle(BASE)) == CYCLE_SHARED
        msg = plugin._ctx.bus.inbound[0]
        assert msg.metadata["expression_path"] == "natural"
        assert msg.metadata["fallback_reason"] == ""
        assert msg.metadata["final_expression"] is True
        expr_id = msg.metadata["expression_id"]
        assert ledger.get(expr_id)["metadata"]["expression_path"] == \
            "natural"
        rows = [json.loads(line) for line in
                (tmp_path / "expr.jsonl").read_text(
                    encoding="utf-8").splitlines()]
        natural_rows = [r for r in rows
                        if r.get("expression_path") == "natural"]
        assert len(natural_rows) == 1
        assert natural_rows[0]["fallback_reason"] == ""
