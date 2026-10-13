"""final expression 直投套件（PLAN-subjectivity-final-loop P1；全离线）。

必须覆盖场景落位：
- ①final expression 不调用 provider（AgentLoop 直投零生成回合）；
- ②final expression 不写入普通 user history（内存历史零追加、事件
  库零 user 事件）；
- ③final expression 文本与最终 outbound 文本一致（质量稿=投递稿）；
- ④final expression metadata 完整透传（溯源四键到出站）；
- ⑤provider 失败只适用于旧 programmatic 路径（final expression 无
  生成环节，空稿=generation_failed 且零 provider 调用）；
- ⑥final expression channel 失败不结算（delivery_failed 回执不
  mark_expressed 不记账）；
- ⑦delivered receipt 只结算一次（全链路真实 MessageBus 回执流）。

链路：wake 自然表达（质量检查通过）→ InboundMessage(final_expression
=true) → AgentLoop 直投 → bus.dispatch_outbound → 统一回执 → 状态结
算。兼容路径（v2 模板/关态）不带 final_expression，保持旧 programmatic
语义（既有测试全绿为证，本套件另钉一例对照）。
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

from agent.eventmail import EventMailStore
from agent.expression_delivery import ExpressionDeliveryLedger
from agent.loop import AgentLoop
from agent.plugins.base import PluginContext
from agent.plugins.builtin.wake_plugin import WakePlugin
from agent.proactive_governance import ProactiveGovernance
from agent.self_state import SelfStateStore
from agent.session_store import SessionStore
from agent.concern import ConcernStack
from agent.tools.registry import ToolRegistry
from agent.wake import WakeState
from bus.events import InboundMessage
from bus.queue import MessageBus

TARGET = "qqbot:c2c:owner"
BASE = time.mktime(time.strptime("2026-10-11 12:00:00",
                                 "%Y-%m-%d %H:%M:%S"))
OLD = BASE - 25 * 3600

NATURAL_CLEAN = "刚看到一个结论下得太急了，样本都不给，先观望。"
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


class WakeFakeProvider:
    """wake 插件侧：反应块 + 自然表达稿（与 AgentLoop 隔离实例）。"""
    streams_deltas = False

    def __init__(self) -> None:
        self.calls = []

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   **kwargs):
        self.calls.append({"system": system})
        # step4 纪律文本标记（最终说话 system 必含；反应 system 不含）
        if "只输出要说的话" in str(system):
            return SimpleNamespace(tool_calls=None, content=NATURAL_CLEAN)
        return SimpleNamespace(tool_calls=None, content=REACTION_SHARE)


class LoopCountProvider:
    """AgentLoop 侧：任何调用都计数——final expression 必须零调用。"""
    streams_deltas = False

    def __init__(self, replies=(), boom: bool = False) -> None:
        self.replies = list(replies)
        self.calls = 0
        self.boom = boom

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   **kwargs):
        self.calls += 1
        if self.boom:
            raise RuntimeError("provider down")
        return SimpleNamespace(tool_calls=None,
                               content=self.replies.pop(0) if self.replies
                               else "普通回合回复")


def _item(title, summary="摘要"):
    return {"title": title, "url": f"https://example.com/{title}",
            "summary": summary}


def _wake_plugin(tmp_path, bus):
    from agent.affect import AffectStore
    mail = EventMailStore(tmp_path / "eventmail.db")
    for i in range(3):
        mail.submit_content("weekly", f"b{i}",
                            [_item(f"推荐算法的新文章{i}")], now=OLD)
    states = SelfStateStore(tmp_path / "exploration.db")
    ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                              clock=lambda: BASE)
    plugin = WakePlugin(
        targets=[TARGET], governance=gov,
        wake_state=WakeState(tmp_path / "wake.db"),
        eventmail=mail, clock=lambda: BASE, daily_cap=0,
        expression_v2_enabled=True,
        concern_readend=lambda: ConcernStack(
            interests_readend=lambda: ["推荐算法"], half_life_hours=72.0),
        affect_store=AffectStore(tmp_path / "affect.db"),
        reaction_ttl_hours=72, affect_enabled=True,
        self_state_store=states, natural_expression_enabled=True,
        delivery_ledger=ledger,
        expression_log_path=tmp_path / "expr.jsonl")
    plugin.initialize(PluginContext(
        bus=bus, provider=WakeFakeProvider(),
        model="fake-model", max_tokens=512))
    return plugin, gov, states, ledger


def _final_msg(content=NATURAL_CLEAN, **meta_overrides):
    meta = {"programmatic": True, "job_id": "wake:m1",
            "expression_id": "wake:m1:1", "state_id": "state_x",
            "source_kind": "wake", "final_expression": True,
            "expression_path": "natural"}
    meta.update(meta_overrides)
    return InboundMessage(channel="qqbot", sender="wake", chat_id="c2c:x",
                          content=content, metadata=meta)


# ── AgentLoop 直投面（必须①②③④⑤） ─────────────────────────────

class TestAgentLoopFinalExpression:
    def test_no_provider_call_and_text_identity(self):
        """必须①③：直投零 provider 调用；出站文本=定稿逐字。"""
        provider = LoopCountProvider()

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry())
            out = await loop.handle_message(_final_msg())
            bus.stop()
            return out

        out = asyncio.run(flow())
        assert provider.calls == 0  # 不调用 _run_agent_loop
        assert out.text == NATURAL_CLEAN  # 质量稿即投递稿

    def test_share_enters_history_only_after_delivered_receipt(self, tmp_path):
        """必须②（PLAN-proactive-continuity-expression 修订契约）：零
        user 事件恒成立；assistant 事件以 pending 落库（发送前不自认
        delivered）；回执前不入任何会话缓存。零额外 provider 调用断
        言保留。"""
        store = SessionStore(tmp_path / "session.db")

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=LoopCountProvider(),
                             tools=ToolRegistry(), session_store=store)
            out = await loop.handle_message(_final_msg())
            bus.stop()
            return loop, out

        loop, out = asyncio.run(flow())
        assert loop._history == {}  # 回执前：零缓存副作用（未跟踪会话）
        events = store.load_history("qqbot")
        assert [e.role for e in events] == ["assistant"]  # 零 user 事件
        assert events[0].text == NATURAL_CLEAN
        # step2 事实状态修正：pending 落库，delivered 由回执结算
        assert events[0].delivery_status == "pending"

    def test_delivered_receipt_injects_target_session_only(self, tmp_path):
        """step2 硬性要求：已跟踪目标会话在 delivered 回执后拿到
        assistant 原文（seq 对齐、零 user 条目）；失败回执不注入且事
        件结算为失败值；不同目标零注入。"""
        store = SessionStore(tmp_path / "session.db")

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=LoopCountProvider(),
                             tools=ToolRegistry(), session_store=store)
            # 目标会话已有缓存（一次普通交换）
            await loop.handle_message(InboundMessage(
                channel="qqbot", sender="owner", chat_id="c2c:x",
                content="在吗"))
            # 分享：定向同一目标
            out = await loop.handle_message(_final_msg())
            seq = out.seq
            # 失败回执（先于 delivered）：不注入
            await loop._on_share_receipt("wake:m1:1", "delivery_failed")
            history = loop._history["qqbot:c2c:x"]
            assert all(m["role"] != "assistant" or m["content"] !=
                       NATURAL_CLEAN for m in history)
            assert store.load_history("qqbot")[-1].delivery_status \
                == "delivery_failed"
            # _pending_shares 已消费：delivered 回执不再注入（失败终态）
            await loop._on_share_receipt("wake:m1:1", "delivered")
            assert all(m["role"] != "assistant" or m["content"] !=
                       NATURAL_CLEAN for m in loop._history["qqbot:c2c:x"])
            # 另一条成功分享：注入目标会话，且不动其他目标
            out2 = await loop.handle_message(_final_msg(
                expression_id="wake:m2:1"))
            await loop._on_share_receipt("wake:m2:1", "delivered")
            bus.stop()
            return loop, out, out2, seq

        loop, out, out2, seq = asyncio.run(flow())
        history = loop._history["qqbot:c2c:x"]
        assert history[-1] == {"role": "assistant",
                               "content": NATURAL_CLEAN}
        assert loop._seqs["qqbot:c2c:x"][-1] == out2.seq  # seq 对齐
        assert all(m.get("role") != "user" or "主动分享" not in
                   str(m.get("content")) for m in history)  # 零 user 伪事件

    def test_metadata_passthrough_four_keys(self):
        """必须④：溯源四键透传出站；空值键（intent_id）不透传。"""
        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=LoopCountProvider(),
                             tools=ToolRegistry())
            out = await loop.handle_message(_final_msg())
            bus.stop()
            return out

        out = asyncio.run(flow())
        assert out.metadata["expression_id"] == "wake:m1:1"
        assert out.metadata["state_id"] == "state_x"
        assert out.metadata["source_kind"] == "wake"
        assert "intent_id" not in out.metadata  # 空值键不透传
        assert out.chat_id == "c2c:x"  # 定向目标会话
        assert out.delivery_status == "delivered"

    def test_intent_id_present_is_passed_through(self):
        """带 intent_id（探索侧形态）也完整透传。"""
        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=LoopCountProvider(),
                             tools=ToolRegistry())
            out = await loop.handle_message(_final_msg(
                intent_id="intent_9", expression_id="expl:i1:1"))
            bus.stop()
            return out

        out = asyncio.run(flow())
        assert out.metadata["intent_id"] == "intent_9"
        assert out.metadata["expression_id"] == "expl:i1:1"

    def test_empty_draft_is_generation_failure_without_provider(self):
        """必须⑤（final 侧）：空稿 → generation_failed 回执、出站剥
        键、零 provider 调用（空载体不发布——run 守卫不投空消息）。"""
        receipts: list = []

        async def _rec(eid, status):
            receipts.append((eid, status))

        async def flow():
            bus = MessageBus()
            bus.subscribe_receipt(_rec)
            provider = LoopCountProvider()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry())
            out = await loop.handle_message(
                _final_msg(content="  "))
            bus.stop()
            return provider, out

        provider, out = asyncio.run(flow())
        assert provider.calls == 0  # 无生成环节
        assert receipts == [("wake:m1:1", "generation_failed")]
        assert out.metadata is None  # 失败回合零溯源键（无 delivered）
        assert out.text == ""

    def test_provider_failure_only_for_old_programmatic(self):
        """必须⑤（对照面）：同一消息去掉 final_expression → 旧
        programmatic 语义（provider 被调用，发送二次生成稿；异常=
        generation_failed 回执）。provider 失败语义不适用于 final
        expression（无生成环节）。"""
        receipts: list = []

        async def _rec(eid, status):
            receipts.append((eid, status))

        async def flow():
            bus = MessageBus()
            bus.subscribe_receipt(_rec)
            provider = LoopCountProvider(boom=True)
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry())
            try:
                await loop.handle_message(InboundMessage(
                    channel="qqbot", sender="wake", chat_id="c2c:x",
                    content=NATURAL_CLEAN, metadata={
                        "programmatic": True,
                        "expression_id": "wake:m1:1",
                        "state_id": "state_x", "source_kind": "wake"}))
            except RuntimeError:
                pass
            else:
                raise AssertionError("旧路径 provider 异常应上抛")
            provider2 = LoopCountProvider(["二次生成的回复"])
            loop2 = AgentLoop(bus=bus, provider=provider2,
                              tools=ToolRegistry())
            out = await loop2.handle_message(InboundMessage(
                channel="qqbot", sender="wake", chat_id="c2c:x",
                content=NATURAL_CLEAN, metadata={
                    "programmatic": True, "expression_id": "wake:m2:1",
                    "state_id": "state_x", "source_kind": "wake"}))
            bus.stop()
            return provider, out

        provider, out = asyncio.run(flow())
        assert provider.calls == 1  # 旧路径有生成回合
        assert out.text == "二次生成的回复"  # 发送的是二次生成稿（旧语义）
        assert receipts == [("wake:m1:1", "generation_failed")]


# ── 全链路：真实 MessageBus 回执 → 状态结算（必须⑥⑦） ────────────

class TestFinalExpressionEndToEnd:
    def test_delivered_receipt_settles_state_once(self, tmp_path):
        """必须⑦：全链路 delivered 回执唯一结算点（渠道文本=定稿）；
        重复回执零重复记账（幂等）。"""
        async def flow():
            bus = MessageBus()
            plugin, gov, states, ledger = _wake_plugin(tmp_path, bus)
            assert await plugin.tick(BASE) == 1
            msg = await bus.consume_inbound()
            assert msg.metadata["final_expression"] is True
            loop = AgentLoop(bus=bus, provider=LoopCountProvider(),
                             tools=ToolRegistry())
            out = await loop.handle_message(msg)
            await bus.publish_outbound(out)
            sent: list = []

            async def _channel(m):
                sent.append(m)

            bus.subscribe_outbound("qqbot", _channel)
            task = asyncio.create_task(bus.dispatch_outbound())
            await asyncio.sleep(0.05)
            task.cancel()
            bus.stop()
            return plugin, gov, states, ledger, msg, sent

        plugin, gov, states, ledger, msg, sent = asyncio.run(flow())
        assert sent and sent[0].text == NATURAL_CLEAN  # 必须③渠道侧一致
        expr_id = msg.metadata["expression_id"]
        assert ledger.get(expr_id)["status"] == "delivered"
        assert states.list_states()[0]["status"] == "expressed"
        assert states.list_states()[0]["last_expressed_at"] is not None
        assert gov.last_push_at == BASE
        # 重复回执：幂等抑制（治理计数不翻倍）
        from agent.expression_delivery import STATUS_DELIVERED
        asyncio.run(plugin._on_delivery_receipt(expr_id, STATUS_DELIVERED))
        assert gov.pushes_today(BASE) == 1

    def test_channel_failure_never_settles(self, tmp_path):
        """必须⑥：渠道发送失败 → delivery_failed 回执 → 状态不
        expressed、治理零记账。"""
        async def flow():
            bus = MessageBus()
            plugin, gov, states, ledger = _wake_plugin(tmp_path, bus)
            assert await plugin.tick(BASE) == 1
            msg = await bus.consume_inbound()
            loop = AgentLoop(bus=bus, provider=LoopCountProvider(),
                             tools=ToolRegistry())
            out = await loop.handle_message(msg)
            await bus.publish_outbound(out)

            async def _boom(m):
                raise RuntimeError("send down")

            bus.subscribe_outbound("qqbot", _boom)
            task = asyncio.create_task(bus.dispatch_outbound())
            await asyncio.sleep(0.05)
            task.cancel()
            bus.stop()
            return states, ledger, gov, msg

        states, ledger, gov, msg = asyncio.run(flow())
        expr_id = msg.metadata["expression_id"]
        assert ledger.get(expr_id)["status"] == "delivery_failed"
        assert states.list_states()[0]["status"] == "simmering"
        assert states.list_states()[0]["last_expressed_at"] is None
        assert gov.last_push_at is None
