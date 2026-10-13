"""主动分享连续性与表达套件（PLAN-proactive-continuity-expression
step5 验收；全离线，FakeProvider）。

计划「必要场景」落位：
- 场景1：已有缓存会话 → 分享发送成功 → 「什么意思」→ provider 输入
  含该 assistant 原文（回执注入 + 回合起点对账双路径）；
- 场景2：粘贴原文问「这不是你发的吗」→ 输入含发送原文 + 分享背景
  块（prompt 面）——确认发送记录的机制基础；
- 场景3：先讨论虎鲸、后分享招聘 → 「为啥不敢信」→ 输入含招聘消息
  且顺序正确（不串话题）；
- 场景4：无摘要只有标题 → 表达 prompt 含最少背景且不虚构正文
  （prompt 级断言在 test_self_expression.py，本文件钉 wake 全链）；
- 场景5：失败投递/无订阅者/重复回执/重复同步/不同目标/LRU 驱逐恢
  复/进程重启/压缩 checkpoint 恢复后历史均正确；
- 场景6：wake/exploration 两路一致（正文不二次生成、零 user 伪事
  件、seq 对齐、分享记录落账）、delivered 才结算（既有套件已钉，本
  文件补 exploration 侧人格读端与记录落账）；
- 场景7：生产开关组合实际调用 ConcernStack 读端，NameError 不再被
  fail-open 隐藏（build_agent 真装配）。
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import main as main_module
from agent.compaction import (
    CompactionCheckpoint,
    CompactionConfig,
    CompactionManager,
    CompactionStore,
)
from agent.expression_delivery import ExpressionDeliveryLedger
from agent.loop import AgentLoop
from agent.prompting import PromptAssembler, recent_shares_block
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus
from conftest import ensure_event_loop

TARGET = "qqbot:c2c:owner"
CHANNEL = "qqbot"
CHAT = "c2c:owner"

WHALE_MSG = "刚才聊到虎鲸妈妈托着夭折幼崽游了十七天，你怎么看？"
WHALE_REPLY = "我不太想急着管那叫哀悼，先看看还有没有别的解释。"
ORCA_SHARE = ("刚又刷到那条虎鲸新闻。我不太想急着管那叫哀悼，"
              "十七天的坚持更像是不肯撒手。")
RECRUIT_SHARE = "看到组里挂出的招聘数字了，投递量挺大，但我先观望，不太敢信。"
OTHER_TURN_MARK = "我错过了什么？"  # other 会话回合的标记消息


class CapturingProvider:
    """记录每次 provider 输入的完整 messages 与 system。"""
    streams_deltas = False

    def __init__(self, replies=()) -> None:
        self.replies = list(replies)
        self.turns: list = []

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   **kwargs):
        self.turns.append({"messages": [dict(m) for m in messages],
                           "system": system})
        return SimpleNamespace(
            tool_calls=None,
            content=self.replies.pop(0) if self.replies else "好的。")


def _user_msg(content: str) -> InboundMessage:
    return InboundMessage(channel=CHANNEL, sender="owner", chat_id=CHAT,
                          content=content)


def _share_msg(content: str, expr_id: str) -> InboundMessage:
    return InboundMessage(channel=CHANNEL, sender="wake", chat_id=CHAT,
                          content=content, metadata={
                              "programmatic": True,
                              "expression_id": expr_id,
                              "source_kind": "wake",
                              "final_expression": True,
                          })


async def _dispatch_delivered(bus: MessageBus, out, fail: bool = False) -> None:
    """真实回执流：出站入队 → 渠道订阅方（成功/失败）→ bus 产生
    delivered/delivery_failed 终态回执 → AgentLoop 结算。等待终态回
    执到达（generated → delivered 有先后，只看队列空会提前取消）。
    fail 只作用于本次分发（订阅者保留但转为直通——bus 订阅列表无法
    注销，一次性失败语义避免残留失败订阅污染后续分发）。"""
    terminal: list = []
    state = {"fail": bool(fail)}

    async def _receipt(eid, status):
        if eid == (out.metadata or {}).get("expression_id") and status in (
                "delivered", "delivery_failed"):
            terminal.append(status)

    async def _channel(m):
        if state["fail"]:
            raise RuntimeError("send down")

    subscribe = getattr(bus, "subscribe_receipt", None)
    if callable(subscribe):
        subscribe(_receipt)
    bus.subscribe_outbound(CHANNEL, _channel)
    await bus.publish_outbound(out)
    task = asyncio.create_task(bus.dispatch_outbound())
    for _ in range(300):
        await asyncio.sleep(0.01)
        if terminal:
            break
    task.cancel()
    state["fail"] = False
    await asyncio.sleep(0.01)
    assert terminal, "分发循环未产生终态回执"


# ── 场景1/2/3：连续追问的输入面 ───────────────────────────────────

class TestContinuityScenarios:
    def _loop(self, store, provider):
        bus = MessageBus()
        return AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         session_store=store), bus

    def test_scenario1_followup_question_sees_share(self, tmp_path):
        """场景1：已缓存会话 → 分享成功 → 「什么意思」→ provider 输
        入含分享原文（回执注入路径）。"""
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["嗯，在。"])

        async def flow():
            loop, bus = self._loop(store, provider)
            await loop.handle_message(_user_msg("在吗"))  # 建缓存
            out = await loop.handle_message(_share_msg(ORCA_SHARE,
                                                       "wake:orca:1"))
            await _dispatch_delivered(bus, out)
            await loop.handle_message(_user_msg("什么意思？"))
            bus.stop()

        asyncio.run(flow())
        ask = provider.turns[-1]["messages"]
        roles = [m["role"] for m in ask]
        assert roles.count("user") == 2  # 零伪造 user 事件
        assert ask[-1]["content"] == "什么意思？"
        share = [m for m in ask if m["role"] == "assistant"
                 and ORCA_SHARE in str(m["content"])]
        assert share, "provider 输入必须含分享原文"
        # 顺序：分享在追问之前
        assert ask.index(share[0]) < len(ask) - 1

    def test_scenario1_reconcile_covers_lost_receipt(self, tmp_path):
        """场景1（对账路径）：回执丢失（进程在结算前重启形态）——事
        件库已结算 delivered 的分享由对账补入（目标关联在落库时已持久
        ，不依赖回执存活），并自愈账本投递时间。"""
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["嗯。"])
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             expression_ledger=ledger)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(ORCA_SHARE,
                                                       "wake:orca:2"))
            # 回执永不到达：直接把事件结算为 delivered（模拟回执前的崩
            # 溃 + 运维核对后的状态修正）；下一回合对账补入
            store.mark_delivery_status(CHANNEL, out.seq, "delivered")
            await loop.handle_message(_user_msg("你刚说啥？"))
            bus.stop()
            return out

        out = asyncio.run(flow())
        ask = provider.turns[-1]["messages"]
        assert any(m["role"] == "assistant" and ORCA_SHARE in str(m["content"])
                   for m in ask), "游标对账必须补入已投递分享"
        # 自愈：账本投递时间由对账补齐（事件与账本状态收敛）
        row = ledger.get_share("wake:orca:2")
        assert row is not None and row["delivered_at"] is not None

    def test_scenario2_quote_attribution(self, tmp_path):
        """场景2：用户粘贴原文问「这不是你发的吗」→ 输入含原文与分
        享背景块（机制面：模型具备确认发送记录的全部材料）。"""
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["嗯。", "是我发的。"])
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")
        ledger.record_share_context(
            "wake:orca:3", source="wake", channel=CHANNEL, chat_id=CHAT,
            content=ORCA_SHARE, source_ref="mail_orca",
            title="虎鲸妈妈托着夭折幼崽游了 17 天")

        prompts = PromptAssembler()
        prompts.add(recent_shares_block())

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             prompts=prompts, expression_ledger=ledger)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(ORCA_SHARE,
                                                       "wake:orca:3"))
            await _dispatch_delivered(bus, out)
            await loop.handle_message(_user_msg(
                f"「{ORCA_SHARE}」这不是你发给我的话吗"))
            bus.stop()

        asyncio.run(flow())
        ask = provider.turns[-1]
        texts = [str(m.get("content")) for m in ask["messages"]]
        assert any(ORCA_SHARE in t for t in texts)  # 原文在史
        assert "你最近主动分享给对方的记录" in str(ask["system"])
        assert "虎鲸妈妈托着夭折幼崽游了 17 天" in str(ask["system"])

    def test_scenario3_topic_switch_stays_on_latest(self, tmp_path):
        """场景3：先讨论虎鲸 → 分享招聘 → 「为啥不敢信」→ 输入含招
        聘分享且位于虎鲸讨论之后（话题接最新分享，不回头解释作者归
        属）。"""
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider([WHALE_REPLY, "嗯。"])

        async def flow():
            loop, bus = self._loop(store, provider)
            await loop.handle_message(_user_msg(WHALE_MSG))
            out = await loop.handle_message(_share_msg(RECRUIT_SHARE,
                                                       "wake:job:1"))
            await _dispatch_delivered(bus, out)
            await loop.handle_message(_user_msg("为啥不敢信？"))
            bus.stop()

        asyncio.run(flow())
        ask = provider.turns[-1]["messages"]
        assert any(m["role"] == "assistant" and RECRUIT_SHARE in str(
            m["content"]) for m in ask), "输入必须含招聘分享"
        whale_idx = next(i for i, m in enumerate(ask)
                         if WHALE_MSG in str(m.get("content")))
        recruit_idx = next(i for i, m in enumerate(ask)
                           if m["role"] == "assistant"
                           and RECRUIT_SHARE in str(m["content"]))
        assert whale_idx < recruit_idx  # 时间顺序：虎鲸在前、招聘在后


# ── 场景5：失败/重复/隔离/恢复 ────────────────────────────────────

class TestFailureAndRecovery:
    def _loop(self, store, provider, **kwargs):
        bus = MessageBus()
        return AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         session_store=store, **kwargs), bus

    def test_delivery_failed_never_enters_history_or_restore(
            self, tmp_path):
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["嗯。"])

        async def flow():
            loop, bus = self._loop(store, provider)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(ORCA_SHARE,
                                                       "wake:fail:1"))
            await _dispatch_delivered(bus, out, fail=True)
            await loop.handle_message(_user_msg("你刚说啥？"))
            bus.stop()
            return out

        out = asyncio.run(flow())
        ask = provider.turns[-1]["messages"]
        assert not any(ORCA_SHARE in str(m.get("content"))
                       for m in ask), "失败投递不得进入 provider 输入"
        events = store.load_history(CHANNEL)
        failed = [e for e in events if e.seq == out.seq]
        assert failed and failed[0].delivery_status == "delivery_failed"

        # 重启恢复（新 loop 读同一事件库）：失败分享仍不入史
        async def flow2():
            store2 = SessionStore(tmp_path / "session.db")
            bus2 = MessageBus()
            loop2 = AgentLoop(bus=bus2, provider=CapturingProvider(),
                              tools=ToolRegistry(), session_store=store2)
            history, seqs = loop2._restore_history(
                CHANNEL, session_key="qqbot:c2c:owner")
            bus2.stop()
            return history

        history = asyncio.run(flow2())
        assert not any(ORCA_SHARE in str(m.get("content"))
                       for m in history)

    def test_generated_without_subscribers_not_injected(self, tmp_path):
        """无订阅方：bus 只产生 generated 回执——不注入、事件不冒充
        delivered。"""
        store = SessionStore(tmp_path / "session.db")

        async def flow():
            bus = MessageBus()
            loop, _ = self._loop(store, CapturingProvider(["嗯。"]))
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(ORCA_SHARE,
                                                       "wake:nosub:1"))
            await bus.publish_outbound(out)
            task = asyncio.create_task(bus.dispatch_outbound())
            for _ in range(200):
                await asyncio.sleep(0.01)
                if bus.outbound_size == 0:
                    break
            task.cancel()
            bus.stop()
            return loop, out

        loop, out = asyncio.run(flow())
        history = loop._history["qqbot:c2c:owner"]
        assert not any(ORCA_SHARE in str(m.get("content"))
                       for m in history)
        row = [e for e in store.load_history(CHANNEL) if e.seq == out.seq]
        # 无订阅方只有 generated 回执：事件停在 pending，不冒充 delivered
        assert row and row[0].delivery_status == "pending"

    def test_duplicate_receipt_and_reconcile_no_double_append(
            self, tmp_path):
        store = SessionStore(tmp_path / "session.db")

        async def flow():
            loop, bus = self._loop(store, CapturingProvider(["嗯。"]))
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(ORCA_SHARE,
                                                       "wake:dup:1"))
            await _dispatch_delivered(bus, out)
            # 重复回执 + 重复对账：零重复追加
            await loop._on_share_receipt("wake:dup:1", "delivered")
            loop._reconcile_delivered_shares(_user_msg("还在？"))
            history = loop._history["qqbot:c2c:owner"]
            seqs = list(loop._seqs["qqbot:c2c:owner"])
            bus.stop()
            return history, seqs, out

        history, seqs, out = asyncio.run(flow())
        hits = [m for m in history if m["role"] == "assistant"
                and ORCA_SHARE in str(m["content"])]
        assert len(hits) == 1
        seq_hits = [s for s in seqs if s == out.seq]
        assert len(seq_hits) == 1  # seq 对齐不重复

    def test_different_target_isolated(self, tmp_path):
        """REVIEW P1（替换原空断言）：双目标真实交错——给 other 的成功
        分享在 owner 的下一次提问、恢复重建、表达对话读端三处都不可
        见；other 自己的会话可见（正向对照）。"""
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["嗯。", "在的。", "在的。"])
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             expression_ledger=ledger)
            # owner 建缓存 → 给 other 成功分享
            await loop.handle_message(_user_msg("在吗"))
            other_share = InboundMessage(
                channel=CHANNEL, sender="wake", chat_id="c2c:other",
                content=ORCA_SHARE, metadata={
                    "programmatic": True, "expression_id": "wake:iso:1",
                    "source_kind": "wake", "final_expression": True})
            out = await loop.handle_message(other_share)
            await _dispatch_delivered(bus, out)
            # owner 再发普通消息：provider 输入不得出现他方分享
            await loop.handle_message(_user_msg("说点别的"))
            # 驱逐 owner 会话 → 恢复重建（恢复输入面同断言）
            loop._history.pop("qqbot:c2c:owner")
            loop._seqs.pop("qqbot:c2c:owner")
            await loop.handle_message(_user_msg("还在吗"))
            # other 自己问一句：正向对照（他方目标自己可见）
            await loop.handle_message(InboundMessage(
                channel=CHANNEL, sender="other", chat_id="c2c:other",
                content="我错过了什么？"))
            bus.stop()
            # 表达对话读端：owner 视角不串他方分享
            return loop

        loop = asyncio.run(flow())
        # 下一次 provider 输入（恢复后的那条）不含他方分享
        for turn in provider.turns:
            for m in turn["messages"]:
                if ORCA_SHARE in str(m.get("content")):
                    # 只有 other 会话的回合可见
                    assert any(OTHER_TURN_MARK in str(x.get("content"))
                               for x in turn["messages"]), \
                        "他方分享不得进入 owner 的 provider 输入"
        events = store.load_history(CHANNEL)
        assert any(ORCA_SHARE in e.text for e in events)  # 事件库仍在（审计）
        # 恢复面：owner 目标重建历史不含他方分享；other 目标含
        owner_h, _ = loop._restore_history(CHANNEL,
                                           session_key="qqbot:c2c:owner")
        assert not any(ORCA_SHARE in str(m.get("content"))
                       for m in owner_h)
        other_h, _ = loop._restore_history(CHANNEL,
                                           session_key="qqbot:c2c:other")
        assert any(ORCA_SHARE in str(m.get("content")) for m in other_h)
        # 表达对话读端（与 main._dialogue_readend 同过滤语义）：owner
        # 视角读取不出现他方分享（读端由装配测试覆盖，此处钉恢复与输
        # 入面）

    def test_lru_eviction_and_restart_restore_includes_delivered(
            self, tmp_path):
        """LRU 驱逐（=进程重启同路径：下次消息从事件库重建）后，用户
        的下一条消息 provider 输入包含已投递分享——重启不丢连续性。"""
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["嗯。", "在的。"])

        async def flow():
            loop, bus = self._loop(store, provider)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(ORCA_SHARE,
                                                       "wake:lru:1"))
            await _dispatch_delivered(bus, out)
            # LRU 驱逐（下次消息从事件库重建）
            loop._history.pop("qqbot:c2c:owner")
            loop._seqs.pop("qqbot:c2c:owner")
            await loop.handle_message(_user_msg("还在吗"))
            bus.stop()

        asyncio.run(flow())
        events = store.load_history(CHANNEL)
        delivered = [e for e in events if e.delivery_status == "delivered"
                     and e.role == "assistant"]
        assert any(ORCA_SHARE in e.text for e in delivered)
        # 重启语义的端到端断言：驱逐后首回合 provider 输入含分享原文
        ask = provider.turns[-1]["messages"]
        assert any(m["role"] == "assistant"
                   and ORCA_SHARE in str(m["content"]) for m in ask)

    def test_compaction_checkpoint_restore_excludes_failed_share(
            self, tmp_path):
        """checkpoint 恢复：恢复列表由 _restore_history 过滤后的集合
        驱动——失败分享不入恢复历史；delivered 分享在 checkpoint 之后
        正常保留。"""
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["一", "二", "三", "四"])
        compaction = CompactionManager(
            CompactionStore(),
            CompactionConfig(context_window_tokens=10**9,
                             soft_limit_ratio=0.99,
                             keep_recent_tokens=1,
                             summary_max_tokens=64))

        async def flow():
            loop, bus = self._loop(store, provider, compaction=compaction)
            await loop.handle_message(_user_msg("一"))
            fail_out = await loop.handle_message(_share_msg(
                ORCA_SHARE, "wake:cp:f"))
            await _dispatch_delivered(bus, fail_out, fail=True)  # 失败终态
            await loop.handle_message(_user_msg("二"))
            ok_out = await loop.handle_message(_share_msg(RECRUIT_SHARE,
                                                          "wake:cp:ok"))
            await _dispatch_delivered(bus, ok_out)
            bus.stop()
            return ok_out

        ok_out = asyncio.run(flow())
        async def flow2():
            store2 = SessionStore(tmp_path / "session.db")
            bus2 = MessageBus()
            loop2 = AgentLoop(bus=bus2, provider=CapturingProvider(),
                              tools=ToolRegistry(), session_store=store2,
                              compaction=compaction)
            history, seqs = loop2._restore_history(
                CHANNEL, session_key="qqbot:c2c:owner")
            bus2.stop()
            return history, seqs

        history, seqs = asyncio.run(flow2())
        texts = [str(m["content"]) for m in history]
        assert any(RECRUIT_SHARE in t for t in texts)  # delivered 保留
        # 失败分享（delivery_failed 终态行）不入恢复历史
        assert not any(ORCA_SHARE in t for t in texts)


# ── 场景6：exploration 侧一致性与分享记录落账 ─────────────────────

class TestShareLedgerRecording:
    def test_wake_tick_records_share_context_and_settles_seq(self, tmp_path):
        """wake 全链：prepare 落上下文（无 delivered_at）→ delivered
        回执结算 seq/目标/投递时间 → recent 读端可见；失败路径不可见
        。人格读端注入时最终说话 system 携带人格文本。"""
        from agent.affect import AffectStore
        from agent.concern import ConcernStack
        from agent.eventmail import EventMailStore
        from agent.plugins.base import PluginContext
        from agent.plugins.builtin.wake_plugin import WakePlugin
        from agent.proactive_governance import ProactiveGovernance
        from agent.self_state import SelfStateStore
        from agent.wake import WakeState

        base = time.mktime(time.strptime("2026-10-11 12:00:00",
                                         "%Y-%m-%d %H:%M:%S"))
        old = base - 25 * 3600
        natural = "招聘数字看着挺大，不过我先核对一下再说。"
        reaction_block = ("<entry_reaction>\n"
                          "noticed: yes\n"
                          "noticed_why: 看到数字想了一下\n"
                          "stance: 数字先别急着眼信\n"
                          "doubt: 口径不明\n"
                          "memory_link: none\n"
                          "related_memory_ids: \n"
                          "continue_thinking: yes\n"
                          "expression_motive: self_reaction\n"
                          "</entry_reaction>")

        class P:
            streams_deltas = False

            async def chat(self, *, messages, tools, model, max_tokens,
                           system, **kw):
                if "只输出要说的话" in str(system):
                    return SimpleNamespace(tool_calls=None, content=natural)
                return SimpleNamespace(tool_calls=None,
                                       content=reaction_block)

        bus = MessageBus()
        mail = EventMailStore(tmp_path / "eventmail.db")
        mail.submit_content("weekly", "job1", [{
            "title": "大厂招聘数字创三年新高", "url": "https://x/y",
            "summary": ""}], now=old)
        mail.submit_content("weekly", "job2", [{
            "title": "招聘市场回暖的另一个信号", "url": "https://x/z",
            "summary": "岗位量上升"}], now=old)
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")
        gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                                  clock=lambda: base)
        plugin = WakePlugin(
            targets=[TARGET], governance=gov,
            wake_state=WakeState(tmp_path / "wake.db"),
            eventmail=mail, clock=lambda: base, daily_cap=0,
            keywords=["招聘"],
            expression_v2_enabled=True,
            concern_readend=lambda: ConcernStack(
                interests_readend=lambda: ["招聘"], half_life_hours=72.0),
            affect_store=AffectStore(tmp_path / "affect.db"),
            reaction_ttl_hours=72, affect_enabled=True,
            self_state_store=SelfStateStore(tmp_path / "exploration.db"),
            natural_expression_enabled=True,
            delivery_ledger=ledger,
            persona_readend=lambda: "# Veda\n你是 Isla。",
            expression_log_path=tmp_path / "expr.jsonl")
        plugin.initialize(PluginContext(bus=bus, provider=P(),
                                        model="fake", max_tokens=512))

        async def flow():
            assert await plugin.tick(base) == 1
            msg = await bus.consume_inbound()
            loop = AgentLoop(bus=bus, provider=CapturingProvider(),
                             tools=ToolRegistry(), expression_ledger=ledger)
            out = await loop.handle_message(msg)
            await _dispatch_delivered(bus, out)
            bus.stop()
            return msg, out

        msg, out = asyncio.run(flow())
        expr_id = msg.metadata["expression_id"]
        row = ledger.get_share(expr_id)
        assert row is not None
        assert row["content"] == natural
        assert row["title"] in ("大厂招聘数字创三年新高",
                                "招聘市场回暖的另一个信号")
        assert row["delivered_at"] is not None  # 回执后结算投递时间
        # delivered 回执结算后：recent 读端可见且带权威 seq
        recent = ledger.recent_delivered_shares("qqbot", "c2c:owner")
        assert recent and recent[0]["expression_id"] == expr_id
        assert recent[0]["seq"] == out.seq
        assert recent[0]["delivered_at"] is not None

    def test_ledger_bounded_and_search(self, tmp_path):
        """share_records 有界（MAX_SHARE_RECORDS）+ 关键词检索只见
        delivered 行 + 目标隔离。"""
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")
        for i in range(205):
            ledger.record_share_context(
                f"wake:x:{i}", source="wake", channel="qqbot",
                chat_id="c2c:owner", content=f"分享 {i}",
                title=f"标题{i}", now=1000.0 + i)
            ledger.mark_share_delivered(f"wake:x:{i}", channel="qqbot",
                                        chat_id="c2c:owner", seq=i + 1,
                                        now=1000.0 + i)
        count = ledger._conn.execute(
            "SELECT COUNT(*) FROM share_records").fetchone()[0]
        assert count <= 200  # 有界
        hits = ledger.search_shares("分享 199", channel="qqbot",
                                    chat_id="c2c:owner")
        assert hits and hits[0]["expression_id"] == "wake:x:199"
        # 未投递行不可检索
        ledger.record_share_context("wake:p:1", source="wake",
                                    channel="qqbot", chat_id="c2c:owner",
                                    content="在途分享", title="在途")
        assert ledger.search_shares("在途分享") == []
        # 目标隔离
        assert ledger.recent_delivered_shares("qqbot", "c2c:other") == []


# ── REVIEW 二次修复套件：P1 投递事实/目标隔离/工具权限，P2 时序 ──

class TestReviewP1DeliveryFacts:
    def test_failed_receipt_never_marks_share_delivered(self, tmp_path):
        """REVIEW P1-1：失败回执只结算事件状态——share_records 无
        delivered_at，recent/search/recall 三读端与下一回合 system 块
        均不声称已发送。"""
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["嗯。", "好的。"])
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")
        prompts = PromptAssembler()
        prompts.add(recent_shares_block())

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             prompts=prompts, expression_ledger=ledger)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(ORCA_SHARE,
                                                       "wake:pf:1"))
            await _dispatch_delivered(bus, out, fail=True)
            # 失败后的下一回合：system 块与 provider 输入都不得出现
            await loop.handle_message(_user_msg("你刚说啥？"))
            bus.stop()
            return out

        out = asyncio.run(flow())
        row = ledger.get_share("wake:pf:1")
        assert row is not None
        assert row["delivered_at"] is None  # 失败不写投递时间
        assert ledger.recent_delivered_shares(CHANNEL, CHAT) == []
        assert ledger.search_shares("虎鲸") == []
        assert ledger.search_shares(ORCA_SHARE[:6]) == []
        events = store.load_history(CHANNEL)
        failed = [e for e in events if e.seq == out.seq]
        assert failed and failed[0].delivery_status == "delivery_failed"
        # 下一回合 provider 输入与 system 块
        ask = provider.turns[-1]
        assert not any(ORCA_SHARE in str(m.get("content"))
                       for m in ask["messages"])
        assert "你最近主动分享给对方的记录" not in str(ask["system"])

    def test_recall_tool_scoped_and_fail_closed(self, tmp_path):
        """REVIEW P1-3：recall_share 由运行时提供可信目标——关键词与
        精确 ID 双路径都只见当前目标；其他渠道/其他目标不可见（含存在
        性）；无运行时目标 fail-closed 拒绝查询。"""
        from agent.tools.share_recall import ShareRecallTool
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")
        for expr, ch, cid, text in (
                ("w:own:1", "qqbot", "c2c:owner", "OWNER_SECRET_NUMBER"),
                ("w:other:1", "qqbot", "c2c:other", "OTHER_TARGET_SECRET"),
                ("tg:priv:1", "telegram", "private", "PRIVATE_CONTENT")):
            ledger.record_share_context(expr, source="wake", channel=ch,
                                        chat_id=cid, content=text,
                                        title=text[:6], now=1000.0)
            ledger.mark_share_delivered(expr, channel=ch, chat_id=cid,
                                        seq=1, now=1001.0)

        async def call(tool, **kw):
            return await tool.execute(**kw)

        # owner 视角：只回自己的
        tool = ShareRecallTool(ledger,
                               target_provider=lambda: ("qqbot", "c2c:owner"))
        out = asyncio.run(call(tool, query="SECRET_NUMBER"))
        assert "OWNER_SECRET_NUMBER" in out
        assert "OTHER_TARGET_SECRET" not in out
        assert "PRIVATE_CONTENT" not in out
        # 关键词命中他方内容 → 范围过滤后为空
        out = asyncio.run(call(tool, query="OTHER_TARGET"))
        assert "OTHER_TARGET_SECRET" not in out
        out = asyncio.run(call(tool, query="PRIVATE"))
        assert "PRIVATE_CONTENT" not in out
        # 精确 ID：他方记录拒绝（话术与未找到一致，不泄漏存在性）
        own = asyncio.run(call(tool, expression_id="w:own:1"))
        assert "OWNER_SECRET_NUMBER" in own
        other = asyncio.run(call(tool, expression_id="w:other:1"))
        priv = asyncio.run(call(tool, expression_id="tg:priv:1"))
        assert "没有找到本会话可查" in other
        assert "没有找到本会话可查" in priv
        # 无运行时目标：fail-closed
        bare = ShareRecallTool(ledger)
        out = asyncio.run(call(bare, query="SECRET_NUMBER"))
        assert "不能查询" in out
        out = asyncio.run(call(bare, expression_id="w:own:1"))
        assert "不能查询" in out


class TestReviewP2Ordering:
    def test_late_receipt_keeps_seq_order(self, tmp_path):
        """REVIEW P2：分享尚在投递时一个完整用户回合先完成——迟到回
        执按 seq 有序插入（不追加到新回合之后）；非 None seq 全局递
        增。"""
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["嗯。", "在的。"])

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(ORCA_SHARE,
                                                       "wake:late:1"))
            # 完整的下一个用户回合先完成（分享回执仍未到达）
            await loop.handle_message(_user_msg("先答我这个"))
            # 迟到回执
            await loop._on_share_receipt("wake:late:1", "delivered")
            history = loop._history["qqbot:c2c:owner"]
            seqs = loop._seqs["qqbot:c2c:owner"]
            bus.stop()
            return history, seqs, out.seq

        history, seqs, share_seq = asyncio.run(flow())
        known = [s for s in seqs if s is not None]
        assert known == sorted(known)  # 单调递增（无乱序）
        assert share_seq in known
        at = seqs.index(share_seq)
        # 分享位于其后回合的 user 消息之前（时间序）
        later_user = next(i for i, m in enumerate(history)
                          if m.get("content") == "先答我这个")
        assert at < later_user

    def test_reversed_receipts_insert_in_seq_order(self, tmp_path):
        """REVIEW P2：两条回执反序到达——历史仍按 seq 排列，零重复。"""
        store = SessionStore(tmp_path / "session.db")

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=CapturingProvider(["嗯。"]),
                             tools=ToolRegistry(), session_store=store)
            await loop.handle_message(_user_msg("在吗"))
            out1 = await loop.handle_message(_share_msg("第一条分享AAA",
                                                        "wake:rev:1"))
            out2 = await loop.handle_message(_share_msg("第二条分享BBB",
                                                        "wake:rev:2"))
            assert out2.seq > out1.seq
            await loop._on_share_receipt("wake:rev:2", "delivered")
            await loop._on_share_receipt("wake:rev:1", "delivered")
            seqs = list(loop._seqs["qqbot:c2c:owner"])
            history = loop._history["qqbot:c2c:owner"]
            bus.stop()
            return history, seqs

        history, seqs = asyncio.run(flow())
        known = [s for s in seqs if s is not None]
        assert known == sorted(known)
        texts = [str(m.get("content")) for m in history]
        assert texts.index("第一条分享AAA") < texts.index("第二条分享BBB")

    def test_reconcile_fills_seq_hole_after_late_settlement(
            self, tmp_path):
        """REVIEW P2：pending 期游标已推进（后续回合完成）、回执迟到
        结算且注入当时不可行（会话未跟踪）——下一回合对账经账本读端
        补入 seq 空洞（max 游标单路扫描漏掉的记录）。"""
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["嗯。", "在的。", "嗯。"])
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             expression_ledger=ledger)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(ORCA_SHARE,
                                                       "wake:hole:1"))
            # 注入映射丢失（模拟重启/超限淘汰）
            loop._pending_shares.pop("wake:hole:1")
            # 会话未跟踪（驱逐）时回执才到：结算照常（持久关联恢复），
            # 注入无处可做
            loop._history.pop("qqbot:c2c:owner")
            loop._seqs.pop("qqbot:c2c:owner")
            await loop._on_share_receipt("wake:hole:1", "delivered")
            # owner 回归：恢复重建应已含分享（delivered 状态）
            await loop.handle_message(_user_msg("回来了"))
            bus.stop()
            return out

        out = asyncio.run(flow())
        events = store.load_history(CHANNEL)
        row = [e for e in events if e.seq == out.seq]
        assert row and row[0].delivery_status == "delivered"  # 结算达成
        assert ledger.get_share("wake:hole:1")["delivered_at"] is not None
        ask = provider.turns[-1]["messages"]
        assert any(m["role"] == "assistant"
                   and ORCA_SHARE in str(m["content"]) for m in ask)


class TestReviewP2DialogueReadend:
    def test_dialogue_readend_filters_and_stamps(self, tmp_path,
                                                 monkeypatch):
        """REVIEW P2：表达对话读端——失败/在途分享、他方分享、任务书
        （含时间锚前缀与定时播报）不进表达材料；正常行带绝对时间戳。"""
        from datetime import timedelta
        loop, bus = TestConcernReadendWiring()._build(
            tmp_path, monkeypatch, {
                "expression_v2_enabled": True,
                "natural_expression_enabled": True,
            })
        store = loop.session_store
        now = time.time()
        # 播种带真实目标（chat_id 列）：owner 行 + 一行他方目标行。
        # 事件类别（event_kind）由 append_event 调用方给；普通行缺省
        # None=legacy 形态（任务书过滤对 legacy 行退回标识子串匹配）。
        seed = [
            ("user", "今天好累", "received", "c2c:owner"),
            ("assistant", "怎么了，说说", "delivered", "c2c:owner"),
            ("user", "【主动分享任务】最近攒到一条", "received", "c2c:owner"),
            ("user", "[今天 2026-10-12]\n【主动分享任务】带锚的任务书",
             "received", "c2c:owner"),
            ("user", "【定时播报任务·digest】以下是积累的未读内容",
             "received", "c2c:owner"),
            ("assistant", "给other的分享", "delivered", "c2c:other"),
            ("assistant", "在途分享", "pending", "c2c:owner"),
            ("assistant", "失败分享", "delivery_failed", "c2c:owner"),
            ("user", "对话还在继续", "received", "c2c:owner"),
        ]
        for role, content, status, chat in seed:
            store.append_event(__import__("agent.outbound", fromlist=[
                "OutboundMessage"]).OutboundMessage(
                channel="qqbot", role=role, text=content,
                delivery_status=status, chat_id=chat))
        # 他方分享登记关联；owner 分享登记为 delivered
        ledger = loop._expression_ledger
        rows = store.load_history("qqbot")
        seq_by_text = {e.text: e.seq for e in rows}
        ledger.attach_share_target("w:other", channel="qqbot",
                                   chat_id="c2c:other",
                                   seq=seq_by_text["给other的分享"])
        ledger.mark_share_delivered("w:other", channel="qqbot",
                                    chat_id="c2c:other",
                                    seq=seq_by_text["给other的分享"])
        ledger.attach_share_target("w:pending", channel="qqbot",
                                   chat_id="c2c:owner",
                                   seq=seq_by_text["在途分享"])
        ledger.attach_share_target("w:fail", channel="qqbot",
                                   chat_id="c2c:owner",
                                   seq=seq_by_text["失败分享"])
        wake = next(p for p in loop._plugins.plugins if p.name == "wake")
        lines = wake._dialogue_readend("qqbot", "c2c:owner")
        texts = " || ".join(str(t.get("text")) for t in lines)
        assert "今天好累" in texts and "对话还在继续" in texts
        for banned in ("主动分享任务", "定时播报任务", "给other的分享",
                       "在途分享", "失败分享"):
            assert banned not in texts, f"{banned} 不得进入表达材料"
        assert "[01-01" in texts or "[" in texts  # 绝对时间戳在位
        bus.stop()


class TestReviewP2ExplorationRecall:
    def test_exploration_recall_text_wiring(self, tmp_path):
        """REVIEW P2：exploration 有真实记忆文本时注入 recall 位；取
        不到文本时只有「没有真实想起」硬纪律，不凭 ID 暗示共同经历。"""
        from agent.plugins.builtin.exploration_plugin import (
            ExplorationPlugin,
        )
        from agent.proactive_governance import ProactiveGovernance

        captured = {}

        class P:
            streams_deltas = False

            async def chat(self, *, messages, tools, model, max_tokens,
                           system, **kw):
                captured["prompt"] = str(messages[0]["content"])
                return SimpleNamespace(tool_calls=None,
                                       content="先记着这个想法。")

        plugin = ExplorationPlugin(
            governance=ProactiveGovernance(targets=[TARGET]),
            natural_expression_enabled=True,
            recall_readend=lambda ids: "（ID 7）对方说：面试挂了；你说过："
                                       "补知识面" if "7" in ids else "",
            clock=lambda: 1000.0)
        plugin._ctx = SimpleNamespace(provider=P(), model="m",
                                      max_tokens=512)
        intent = {"intent_id": "i1", "question": "怎么复盘面试",
                  "related_memory_ids": ["7"]}
        finalized = {"observed": "看了一些复盘方法",
                     "trust_assessment": "", "initial_belief": "",
                     "belief_change": "该补知识面"}
        decision = {"motivation": "self_reaction",
                    "relation_strength": "weak"}
        result = asyncio.run(plugin._compose_expression(
            intent, finalized, decision, state_id="", channel="qqbot",
            chat_id="c2c:owner"))
        assert result is not None
        assert "（ID 7）" in captured["prompt"]
        assert "面试挂了" in captured["prompt"]
        assert "没有真实想起任何相关记忆" not in captured["prompt"]
        # ID 存在但内容不可得：不暗示读到记忆
        intent2 = dict(intent, related_memory_ids=["9"])
        asyncio.run(plugin._compose_expression(
            intent2, finalized, decision, state_id="", channel="qqbot",
            chat_id="c2c:owner"))
        assert "没有真实想起任何相关记忆" in captured["prompt"]
        assert "记忆 ID 支撑" not in captured["prompt"]


# ── 场景7：生产开关组合的 ConcernStack 读端真装配 ─────────────────

class TestConcernReadendWiring:
    def _build(self, tmp_path, monkeypatch, config_extra):
        ensure_event_loop()
        config_path = tmp_path / "config.json"
        data = {
            "provider": "qwen", "model": "qwen-max", "api_key": "k",
            "db_path": str(tmp_path / "isla.db"),
            "schedule_targets": [TARGET],
            "schedule_db_path": str(tmp_path / "schedules.db"),
            "wake_enabled": True,
        }
        data.update(config_extra)
        config_path.write_text(json.dumps(data), encoding="utf-8")
        monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
        loop, bus = main_module.build_agent(config_path)
        return loop, bus

    def test_production_switch_combo_calls_concernstack(self, tmp_path,
                                                        monkeypatch):
        """生产开关组合（v2+affect+self_state+natural 全开）下 wake 的
        concern 读端可实际调用并返回 ConcernStack——NameError 不再被
        _concern_gate 的 fail-open 吞掉。"""
        loop, bus = self._build(tmp_path, monkeypatch, {
            "expression_v2_enabled": True,
            "affect_enabled": True,
            "self_state_enabled": True,
            "natural_expression_enabled": True,
        })
        wake = next(p for p in loop._plugins.plugins if p.name == "wake")
        assert wake._concern_readend is not None
        stack = wake._concern_readend()  # NameError 回归点（真实调用）
        items = stack.refresh()
        assert isinstance(items, list)
        # 读端失败降级（源级 fail-open）：某个供源抛异常时 refresh 仍
        # 返回、其余供源照常入栈——装配读端坏了不炸评估。
        from agent.concern import ConcernStack as CS

        def _boom():
            raise RuntimeError("readend down")

        degraded = CS(interests_readend=_boom,
                      recents_readend=lambda: ["最近聊过沉没成本"],
                      half_life_hours=72.0)
        refreshed = degraded.refresh()
        assert isinstance(refreshed, list)
        assert any(c["kind"] == "recent_topic" for c in refreshed)
        bus.stop()

    def test_v2_off_no_concern_readend(self, tmp_path, monkeypatch):
        """关态（v2 关）：concern 读端不装配（None）——零回归。"""
        loop, bus = self._build(tmp_path, monkeypatch, {
            "affect_enabled": True,
        })
        wake = next(p for p in loop._plugins.plugins if p.name == "wake")
        assert wake._concern_readend is None
        bus.stop()

    def test_wiring_injects_ledger_persona_dialogue(self, tmp_path,
                                                    monkeypatch):
        """装配面：AgentLoop 持投递账本；wake/exploration 持人格与对
        话读端；recall_share 工具上注册表。"""
        loop, bus = self._build(tmp_path, monkeypatch, {
            "expression_v2_enabled": True,
            "natural_expression_enabled": True,
            "self_state_enabled": True,
            "exploration_enabled": True,
            "exploration_db_path": str(tmp_path / "exploration.db"),
        })
        assert loop._expression_ledger is not None
        for name in ("wake", "exploration"):
            plugin = next(p for p in loop._plugins.plugins
                          if p.name == name)
            assert callable(plugin._persona_readend)
            assert callable(plugin._dialogue_readend)
        loop._ensure_plugins_initialized()
        assert "recall_share" in loop.tools._tools
        # 对话读端真实调用（空库 → 空列表，fail-open）
        assert loop._expression_ledger is not None
        wake = next(p for p in loop._plugins.plugins if p.name == "wake")
        assert wake._dialogue_readend("qqbot", CHAT) == []
        bus.stop()

# ── PLAN-proactive-complete-remediation：第二轮缺陷回归与收口场景 ──

OTHER_SECRET = "OTHER_TARGET_SECRET_MATERIAL"


class TestRound2P1PruneKeepsIsolation:
    """REVIEW round2 P1：share_records 200 行淘汰不再影响目标隔离——
    归属在事件行上（event_kind/chat_id），正文缓存整表淘汰后恢复、
    对账、检索仍隔离。"""

    def test_prune_does_not_leak_other_target(self, tmp_path):
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["嗯。", "好的。"])
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             expression_ledger=ledger)
            await loop.handle_message(_user_msg("在吗"))
            other = InboundMessage(
                channel=CHANNEL, sender="wake", chat_id="c2c:other",
                content=OTHER_SECRET, metadata={
                    "programmatic": True, "expression_id": "w:p1:o",
                    "source_kind": "wake", "final_expression": True})
            out = await loop.handle_message(other)
            await _dispatch_delivered(bus, out)
            # owner 下一轮：隔离修复的直接证据
            await loop.handle_message(_user_msg("说点别的"))
            # 触发 202+ 条正文缓存正常淘汰（事件行归属不受影响）
            for i in range(202):
                ledger.record_share_context(
                    f"w:fill:{i}", source="wake", channel="telegram",
                    chat_id=f"t:chat{i}", content=f"填充 {i}",
                    now=1000.0 + i)
                ledger.mark_share_delivered(
                    f"w:fill:{i}", channel="telegram", chat_id=f"t:chat{i}",
                    seq=i + 1, now=1000.5 + i)
            count = ledger._conn.execute(
                "SELECT COUNT(*) FROM share_records").fetchone()[0]
            # owner 驱逐 → 恢复重建（归属判定不再走缓存）
            loop._history.pop("qqbot:c2c:owner")
            loop._seqs.pop("qqbot:c2c:owner")
            await loop.handle_message(_user_msg("还在吗"))
            bus.stop()
            return count

        count = asyncio.run(flow())
        assert count <= 200, "缓存淘汰应真实发生"
        ask = provider.turns[-1]["messages"]
        assert not any(OTHER_SECRET in str(m.get("content"))
                       for m in ask), "淘汰后他方分享不得进 provider 输入"

        # 恢复面（独立 loop 读同一事件库）
        async def flow2():
            bus2 = MessageBus()
            loop2 = AgentLoop(bus=bus2, provider=CapturingProvider(),
                              tools=ToolRegistry(), session_store=store,
                              expression_ledger=ledger)
            history, _ = loop2._restore_history(
                CHANNEL, session_key="qqbot:c2c:owner")
            other_h, _ = loop2._restore_history(
                CHANNEL, session_key="qqbot:c2c:other")
            bus2.stop()
            return history, other_h

        owner_h, other_h = asyncio.run(flow2())
        assert not any(OTHER_SECRET in str(m.get("content"))
                       for m in owner_h), "淘汰后恢复不得串目标"
        assert any(OTHER_SECRET in str(m.get("content"))
                   for m in other_h), "other 自己的会话仍可见"

    def test_restore_survives_ledger_failure(self, tmp_path):
        """账本不可用（查询抛异常）时恢复照常按事件行隔离——隔离不
        依赖任何可有界淘汰/可故障的缓存面。"""
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["嗯。"])

        class BoomLedger:
            def get_share_by_event(self, *a, **k):
                raise RuntimeError("ledger down")

            def get_share(self, *a, **k):
                raise RuntimeError("ledger down")

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             expression_ledger=BoomLedger())
            await loop.handle_message(_user_msg("在吗"))
            other = InboundMessage(
                channel=CHANNEL, sender="wake", chat_id="c2c:other",
                content=OTHER_SECRET, metadata={
                    "programmatic": True, "expression_id": "w:boom:o",
                    "source_kind": "wake", "final_expression": True})
            out = await loop.handle_message(other)
            await _dispatch_delivered(bus, out)
            loop._history.pop("qqbot:c2c:owner")
            loop._seqs.pop("qqbot:c2c:owner")
            await loop.handle_message(_user_msg("还在吗"))
            bus.stop()

        asyncio.run(flow())
        ask = provider.turns[-1]["messages"]
        assert not any(OTHER_SECRET in str(m.get("content"))
                       for m in ask)


class TestEventTargetPersistence:
    """§3.1：事件类别/目标/表达关联/真实投递时刻在事件行上持久。"""

    def test_normal_turns_persist_target_and_kind(self, tmp_path):
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["嗯。", "好。"])

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store)
            await loop.handle_message(_user_msg("普通一句话"))
            task = InboundMessage(
                channel=CHANNEL, sender="scheduler", chat_id=CHAT,
                content="【定时播报任务·digest】以下是积累的未读内容",
                metadata={"programmatic": True})
            await loop.handle_message(task)
            bus.stop()

        asyncio.run(flow())
        events = store.load_history(CHANNEL)
        by_text = {e.text: e for e in events}
        user_row = by_text["普通一句话"]
        assert user_row.chat_id == CHAT and user_row.event_kind == "user"
        task_row = by_text["【定时播报任务·digest】以下是积累的未读内容"]
        assert task_row.chat_id == CHAT
        assert task_row.event_kind == "programmatic_task"
        reply_rows = [e for e in events if e.event_kind == "assistant"]
        assert reply_rows and all(e.chat_id == CHAT for e in reply_rows)

    def test_share_event_atomic_and_delivered_at(self, tmp_path):
        """final expression：pending 事件与归属/表达 ID 同一行原子落
        库；delivered 回执写真实投递时刻；失败回执永不写。"""
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["嗯。"])
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             expression_ledger=ledger)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(ORCA_SHARE,
                                                       "w:atom:1"))
            await _dispatch_delivered(bus, out)
            out2 = await loop.handle_message(_share_msg("第二条BBB",
                                                        "w:atom:2"))
            await _dispatch_delivered(bus, out2, fail=True)
            bus.stop()
            return out, out2

        out, out2 = asyncio.run(flow())
        events = store.load_history(CHANNEL)
        by_seq = {e.seq: e for e in events}
        share1 = by_seq[out.seq]
        assert share1.event_kind == "share"
        assert share1.expression_id == "w:atom:1"
        assert share1.chat_id == CHAT
        assert share1.delivery_status == "delivered"
        assert share1.delivered_at is not None
        share2 = by_seq[out2.seq]
        assert share2.event_kind == "share"
        assert share2.delivery_status == "delivery_failed"
        assert share2.delivered_at is None  # 失败永不写成功时间

    def test_conflicting_receipt_keeps_first_terminal(self, tmp_path):
        """冲突终态保守规则：delivered 之后迟到的失败回执不翻案；
        delivered_at 保留（不任意后写覆盖已确定事实）。"""
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["嗯。"])
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             expression_ledger=ledger)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(ORCA_SHARE,
                                                       "w:conf:1"))
            await _dispatch_delivered(bus, out)
            # 迟到的冲突回执：经真实处理器（内存映射已弹出 → 持久恢
            # 复面 → 事件结算被保守拒绝 → 不注入不翻案）
            await loop._on_share_receipt("w:conf:1", "delivery_failed")
            bus.stop()
            return out

        out = asyncio.run(flow())
        row = [e for e in store.load_history(CHANNEL)
               if e.seq == out.seq][0]
        assert row.delivery_status == "delivered"
        assert row.delivered_at is not None
        # 重复 delivered 回执幂等（delivered_at 首写保留）
        before = row.delivered_at
        asyncio.run(loop2_receipt(store, "w:conf:1"))
        row = [e for e in store.load_history(CHANNEL)
               if e.seq == out.seq][0]
        assert row.delivered_at == before


async def loop2_receipt(store, expr_id):
    bus = MessageBus()
    loop = AgentLoop(bus=bus, provider=CapturingProvider(),
                     tools=ToolRegistry(), session_store=store)
    await loop._on_share_receipt(expr_id, "delivered")
    bus.stop()


class TestCheckpointCoverageAndRestore:
    """§3.3 / PLAN step4：真 checkpoint 保存 + 真实 on_restore + 覆盖
    集合精确语义。"""

    def _compaction(self, db_path):
        return CompactionManager(
            CompactionStore(db_path),
            CompactionConfig(context_window_tokens=60,
                             soft_limit_ratio=0.74,
                             keep_recent_tokens=12,
                             summary_max_tokens=64))

    def test_real_checkpoint_restore_and_no_reinsert(self, tmp_path):
        """REVIEW round2 P2 直接复现：真实压缩保存 checkpoint（会话键
        绑定 + 覆盖集合），恢复执行真实 on_restore，原文移除后对账不
        复活；provider 输入也不含。"""
        store = SessionStore(tmp_path / "session.db")
        compaction = self._compaction(tmp_path / "c.db")
        provider = CapturingProvider(["嗯。", "回复甲。", "回复乙。"])

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             compaction=compaction,
                             expression_ledger=ExpressionDeliveryLedger(
                                 tmp_path / "delivery.db"))
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(ORCA_SHARE,
                                                       "w:cp2:1"))
            await _dispatch_delivered(bus, out)
            # 长消息推高水位触发真实压缩
            await loop.handle_message(_user_msg("甲" * 80))
            await loop.handle_message(_user_msg("乙" * 80))
            bus.stop()
            return out

        out = asyncio.run(flow())
        checkpoint = compaction.latest(CHANNEL, session_key="qqbot:c2c:owner")
        assert checkpoint is not None, "压缩必须真实发生并保存 checkpoint"
        assert out.seq in checkpoint.covered_seqs, \
            "已摘要分享必须在覆盖集合中"

        # 恢复（新 loop）：真实 dispatch_on_restore 路径 + 对账
        provider2 = CapturingProvider(["好的。"])

        async def flow2():
            bus2 = MessageBus()
            store2 = SessionStore(tmp_path / "session.db")
            loop2 = AgentLoop(bus=bus2, provider=provider2,
                              tools=ToolRegistry(), session_store=store2,
                              compaction=self._compaction(tmp_path / "c.db"),
                              expression_ledger=ExpressionDeliveryLedger(
                                  tmp_path / "delivery.db"))
            await loop2.handle_message(_user_msg("我回来了"))
            bus2.stop()
            return loop2

        loop2 = asyncio.run(flow2())
        ask = provider2.turns[-1]["messages"]
        assert any("[对话摘要]" in str(m.get("content")) for m in ask), \
            "恢复必须携带摘要前缀（真实 checkpoint 生效）"
        hits = [m for m in ask if m.get("role") == "assistant"
                and ORCA_SHARE in str(m.get("content"))]
        assert not hits, "已摘要覆盖的分享不得以原始记录复活"
        # 再对账一次（幂等）：仍不复活
        loop2._reconcile_delivered_shares(_user_msg("再问一次"))
        ask = provider2.turns[-1]["messages"]
        assert not any(m.get("role") == "assistant"
                       and ORCA_SHARE in str(m.get("content"))
                       for m in ask)

    def test_summary_hole_share_backfilled_once(self, tmp_path):
        """摘要空洞：分享 pending 期水位推进（后续回合进入被摘要前缀，
        cutoff 越过空洞 seq），回执在会话未跟踪时才结算——恢复后原文
        已被截断且不在覆盖集合，对账把它补入且只出现一次。"""
        store = SessionStore(tmp_path / "session.db")
        compaction = CompactionManager(
            CompactionStore(tmp_path / "c.db"),
            CompactionConfig(context_window_tokens=200,
                             soft_limit_ratio=0.74,
                             keep_recent_tokens=60,
                             summary_max_tokens=64))
        provider = CapturingProvider(["嗯。", "回复甲。", "好的。"])
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             compaction=compaction, expression_ledger=ledger)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg("空洞分享XYZ",
                                                       "w:hole:9"))
            # 回执未到（pending 期）：两个回合推高水位
            await loop.handle_message(_user_msg("甲" * 20))
            await loop.handle_message(_user_msg("乙" * 150))
            checkpoint = compaction.latest(
                CHANNEL, session_key="qqbot:c2c:owner")
            assert checkpoint is not None, "压缩必须已真实发生"
            assert checkpoint.source_from_seq >= out.seq,                 "cutoff 必须越过空洞 seq（后续回合进入被摘要前缀）"
            assert out.seq not in checkpoint.covered_seqs,                 "压缩时不在史中的 pending 分享不得进覆盖集合"
            # 会话驱逐后回执才结算：注入无处可做（真实空洞形成）
            loop._history.pop("qqbot:c2c:owner")
            loop._seqs.pop("qqbot:c2c:owner")
            await loop._on_share_receipt("w:hole:9", "delivered")
            bus.stop()
            return out

        out = asyncio.run(flow())

        # 恢复（新 loop）：checkpoint 截断 seq≤cutoff（空洞分享原文移
        # 出原始历史、不在覆盖集合），对账补入一次；本回合摘要调用返
        # 回空（既有语义：空摘要不落盘不替换——压缩不吞掉刚补入的原
        # 文，断言保持确定性）
        class NoSummaryProvider(CapturingProvider):
            async def chat(self, *, messages, tools, model, max_tokens,
                           system, **kwargs):
                if "压缩长对话历史为上下文摘要" in str(
                        messages[-1].get("content")):
                    return SimpleNamespace(tool_calls=None, content="")
                return await super().chat(
                    messages=messages, tools=tools, model=model,
                    max_tokens=max_tokens, system=system, **kwargs)

        provider2 = NoSummaryProvider(["好的。"])

        async def flow2():
            bus2 = MessageBus()
            store2 = SessionStore(tmp_path / "session.db")
            loop2 = AgentLoop(bus=bus2, provider=provider2,
                              tools=ToolRegistry(), session_store=store2,
                              compaction=CompactionManager(
                                  CompactionStore(tmp_path / "c.db"),
                                  CompactionConfig(
                                      context_window_tokens=200,
                                      soft_limit_ratio=0.74,
                                      keep_recent_tokens=60,
                                      summary_max_tokens=64)),
                              expression_ledger=ledger)
            await loop2.handle_message(_user_msg("回来了"))
            bus2.stop()
            return loop2

        loop2 = asyncio.run(flow2())
        ask = provider2.turns[-1]["messages"]
        hits = [m for m in ask if m.get("role") == "assistant"
                and "空洞分享XYZ" in str(m.get("content"))]
        assert len(hits) == 1, f"空洞分享应恰好补入一次，得到 {len(hits)}"
        assert any("[对话摘要]" in str(m.get("content")) for m in ask),             "恢复携带第一代摘要前缀"
        seqs = loop2._seqs["qqbot:c2c:owner"]
        assert seqs.count(out.seq) == 1

    def test_compaction_race_aborts_no_mis_slice(self, tmp_path):
        """压缩竞争：summarize await 期间回执注入历史——放弃本回合压
        缩（不落盘不切片），原始历史不误删，注入照常生效。"""
        store = SessionStore(tmp_path / "session.db")
        compaction = self._compaction(tmp_path / "c.db")
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")

        class RaceProvider(CapturingProvider):
            async def chat(self, *, messages, tools, model, max_tokens,
                           system, **kwargs):
                if "压缩长对话历史为上下文摘要" in str(
                        messages[-1].get("content")):
                    # 摘要调用：注入发生在摘要返回前（竞争窗口）
                    await holder["loop"]._on_share_receipt(
                        "w:race:1", "delivered")
                    return SimpleNamespace(tool_calls=None,
                                           content="竞争摘要")
                return await super().chat(
                    messages=messages, tools=tools, model=model,
                    max_tokens=max_tokens, system=system, **kwargs)

        provider = RaceProvider(["嗯。", "回复甲。"])
        holder = {}

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             compaction=compaction, expression_ledger=ledger)
            holder["loop"] = loop
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg("竞争分享QQQ",
                                                       "w:race:1"))
            await loop.handle_message(_user_msg("甲" * 90))
            bus.stop()
            return out

        out = asyncio.run(flow())
        loop = holder["loop"]
        assert compaction.latest(CHANNEL,
                                 session_key="qqbot:c2c:owner") is None, \
            "摘要期间历史被修改的回合不得落盘 checkpoint"
        texts = [str(m.get("content")) for m in
                 loop._history["qqbot:c2c:owner"]]
        assert any("竞争分享QQQ" in t for t in texts), "注入不得丢失"
        assert any("甲" in t for t in texts), "原始历史不得被误删"

    def test_legacy_channel_checkpoint_not_applied(self, tmp_path):
        """渠道级旧摘要（session_key 空）不应用到任何具体会话——旧
        摘要不复制给新会话；恢复走原始事件。"""
        compaction = self._compaction(tmp_path / "c.db")
        compaction.store.save(CompactionCheckpoint(
            channel=CHANNEL, summary="渠道级旧摘要", source_from_seq=99))
        store = SessionStore(tmp_path / "session.db")
        from agent.outbound import OutboundMessage
        for role, text in (("user", "旧消息一"), ("assistant", "旧回复一")):
            store.append_event(OutboundMessage(
                channel=CHANNEL, role=role, text=text,
                delivery_status="delivered", chat_id=CHAT))
        provider = CapturingProvider(["嗯。"])

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             compaction=compaction)
            await loop.handle_message(_user_msg("新会话第一句"))
            bus.stop()

        asyncio.run(flow())
        ask = provider.turns[-1]["messages"]
        assert not any("渠道级旧摘要" in str(m.get("content"))
                       for m in ask), "渠道级旧摘要不得进入会话"
        assert any("旧消息一" in str(m.get("content")) for m in ask), \
            "原始事件恢复不受旧 checkpoint 影响"

    def test_multi_generation_coverage_inherits(self, tmp_path):
        """多代摘要：覆盖集合随代际累积，两代分享都不复活。"""
        store = SessionStore(tmp_path / "session.db")
        compaction = self._compaction(tmp_path / "c.db")
        provider = CapturingProvider(["嗯。", "一。", "二。"])

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             compaction=compaction)
            await loop.handle_message(_user_msg("在吗"))
            out1 = await loop.handle_message(_share_msg("一代分享AAA",
                                                        "w:gen:1"))
            await _dispatch_delivered(bus, out1)
            await loop.handle_message(_user_msg("甲" * 90))  # 触发第一代
            out2 = await loop.handle_message(_share_msg("二代分享BBB",
                                                        "w:gen:2"))
            await _dispatch_delivered(bus, out2)
            await loop.handle_message(_user_msg("乙" * 90))  # 触发第二代
            bus.stop()
            return out1, out2

        out1, out2 = asyncio.run(flow())
        checkpoint = compaction.latest(CHANNEL, session_key="qqbot:c2c:owner")
        assert out1.seq in checkpoint.covered_seqs
        assert out2.seq in checkpoint.covered_seqs, "覆盖集合必须继承累积"
        texts = "".join(str(e.text) for e in store.load_history(CHANNEL))
        # 事件行仍在（审计面），恢复/对账读端不再回放
        assert "一代分享AAA" in texts


class TestTurnScopeConcurrency:
    """§3.2：运行期工具的权限范围来自每回合上下文（ContextVar）——
    并发 handle_message 互不串范围。"""

    def test_concurrent_turns_keep_own_scope(self, tmp_path):
        import agent.loop as loop_mod

        store = SessionStore(tmp_path / "session.db")
        seen_scopes = {}

        class SlowProvider(CapturingProvider):
            def __init__(self):
                super().__init__(["嗯。", "好。"])

            async def chat(self, **kwargs):
                scope = loop_mod.current_turn_scope()
                last_msg = str(kwargs["messages"][-1]["content"])
                await asyncio.sleep(0.05)
                seen_scopes[last_msg] = scope
                return await super().chat(**kwargs)

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=SlowProvider(),
                             tools=ToolRegistry(), session_store=store)
            owner_msg = _user_msg("owner 的问题")
            other_msg = InboundMessage(channel=CHANNEL, sender="other",
                                       chat_id="c2c:other",
                                       content="other 的问题")
            await asyncio.gather(loop.handle_message(owner_msg),
                                 loop.handle_message(other_msg))
            bus.stop()

        asyncio.run(flow())
        assert seen_scopes["owner 的问题"] == (CHANNEL, CHAT)
        assert seen_scopes["other 的问题"] == (CHANNEL, "c2c:other")

    def test_no_active_turn_scope_is_none(self):
        import agent.loop as loop_mod
        assert loop_mod.current_turn_scope() is None


class TestUndoTargetScoping:
    """多目标同渠道：/undo 只删当前目标末轮（不碰他方事件行）。"""

    def test_undo_only_touches_own_target(self, tmp_path):
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["答owner。", "答other。"])

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store)
            await loop.handle_message(_user_msg("owner 第一轮"))
            await loop.handle_message(InboundMessage(
                channel=CHANNEL, sender="other", chat_id="c2c:other",
                content="other 第一轮"))
            out = await loop.handle_message(_user_msg("/undo"))
            bus.stop()
            return out

        out = asyncio.run(flow())
        assert "已撤销" in out.text
        texts = [e.text for e in store.load_history(CHANNEL)]
        assert "owner 第一轮" not in texts
        assert "答owner。" not in texts
        assert "other 第一轮" in texts, "他方目标事件行不得被误删"
        assert "答other。" in texts


class TestInFlightQuotaByDate:
    """step2：在途额度按日期计算——陈旧滞留不永久封锁后续日。"""

    def test_stale_in_flight_released_next_day(self, tmp_path):
        from datetime import datetime
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")
        day1 = datetime(2026, 10, 12, 9, 0, 0).timestamp()
        ledger.prepare("w:stale:1", source="wake", now=day1)
        ledger.mark_generated("w:stale:1", now=day1)
        assert ledger.in_flight("wake", today="2026-10-12") == 1
        assert ledger.in_flight("wake", today="2026-10-13") == 0, \
            "跨日后陈旧在途不再占用当日额度"
        # 兼容面：不给 today 保持全量语义
        assert ledger.in_flight("wake") == 1


class TestShareRecallEventsBacked:
    """检索工具以事件库为身份权威：正文缓存淘汰后仍能查回发送事实
    （谁发送、何时投递）；失败/他方不可见。"""

    def _loop(self, store, ledger):
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=CapturingProvider(),
                         tools=ToolRegistry(), session_store=store,
                         expression_ledger=ledger)
        return loop, bus

    def _send(self, loop, expr_id, chat, text):
        return loop.handle_message(InboundMessage(
            channel=CHANNEL, sender="wake", chat_id=chat, content=text,
            metadata={"programmatic": True, "expression_id": expr_id,
                      "source_kind": "wake", "final_expression": True}))

    def test_recall_after_cache_prune(self, tmp_path):
        from agent.tools.share_recall import ShareRecallTool
        store = SessionStore(tmp_path / "session.db")
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")

        async def flow():
            loop, bus = self._loop(store, ledger)
            out = await self._send(loop, "w:ev:1", CHAT, "事件权威分享MEMO")
            await _dispatch_delivered(bus, out)
            out_f = await self._send(loop, "w:ev:2", CHAT, "失败分享NOPE")
            await _dispatch_delivered(bus, out_f, fail=True)
            # 淘汰正文缓存（时间锚更新 → 两行被整表挤出）
            base = time.time()
            for i in range(205):
                ledger.record_share_context(
                    f"w:fill:{i}", source="wake", channel="telegram",
                    chat_id=f"t:{i}", content=f"填充 {i}",
                    now=base + 1 + i)
                ledger.mark_share_delivered(
                    f"w:fill:{i}", channel="telegram", chat_id=f"t:{i}",
                    seq=i + 1, now=base + 1.5 + i)
            bus.stop()
            return out

        out = asyncio.run(flow())
        assert ledger.get_share("w:ev:1") is None, "正文缓存行应已被淘汰"
        tool = ShareRecallTool(
            ledger, target_provider=lambda: (CHANNEL, CHAT),
            session_store=store)
        got = asyncio.run(tool.execute(query="事件权威分享MEMO"))
        assert "事件权威分享MEMO" in got, "缓存淘汰后事件读端仍可查回"
        assert f"seq={out.seq}" in got and "投递时间" in got
        # 他方目标不可见
        tool_other = ShareRecallTool(
            ledger, target_provider=lambda: (CHANNEL, "c2c:other"),
            session_store=store)
        got = asyncio.run(tool_other.execute(query="MEMO"))
        assert "事件权威分享MEMO" not in got, "他方目标不得查回该分享"
        assert "共 " not in got or "共 0" in got
        # 失败分享不可见（事件行 delivery_failed）
        got = asyncio.run(tool.execute(query="NOPE"))
        assert "失败分享NOPE" not in got, "失败分享不得被检索"
        assert "共 0" not in got  # 未找到话术而非零条清单


class TestLifecycleMatrix:
    """验收矩阵「生命周期/顺序」补遗：工具链期间到回执（tool 配对保
    持合法）与事件清理后检索不复活。"""

    def test_receipt_during_tool_chain_keeps_pairing(self, tmp_path):
        """分享回执在回合工具链进行中到达：有序插入不切断 assistant
        (tool_calls)/tool 配对，seq 单调，provider 输入合法。"""
        store = SessionStore(tmp_path / "session.db")

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=CapturingProvider(["嗯。"]),
                             tools=ToolRegistry(), session_store=store)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg("链中分享MMM",
                                                       "w:chain:1"))
            # 模拟回合进行中的内存形态：user(seq) → assistant(tool_calls)
            # → tool（seq=None，未落事件存储）
            history = loop._history["qqbot:c2c:owner"]
            seqs = loop._seqs["qqbot:c2c:owner"]
            # 在途 user 消息已落事件（seq=4），随后进入工具链
            history.append({"role": "user", "content": "帮我查一下"})
            seqs.append(4)
            history.append({"role": "assistant", "content": "",
                            "tool_calls": [{"id": "t1", "type": "function",
                                            "function": {"name": "x",
                                                         "arguments": "{}"}}]})
            seqs.append(None)
            history.append({"role": "tool", "tool_call_id": "t1",
                            "content": "ok"})
            seqs.append(None)
            # 工具链期间回执到达
            await loop._on_share_receipt("w:chain:1", "delivered")
            from agent.loop import _repair_tool_pairing
            repaired = _repair_tool_pairing(history)
            assert repaired == history, "插入不得破坏 tool 配对"
            known = [s for s in seqs if s is not None]
            assert known == sorted(known), "seq 全程有序"
            texts = [str(m.get("content")) for m in history]
            assert any("链中分享MMM" in t for t in texts)
            # 插入点在 tool 链之前（seq 有序），tool 组保持相邻
            share_at = next(i for i, t in enumerate(texts)
                            if "链中分享MMM" in t)
            tc_at = next(i for i, m in enumerate(history)
                         if m.get("tool_calls"))
            assert share_at < tc_at
            bus.stop()
            return out

        asyncio.run(flow())

    def test_undo_removed_share_not_resurrected_by_recall(self, tmp_path):
        """/undo 删除分享事件后：检索工具不得经正文缓存复活（事件库
        在场即权威；缓存行残存不入选）。"""
        from agent.tools.share_recall import ShareRecallTool
        store = SessionStore(tmp_path / "session.db")
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=CapturingProvider(["嗯。"]),
                             tools=ToolRegistry(), session_store=store,
                             expression_ledger=ledger)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg("被撤销分享ZZZ",
                                                       "w:undo:1"))
            await _dispatch_delivered(bus, out)
            bus.stop()
            return out

        out = asyncio.run(flow())
        # /undo：删末轮（user + 分享 assistant 事件行）
        store.delete_last_turn(CHANNEL, chat_id=CHAT)
        events = store.load_history(CHANNEL)
        assert not any("被撤销分享ZZZ" in e.text for e in events), \
            "事件行已删除"
        assert ledger.get_share("w:undo:1") is not None, \
            "正文缓存行残存（前置条件）"
        tool = ShareRecallTool(
            ledger, target_provider=lambda: (CHANNEL, CHAT),
            session_store=store)
        got = asyncio.run(tool.execute(query="ZZZ"))
        assert "没有找到" in got and "原文：" not in got,             "已删除事件不得复活（拒绝而非清单）"
        got = asyncio.run(tool.execute(expression_id="w:undo:1"))
        assert "没有找到本会话可查" in got, "精确 ID 同样不复活"
        # 恢复/对账同样不复活（事件行不存在）
        async def flow2():
            bus2 = MessageBus()
            loop2 = AgentLoop(bus=bus2, provider=CapturingProvider(),
                              tools=ToolRegistry(), session_store=store,
                              expression_ledger=ledger)
            await loop2.handle_message(_user_msg("还在吗"))
            bus2.stop()

        asyncio.run(flow2())
