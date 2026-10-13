"""身份、回执与检索收口套件（PLAN-proactive-identity-receipt-closure
步骤 1 失败测试 + 全部必测场景；全离线，FakeProvider，固定断言不含
真实时钟依赖）。

复现第三轮 REVIEW 的三个确定遗漏：
- P1：删除 A 后 seq 被 B 复用，A 的迟到回执把 B 标为 delivered；
- P2：成功分享进摘要后，重复 delivered 回执重新插入原文；
- P3：query 只命中标题/摘要时，事件真实存在仍返回未找到；
- 旧缓存按 (channel,seq) 回填把复用 seq 的新行误关联为旧分享。

以及设计一~四的必测场景（seq 永不复用、表达身份不复用、删除不
复活、v0 覆盖集合身份歧义、LIKE 字面转义、持久来源标题检索）。
"""
from __future__ import annotations

import asyncio
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from agent.compaction import (
    CompactionCheckpoint,
    CompactionConfig,
    CompactionManager,
    CompactionStore,
)
from agent.expression_delivery import ExpressionDeliveryLedger
from agent.loop import AgentLoop
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

CHANNEL = "qqbot"
CHAT = "c2c:owner"
CHAT_A = "c2c:a"
CHAT_B = "c2c:b"

ORCA_SHARE = "刚又刷到那条虎鲸新闻，十七天的坚持更像是不肯撒手。"
SHARE_A = "分享AAA目标a"
SHARE_B = "分享BBB目标b"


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


def _user_msg(content: str, chat: str = CHAT) -> InboundMessage:
    return InboundMessage(channel=CHANNEL, sender="owner", chat_id=chat,
                          content=content)


def _share_msg(content: str, expr_id: str, chat: str = CHAT,
               extra_meta: dict | None = None) -> InboundMessage:
    meta = {"programmatic": True, "expression_id": expr_id,
            "source_kind": "wake", "final_expression": True}
    if extra_meta:
        meta.update(extra_meta)
    return InboundMessage(channel=CHANNEL, sender="wake", chat_id=chat,
                          content=content, metadata=meta)


async def _dispatch_delivered(bus: MessageBus, out, fail: bool = False) -> None:
    """真实回执流（同 test_proactive_continuity 手法）。"""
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


# ── P1：删除 A 后 seq 复用，迟到回执不得结算他条 ──────────────────

class TestP1SeqReuseLateReceipt:
    def test_late_receipt_of_deleted_share_never_settles_reused_seq(
            self, tmp_path):
        """pending A 删除 → 另一目标 pending B 复用同号 → A 迟到
        delivered：B 仍 pending；A 不复活；无跨目标状态修改。"""
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["嗯。", "嗯。", "嗯。"])

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store)
            # 目标 a：普通回合（seq1/2）；目标 b：普通回合（seq3/4）
            await loop.handle_message(_user_msg("在吗", chat=CHAT_A))
            await loop.handle_message(_user_msg("在吗", chat=CHAT_B))
            # 目标 a：pending 分享 A（seq5）
            out_a = await loop.handle_message(
                _share_msg(SHARE_A, "w:p1:a", chat=CHAT_A))
            seq_a = out_a.seq
            assert seq_a is not None
            # /undo 删除 a 的末轮（含 A 的事件行）——旧分配器按存活行
            # MAX(seq) 回退到 4
            deleted = store.delete_last_turn(CHANNEL, chat_id=CHAT_A)
            assert deleted is not None and seq_a in deleted
            # 目标 b：pending 分享 B——旧分配器把 A 的 seq 分配给 B
            # （复用），B 停在 pending
            out_b = await loop.handle_message(
                _share_msg(SHARE_B, "w:p1:b", chat=CHAT_B))
            bus.stop()
            return out_a, out_b

        out_a, out_b = asyncio.run(flow())
        # seq 永不复用：B 的序号必须严格大于 A 曾经用过的序号
        assert out_b.seq > out_a.seq, \
            f"seq 被复用：A={out_a.seq} B={out_b.seq}"

        # A 的迟到 delivered 回执到达
        async def flow2():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=CapturingProvider(),
                             tools=ToolRegistry(), session_store=store)
            await loop._on_share_receipt("w:p1:a", "delivered")
            # b 的下一回合：provider 输入面验证
            await loop.handle_message(_user_msg("B 说了啥", chat=CHAT_B))
            bus.stop()
            return loop

        loop = asyncio.run(flow2())
        rows = {e.seq: e for e in store.load_history(CHANNEL)}
        # B 仍 pending：A 的迟到回执没有跨目标改写 B 的状态
        b_row = rows[out_b.seq]
        assert b_row.expression_id == "w:p1:b"
        assert b_row.delivery_status == "pending", \
            f"B 被误标 delivered（实际 {b_row.delivery_status}）"
        assert b_row.delivered_at is None
        # A 不复活：事件行不存在，a 的会话缓存（含恢复面）无 A 正文
        assert not any(SHARE_A in (e.text or "") for e in rows.values())
        a_h, _ = loop._restore_history(CHANNEL, session_key=f"{CHANNEL}:{CHAT_A}")
        assert not any(SHARE_A in str(m.get("content")) for m in a_h)
        # b 的 provider 输入不含任何被误标投递的分享
        ask = provider.turns[-1]["messages"]
        assert not any(m.get("role") == "assistant"
                       and SHARE_A in str(m.get("content")) for m in ask)


# ── seq 永不复用与表达身份唯一 ────────────────────────────────────

class TestSeqAndIdentityAllocation:
    def test_seq_strictly_advances_across_delete_and_restart(self, tmp_path):
        """删除尾事件→重新写事件→重启后再写：seq 严格推进（含重启后
        新 store 实例）。"""
        db = tmp_path / "session.db"
        store = SessionStore(db)

        def append(role, text, **kw):
            from agent.outbound import OutboundMessage
            return store.append_event(OutboundMessage(
                channel=CHANNEL, role=role, text=text, **kw))

        e1 = append("user", "一")
        e2 = append("assistant", "二", delivery_status="delivered")
        assert (e1.seq, e2.seq) == (1, 2)
        store.delete_last_turn(CHANNEL)
        e3 = append("user", "三")
        assert e3.seq > e2.seq, "删除后 seq 被回退复用"
        store.close()
        # 重启（新实例）：高水位不丢
        store2 = SessionStore(db)
        from agent.outbound import OutboundMessage
        e4 = store2.append_event(OutboundMessage(
            channel=CHANNEL, role="assistant", text="四",
            delivery_status="delivered"))
        assert e4.seq > e3.seq, "重启后 seq 高水位丢失"
        store2.close()

    def test_expression_id_not_reusable_after_deletion(self, tmp_path):
        """删除后的表达身份不得绑定新分享（删除标记/身份表去重）。"""
        store = SessionStore(tmp_path / "session.db")

        def share(text, expr):
            from agent.outbound import OutboundMessage
            return store.append_event(OutboundMessage(
                channel=CHANNEL, role="assistant", text=text,
                chat_id=CHAT), event_kind="share", expression_id=expr)

        share("第一条", "w:idup:1")
        store.delete_last_turn(CHANNEL)
        try:
            share("复用同表达 ID 的新分享", "w:idup:1")
        except ValueError:
            pass  # 期望：fail-loud 拒绝复用
        else:
            rows = store.load_history(CHANNEL)
            assert not any("复用同表达 ID" in (e.text or "")
                           for e in rows), \
                "已删除的表达身份被静默复用"
        finally:
            store.close()


# ── P2：真 checkpoint 后重复回执不得复活原文 ─────────────────────

class TestP2DuplicateReceiptAfterCheckpoint:
    def _compaction(self, db_path):
        return CompactionManager(
            CompactionStore(db_path),
            CompactionConfig(context_window_tokens=60,
                             soft_limit_ratio=0.74,
                             keep_recent_tokens=12,
                             summary_max_tokens=64))

    def test_duplicate_receipt_after_checkpoint_no_resurrection(
            self, tmp_path):
        """成功分享进摘要 → 真 checkpoint → 恢复 → 对账不复活（既有
        语义）→ 重复 delivered 回执：原文不插回、成功时间不改变、覆
        盖集合不倒退。"""
        store = SessionStore(tmp_path / "session.db")
        compaction = self._compaction(tmp_path / "c.db")
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")
        provider = CapturingProvider(["嗯。", "回复甲。", "回复乙。"])

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             compaction=compaction, expression_ledger=ledger)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(ORCA_SHARE,
                                                       "w:p2:1"))
            await _dispatch_delivered(bus, out)
            await loop.handle_message(_user_msg("甲" * 80))   # 触发压缩
            await loop.handle_message(_user_msg("乙" * 80))
            bus.stop()
            return out, loop

        out, loop = asyncio.run(flow())
        cp = compaction.latest(CHANNEL, session_key=f"{CHANNEL}:{CHAT}")
        assert cp is not None and out.seq in cp.covered_seqs
        delivered_before = [e.delivered_at for e in store.load_history(
            CHANNEL) if e.expression_id == "w:p2:1"][0]
        assert delivered_before

        # 恢复（新 loop，真实 on_restore）→ 对账（不复活）→ 重复回执
        provider2 = CapturingProvider(["好的。"])

        async def flow2():
            bus2 = MessageBus()
            store2 = SessionStore(tmp_path / "session.db")
            loop2 = AgentLoop(bus=bus2, provider=provider2,
                              tools=ToolRegistry(), session_store=store2,
                              compaction=self._compaction(tmp_path / "c.db"),
                              expression_ledger=ledger)
            await loop2.handle_message(_user_msg("我回来了"))
            loop2._reconcile_delivered_shares(_user_msg("再问", chat=CHAT))
            # 同一 expression 的重复 delivered 回执（快路径）
            await loop2._on_share_receipt("w:p2:1", "delivered")
            # 再来一次对账：仍不复活
            loop2._reconcile_delivered_shares(_user_msg("三问", chat=CHAT))
            bus2.stop()
            return loop2

        loop2 = asyncio.run(flow2())
        for ask in provider2.turns:
            hits = [m for m in ask["messages"]
                    if m.get("role") == "assistant"
                    and ORCA_SHARE in str(m.get("content"))]
            assert not hits, "已摘要分享经对账/重复回执复活"
        # 持久状态：成功时间不变、覆盖集合不倒退
        row = [e for e in store.load_history(CHANNEL)
               if e.expression_id == "w:p2:1"][0]
        assert row.delivered_at == delivered_before
        cp2 = compaction.latest(CHANNEL, session_key=f"{CHANNEL}:{CHAT}")
        assert out.seq in cp2.covered_seqs
        assert ORCA_SHARE in (cp2.summary or "") or cp2.summary, \
            "摘要仍覆盖该分享（集合无倒退）"
        # 覆盖身份（精确表达集合）已在 checkpoint 上持久
        assert "w:p2:1" in (cp2.covered_expression_ids or ()), \
            "checkpoint 必须持久记录 covered_expression_ids"

    def test_summary_failure_does_not_advance_coverage(self, tmp_path):
        """摘要失败（空摘要）：不落盘、覆盖身份不推进、前缀不误删。"""
        store = SessionStore(tmp_path / "session.db")
        compaction = CompactionManager(
            CompactionStore(tmp_path / "c.db"),
            CompactionConfig(context_window_tokens=60,
                             soft_limit_ratio=0.74,
                             keep_recent_tokens=12,
                             summary_max_tokens=64))
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")

        class NoSummaryProvider(CapturingProvider):
            async def chat(self, *, messages, tools, model, max_tokens,
                           system, **kwargs):
                if "压缩长对话历史为上下文摘要" in str(
                        messages[-1].get("content")):
                    return SimpleNamespace(tool_calls=None, content="")
                return await super().chat(
                    messages=messages, tools=tools, model=model,
                    max_tokens=max_tokens, system=system, **kwargs)

        provider = NoSummaryProvider(["嗯。", "回复甲。"])

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             compaction=compaction, expression_ledger=ledger)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(ORCA_SHARE, "w:sf:1"))
            await _dispatch_delivered(bus, out)
            await loop.handle_message(_user_msg("甲" * 90))
            bus.stop()
            return out, loop

        out, loop = asyncio.run(flow())
        assert compaction.latest(CHANNEL,
                                 session_key=f"{CHANNEL}:{CHAT}") is None, \
            "摘要失败不得落盘 checkpoint"
        texts = [str(m.get("content"))
                 for m in loop._history[f"{CHANNEL}:{CHAT}"]]
        assert any(ORCA_SHARE in t for t in texts), "前缀不得被误删"


# ── v0 覆盖集合身份歧义 ──────────────────────────────────────────

class TestLegacyCoveredSeqsAmbiguity:
    def _seed_legacy(self, db: Path, share_seq: int, text: str,
                     created_at: str, delivered: bool) -> None:
        """直接构造旧形态行（复用 seq 的同号新事件，绕过分配器）。"""
        conn = sqlite3.connect(str(db))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                seq INTEGER, channel TEXT, role TEXT, content TEXT,
                delivery_status TEXT, created_at TEXT, chat_id TEXT,
                event_kind TEXT, expression_id TEXT, delivered_at TEXT)""")
        conn.execute(
            "INSERT INTO events (seq, channel, role, content,"
            " delivery_status, created_at, chat_id, event_kind,"
            " expression_id, delivered_at) VALUES (1, ?, 'user', '旧消息',"
            " 'received', '2026-10-01T00:00:00', ?, NULL, NULL, NULL)",
            (CHANNEL, CHAT))
        conn.execute(
            "INSERT INTO events (seq, channel, role, content,"
            " delivery_status, created_at, chat_id, event_kind,"
            " expression_id, delivered_at) VALUES (?, ?, 'assistant', ?,"
            " ?, ?, ?, 'share', 'w:v0:1', ?)",
            (share_seq, CHANNEL, text,
             "delivered" if delivered else "pending",
             created_at, CHAT,
             created_at if delivered else None))
        conn.commit()
        conn.close()

    def _v0_checkpoint_saved(self, db_path: Path, covered_seq: int):
        store = CompactionStore(db_path)
        store.save(CompactionCheckpoint(
            channel=CHANNEL, summary="旧摘要内容", source_from_seq=99,
            session_key=f"{CHANNEL}:{CHAT}", covered_seqs=(covered_seq,),
            created_at="2026-10-01T00:00:00", coverage_version=0))
        store.close()

    def test_same_seq_new_event_not_treated_as_covered(self, tmp_path):
        """旧 checkpoint 只有 covered_seqs：同号新事件（创建晚于
        checkpoint）不得被当作旧摘要已覆盖内容——晚到的 delivered 必
        须照常补入。"""
        db = tmp_path / "session.db"
        cp_db = tmp_path / "c.db"
        self._v0_checkpoint_saved(cp_db, covered_seq=2)
        # 同号新事件：2026-10-12 创建（晚于 checkpoint 的 10-01）
        self._seed_legacy(db, share_seq=2, text="同号新分享NEW",
                          created_at="2026-10-12T08:00:00", delivered=True)
        compaction = CompactionManager(
            CompactionStore(cp_db),
            CompactionConfig(context_window_tokens=10**9,
                             soft_limit_ratio=0.99,
                             keep_recent_tokens=1,
                             summary_max_tokens=64))
        provider = CapturingProvider(["好的。"])

        async def flow():
            bus = MessageBus()
            store = SessionStore(db)
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             compaction=compaction)
            await loop.handle_message(_user_msg("回来了"))
            bus.stop()

        asyncio.run(flow())
        ask = provider.turns[-1]["messages"]
        assert any(m.get("role") == "assistant"
                   and "同号新分享NEW" in str(m.get("content"))
                   for m in ask), \
            "同号新事件被旧 covered_seqs 误判为已覆盖（身份歧义）"

    def test_genuinely_old_covered_share_stays_summarized(self, tmp_path):
        """v0 checkpoint：真正早于 checkpoint 的 share 行（同号且归属
        可信）仍按已摘要处理，对账不复活。"""
        db = tmp_path / "session.db"
        cp_db = tmp_path / "c.db"
        self._v0_checkpoint_saved(cp_db, covered_seq=2)
        # 早于 checkpoint（10-01）创建的 share 行
        self._seed_legacy(db, share_seq=2, text="旧摘要里的分享OLD",
                          created_at="2026-09-30T08:00:00", delivered=True)
        compaction = CompactionManager(
            CompactionStore(cp_db),
            CompactionConfig(context_window_tokens=10**9,
                             soft_limit_ratio=0.99,
                             keep_recent_tokens=1,
                             summary_max_tokens=64))
        provider = CapturingProvider(["好的。"])

        async def flow():
            bus = MessageBus()
            store = SessionStore(db)
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             compaction=compaction)
            await loop.handle_message(_user_msg("回来了"))
            loop._reconcile_delivered_shares(_user_msg("再问", chat=CHAT))
            bus.stop()

        asyncio.run(flow())
        ask = provider.turns[-1]["messages"]
        assert not any(m.get("role") == "assistant"
                       and "旧摘要里的分享OLD" in str(m.get("content"))
                       for m in ask), "真正已摘要的旧分享被对账复活"


# ── P3：标题/摘要关键词查询 ──────────────────────────────────────

class TestP3TitleOnlySearch:
    def _prepared(self, tmp_path):
        store = SessionStore(tmp_path / "session.db")
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")
        provider = CapturingProvider(["嗯。"])
        return store, ledger, provider

    def test_title_only_query_finds_existing_share(self, tmp_path):
        """事件正文无关键词、标题命中：真实存在、目标正确且成功的分
        享必须返回（第三轮 P3 复现）。"""
        store, ledger, provider = self._prepared(tmp_path)

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             expression_ledger=ledger)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(
                "这一条正文里完全没有那个关键词。", "w:p3:1",
                extra_meta={"share_title": "TITLE_ONLY_KEY",
                            "share_summary": "",
                            "share_source_ref": "mail_p3"}))
            await _dispatch_delivered(bus, out)
            bus.stop()
            return out

        asyncio.run(flow())
        from agent.tools.share_recall import ShareRecallTool
        tool = ShareRecallTool(ledger,
                               target_provider=lambda: (CHANNEL, CHAT),
                               session_store=store)
        got = asyncio.run(tool.execute(query="TITLE_ONLY_KEY"))
        assert "TITLE_ONLY_KEY" in got or "w:p3:1" in got, \
            f"title-only 查询未返回真实存在的分享：{got}"
        assert "没有找到" not in got

    def test_title_only_rejects_deleted_failed_and_other_target(
            self, tmp_path):
        """title-only 命中已删除/失败/他方事件：不返回、不泄漏存在性
        （持久来源行在场也一样）。"""
        store, ledger, provider = self._prepared(tmp_path)

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             expression_ledger=ledger)
            await loop.handle_message(_user_msg("在吗"))
            ok = await loop.handle_message(_share_msg(
                "正常分享正文。", "w:p3:ok",
                extra_meta={"share_title": "删除我标题DEL"}))
            await _dispatch_delivered(bus, ok)
            gone = await loop.handle_message(_share_msg(
                "被删除分享正文。", "w:p3:gone",
                extra_meta={"share_title": "_deleted_TITLE_KEY"}))
            await _dispatch_delivered(bus, gone)
            store.delete_last_turn(CHANNEL, chat_id=CHAT)  # 删除末轮（gone）
            failed = await loop.handle_message(_share_msg(
                "失败分享正文。", "w:p3:fail",
                extra_meta={"share_title": "_failed_TITLE_KEY_"}))
            await _dispatch_delivered(bus, failed, fail=True)
            other = await loop.handle_message(_share_msg(
                "他方分享正文。", "w:p3:other", chat="c2c:other",
                extra_meta={"share_title": "_other_TITLE_KEY_x"}))
            await _dispatch_delivered(bus, other)
            bus.stop()

        asyncio.run(flow())
        from agent.tools.share_recall import ShareRecallTool
        tool = ShareRecallTool(ledger,
                               target_provider=lambda: (CHANNEL, CHAT),
                               session_store=store)
        for key in ("_deleted_TITLE_KEY", "_failed_TITLE_KEY_",
                    "_other_TITLE_KEY"):
            got = asyncio.run(tool.execute(query=key))
            assert "没有找到" in got, f"{key} 命中了不可见分享：{got}"
        # 正向对照：已删除分享的标题不再可见；存活分享标题可查
        got = asyncio.run(tool.execute(query="删除我标题DEL"))
        assert "w:p3:ok" in got

    def test_like_wildcards_are_literal(self, tmp_path):
        """LIKE 的 %/_ 按字面匹配：普通文本中的下划线/百分号不被当通
        配符（事件库与账本缓存两侧一致）。"""
        store, ledger, provider = self._prepared(tmp_path)

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             expression_ledger=ledger)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(
                "增长100_倍了，置信度50%左右。", "w:like:1"))
            await _dispatch_delivered(bus, out)
            bus.stop()

        asyncio.run(flow())
        from agent.tools.share_recall import ShareRecallTool
        tool = ShareRecallTool(ledger,
                               target_provider=lambda: (CHANNEL, CHAT),
                               session_store=store)
        got = asyncio.run(tool.execute(query="100_倍"))
        assert "w:like:1" in got, "字面下划线查询未命中"
        got = asyncio.run(tool.execute(query="100倍"))
        assert "没有找到" in got, "下划线被当作通配符（误命中）"
        got = asyncio.run(tool.execute(query="50%左右"))
        assert "w:like:1" in got, "字面百分号查询未命中"
        got = asyncio.run(tool.execute(query="50X左右"))
        assert "没有找到" in got, "百分号被当作通配符（误命中）"

    def test_persistent_title_search_survives_cache_prune(self, tmp_path):
        """缓存 ≥202 行淘汰后：持久来源标题查询仍有效、身份隔离不变。"""
        store, ledger, provider = self._prepared(tmp_path)

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             expression_ledger=ledger)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(
                "事件正文里也没有标题词。", "w:persist:1",
                extra_meta={"share_title": "PERSIST_TITLE_XYZ",
                            "share_source_ref": "mail_p"}))
            await _dispatch_delivered(bus, out)
            # 202+ 条填充触发 share_records 整表淘汰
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

        asyncio.run(flow())
        assert ledger.get_share("w:persist:1") is None, "前置：缓存行已淘汰"
        from agent.tools.share_recall import ShareRecallTool
        tool = ShareRecallTool(ledger,
                               target_provider=lambda: (CHANNEL, CHAT),
                               session_store=store)
        got = asyncio.run(tool.execute(query="PERSIST_TITLE_XYZ"))
        assert "w:persist:1" in got, \
            f"缓存淘汰后持久标题查询失效：{got}"
        tool_other = ShareRecallTool(
            ledger, target_provider=lambda: (CHANNEL, "c2c:other"),
            session_store=store)
        got = asyncio.run(tool_other.execute(query="PERSIST_TITLE_XYZ"))
        assert "没有找到" in got, "持久标题查询泄漏到其他目标"


# ── 删除事件后缓存/映射残留：回执/检索/对账均不恢复正文 ──────────

class TestDeletionNoResurrection:
    def test_deleted_share_with_stale_cache_and_mapping(self, tmp_path):
        """删除事件后正文缓存仍在、旧内存映射仍在：迟到回执不写镜像、
        不注入；检索不返回；对账不恢复。"""
        store = SessionStore(tmp_path / "session.db")
        ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")
        provider = CapturingProvider(["嗯。", "在的。"])

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store,
                             expression_ledger=ledger)
            await loop.handle_message(_user_msg("在吗"))
            out = await loop.handle_message(_share_msg(
                "被撤销分享ZZZ", "w:dead:1",
                extra_meta={"share_title": "ZZZ_TITLE"}))
            await _dispatch_delivered(bus, out)
            delivered_before = ledger.get_share("w:dead:1")["delivered_at"]
            # /undo 删除事件行（同真实命令面：内存会话一并驱逐）；
            # share_records 缓存行残存（前置）
            store.delete_last_turn(CHANNEL, chat_id=CHAT)
            loop._history.pop(f"{CHANNEL}:{CHAT}", None)
            loop._seqs.pop(f"{CHANNEL}:{CHAT}", None)
            assert ledger.get_share("w:dead:1") is not None
            # 同一 loop（旧内存映射已消费）+ 新回执（映射丢失形态经持
            # 久面恢复）都不复活
            await loop._on_share_receipt("w:dead:1", "delivered")
            await loop.handle_message(_user_msg("还在吗"))
            loop._reconcile_delivered_shares(_user_msg("再问", chat=CHAT))
            bus.stop()
            return loop, delivered_before

        loop, delivered_before = asyncio.run(flow())
        row = ledger.get_share("w:dead:1")
        # 缓存行允许残存（有界淘汰面），但迟到回执不得翻新已删事件的
        # 镜像（delivered_at 首写保留、不被重写）
        assert row is None or row.get("delivered_at") == delivered_before, \
            "已删除事件经缓存被迟到回执改写镜像"
        for ask in provider.turns:
            assert not any("被撤销分享ZZZ" in str(m.get("content"))
                           for m in ask["messages"]), "正文经回执/对账复活"
        from agent.tools.share_recall import ShareRecallTool
        tool = ShareRecallTool(ledger,
                               target_provider=lambda: (CHANNEL, CHAT),
                               session_store=store)
        got = asyncio.run(tool.execute(query="ZZZ"))
        assert "没有找到" in got and "原文：" not in got
        got = asyncio.run(tool.execute(expression_id="w:dead:1"))
        assert "没有找到本会话可查" in got


# ── 重启后重复/反序回执：与在线快路径同准入 ──────────────────────

class TestRestartReceiptAdmission:
    def test_restart_duplicate_and_reversed_receipts_no_double_insert(
            self, tmp_path):
        store = SessionStore(tmp_path / "session.db")
        provider = CapturingProvider(["嗯。"])

        async def flow():
            bus = MessageBus()
            loop = AgentLoop(bus=bus, provider=provider,
                             tools=ToolRegistry(), session_store=store)
            await loop.handle_message(_user_msg("在吗"))
            out1 = await loop.handle_message(_share_msg("第一条AAA",
                                                        "w:rr:1"))
            out2 = await loop.handle_message(_share_msg("第二条BBB",
                                                        "w:rr:2"))
            await _dispatch_delivered(bus, out1)
            await _dispatch_delivered(bus, out2)
            bus.stop()
            return out1.seq, out2.seq

        seq1, seq2 = asyncio.run(flow())

        # 重启（新 loop）：重复 + 反序回执
        async def flow2():
            bus2 = MessageBus()
            store2 = SessionStore(tmp_path / "session.db")
            loop2 = AgentLoop(bus=bus2, provider=CapturingProvider(),
                              tools=ToolRegistry(), session_store=store2)
            await loop2._on_share_receipt("w:rr:2", "delivered")  # 后发先至
            await loop2._on_share_receipt("w:rr:1", "delivered")
            await loop2._on_share_receipt("w:rr:1", "delivered")  # 重复
            await loop2.handle_message(_user_msg("回来了"))
            loop2._reconcile_delivered_shares(_user_msg("再问", chat=CHAT))
            bus2.stop()
            return loop2

        loop2 = asyncio.run(flow2())
        seqs = loop2._seqs[f"{CHANNEL}:{CHAT}"]
        known = [s for s in seqs if s is not None]
        assert known == sorted(known), "重启后回执乱序/重复破坏 seq 有序"
        assert seqs.count(seq1) == 1 and seqs.count(seq2) == 1, \
            "重复回执导致重复入史"
        texts = [str(m.get("content")) for m in
                 loop2._history[f"{CHANNEL}:{CHAT}"]]
        assert texts.index("第一条AAA") < texts.index("第二条BBB")


# ── 迁移：旧缓存 (channel,seq) 不得误关联复用 seq 的新行 ─────────

TOOL = Path(__file__).resolve().parents[1] / "tools" / \
    "backfill_event_targets.py"


class TestBackfillStableEvidence:
    def _events_db(self, path: Path) -> None:
        conn = sqlite3.connect(str(path))
        conn.execute("""
            CREATE TABLE events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                seq INTEGER, channel TEXT, role TEXT, content TEXT,
                delivery_status TEXT, created_at TEXT, chat_id TEXT,
                event_kind TEXT, expression_id TEXT, delivered_at TEXT)""")
        rows = [
            # seq 复用形态：旧分享 seq=4 已删，新普通回复占 seq=4
            (1, CHANNEL, "user", "旧的用户消息", "received",
             "2026-10-01T10:00:00", None, None, None, None),
            (4, CHANNEL, "assistant", "全新的普通回复", "delivered",
             "2026-10-12T09:00:00", None, None, None, None),
            # 正文一致但状态冲突：事件=失败，缓存=已投递成功
            (5, CHANNEL, "assistant", "旧的失败分享", "delivery_failed",
             "2026-10-11T20:00:00", None, None, None, None),
        ]
        conn.executemany(
            "INSERT INTO events (seq, channel, role, content,"
            " delivery_status, created_at, chat_id, event_kind,"
            " expression_id, delivered_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        conn.commit()
        conn.close()

    def _ledger_db(self, path: Path) -> None:
        conn = sqlite3.connect(str(path))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS share_records (
                expression_id TEXT PRIMARY KEY, source TEXT NOT NULL
                  DEFAULT '',
                channel TEXT NOT NULL DEFAULT '', chat_id TEXT NOT NULL
                  DEFAULT '',
                seq INTEGER, content TEXT NOT NULL DEFAULT '',
                source_ref TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                stance TEXT NOT NULL DEFAULT '',
                doubt TEXT NOT NULL DEFAULT '',
                state_id TEXT NOT NULL DEFAULT '',
                intent_id TEXT NOT NULL DEFAULT '',
                prepared_at TEXT NOT NULL, delivered_at TEXT)""")
        conn.executemany(
            "INSERT INTO share_records (expression_id, source, channel,"
            " chat_id, seq, content, prepared_at, delivered_at)"
            " VALUES (?,?,?,?,?,?,?,?)", [
                # (channel,seq)=(qqbot,4) 指向新普通回复行——正文不一致
                ("w:old:reuse", "wake", CHANNEL, "c2c:other", 4,
                 "旧的失败分享", "2026-10-11T20:00:00",
                 "2026-10-11T20:00:05"),
                # 正文一致、但缓存成功 vs 事件失败=状态冲突
                ("w:old:conflict", "wake", CHANNEL, "c2c:other", 5,
                 "旧的失败分享", "2026-10-11T19:00:00",
                 "2026-10-11T19:00:05"),
            ])
        conn.commit()
        conn.close()

    def _run(self, db, ledger_db, *extra):
        return subprocess.run(
            [sys.executable, str(TOOL), "--events", str(db),
             "--ledger", str(ledger_db), *extra],
            capture_output=True, text=True)

    def test_reused_seq_cache_not_bound_to_new_row(self, tmp_path):
        """旧缓存 seq 指向新行、正文不一致：回填拒绝误关联（保持未
        知），dry-run 不写、apply 幂等。"""
        db = tmp_path / "isla.db"
        ledger_db = tmp_path / "expression_delivery.db"
        self._events_db(db)
        self._ledger_db(ledger_db)
        store = SessionStore(db)
        store.close()

        r = self._run(db, ledger_db)  # dry-run
        assert r.returncode == 0, r.stderr
        assert "拒绝" in r.stdout or "rejected" in r.stdout, \
            f"dry-run 未报告拒绝计数：{r.stdout}"
        store = SessionStore(db)
        rows = {e.seq: e for e in store.load_history(CHANNEL)}
        assert rows[4].chat_id is None, "dry-run 不得写库"
        store.close()

        r = self._run(db, ledger_db, "--apply")
        assert r.returncode == 0, r.stderr
        store = SessionStore(db)
        rows = {e.seq: e for e in store.load_history(CHANNEL)}
        # 复用 seq 的新行不得被绑定为旧分享
        assert rows[4].chat_id is None or rows[4].event_kind != "share", \
            "正文不一致的旧缓存把新行误关联为分享"
        store.close()
        # 幂等：重复 apply 不再变化
        r2 = self._run(db, ledger_db, "--apply")
        assert r2.returncode == 0

    def test_status_conflict_keeps_failure_fact(self, tmp_path):
        """正文一致但状态冲突（缓存成功 vs 事件失败）：失败事实不被
        缓存成功时间覆盖；身份可回填但 delivered_at 永不补写。"""
        db = tmp_path / "isla.db"
        ledger_db = tmp_path / "expression_delivery.db"
        self._events_db(db)
        self._ledger_db(ledger_db)
        store = SessionStore(db)
        store.close()
        r = self._run(db, ledger_db, "--apply")
        assert r.returncode == 0, r.stderr
        store = SessionStore(db)
        rows = {e.seq: e for e in store.load_history(CHANNEL)}
        row5 = rows[5]
        assert row5.delivery_status == "delivery_failed", \
            "缓存成功时间覆盖了事件失败事实"
        assert row5.delivered_at is None, "失败事件被补写成功时间"
        store.close()
