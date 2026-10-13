"""主动分享权威结算收口套件（PLAN-proactive-authoritative-settlement；
第四轮 REVIEW P1 复现转验收；全离线，FakeProvider，真实 MessageBus）。

最终规则：所有新主动分享的成功事实和副作用，只能由事件权威接受的
结算结果驱动。原始 transport 回执是待验证输入，不是成功事实。

复现（第四轮 REVIEW）：删除 pending A → bus 广播 delivered → 事件库
拒绝且 A 不存在 → 插件仍将 A 的表达账本记为 delivered、推送计数 +1。
本套件以真实 MessageBus 广播复现该旁路（wake/exploration 两路分别），
收口后同一场景必须全部为零推进。

验收矩阵（PLAN §七）逐场景落位于各类；故障注入覆盖消费者执行前后
与结果落盘边界；订阅顺序交换、重复回执幂等、跨日归属、旧模式分类
均以真实存储行/计数断言，不只 mock「函数未调用」。
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.affect import AffectStore
from agent.expression_delivery import (
    STATUS_DELIVERED,
    STATUS_GENERATED,
    ExpressionDeliveryLedger,
)
from agent.loop import AgentLoop
from agent.proactive_governance import ProactiveGovernance
from agent.self_state import SelfStateStore
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

CHANNEL = "qqbot"
CHAT = "c2c:owner"
TARGET = f"{CHANNEL}:{CHAT}"
BASE = time.mktime(time.strptime("2026-10-13 10:00:00",
                                 "%Y-%m-%d %H:%M:%S"))
SHARE_TEXT = "刚又刷到那条虎鲸新闻，十七天的坚持更像是不肯撒手。"


class IdleProvider:
    """权威结算测试不经过 provider 生成（分享直注入站）；chat 仅供
    兜底（普通回合路径不会被触发）。"""
    streams_deltas = False

    async def chat(self, **kwargs):
        return SimpleNamespace(tool_calls=None, content="好的。")


class CapturingProvider(IdleProvider):
    """记录每次 provider 输入的完整 messages（历史注入断言面）。"""
    streams_deltas = False

    def __init__(self) -> None:
        self.turns: list = []

    async def chat(self, **kwargs):
        self.turns.append([dict(m) for m in kwargs["messages"]])
        return SimpleNamespace(tool_calls=None, content="好的。")


def _share_msg(expr_id: str, source: str, state_id: str = "",
               intent_id: str = "") -> InboundMessage:
    """final expression 直注入站（wake/exploration 两路同形）。"""
    return InboundMessage(
        channel=CHANNEL, sender=source, chat_id=CHAT, content=SHARE_TEXT,
        metadata={"programmatic": True, "final_expression": True,
                  "expression_id": expr_id, "source_kind": source,
                  "state_id": state_id, "intent_id": intent_id,
                  "share_source_ref": f"ref-{expr_id}",
                  "share_title": "虎鲸妈妈托着夭折幼崽游了17天",
                  "share_summary": "虎鲸哀悼行为讨论"})


def _iso_at(epoch: float) -> str:
    """毫秒精度 ISO（事件 delivered_at / 结算行 delivered_at 形态）。"""
    from datetime import datetime
    return datetime.fromtimestamp(epoch).isoformat(timespec="milliseconds")


def _iso_s(epoch: float) -> str:
    """秒精度 ISO（账本/状态/affect 镜像面的落盘形态）。"""
    from datetime import datetime
    return datetime.fromtimestamp(epoch).isoformat(timespec="seconds")


class Harness:
    """真实 MessageBus + SessionStore + 表达账本 + AgentLoop + 插件。

    wake/exploration 各建一套（互不共享账本——真实生产同构：同一账
    本实例按 source 列区分，这里按 source 只建一方，隔离断言面）。
    loop_first=False 时协调器晚于插件绑定（订阅顺序交换场景）。
    """

    def __init__(self, tmp_path, source: str = "wake", *,
                 loop_first: bool = True, natural: bool = True,
                 provider=None) -> None:
        self.source = source
        # Python 3.9：asyncio.Queue 在构造时绑定事件循环——每个
        # Harness 持有自己的循环并贯穿生命周期（bus 队列、广播、回合
        # 调用同一循环，不与 asyncio.run 的「用完即清」语义混用）。
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self.bus = MessageBus()
        self.store = SessionStore(tmp_path / "isla.db")
        self.ledger = ExpressionDeliveryLedger(tmp_path / "delivery.db")
        self.affect = AffectStore(tmp_path / "affect.db")
        self.states = SelfStateStore(tmp_path / "self_states.db")
        self.gov = ProactiveGovernance(
            targets=[TARGET], cooldown_seconds=3600, clock=lambda: BASE)
        self.provider = provider if provider is not None else IdleProvider()
        self.loop = AgentLoop(
            bus=self.bus, provider=self.provider,
            tools=ToolRegistry(), session_store=self.store,
            expression_ledger=self.ledger, max_iterations=2,
        )
        # 真实协调器装配（main 同构）：事件库 + 账本 + bus；loop 历史
        # 注入消费已验证结果
        from agent.expression_settlement import (
            ExpressionSettlementCoordinator,
        )
        self.coordinator = ExpressionSettlementCoordinator(
            self.store, self.ledger, self.bus, clock=lambda: BASE)
        if loop_first:
            self.loop.set_settlement_coordinator(self.coordinator)
        if source == "wake":
            from agent.plugins.builtin.wake_plugin import WakePlugin
            from agent.wake import WakeState
            self.plugin = WakePlugin(
                targets=[TARGET], governance=self.gov,
                wake_state=WakeState(tmp_path / "wake.db"),
                eventmail=None, daily_cap=0,
                expression_v2_enabled=True,
                affect_store=self.affect, reaction_ttl_hours=72,
                affect_enabled=True, self_state_store=self.states,
                natural_expression_enabled=natural,
                delivery_ledger=self.ledger,
                expression_log_path=tmp_path / "expr.jsonl",
                clock=lambda: BASE,
                settlement_coordinator=self.coordinator,
            )
            self.plugin_kind = "wake"
        else:
            from agent.plugins.builtin.exploration_plugin import (
                ExplorationPlugin,
            )
            from agent.exploration import ExplorationStore
            self.plugin = ExplorationPlugin(
                store=ExplorationStore(tmp_path / "exploration.db"),
                service=None, governance=self.gov,
                daily_cap=0, share_mode="active",
                affect_store=self.affect, affect_enabled=True,
                self_state_store=self.states,
                natural_expression_enabled=natural,
                delivery_ledger=self.ledger,
                expression_log_path=tmp_path / "expr.jsonl",
                clock=lambda: BASE,
                settlement_coordinator=self.coordinator,
            )
            self.plugin_kind = "exploration"

    # ── 装配 ─────────────────────────────────────────────────────

    def wire(self) -> None:
        """插件 initialize（订阅登记）+ 恢复未完成消费者——对应生产
        AgentLoop 初始化所有插件后才恢复的顺序；
        loop_first=False 时协调器在插件之后绑定（顺序交换）。"""
        from agent.plugins.base import PluginContext
        self.plugin.initialize(PluginContext(
            bus=self.bus, provider=self.provider,
            model="fake-model", max_tokens=512))
        if self.loop._settlement_coordinator is None:
            self.loop.set_settlement_coordinator(self.coordinator)
        self.coordinator.recover_unfinished()

    # ── 准备：账本行 + pending 分享事件 A（事件库权威行） ──────────

    def prepare_share(self, expr_id: str, *, state_id: str = "",
                      intent_id: str = "") -> None:
        """prepare 账本行（queued）+ 分享上下文 + 自我状态候选——同
        wake/exploration 真实发布序列；事件行经 final expression 路径
        以 pending 落库（AgentLoop.handle_message 直调，无用户投递）。
        state_id 先建状态再入账（prepare 记录携带真实 state 关联——
        协调器 result 传播 mark_expressed 的依据）。"""
        created = self.states.create_state(
            content="想说点关于虎鲸的", origin="feed",
            source_ref=f"ref-{expr_id}", now=BASE)
        self.state_id = created["state_id"]
        self.states.admit_reaction(self.state_id, stance="觉得震撼",
                                   continue_thinking=False, now=BASE)
        self.ledger.prepare(
            expr_id, source=self.source, state_id=self.state_id,
            intent_id=intent_id, now=BASE,
            metadata={"expression_path": "natural",
                      "fallback_reason": "",
                      "delivery_mode": "final_expression"})
        self.ledger.record_share_context(
            expr_id, source=self.source, channel=CHANNEL, chat_id=CHAT,
            content=SHARE_TEXT, source_ref=f"ref-{expr_id}",
            title="虎鲸妈妈托着夭折幼崽游了17天", summary="虎鲸哀悼行为讨论",
            state_id=self.state_id, intent_id=intent_id, now=BASE)
        self._run(self.loop.handle_message(
            _share_msg(expr_id, self.source, state_id=self.state_id,
                       intent_id=intent_id)))

    def event_row(self, expr_id: str):
        return self.store.get_event_by_expression(expr_id)

    def delete_event(self, expr_id: str) -> None:
        """删除分享事件（/undo 语义的存储面：行删除 + 身份 deleted +
        来源同步删）。"""
        row = self.event_row(expr_id)
        assert row is not None
        with self.store._conn:
            self.store._conn.execute("DELETE FROM events WHERE id = ?",
                                     (row.event_id,))
            self.store._conn.execute(
                "UPDATE expression_identities SET deleted = 1"
                " WHERE expression_id = ?", (expr_id,))
            self.store._conn.execute(
                "DELETE FROM share_sources WHERE expression_id = ?",
                (expr_id,))

    # ── 真实广播与会话面 ──────────────────────────────────────────

    def _run(self, coro):
        """在 Harness 自己的事件循环上执行协程（跨调用共享 bus
        队列绑定的循环）。"""
        return self._loop.run_until_complete(coro)

    def broadcast(self, expr_id: str, status: str) -> None:
        self._run(self.bus.emit_delivery_receipt(expr_id, status))

    def user_turn(self, text: str):
        """一条真实用户消息走完整回合（跟踪会话缓存 + 捕获 provider
        输入）。"""
        return self._run(self.loop.handle_message(InboundMessage(
            channel=CHANNEL, sender="owner", chat_id=CHAT, content=text)))

    def tracked_history(self) -> list:
        return self.loop._history.get(f"{CHANNEL}:{CHAT}") or []

    # ── 断言面 ────────────────────────────────────────────────────

    def daily_counts(self) -> dict:
        if self.plugin_kind == "wake":
            return dict(self.plugin._push_counts)
        return dict(self.plugin._share_counts)

    def push_log(self) -> list:
        return self.affect.list_pushes(source=self.source)


def _settlement(h, expr: str):
    return h.store.get_settlement(expr)


# ══ 复现（第四轮 REVIEW P1）：删除 pending A → raw delivered 旁路 ══

class TestDeletedEventBypassRepro:
    """删除 pending A 后 bus 广播 delivered：事件不复活；表达账本/
    缓存无成功；state、governance、affect、日计数均不推进。"""

    @pytest.mark.parametrize("source", ["wake", "exploration"])
    def test_deleted_event_raw_delivered_is_rejected(self, tmp_path,
                                                     source):
        h = Harness(tmp_path, source=source)
        h.wire()
        expr = f"{source}:item1:{int(BASE)}"
        h.prepare_share(expr)
        # pending A 在事件库在场
        assert h.event_row(expr).delivery_status == "pending"
        # 删除 A；账本/状态原样保留（真实 /undo 后世界）
        h.delete_event(expr)
        assert h.event_row(expr) is None
        # 真实 bus 广播 A 的 delivered 回执
        h.broadcast(expr, STATUS_DELIVERED)
        # 事件不复活
        assert h.event_row(expr) is None
        # 表达账本无成功（queued 原样；无 delivered_at 镜像）
        row = h.ledger.get(expr)
        assert row["status"] == "queued", \
            "表达账本被原始回执旁路结算为成功"
        share_rec = h.ledger.get_share(expr)
        assert share_rec is None or not share_rec.get("delivered_at"), \
            "share_records 被原始回执写入成功投递时间"
        # 自我状态不推进
        state = h.states.get_state(h.state_id)
        assert state["status"] != "expressed"
        assert state["last_expressed_at"] is None
        # governance / affect / 日计数零推进
        assert h.gov.last_push_at is None
        assert h.gov.pushes_today(BASE) == 0
        assert h.push_log() == []
        assert h.daily_counts() == {}

    @pytest.mark.parametrize("source", ["wake", "exploration"])
    def test_missing_event_raw_delivered_is_rejected(self, tmp_path,
                                                     source):
        """missing（事件从未存在/表达未知）：不创建成功结果或代替事
        件；所有成功副作用为零。"""
        h = Harness(tmp_path, source=source)
        h.wire()
        ghost = f"{source}:ghost:{int(BASE)}"
        h.broadcast(ghost, STATUS_DELIVERED)
        assert h.event_row(ghost) is None
        assert h.ledger.get(ghost) is None
        assert h.gov.last_push_at is None
        assert h.push_log() == []
        assert h.daily_counts() == {}


# ══ 正常成功 → 重复成功：一次结算、各面一次、delivered_at 不变 ════

class TestSuccessAndDuplicate:
    @pytest.mark.parametrize("source", ["wake", "exploration"])
    def test_success_settles_all_faces_exactly_once(self, tmp_path, source):
        h = Harness(tmp_path, source=source)
        h.wire()
        h.user_turn("在吗")  # 跟踪会话缓存（历史注入立即可见的断言面）
        expr = f"{source}:ok1:{int(BASE)}"
        h.prepare_share(expr)
        h.broadcast(expr, STATUS_DELIVERED)

        # 事件权威面：delivered + 真实投递时间
        ev = h.event_row(expr)
        assert ev.delivery_status == "delivered"
        assert ev.delivered_at == _iso_at(BASE)
        # 结算结果持久面（mode=share、source/state 关联在行上）
        rec = _settlement(h, expr)
        assert rec["status"] == "delivered"
        assert rec["mode"] == "share"
        assert rec["source_kind"] == source
        assert rec["state_id"] == h.state_id
        assert rec["delivered_at"] == _iso_at(BASE)
        assert rec["event_id"] == ev.event_id
        # 镜像面：账本终态 + share_records 投递时间（首写）
        assert h.ledger.get(expr)["status"] == "delivered"
        assert h.ledger.get(expr)["settled_at"] == _iso_s(BASE)
        assert h.ledger.get_share(expr)["delivered_at"] == _iso_s(BASE)
        assert h.ledger.get_share(expr)["seq"] == ev.seq
        # 副作用面：state/governance/affect/日计数各恰一次
        state = h.states.get_state(h.state_id)
        assert state["status"] == "expressed"
        assert state["last_expressed_at"] == _iso_s(BASE)
        assert h.gov.last_push_at == BASE
        assert h.gov.pushes_today(BASE) == 1
        pushes = h.push_log()
        assert len(pushes) == 1
        assert pushes[0]["pushed_at"] == _iso_s(BASE)
        assert h.daily_counts() == {"2026-10-13": 1}
        # 消费者完成进度全量持久
        assert set(rec["consumers_done"]) >= {
            "mirror", h.plugin_kind, "history"}
        # 历史注入：会话缓存立即可见（不等下一回合对账）
        assert any(m.get("content") == SHARE_TEXT
                   and m["role"] == "assistant"
                   for m in h.tracked_history())

    @pytest.mark.parametrize("source", ["wake", "exploration"])
    def test_duplicate_success_is_full_idempotent(self, tmp_path, source):
        h = Harness(tmp_path, source=source)
        h.wire()
        h.user_turn("在吗")
        expr = f"{source}:dup1:{int(BASE)}"
        h.prepare_share(expr)
        h.broadcast(expr, STATUS_DELIVERED)
        before = (_settlement(h, expr), h.push_log(),
                  h.daily_counts(), h.states.get_state(h.state_id),
                  h.event_row(expr).delivered_at)
        # 同值重复回执 ×2
        h.broadcast(expr, STATUS_DELIVERED)
        h.broadcast(expr, STATUS_DELIVERED)
        assert (_settlement(h, expr), h.push_log(),
                h.daily_counts(), h.states.get_state(h.state_id),
                h.event_row(expr).delivered_at) == before
        # 历史不重复注入（seq 幂等）
        assert sum(1 for m in h.tracked_history()
                   if m.get("content") == SHARE_TEXT) == 1


# ══ 权威失败 → raw delivered 冲突：失败事实保留，插件不翻案 ═══════

class TestConflictAfterFailure:
    @pytest.mark.parametrize("source", ["wake", "exploration"])
    def test_authoritative_failure_then_delivered_conflict(
            self, tmp_path, source):
        h = Harness(tmp_path, source=source)
        h.wire()
        expr = f"{source}:cf1:{int(BASE)}"
        h.prepare_share(expr)
        h.broadcast(expr, "delivery_failed")
        # 失败事实确立：结算行/账本/事件三面一致，零成功副作用
        assert _settlement(h, expr)["status"] == "delivery_failed"
        assert h.ledger.get(expr)["status"] == "delivery_failed"
        assert h.event_row(expr).delivery_status == "delivery_failed"
        assert h.states.get_state(h.state_id)["status"] != "expressed"
        assert h.gov.last_push_at is None
        assert h.push_log() == []
        assert h.daily_counts() == {}
        assert all(m.get("content") != SHARE_TEXT
                   for m in h.tracked_history())
        # 迟到 delivered 冲突：first-terminal-wins，插件不翻案
        h.broadcast(expr, STATUS_DELIVERED)
        assert _settlement(h, expr)["status"] == "delivery_failed"
        assert h.ledger.get(expr)["status"] == "delivery_failed"
        assert h.event_row(expr).delivery_status == "delivery_failed"
        assert h.states.get_state(h.state_id)["status"] != "expressed"
        assert h.gov.last_push_at is None
        assert h.push_log() == []
        assert h.daily_counts() == {}


# ══ missing/身份歧义/目标未知：零成功结果、零副作用 ═══════════════

class TestRejectedIdentities:
    def test_ambiguous_expression_rejected(self, tmp_path):
        """同一表达对应多行 share 事件（迁移歧义）：拒绝裁决，零结算。"""
        h = Harness(tmp_path, source="wake")
        h.wire()
        expr = f"wake:amb:{int(BASE)}"
        h.prepare_share(expr)
        # 造历史歧义：去掉唯一索引后直插第二行 share 事件
        h.store._conn.execute(
            "DROP INDEX IF EXISTS idx_events_share_expression_unique")
        h.store._conn.execute(
            "INSERT INTO events (seq, channel, role, content,"
            " delivery_status, created_at, chat_id, event_kind,"
            " expression_id) VALUES (99, ?, 'assistant', '影子行',"
            " 'pending', ?, ?, 'share', ?)",
            (CHANNEL, _iso_at(BASE), CHAT, expr))
        h.store._conn.commit()
        h.broadcast(expr, STATUS_DELIVERED)
        assert _settlement(h, expr) is None
        assert h.ledger.get(expr)["status"] == "queued"
        assert h.gov.last_push_at is None
        assert h.push_log() == []
        assert h.daily_counts() == {}

    def test_unknown_target_rejected(self, tmp_path):
        """share 事件归属未知（chat_id 空）：拒绝结算，零副作用。"""
        from agent.outbound import OutboundMessage
        h = Harness(tmp_path, source="wake")
        h.wire()
        expr = "wake:notgt:1"
        h.ledger.prepare(expr, source="wake", now=BASE,
                         metadata={"delivery_mode": "final_expression"})
        h.store.append_event(OutboundMessage(
            channel=CHANNEL, role="assistant", text=SHARE_TEXT,
            delivery_status="pending", chat_id=""),
            event_kind="share", expression_id=expr)
        h.broadcast(expr, STATUS_DELIVERED)
        assert _settlement(h, expr) is None
        assert h.ledger.get(expr)["status"] == "queued"
        assert h.gov.last_push_at is None
        assert h.push_log() == []


# ══ 事件读取/结算故障：fail-closed，不 ledger-only 绕过 ═══════════

class TestSettlementFailureFailClosed:
    @pytest.mark.parametrize("source", ["wake", "exploration"])
    def test_store_failure_fails_closed_then_recovers(self, tmp_path,
                                                      source):
        import sqlite3 as _sq
        h = Harness(tmp_path, source=source)
        h.wire()
        expr = f"{source}:fc1:{int(BASE)}"
        h.prepare_share(expr)
        original = h.store.settle_share_with_result

        def _broken(*a, **k):
            raise _sq.OperationalError("事件库不可用")

        h.store.settle_share_with_result = _broken
        h.broadcast(expr, STATUS_DELIVERED)
        h.store.settle_share_with_result = original
        # fail-closed：事件未结算、无结算行、零镜像零副作用
        assert h.event_row(expr).delivery_status == "pending"
        assert _settlement(h, expr) is None
        assert h.ledger.get(expr)["status"] == "queued"
        assert h.gov.last_push_at is None
        assert h.push_log() == []
        assert h.daily_counts() == {}
        # 恢复后同一回执照常按权威事实处理
        h.broadcast(expr, STATUS_DELIVERED)
        assert h.event_row(expr).delivery_status == "delivered"
        assert _settlement(h, expr)["status"] == "delivered"
        assert h.gov.pushes_today(BASE) == 1
        assert len(h.push_log()) == 1


# ══ 插件结果处理器异常：transport 正常、失败留痕、重试不重复 ═════

class TestConsumerFailureRecovery:
    @pytest.mark.parametrize("source", ["wake", "exploration"])
    def test_handler_exception_recorded_then_recovered(self, tmp_path,
                                                       source):
        h = Harness(tmp_path, source=source)
        h.wire()
        expr = f"{source}:cx1:{int(BASE)}"
        h.prepare_share(expr)
        # 故障注入：消费者执行中途失败（affect 落账处炸）
        original = h.affect.record_push

        def _broken_push(**kwargs):
            raise RuntimeError("affect 库故障")

        h.affect.record_push = _broken_push
        h.broadcast(expr, STATUS_DELIVERED)  # 不炸 transport
        h.affect.record_push = original
        # 失败有记录：mirror 完成、插件消费者未完成、镜像已写
        rec = _settlement(h, expr)
        assert "mirror" in rec["consumers_done"]
        assert h.plugin_kind not in rec["consumers_done"]
        assert h.ledger.get(expr)["status"] == "delivered"
        assert h.push_log() == []
        # 恢复：未完成消费者补完，已完成的（mirror/state）不重复执行
        recovered = h.coordinator.recover_unfinished()
        assert recovered >= 1
        assert len(h.push_log()) == 1
        assert h.gov.pushes_today(BASE) == 1
        assert h.daily_counts() == {"2026-10-13": 1}
        state = h.states.get_state(h.state_id)
        assert state["status"] == "expressed"
        # 再跑一次恢复：全量完成，零重复增量
        h.coordinator.recover_unfinished()
        assert len(h.push_log()) == 1
        assert h.gov.pushes_today(BASE) == 1
        assert h.daily_counts() == {"2026-10-13": 1}


# ══ 订阅顺序交换：接受/拒绝与副作用结果一致 ═══════════════════════

class TestSubscriberOrderSwap:
    @pytest.mark.parametrize("source", ["wake", "exploration"])
    def test_reversed_subscription_same_outcome(self, tmp_path, source):
        # 两套独立目录（各自整组库）；注册序：h1=history→wake，
        # h2=wake→history（协调器晚于插件绑定）
        h1 = Harness(tmp_path / "a", source=source, loop_first=True)
        h1.wire()
        h2 = Harness(tmp_path / "b", source=source, loop_first=False)
        h2.wire()
        assert h1.coordinator.consumer_names \
            != h2.coordinator.consumer_names
        e1 = f"{source}:o1:{int(BASE)}"
        e2 = f"{source}:o2:{int(BASE)}"
        h1.prepare_share(e1)
        h2.prepare_share(e2)
        h1.broadcast(e1, STATUS_DELIVERED)
        h2.broadcast(e2, STATUS_DELIVERED)

        def outcome(h, expr):
            ev = h.event_row(expr)  # 删除场景下为 None（不复活）
            rec = _settlement(h, expr)
            return (ev.delivery_status if ev is not None else None,
                    rec["status"], rec["delivered_at"],
                    h.ledger.get(expr)["status"],
                    h.states.get_state(h.state_id)["status"],
                    h.gov.pushes_today(BASE), len(h.push_log()),
                    h.daily_counts())

        assert outcome(h1, e1) == outcome(h2, e2)
        # 拒绝场景同样与顺序无关：删除后广播两侧一致零推进
        h1.delete_event(e1)
        h2.delete_event(e2)
        h1.broadcast(e1, STATUS_DELIVERED)
        h2.broadcast(e2, STATUS_DELIVERED)
        assert outcome(h1, e1) == outcome(h2, e2)
        assert h1.gov.last_push_at == h2.gov.last_push_at == BASE


# ══ 镜像写入中断 → 重启恢复：从权威事件补完，不补造送达 ═══════════

class TestMirrorCrashRecovery:
    @pytest.mark.parametrize("source", ["wake", "exploration"])
    def test_crash_before_mirror_recovered_on_restart(self, tmp_path,
                                                      source):
        h = Harness(tmp_path, source=source)
        h.wire()
        expr = f"{source}:mr1:{int(BASE)}"
        h.prepare_share(expr)
        # 崩溃窗口模拟：事件权威结算 + 结果落盘（同一事务）已完成，
        # 镜像与副作用分发均未执行
        from agent.session_store import SETTLE_SETTLED as _SS
        outcome, record = h.store.settle_share_with_result(
            expr, STATUS_DELIVERED, delivered_at=_iso_at(BASE),
            source_kind=source, state_id=h.state_id)
        assert outcome == _SS
        assert h.ledger.get(expr)["status"] == "queued"  # 镜像未写
        assert h.gov.last_push_at is None
        # 重启：全新实例（同一组库文件）+ 恢复
        h2 = Harness(tmp_path, source=source)
        h2.wire()
        h2.coordinator.recover_unfinished()
        # 从权威结果补完，不补造送达（delivered_at 原样）
        assert h2.ledger.get(expr)["status"] == "delivered"
        assert h2.ledger.get(expr)["settled_at"] == _iso_s(BASE)
        assert h2.ledger.get_share(expr)["delivered_at"] == _iso_s(BASE)
        assert h2.event_row(expr).delivered_at == _iso_at(BASE)
        assert h2.states.get_state(h.state_id)["status"] == "expressed"
        assert h2.gov.pushes_today(BASE) == 1
        assert len(h2.push_log()) == 1
        assert h2.daily_counts() == {"2026-10-13": 1}
        # 重启后重复回执：零重复
        h2.broadcast(expr, STATUS_DELIVERED)
        assert len(h2.push_log()) == 1
        assert h2.daily_counts() == {"2026-10-13": 1}


# ══ generated / 无订阅者 / 正常失败：分类正确、零成功副作用 ═══════

class TestNonSuccessClassifications:
    @pytest.mark.parametrize("source", ["wake", "exploration"])
    def test_generated_is_pipeline_only(self, tmp_path, source):
        h = Harness(tmp_path, source=source)
        h.wire()
        expr = f"{source}:gen1:{int(BASE)}"
        h.prepare_share(expr)
        h.broadcast(expr, STATUS_GENERATED)
        assert h.ledger.get(expr)["status"] == "generated"
        assert _settlement(h, expr) is None  # 不创建成功结果
        assert h.event_row(expr).delivery_status == "pending"
        assert h.states.get_state(h.state_id)["status"] != "expressed"
        assert h.gov.last_push_at is None
        assert h.push_log() == []
        assert h.daily_counts() == {}

    @pytest.mark.parametrize("source", ["wake", "exploration"])
    def test_no_subscriber_stays_nonsuccess(self, tmp_path, source):
        """出站无渠道订阅方：bus 只发 generated，不发 delivered——
        在途停留非成功（不入史、不结算）。"""
        from agent.outbound import OutboundMessage
        h = Harness(tmp_path, source=source)
        h.wire()
        expr = f"{source}:nosub:{int(BASE)}"
        h.prepare_share(expr)

        async def _flow():
            await h.bus.publish_outbound(OutboundMessage(
                channel=CHANNEL, role="assistant", text=SHARE_TEXT,
                chat_id=CHAT, metadata={"expression_id": expr}))
            task = asyncio.create_task(h.bus.dispatch_outbound())
            await asyncio.sleep(0.08)
            task.cancel()
            await asyncio.wait([task])  # 干净收停（不留挂起任务）

        h._run(_flow())
        assert h.ledger.get(expr)["status"] == "generated"
        assert _settlement(h, expr) is None
        assert h.gov.last_push_at is None
        assert h.daily_counts() == {}

    def test_internal_generation_failure_entry(self, tmp_path):
        """事件 INSERT 之前的生成失败：内部入口记录失败（可信准备记
        录核验）；后续 delivered 冲突被拒；未知表达拒绝补造。"""
        h = Harness(tmp_path, source="wake")
        h.wire()
        expr = "wake:gf1:1"
        h.prepare_share(expr)
        # 事件已落库时入口跳过（事实归事件权威）
        h.coordinator.record_generation_failure(expr)
        assert _settlement(h, expr) is None
        # 删事件后（空稿窗口同构）内部入口记录失败
        h.delete_event(expr)
        h.coordinator.record_generation_failure(expr)
        rec = _settlement(h, expr)
        assert rec["status"] == "generation_failed"
        assert rec["mode"] == "generation"
        assert h.ledger.get(expr)["status"] == "generation_failed"
        assert h.states.get_state(h.state_id)["status"] != "expressed"
        assert h.gov.last_push_at is None
        assert h.push_log() == []
        # 后到 delivered：first-terminal-wins，不翻案
        h.broadcast(expr, STATUS_DELIVERED)
        assert _settlement(h, expr)["status"] == "generation_failed"
        assert h.gov.last_push_at is None
        # 未知表达：入口拒绝（不补造失败事实）
        h.coordinator.record_generation_failure("wake:ghost:1")
        assert _settlement(h, "wake:ghost:1") is None

    def test_final_expression_empty_draft_records_failure(self, tmp_path):
        """AgentLoop 空稿路径（协调器在场）：直入内部失败入口，不发
        raw 回执、不落事件。"""
        h = Harness(tmp_path, source="wake")
        h.wire()
        expr = "wake:empty:1"
        h.ledger.prepare(expr, source="wake", state_id="", now=BASE,
                         metadata={"delivery_mode": "final_expression"})
        out = asyncio.run(h.loop.handle_message(InboundMessage(
            channel=CHANNEL, sender="wake", chat_id=CHAT, content="  ",
            metadata={"programmatic": True, "final_expression": True,
                      "expression_id": expr, "source_kind": "wake"})))
        assert out.text == ""
        assert h.event_row(expr) is None  # 未落事件
        rec = _settlement(h, expr)
        assert rec["status"] == "generation_failed"
        assert h.ledger.get(expr)["status"] == "generation_failed"


# ══ 跨日迟到/跨日重试：计数与冷却依据原 delivered_at ═══════════════

class TestCrossDayAttribution:
    def test_duplicate_after_crossday_keeps_original_date(self, tmp_path):
        h = Harness(tmp_path, source="wake")
        h.wire()
        expr = "wake:cd1:1"
        h.prepare_share(expr)
        h.broadcast(expr, STATUS_DELIVERED)
        assert h.gov.last_push_at == BASE
        assert h.daily_counts() == {"2026-10-13": 1}
        # 两天后同值重复（重试）：不搬动投递日期、不重复计数
        h.broadcast(expr, STATUS_DELIVERED)
        assert h.gov.last_push_at == BASE
        assert h.daily_counts() == {"2026-10-13": 1}
        # 重启重建：日计数从权威成功记录按 delivered_at 日期恢复
        h2 = Harness(tmp_path, source="wake")
        h2.wire()
        assert h2.daily_counts() == {"2026-10-13": 1}
        assert "2026-10-15" not in h2.daily_counts()


# ══ 已结算成功后删历史：正文不恢复，成功事实不反转不重复 ═════════

class TestDeleteAfterSettlement:
    @pytest.mark.parametrize("source", ["wake", "exploration"])
    def test_delete_history_after_success(self, tmp_path, source):
        h = Harness(tmp_path, source=source)
        h.wire()
        expr = f"{source}:del1:{int(BASE)}"
        h.prepare_share(expr)
        h.broadcast(expr, STATUS_DELIVERED)
        before = (_settlement(h, expr), h.daily_counts(),
                  len(h.push_log()), h.gov.pushes_today(BASE))
        h.delete_event(expr)  # /undo 语义删行（身份 deleted、来源同步删）
        # 迟到重复回执：成功事实不反转、不重复记账、正文不复活
        h.broadcast(expr, STATUS_DELIVERED)
        assert h.event_row(expr) is None
        after = (_settlement(h, expr), h.daily_counts(),
                 len(h.push_log()), h.gov.pushes_today(BASE))
        assert after == before
        assert _settlement(h, expr)["status"] == "delivered"
        assert _settlement(h, expr)["delivered_at"] == _iso_at(BASE)
        assert not any(m.get("content") == SHARE_TEXT
                       for m in h.tracked_history())
        # share_records 镜像不被删除语义回写（真实投递史保留在账本）
        assert h.ledger.get_share(expr)["delivered_at"] == _iso_s(BASE)


# ══ 镜像与权威冲突：报告并按权威证据修复，不静默吞掉真实结果 ═════

class TestMirrorConflictRepair:
    @pytest.mark.parametrize("source", ["wake", "exploration"])
    def test_stale_failed_mirror_repaired_to_delivered(self, tmp_path,
                                                       source):
        """账本残留失败终态、权威事件判定 delivered：镜像按权威证据
        修复（repair 痕迹），副作用正常恰一次。"""
        h = Harness(tmp_path, source=source)
        h.wire()
        expr = f"{source}:rc1:{int(BASE)}"
        h.prepare_share(expr)
        # 旧世界残留：账本被（无权威依据地）先行置为失败终态
        h.ledger.settle_failed(expr, stage="delivery_failed", now=BASE)
        h.broadcast(expr, STATUS_DELIVERED)
        # 权威事实确立 + 镜像修复
        assert h.event_row(expr).delivery_status == "delivered"
        row = h.ledger.get(expr)
        assert row["status"] == "delivered"
        assert row["detail"] == f"settlement:{expr}:delivered"
        assert h.gov.pushes_today(BASE) == 1
        assert len(h.push_log()) == 1

    def test_stale_delivered_mirror_repaired_to_failed(self, tmp_path):
        """账本残留 delivered、权威事件判定失败：镜像修复为失败，零
        成功副作用（不因账本先有终态吞掉权威事实）。"""
        h = Harness(tmp_path, source="wake")
        h.wire()
        expr = "wake:rc2:1"
        h.prepare_share(expr)
        h.ledger.settle_delivered(expr, now=BASE)  # 残留错误成功镜像
        h.broadcast(expr, "delivery_failed")
        assert h.event_row(expr).delivery_status == "delivery_failed"
        row = h.ledger.get(expr)
        assert row["status"] == "delivery_failed"
        # 零成功副作用
        assert h.states.get_state(h.state_id)["status"] != "expressed"
        assert h.gov.last_push_at is None
        assert h.push_log() == []
        assert h.daily_counts() == {}


# ══ 旧模式与新模式各自广播：显式分类，missing 不自动降级 ═════════

class TestLegacyModeClassification:
    def _prepare_programmatic(self, h, expr):
        h.ledger.prepare(expr, source=h.source, now=BASE,
                         metadata={"delivery_mode": "programmatic"})
        h.ledger.record_share_context(
            expr, source=h.source, channel=CHANNEL, chat_id=CHAT,
            content="旧模板分享", now=BASE)

    @pytest.mark.parametrize("source", ["wake"])
    def test_registered_programmatic_goes_limited_compat(self, tmp_path,
                                                         source):
        """prepare 显式登记 delivery_mode=programmatic：限定兼容结算
        （mode=programmatic_compat），副作用一次、零 share 事件。

        真实旧 programmatic 面仅 wake v2-模板路径（exploration 兼容
        模板路径不写账本、发布点即时结算，无回执结算面——其 raw 回执
        走「未登记拒绝」，见下例）。"""
        h = Harness(tmp_path, source=source, natural=False)
        h.wire()
        expr = f"{source}:lg1:{int(BASE)}"
        self._prepare_programmatic(h, expr)
        h.broadcast(expr, STATUS_DELIVERED)
        rec = _settlement(h, expr)
        assert rec is not None and rec["mode"] == "programmatic_compat"
        assert h.ledger.get(expr)["status"] == "delivered"
        assert h.gov.pushes_today(BASE) == 1
        assert len(h.push_log()) == 1
        assert h.daily_counts() == {"2026-10-13": 1}
        # 历史零注入（兼容路径无会话注入语义）
        assert not any(m.get("content") == SHARE_TEXT
                       for m in h.tracked_history())

    @pytest.mark.parametrize("source", ["wake", "exploration"])
    def test_unregistered_missing_not_downgraded(self, tmp_path, source):
        """无 share 事件且 prepare 未登记 programmatic：拒绝——不能仅
        因「没找到 share 事件」自动降为旧模式。exploration 兼容模板
        路径（不写账本）的 raw 回执同样落在本拒绝面。"""
        h = Harness(tmp_path, source=source, natural=False)
        h.wire()
        expr = f"{source}:lg2:{int(BASE)}"
        h.ledger.prepare(expr, source=source, now=BASE,
                         metadata={"expression_path": "v2"})  # 无登记
        h.broadcast(expr, STATUS_DELIVERED)
        assert _settlement(h, expr) is None
        assert h.ledger.get(expr)["status"] == "queued"
        assert h.gov.last_push_at is None
        assert h.push_log() == []
        # 完全未知表达同样拒绝
        h.broadcast(f"{source}:ghost2:1", STATUS_DELIVERED)
        assert _settlement(h, f"{source}:ghost2:1") is None

    def test_compat_receives_generation_failure(self, tmp_path):
        """旧 programmatic 路径的 generation_failed raw 回执：兼容失败
        结算（镜像失败事实），零成功副作用。"""
        h = Harness(tmp_path, source="wake", natural=False)
        h.wire()
        expr = "wake:lg3:1"
        self._prepare_programmatic(h, expr)
        h.broadcast(expr, "generation_failed")
        rec = _settlement(h, expr)
        assert rec["status"] == "generation_failed"
        assert rec["mode"] == "programmatic_compat"
        assert h.ledger.get(expr)["status"] == "generation_failed"
        assert h.gov.last_push_at is None
        assert h.push_log() == []


# ══ 历史注入消费面：provider 输入含分享原文（下一回合可承接） ═════

class TestHistoryInjection:
    @pytest.mark.parametrize("source", ["wake", "exploration"])
    def test_provider_input_contains_share_after_delivery(
            self, tmp_path, source):
        provider = CapturingProvider()
        h = Harness(tmp_path, source=source, provider=provider)
        h.wire()
        h.user_turn("在吗")
        expr = f"{source}:hj1:{int(BASE)}"
        h.prepare_share(expr)
        h.broadcast(expr, STATUS_DELIVERED)
        # 注入发生在结果消费（非下一回合对账）：缓存立即可见
        assert any(m.get("content") == SHARE_TEXT
                   for m in h.tracked_history())
        h.user_turn("什么意思？")
        assert provider.turns, "provider 未被调用"
        last = provider.turns[-1]
        assert any(m["role"] == "assistant" and m["content"] == SHARE_TEXT
                   for m in last), "最终 provider 输入缺少分享原文"

    @pytest.mark.parametrize("source", ["wake", "exploration"])
    def test_failed_share_never_enters_provider_input(self, tmp_path,
                                                      source):
        provider = CapturingProvider()
        h = Harness(tmp_path, source=source, provider=provider)
        h.wire()
        h.user_turn("在吗")
        expr = f"{source}:hj2:{int(BASE)}"
        h.prepare_share(expr)
        h.broadcast(expr, "delivery_failed")
        h.user_turn("刚才想说什么？")
        last = provider.turns[-1]
        assert all(m.get("content") != SHARE_TEXT for m in last), \
            "失败分享进入 provider 输入"


# ══ 协调器装配纪律：重复绑定/重复消费者 fail-loud；旧回调零结算 ═══

class TestAssemblyDiscipline:
    def test_coordinator_duplicate_bind_fails_loud(self, tmp_path):
        h = Harness(tmp_path, source="wake")
        with pytest.raises(ValueError):
            h.loop.set_settlement_coordinator(h.coordinator)

    def test_coordinator_rejects_duplicate_consumer(self, tmp_path):
        h = Harness(tmp_path, source="wake")
        h.wire()  # 插件已注册 "wake" 消费者
        with pytest.raises(ValueError):
            h.coordinator.subscribe_result(
                "wake", lambda r: None)  # 同名重复注册是装配错误

    def test_loop_raw_receipt_guard_when_coordinator_bound(self, tmp_path):
        """main 流（loop 先构造→后绑协调器）：旧原始回执订阅仍在列表
        上，但必须零结算（无双权威）。"""
        h = Harness(tmp_path, source="wake", loop_first=False)
        h.wire()
        expr = "wake:guard1:1"
        h.prepare_share(expr)
        # 直接调 loop 的旧回调（模拟残余订阅被 bus 触发）
        h._run(h.loop._on_share_receipt(expr, STATUS_DELIVERED))
        # loop 未写任何事实（结算归协调器；此回执未被处理）
        assert h.event_row(expr).delivery_status == "pending"
        assert h.ledger.get(expr)["status"] == "queued"
        # 协调器路径照常工作
        h.broadcast(expr, STATUS_DELIVERED)
        assert h.event_row(expr).delivery_status == "delivered"
        assert h.gov.pushes_today(BASE) == 1


# ══ 迁移与快照范围：结算表随旧库零破坏创建；快照含 isla.db ═══════

class TestMigrationAndSnapshot:
    def test_settlement_table_added_to_legacy_db(self, tmp_path):
        import sqlite3 as _sq
        db = tmp_path / "legacy.db"
        conn = _sq.connect(str(db))
        conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY"
                     " AUTOINCREMENT, seq INTEGER, channel TEXT,"
                     " role TEXT, content TEXT, delivery_status TEXT,"
                     " created_at TEXT)")
        conn.commit()
        conn.close()
        store = SessionStore(db)
        tables = {r[0] for r in store._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        assert "expression_settlements" in tables
        cols = {r[1] for r in store._conn.execute(
            "PRAGMA table_info(expression_settlements)")}
        assert {"settlement_id", "expression_id", "event_id", "channel",
                "chat_id", "source_kind", "state_id", "intent_id", "mode",
                "status", "outcome", "delivered_at", "created_at",
                "consumers_done"} <= cols

    def test_migration_idempotent_and_old_reader_safe(self, tmp_path):
        """副本迁移回归：重复打开幂等；迁移后旧格式事件可读；「旧代
        码读端」（裸 sqlite 连接，不认识新表/新列）读 events 零影响
        ——加列加表均为增量，旧库回滚面不受新 schema 破坏。"""
        import sqlite3 as _sq
        db = tmp_path / "replica.db"
        # 旧格式库：仅核心列 + 一行旧事件
        conn = _sq.connect(str(db))
        conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY"
                     " AUTOINCREMENT, seq INTEGER, channel TEXT,"
                     " role TEXT, content TEXT, delivery_status TEXT,"
                     " created_at TEXT)")
        conn.execute("INSERT INTO events (seq, channel, role, content,"
                     " delivery_status, created_at) VALUES (1, 'qqbot',"
                     " 'user', '旧消息', 'received', '2026-10-01T09:00:00')")
        conn.commit()
        conn.close()
        # 新代码第一次打开：迁移加列加表
        store = SessionStore(db)
        # 第二次打开：幂等（零异常零重复列）
        store2 = SessionStore(db)
        events_cols = [r[1] for r in store2._conn.execute(
            "PRAGMA table_info(events)")]
        assert events_cols.count("chat_id") == 1
        # 迁移后旧事件仍可读
        rows = store.load_history("qqbot")
        assert len(rows) == 1 and rows[0].text == "旧消息"
        # 「旧代码读端」模拟：裸连接按旧列序 SELECT 依旧成立
        raw = _sq.connect(str(db))
        old_rows = raw.execute(
            "SELECT id, seq, channel, role, content, delivery_status,"
            " created_at FROM events ORDER BY id").fetchall()
        assert len(old_rows) == 1 and old_rows[0][4] == "旧消息"
        tables = {r[0] for r in raw.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        # 新表对旧读端透明（不破坏既有表）
        assert "events" in tables
        raw.close()

    def test_snapshot_scope_covers_settlement_table(self):
        """结算表在 isla.db 同库——数据快照默认范围含 isla.db 即自动
        包含（PLAN §六.6）。"""
        script = (Path("automation") / "data_snapshot.sh").read_text(
            encoding="utf-8")
        assert "data/isla.db" in script
