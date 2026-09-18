"""e5-scenario-e2e：PLAN.md E5 验收四场景全链路离线测试。

切片有序 / 重试不重复 / 重启续投 / 乱序重组。全部离线：
FakeProvider + tmp SessionStore + tmp DeliveryInbox + sharded web，
全部经 fastapi TestClient，不起端口、不发真实 API 调用。
字节断言一律 encode('utf-8') 后逐字节比对。
"""
from __future__ import annotations

import asyncio
import random
import sqlite3
from types import SimpleNamespace

from fastapi.testclient import TestClient

from agent.dispatch import FinalEvent, TextDelta
from agent.dispatch.dispatcher import ChannelDispatcher
from agent.dispatch.inbox import STATUS_DELIVERED, STATUS_FAILED, DeliveryInbox
from agent.dispatch.slicing import DELTA_BYTES, Reassembler, plan_delivery
from agent.loop import AgentLoop
from agent.outbound import OutboundMessage
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from bus.queue import MessageBus
from channels.web import create_app


class FakeProvider:
    """固定长回复；fail=True 时抛异常。"""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.fail = False

    async def chat(self, *, messages, tools, model, max_tokens, system):
        if self.fail:
            raise RuntimeError("provider 炸了")
        return SimpleNamespace(tool_calls=None, content=self.reply)


def _long_text(min_bytes: int) -> str:
    """含 ASCII/CJK/emoji 多字节混合正文，encode 后 ≥ min_bytes。"""
    unit = "a你🦊好"  # 1 + 3 + 4 + 3 = 11 字节
    repeats = min_bytes // len(unit.encode("utf-8")) + 1
    return unit * repeats


def _build(tmp_path, reply: str, delta_bytes: int = DELTA_BYTES):
    store = SessionStore(tmp_path / "isla.db")
    # TestClient 的 portal 线程与建库线程不同：测试侧放宽 sqlite 线程检查
    store._conn.close()
    store._conn = sqlite3.connect(str(store.db_path), check_same_thread=False)
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    inbox._conn.close()
    inbox._conn = sqlite3.connect(str(inbox.db_path), check_same_thread=False)
    loop = AgentLoop(
        bus=MessageBus(), provider=FakeProvider(reply),
        tools=ToolRegistry(), session_store=store,
    )
    app = create_app(loop, inbox=inbox, sharded=True, delta_bytes=delta_bytes)
    return loop, store, inbox, app


def _read_until_final(ws) -> tuple[list[dict], dict]:
    deltas: list[dict] = []
    while True:
        frame = ws.receive_json()
        if frame["type"] == "final":
            return deltas, frame
        assert frame["type"] == "delta"
        deltas.append(frame)


# ── 场景 (a) · 切片有序 ──────────────────────────────────────────

def test_scenario_a_ordered_slicing_over_1mib(tmp_path):
    reply = _long_text(1024 * 1024)  # ≥1MiB，含 emoji/CJK 多字节
    raw = reply.encode("utf-8")
    assert len(raw) >= 1024 * 1024

    _loop, store, inbox, app = _build(tmp_path, reply)
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text("来一段长的")
        deltas, final = _read_until_final(ws)

    assert len(deltas) >= 2
    # delta 按 ordinal 排序拼接后与原文逐字节一致
    ordered = sorted(deltas, key=lambda d: d["ordinal"])
    assert [d["ordinal"] for d in ordered] == list(range(len(ordered)))
    joined = b"".join(d["text"].encode("utf-8") for d in ordered)
    assert joined == raw
    for d in deltas:
        assert len(d["text"].encode("utf-8")) <= DELTA_BYTES

    # Reassembler 重组结果一致
    r = Reassembler()
    for d in deltas:
        r.add(TextDelta(delivery_id=d["delivery_id"], ordinal=d["ordinal"], text=d["text"]))
    assert r.finish(FinalEvent(delivery_id=final["delivery_id"])).encode("utf-8") == raw

    # final 空正文且 seq 与落库一致
    assert final["text"] == ""
    stored = [e for e in store.load_history("web") if e.role == "assistant"]
    assert stored and stored[-1].seq == final["seq"]
    assert stored[-1].text == reply  # SessionStore 保存完整正文（0019 第 5 条不改正文）

    # 账本恰一行 delivered
    assert inbox.count() == 1
    assert inbox.get(f"web:{final['seq']}")["status"] == STATUS_DELIVERED


# ── 场景 (b) · 重试不重复 ────────────────────────────────────────

def test_scenario_b_retry_no_duplicate(tmp_path):
    store = SessionStore(tmp_path / "isla.db")
    store._conn.close()
    store._conn = sqlite3.connect(str(store.db_path), check_same_thread=False)
    inbox = DeliveryInbox(tmp_path / "inbox.db")
    inbox._conn.close()
    inbox._conn = sqlite3.connect(str(inbox.db_path), check_same_thread=False)

    # send 模拟渠道提交副作用：投递成功时向 SessionStore 追加一条 assistant 事件
    send_calls: list[str] = []

    async def send(channel: str, text: str) -> None:
        send_calls.append(text)
        store.append_event(OutboundMessage(
            channel=channel, role="assistant", text=text,
            delivery_status="delivered",
        ))

    dispatcher = ChannelDispatcher(inbox)
    receipt1 = asyncio.run(dispatcher.dispatch("web", "web:1", "同一条正文", send))
    assert receipt1.status == "success"
    assert len(send_calls) == 1

    # 同 delivery_id 二次 dispatch（重复 durable delivery）
    receipt2 = asyncio.run(dispatcher.dispatch("web", "web:1", "同一条正文", send))

    assert send_calls == ["同一条正文"]            # send 计数不增
    assert receipt2.status == "success"
    assert receipt2.detail == "duplicate-suppressed"
    assert inbox.count() == 1                      # deliveries 表行数不变
    # SessionStore 无第二条 assistant 事件（0045 验收：不产生第二条 Message）
    events = store.load_history("web")
    assert len([e for e in events if e.role == "assistant"]) == 1


# ── 场景 (c) · 重启续投 ──────────────────────────────────────────

def test_scenario_c_restart_resume_delivery(tmp_path):
    db = tmp_path / "inbox.db"

    # 崩溃前：dispatch 时 send 抛异常 → 留 failed 账目
    pre_inbox = DeliveryInbox(db)
    pre_dispatcher = ChannelDispatcher(pre_inbox)

    async def failing_send(channel: str, text: str) -> None:
        raise RuntimeError("连接断了")

    receipt = asyncio.run(
        pre_dispatcher.dispatch("web", "web:7", "崩溃前的一条", failing_send))
    assert receipt.status == "failed"
    assert pre_inbox.get("web:7")["status"] == STATUS_FAILED

    # 重启：同库新建 DeliveryInbox + ChannelDispatcher
    post_inbox = DeliveryInbox(db)
    post_dispatcher = ChannelDispatcher(post_inbox)
    send_calls: list[str] = []

    async def send(channel: str, text: str) -> None:
        send_calls.append(text)

    assert post_inbox.requeue_failed() == 1
    receipts = asyncio.run(post_dispatcher.replay("web", send))

    assert [r.status for r in receipts] == ["success"]
    assert send_calls == ["崩溃前的一条"]  # send 计数恰好 +1（不丢不重）
    assert post_inbox.get("web:7")["status"] == STATUS_DELIVERED

    # 再 replay：无 pending，不再投递
    assert asyncio.run(post_dispatcher.replay("web", send)) == []
    assert len(send_calls) == 1


# ── 场景 (d) · 乱序重组 ──────────────────────────────────────────

def test_scenario_d_out_of_order_reassembly(tmp_path):
    reply = _long_text(30_000)
    deltas, final = plan_delivery("web:1", "", reply)
    assert len(deltas) >= 2

    r = Reassembler()
    rng = random.Random(20260918)
    shuffled = deltas[:]
    rng.shuffle(shuffled)
    for d in shuffled:
        assert r.add(d) is True
        # 同 ordinal 重复帧注入：全部丢弃
        assert r.add(d) is False

    # 空正文 final 分支：按序拼接（finish 不消费缓冲，先于 pop_ready 验证）
    assert r.finish(final).encode("utf-8") == reply.encode("utf-8")

    ready = r.pop_ready()
    assert b"".join(s.encode("utf-8") for s in ready) == reply.encode("utf-8")
    assert r.pop_ready() == []

    # 显式纠正分支：final.text 非空整体替换（不拼接）
    correction = Reassembler()
    correction.add(TextDelta("web:2", 0, "旧开头"))
    correction.add(TextDelta("web:2", 1, "旧结尾"))
    replaced = correction.finish(FinalEvent(delivery_id="web:2", text="权威终稿"))
    assert replaced == "权威终稿"
