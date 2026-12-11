"""Scheduled digests use Isla's agent turn and settle on a transport receipt."""
from __future__ import annotations

import asyncio
import sqlite3
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent.dispatch.inbox import DeliveryInbox
from agent.eventmail import EventMailStore
from agent.expression_delivery import STATUS_DELIVERED
from agent.interrupt import INTERRUPT_MARK
from agent.loop import AgentLoop
from agent.outbound import OutboundMessage, SCHEDULER_DIGEST
from agent.plugins.builtin.scheduler_plugin import _DIGEST_HEADER, SchedulerPlugin
from agent.prompting import PromptAssembler, PromptBlock
from agent.provider import ToolCall
from agent.session_store import SessionStore
from agent.tools.inbox import InboxTool
from agent.tools.message_push import PushTool
from agent.tools.registry import ToolRegistry
from agent.tools.web_fetch import WebFetchTool
from bus.events import InboundMessage
from bus.queue import MessageBus
from channels.qq import QQChannel
from channels.qqbot import QQBotChannel
from channels.telegram import TelegramChannel

BASE = 1_700_000_000.0
DUE = BASE + 60
TARGET = "qqbot:c2c:owner"
REPLY = "早呀，今天这份周刊有件事值得留意，等你喝完咖啡我们接着聊。"


class RecordingBus(MessageBus):
    def __init__(self):
        super().__init__()
        self.inbound = []
        self.outbound = []

    async def publish_inbound(self, msg):
        self.inbound.append(msg)
        await super().publish_inbound(msg)

    async def publish_outbound(self, msg):
        self.outbound.append(msg)
        await super().publish_outbound(msg)


class DigestProvider:
    streams_deltas = True

    def __init__(self, reply=REPLY, *, read_inbox=False):
        self.reply = reply
        self.read_inbox = read_inbox
        self.calls = []

    async def chat(self, *, messages, tools, model, max_tokens, system, on_delta=None):
        self.calls.append({
            "messages": [dict(message) for message in messages],
            "tools": tools, "system": system, "on_delta": on_delta,
        })
        if self.read_inbox and len(self.calls) == 1:
            return SimpleNamespace(content=None, tool_calls=[
                ToolCall("read", "inbox", {"action": "list"}),
            ])
        if isinstance(self.reply, Exception):
            raise self.reply
        return SimpleNamespace(content=self.reply, tool_calls=None)


@asynccontextmanager
async def _pipeline(tmp_path, provider, target=TARGET):
    bus = RecordingBus()
    mailbox = EventMailStore(tmp_path / "eventmail.db")
    sessions = SessionStore(tmp_path / "sessions.db")
    tools = ToolRegistry()
    tools.register(InboxTool(mailbox))
    tools.register(WebFetchTool())
    tools.register(PushTool(bus))
    prompts = PromptAssembler()
    prompts.add(PromptBlock("persona", 10, lambda ctx: "你是 Isla。"))
    prompts.add(PromptBlock("memory", 50, lambda ctx: "【记忆】用户喜欢晨间咖啡。"))
    loop = AgentLoop(bus=bus, provider=provider, tools=tools, prompts=prompts,
                     session_store=sessions)
    loop._ensure_plugins_initialized()
    plugin = SchedulerPlugin(
        targets=[target], cooldown_seconds=0, clock=lambda: BASE,
        db_path=str(tmp_path / "schedules.db"), eventmail=mailbox,
    )
    plugin.initialize(loop._plugin_ctx)

    tasks = [asyncio.create_task(loop.run()), asyncio.create_task(bus.dispatch_outbound())]
    try:
        yield mailbox, bus, plugin, loop
    finally:
        loop.stop()
        bus.stop()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        plugin.terminate()
        sessions.close()
        mailbox.close()


def _job(plugin, payload="digest:早报", target=TARGET):
    channel, chat_id = target.split(":", 1)
    fire_at = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(DUE))
    return plugin.create_job(
        name=payload, trigger="at", payload=payload, channel=channel,
        chat_id=chat_id, mode="soft", at_time=fire_at, now=BASE,
    )


def _seed(mailbox):
    items = [{"title": f"周刊{i}", "url": f"https://r.example/{i}"} for i in range(2)]
    return mailbox.submit_content("test-feed", "batch", items, now=BASE)["mail_ids"]


def _unread(mailbox):
    return {item["mail_id"] for item in mailbox.unsettled_content()}


async def _tick(plugin):
    return await asyncio.wait_for(plugin.tick(DUE), timeout=3)


def test_digest_settles_only_snapshot_after_delivery(tmp_path):
    async def flow():
        provider = DigestProvider(read_inbox=True)
        async with _pipeline(tmp_path, provider) as (mailbox, bus, plugin, loop):
            channel, chat_id = TARGET.split(":", 1)
            loop.session_store.append_event(OutboundMessage(
                channel=channel, chat_id=chat_id, role="user", text="早报里聊聊周刊吧。",
            ))
            initial = set(_seed(mailbox))
            snapshot = mailbox.unsettled_content()
            job = _job(plugin)
            sending = asyncio.Event()
            confirm = asyncio.Event()
            sent = []

            async def deliver(message):
                sent.append(message)
                sending.set()
                await confirm.wait()
                return True

            bus.subscribe_outbound(channel, deliver)
            tick = asyncio.create_task(_tick(plugin))
            try:
                await asyncio.wait_for(sending.wait(), timeout=3)
                assert _unread(mailbox) == initial
                assert not tick.done()
                assert plugin.store.get_job(job["id"])["last_status"] != "done"
                assert plugin.governance.last_push_at is None
                new_ids = mailbox.submit_content(
                    "new-feed", "new-batch", [{"title": "刚到"}], now=DUE,
                )["mail_ids"]
                plugin._clock = lambda: DUE + 1
                confirm.set()
                assert await tick == 1
            finally:
                if not tick.done():
                    tick.cancel()
                    await asyncio.gather(tick, return_exceptions=True)

            inbound, = bus.inbound
            reply, = sent
            batch_id = inbound.metadata["expression_id"]
            assert batch_id.startswith(f"digest:{job['id']}:")
            assert inbound.sender == "scheduler"
            assert inbound.metadata == {
                "programmatic": True, "job_id": job["id"],
                "expression_id": batch_id, "source_kind": SCHEDULER_DIGEST,
            }
            assert inbound.content.splitlines() == [
                _DIGEST_HEADER.format(theme="早报"),
                *(f"{i}. [test-feed] {item['title']}  {item['url']}"
                  for i, item in enumerate(snapshot, 1)),
            ]
            first, second = provider.calls
            assert first["messages"][0]["content"] == "早报里聊聊周刊吧。"
            assert first["messages"][-1]["content"] == inbound.content
            assert "你是 Isla。" in first["system"]
            assert "【记忆】用户喜欢晨间咖啡。" in first["system"]
            assert {tool["function"]["name"] for tool in first["tools"]} == {"inbox", "web_fetch"}
            assert second["messages"][-1]["role"] == "tool"
            assert "周刊0" in second["messages"][-1]["content"]
            assert (reply.channel, reply.chat_id, reply.text) == (channel, chat_id, REPLY)
            assert reply.metadata == {"expression_id": batch_id, "source_kind": SCHEDULER_DIGEST}
            assert loop._history[TARGET][-1]["content"] == REPLY
            logged = loop.session_store.load_history(channel, chat_id=chat_id)[-1]
            assert logged.seq == reply.seq and logged.text == REPLY
            assert _unread(mailbox) == set(new_ids)
            for mail_id in initial:
                delivered = mailbox.transitions_for(mail_id)[-1]
                assert delivered["action"] == "delivered"
                assert delivered["detail"]["settlement_ref"] == batch_id
            assert plugin.store.get_job(job["id"])["last_status"] == "done"
            assert plugin.governance.last_push_at == DUE + 1

    asyncio.run(flow())


@pytest.mark.parametrize("failure", ["exception", "rejected", "no-channel"])
def test_digest_delivery_failure_preserves_unread(tmp_path, failure):
    async def flow():
        async with _pipeline(tmp_path, DigestProvider()) as (mailbox, bus, plugin, _):
            initial = set(_seed(mailbox))
            job = _job(plugin)

            async def deliver(message):
                if failure == "exception":
                    raise OSError("send failed")
                return False

            if failure != "no-channel":
                bus.subscribe_outbound("qqbot", deliver)

            assert await _tick(plugin) == 0
            assert len(bus.outbound) == 1
            assert plugin.store.get_job(job["id"])["last_status"] == "failed"
            assert _unread(mailbox) == initial
            assert plugin.governance.last_push_at is None

    asyncio.run(flow())


@pytest.mark.parametrize("reply", [
    "", "（无响应）", "（已达到最大迭代次数）", f"还在整理{INTERRUPT_MARK}",
    RuntimeError("provider failed"),
], ids=["empty", "placeholder", "iterations", "interrupted", "exception"])
def test_digest_generation_failure_is_silent(tmp_path, reply):
    async def flow():
        provider = DigestProvider(reply)
        async with _pipeline(tmp_path, provider) as (mailbox, bus, plugin, loop):
            initial = set(_seed(mailbox))
            job = _job(plugin)
            deliver = AsyncMock()
            bus.subscribe_outbound("qqbot", deliver)

            assert await _tick(plugin) == 0
            assert bus.outbound == []
            deliver.assert_not_awaited()
            assert all(call["on_delta"] is None for call in provider.calls)
            assert all(message["role"] != "assistant" for message in loop._history[TARGET])
            assert all(event.role != "assistant" for event in loop.session_store.load_history("qqbot"))
            assert plugin.store.get_job(job["id"])["last_status"] == "failed"
            assert _unread(mailbox) == initial
            assert plugin.governance.last_push_at is None

    asyncio.run(flow())


def test_digest_empty_silently_skipped(tmp_path):
    async def flow():
        provider = DigestProvider()
        async with _pipeline(tmp_path, provider) as (_, bus, plugin, _):
            job = _job(plugin)
            assert await _tick(plugin) == 0
            assert bus.inbound == bus.outbound == provider.calls == []
            assert plugin.store.get_job(job["id"])["last_status"] == "done"
            assert plugin.governance.last_push_at is None

    asyncio.run(flow())


def test_digest_settlement_failure_rolls_back_snapshot(tmp_path, monkeypatch):
    async def flow():
        async with _pipeline(tmp_path, DigestProvider()) as (mailbox, bus, plugin, _):
            initial = set(_seed(mailbox))
            job = _job(plugin)
            failed_mail_id = mailbox.unsettled_content()[-1]["mail_id"]
            transition = mailbox._transition

            def fail_last_transition(mail_id, *args):
                if mail_id == failed_mail_id:
                    raise sqlite3.OperationalError("settlement failed")
                transition(mail_id, *args)

            monkeypatch.setattr(mailbox, "_transition", fail_last_transition)
            deliver = AsyncMock(return_value=True)
            bus.subscribe_outbound("qqbot", deliver)

            assert await _tick(plugin) == 0
            deliver.assert_awaited_once()
            assert _unread(mailbox) == initial
            assert plugin.store.get_job(job["id"])["last_status"] == "failed"
            assert plugin.governance.last_push_at == DUE

    asyncio.run(flow())


@pytest.mark.parametrize("channel_name,chat_id", [
    ("qqbot", "c2c:owner"), ("qq", "123"), ("telegram", "123"),
])
def test_digest_failure_does_not_leave_channel_replay(tmp_path, channel_name, chat_id):
    async def flow():
        target = f"{channel_name}:{chat_id}"
        async with _pipeline(tmp_path, DigestProvider(), target) as (mailbox, bus, plugin, _):
            initial = set(_seed(mailbox))
            job = _job(plugin, target=target)
            inbox = DeliveryInbox(tmp_path / "delivery.db")
            send = AsyncMock(side_effect=OSError("send failed"))
            if channel_name == "qqbot":
                channel = QQBotChannel(bus, SimpleNamespace(send_c2c_message=send),
                                       allow_from=["owner"], inbox=inbox)
            elif channel_name == "qq":
                channel = QQChannel(bus, SimpleNamespace(send_private_msg=send), bot_uin=1,
                                    allow_from=[chat_id], inbox=inbox)
            else:
                channel = TelegramChannel(bus, SimpleNamespace(send_message=send),
                                          allow_from=[chat_id], inbox=inbox)

            assert await _tick(plugin) == 0
            send.assert_awaited_once()
            assert bus.outbound[0].seq is not None
            assert _unread(mailbox) == initial
            assert plugin.store.get_job(job["id"])["last_status"] == "failed"
            assert inbox.count(channel_name) == 0
            assert await channel.replay_pending() == 0

    asyncio.run(flow())


def test_digest_and_plain_soft_coexist(tmp_path):
    async def flow():
        async with _pipeline(tmp_path, DigestProvider()) as (mailbox, bus, plugin, _):
            _seed(mailbox)
            digest = _job(plugin)
            soft = _job(plugin, payload="今天的心情")
            ordinary_delivered = asyncio.Event()

            async def deliver(message):
                if message.metadata is None:
                    ordinary_delivered.set()

            bus.subscribe_outbound("qqbot", deliver)
            assert await _tick(plugin) == 2
            await asyncio.wait_for(ordinary_delivered.wait(), timeout=3)
            assert len(bus.outbound) == 2
            ordinary, = [msg for msg in bus.inbound if msg.metadata["job_id"] == soft["id"]]
            assert "今天的心情" in ordinary.content
            assert ordinary.metadata == {"programmatic": True, "job_id": soft["id"]}
            assert _unread(mailbox) == set()
            assert plugin.store.get_job(digest["id"])["last_status"] == "done"
            assert plugin.store.get_job(soft["id"])["last_status"] == "done"

    asyncio.run(flow())


def test_inbound_confirmation_handles_early_receipt_and_timeout(monkeypatch):
    async def flow():
        bus = MessageBus()
        msg = InboundMessage("qqbot", "scheduler", "c2c:owner", "", metadata={"expression_id": "batch"})
        publish = bus.publish_inbound

        async def confirm_during_publish(message):
            await bus.emit_delivery_receipt(message.metadata["expression_id"], STATUS_DELIVERED)

        monkeypatch.setattr(bus, "publish_inbound", confirm_during_publish)
        assert await bus.publish_inbound_confirmed(msg, timeout=0) is True
        assert bus._delivery_waiters == {}

        monkeypatch.setattr(bus, "publish_inbound", publish)
        assert await bus.publish_inbound_confirmed(msg, timeout=0) is False
        assert bus._delivery_waiters == {}

    asyncio.run(flow())
