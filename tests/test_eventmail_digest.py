"""Scheduled digest consumes a fixed snapshot only after transport success."""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest

from agent.dispatch.inbox import DeliveryInbox
from agent.eventmail import EventMailStore
from agent.plugins.base import PluginContext
from agent.plugins.builtin.scheduler_plugin import SchedulerPlugin
from bus.queue import MessageBus
from channels.qqbot import QQBotChannel

BASE = 1_700_000_000.0
TARGET = "qqbot:c2c:owner"


class DigestProvider:
    def __init__(self, *, split=False, response=None, finish_reason="stop"):
        self.split = split
        self.response = response
        self.finish_reason = finish_reason
        self.calls = []

    async def chat(self, *, messages, tools, model, max_tokens, system, **kwargs):
        assert tools == []
        request = json.loads(messages[0]["content"])
        self.calls.append(request)
        ids = [item["id"] for item in request["items"]]
        if self.split:
            sections = [{"title": "一组动态", "body": "经过模型整理的正文。" * 26, "ids": [i]}
                        for i in ids]
        else:
            sections = [{"title": "本期观察", "body": "这是归纳后的专题正文。", "ids": ids}]
        content = json.dumps({"sections": sections}) if self.response is None else self.response
        return SimpleNamespace(content=content, finish_reason=self.finish_reason)


def _setup(tmp_path, provider=None):
    mailbox = EventMailStore(tmp_path / "eventmail.db")
    bus = MessageBus()
    plugin = SchedulerPlugin(
        targets=[TARGET], cooldown_seconds=0,
        db_path=str(tmp_path / "schedules.db"), clock=lambda: BASE,
        eventmail=mailbox,
    )
    plugin.initialize(PluginContext(bus=bus, provider=provider or DigestProvider(),
                                    model="m", max_tokens=4000))
    return mailbox, bus, plugin


def _job(plugin, payload="digest:早报"):
    fire_at = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(BASE + 60))
    return plugin.create_job(
        name=payload, trigger="at", payload=payload, channel="qqbot",
        chat_id="c2c:owner", mode="soft", at_time=fire_at, now=BASE,
    )


def _seed(mailbox, count, title="周刊"):
    items = [{"title": f"{title}{i}", "url": f"https://r.example/{i}"}
             for i in range(count)]
    return mailbox.submit_content("test-feed", uuid4().hex, items, now=BASE)["mail_ids"]


async def _tick(plugin, bus):
    pump_task = asyncio.create_task(bus.dispatch_outbound())
    try:
        return await asyncio.wait_for(plugin.tick(BASE + 60), timeout=3)
    finally:
        pump_task.cancel()
        await asyncio.gather(pump_task, return_exceptions=True)
        plugin.terminate()


def test_digest_settles_only_snapshot_after_delivery(tmp_path):
    async def flow():
        provider = DigestProvider()
        mailbox, bus, plugin = _setup(tmp_path, provider)
        initial = set(_seed(mailbox, 2))
        _job(plugin)
        sent = []
        arrivals = []

        async def deliver(message):
            sent.append(message)
            # The channel sees both items still pending before delivery succeeds.
            assert {i["mail_id"] for i in mailbox.unsettled_content()} == initial
            receipt = mailbox.submit_content("new-feed", "new-batch", [{"title": "刚到"}], now=BASE)
            arrivals.extend(receipt["mail_ids"])

        bus.subscribe_outbound("qqbot", deliver)
        assert await _tick(plugin, bus) == 1
        assert len(sent) == 1 and sent[0].chat_id == "c2c:owner"
        assert len(provider.calls) == 1
        assert {item["title"] for item in provider.calls[0]["items"]} == {"周刊0", "周刊1"}
        assert "这是归纳后的专题正文。" in sent[0].text
        assert "周刊0" not in sent[0].text
        assert "https://r.example/1" in sent[0].text
        assert {i["mail_id"] for i in mailbox.unsettled_content()} == set(arrivals)
        for mail_id in initial:
            delivered = mailbox.transitions_for(mail_id)[-1]
            assert delivered["action"] == "delivered"
            assert delivered["detail"]["settlement_ref"].startswith("digest:")
        mailbox.close()

    asyncio.run(flow())


@pytest.mark.parametrize("failure", ["exception", "rejected", "no-channel", "later-page"])
def test_digest_failure_preserves_all_unread(tmp_path, failure):
    async def flow():
        mailbox, bus, plugin = _setup(tmp_path, DigestProvider(split=True))
        initial = set(_seed(mailbox, 12, "测" * 170))
        job = _job(plugin)
        attempted = []

        async def deliver(message):
            attempted.append(message)
            if failure == "later-page" and len(attempted) == 1:
                return None
            if failure == "rejected":
                return False
            raise OSError("transport unavailable")

        if failure != "no-channel":
            bus.subscribe_outbound("qqbot", deliver)
        try:
            pump = asyncio.create_task(bus.dispatch_outbound())
            try:
                assert await asyncio.wait_for(plugin.tick(BASE + 60), timeout=3) == 0
            finally:
                pump.cancel()
                await asyncio.gather(pump, return_exceptions=True)
            assert plugin.store.get_job(job["id"])["last_status"] == "failed"
            assert {i["mail_id"] for i in mailbox.unsettled_content()} == initial
            if failure == "later-page":
                assert len(attempted) == 2
        finally:
            plugin.terminate()
            mailbox.close()

    asyncio.run(flow())


@pytest.mark.parametrize("provider", [
    DigestProvider(response="19 条都已结算完，信箱空了。"),
    DigestProvider(response='{"sections":[{"title":"要点","body":"只整理一条。","ids":[1]}]}'),
    DigestProvider(response='{"sections":[{"title":"要点","body":"重复一条。","ids":[1,1]}]}'),
    DigestProvider(finish_reason="length"),
])
def test_incomplete_model_draft_keeps_unread_without_sending(tmp_path, provider):
    mailbox, bus, plugin = _setup(tmp_path, provider)
    initial = set(_seed(mailbox, 2))
    job = _job(plugin)
    assert asyncio.run(plugin.tick(BASE + 60)) == 0
    assert bus.outbound_size == 0
    assert plugin.store.get_job(job["id"])["last_status"] == "failed"
    assert {item["mail_id"] for item in mailbox.unsettled_content()} == initial
    plugin.terminate()
    mailbox.close()


def test_digest_empty_silently_skipped(tmp_path):
    mailbox, bus, plugin = _setup(tmp_path)
    job = _job(plugin)
    assert asyncio.run(plugin.tick(BASE + 60)) == 0
    assert bus.outbound_size == 0
    assert bus.inbound_size == 0
    assert plugin.store.get_job(job["id"])["last_status"] == "done"
    plugin.terminate()
    mailbox.close()


def test_qqbot_digest_failure_does_not_leave_untracked_replay(tmp_path):
    async def flow():
        mailbox, bus, plugin = _setup(tmp_path)
        ids = _seed(mailbox, 1)
        _job(plugin)
        inbox = DeliveryInbox(tmp_path / "delivery.db")

        class RejectingAPI:
            async def send_c2c_message(self, target, text, seq, msg_id=None):
                assert target == "owner"
                assert "归纳后的专题正文" in text
                raise OSError("send failed")

        channel = QQBotChannel(bus, RejectingAPI(), allow_from=["owner"], inbox=inbox)
        assert await _tick(plugin, bus) == 0
        assert [item["mail_id"] for item in mailbox.unsettled_content()] == ids
        assert await channel.replay_pending() == 0
        mailbox.close()

    asyncio.run(flow())


def test_digest_and_plain_soft_coexist(tmp_path):
    async def flow():
        mailbox, bus, plugin = _setup(tmp_path)
        _seed(mailbox, 1)
        _job(plugin)
        _job(plugin, payload="今天的心情")

        async def deliver(message):
            assert "归纳后的专题正文" in message.text

        bus.subscribe_outbound("qqbot", deliver)
        assert await _tick(plugin, bus) == 2
        assert bus.inbound_size == 1
        ordinary = await bus.consume_inbound()
        assert "今天的心情" in ordinary.content
        assert mailbox.unsettled_content() == []
        mailbox.close()

    asyncio.run(flow())
