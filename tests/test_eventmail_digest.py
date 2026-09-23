"""night13 sched13-digest：Content 摘要出口（daily_at 早报 soft 任务）。

全离线：tmp sqlite + 假 bus/真 bus + 注入时钟。覆盖：
- 有未结算内容 → digest 注入含编号条目列表（标题/来源/链接）且
  provider 可见（真 bus 全管线）；
- 消费后条目流转 delivered（settlement_ref=任务 id）；
- 空仓 → 零注入零投递（静默跳过，任务照常结算）；
- digest 与普通 soft 共存互不干扰。
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

from agent.eventmail import EventMailStore
from agent.loop import AgentLoop
from agent.plugins.base import PluginContext
from agent.plugins.builtin.scheduler_plugin import SchedulerPlugin
from agent.tools.registry import ToolRegistry
from bus.queue import MessageBus

BASE = 1_700_000_000.0
TARGET = "qqbot:c2c:owner"


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(epoch))


class FakeBus:
    def __init__(self) -> None:
        self.outbound: list = []
        self.inbound: list = []

    async def publish_outbound(self, msg) -> None:
        self.outbound.append(msg)

    async def publish_inbound(self, msg) -> None:
        self.inbound.append(msg)


class RecordingProvider:
    streams_deltas = False

    def __init__(self, content="早报来了") -> None:
        self.content = content
        self.calls: list[dict] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls.append({"messages": [dict(m) for m in messages],
                           "tools": tools, "system": system})
        return SimpleNamespace(tool_calls=None, content=self.content)


def _plugin(tmp_path, targets=(TARGET,), eventmail=None, bus=None):
    plugin = SchedulerPlugin(
        targets=list(targets), cooldown_seconds=0,
        db_path=str(tmp_path / "schedules.db"), clock=lambda: BASE,
        eventmail=eventmail)
    plugin.initialize(PluginContext(
        bus=bus or FakeBus(), provider=object(), model="m", max_tokens=1))
    return plugin


def _digest_job(plugin, fire_at=BASE + 60, payload="digest:早报", name="早报"):
    return plugin.create_job(
        name=name, trigger="at", payload=payload, channel="qqbot",
        chat_id="c2c:owner", mode="soft", at_time=_iso(fire_at), now=BASE)


def _seed_content(em, n=2, src="ruanyifeng-weekly"):
    items = [{"title": f"周刊第 {400 + i} 期", "url": f"https://r.example/{i}",
              "summary": f"摘要{i}"} for i in range(n)]
    em.submit_content(src, f"b{now_ms()}", items, now=BASE)
    return em.unsettled_content()


def now_ms():
    import uuid
    return uuid.uuid4().hex[:8]


# ── 有内容：注入清单 + 消费流转 ──────────────────────────────────

def test_digest_with_content_injects_list_and_settles(tmp_path):
    em = EventMailStore(tmp_path / "eventmail.db")
    plugin = _plugin(tmp_path, eventmail=em)
    _seed_content(em, 2)
    job = _digest_job(plugin)

    sent = asyncio.run(plugin.tick(BASE + 60))
    assert sent == 1
    msg = plugin._ctx.bus.inbound[0]
    assert msg.metadata.get("programmatic") is True
    assert msg.content.startswith("【定时播报任务·早报】")
    assert ("挑选值得说的" in msg.content
            and "推送与调度类工具不可用" in msg.content)  # night21 围栏提示
    # 编号列表：标题/来源/链接（同刻入箱条目顺序不保证，按行集合断言）
    assert ("1. [ruanyifeng-weekly] 周刊第 400 期  https://r.example/0"
            in msg.content) or (
        "1. [ruanyifeng-weekly] 周刊第 401 期  https://r.example/1"
        in msg.content)
    assert "周刊第 400 期" in msg.content
    assert "周刊第 401 期" in msg.content
    # 消费后流转 delivered（settlement_ref=任务 id）
    assert em.unsettled_content() == []
    for mail_id in _all_content_mails(em):
        actions = {t["action"]: t["detail"]
                   for t in em.transitions_for(mail_id)}
        assert actions["delivered"]["settlement_ref"] == job["id"]
    # 任务结算：at 一次性触发过即 disabled
    assert plugin.store.get_job(job["id"])["enabled"] == 0
    em.close()
    plugin.terminate()


def _all_content_mails(em):
    return [r["mail_id"] for r in em._conn.execute(
        "SELECT mail_id FROM mail_envelopes WHERE kind = 'content'"
    ).fetchall()]


# ── 空仓：零注入零投递 ───────────────────────────────────────────

def test_digest_empty_silently_skipped(tmp_path):
    em = EventMailStore(tmp_path / "eventmail.db")
    plugin = _plugin(tmp_path, eventmail=em)
    job = _digest_job(plugin)

    sent = asyncio.run(plugin.tick(BASE + 60))
    assert sent == 0
    assert plugin._ctx.bus.inbound == []      # 零注入
    assert plugin._ctx.bus.outbound == []     # 零投递零打扰
    after = plugin.store.get_job(job["id"])
    assert after["enabled"] == 0              # 任务照常结算（不重试轰炸）
    assert after["last_status"] == "done"
    em.close()
    plugin.terminate()


# ── digest 与普通 soft 共存 ───────────────────────────────────────

def test_digest_and_plain_soft_coexist(tmp_path):
    em = EventMailStore(tmp_path / "eventmail.db")
    plugin = _plugin(tmp_path, eventmail=em)
    _seed_content(em, 1)
    digest_job = _digest_job(plugin, fire_at=BASE + 60)
    plain_job = _digest_job(plugin, fire_at=BASE + 65,
                            payload="今天的心情", name="播报")

    sent = asyncio.run(plugin.tick(BASE + 65))
    assert sent == 2
    contents = [m.content for m in plugin._ctx.bus.inbound]
    assert any(c.startswith("【定时播报任务·早报】") for c in contents)
    assert any(c.startswith("【定时播报任务】") and "今天的心情" in c
               for c in contents)
    assert len(em.unsettled_content()) == 0  # digest 消费了唯一条目
    em.close()
    plugin.terminate()


# ── 真 bus 全管线：provider 可见清单、回复定向 ────────────────────

def test_digest_full_pipeline_provider_sees_items(tmp_path):
    async def flow():
        em = EventMailStore(tmp_path / "eventmail.db")
        _seed_content(em, 2)
        bus = MessageBus()
        provider = RecordingProvider()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         schedule_targets=[TARGET],
                         schedule_db_path=str(tmp_path / "schedules.db"))
        plugin = loop._plugins.plugins[-1]
        plugin._eventmail = em
        plugin._clock = lambda: BASE
        loop._ensure_plugins_initialized()
        _digest_job(plugin)

        received: list = []

        async def collector(msg):
            received.append(msg)

        bus.subscribe_outbound("qqbot", collector)
        runner = asyncio.create_task(loop.run())
        pump = asyncio.create_task(bus.dispatch_outbound())

        await plugin.tick(BASE + 60)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not received:
            await asyncio.sleep(0.02)

        loop.stop()
        bus.stop()
        await asyncio.gather(runner, pump, return_exceptions=True)
        unsettled = em.unsettled_content()
        em.close()
        return received, provider, unsettled

    received, provider, unsettled = asyncio.run(flow())
    first = provider.calls[0]["messages"][0]
    assert first["role"] == "user"
    assert "【定时播报任务·早报】" in first["content"]
    assert "周刊第 400 期" in first["content"]  # 条目列表对 provider 可见
    assert "推送与调度类工具不可用" in first["content"]  # night21 围栏提示
    assert len(received) == 1
    assert received[0].chat_id == "c2c:owner"
    assert received[0].text == "早报来了"
    assert unsettled == []
