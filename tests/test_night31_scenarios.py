"""night31-scenarios：可靠性轮全链场景（FakeApi/FakeWs 全离线）。

七场景：①消息不丢主场景（op7 断线→resume→平台重推窗口内消息→
EchoProvider AgentLoop 回复携带原 msg_id）；②op9 回退 IDENTIFY 收发
照常；③首连无 READY 恒 IDENTIFY；④httpx.ConnectTimeout 注入 token
与 gateway 两处→run() 不退出恢复收发（止血组合）；⑤resume 失败有
界性（op9 后下一轮必为 IDENTIFY，无死循环）；⑥断线重连全程 _last_seq
连续、心跳 d 携带最新 seq；⑦preview 与 delivery 账本路径零回归抽样
（resume 不触碰 _live/_inbox 状态）。

既有 tests/test_qqbot_scenarios.py 与 test_qqbot_channel.py 零改动全
绿为硬证据。不发真实请求、不连 wss 网关、不绑端口。
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx

from agent.loop import AgentLoop
from agent.outbound import OutboundMessage
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from agent.dispatch.inbox import DeliveryInbox
from bus.queue import MessageBus
from channels.qqbot import CHANNEL, QQBotChannel
from test_qqbot_channel import FakeApi, FakeWs, _c2c_dispatch, _hello
from test_night31_gateway import FlakyNetApi
from websockets.exceptions import ConnectionClosed


class EchoProvider:
    """回复 = f"回复：{最后一条用户消息}"，不触网（同既有场景套件）。"""

    async def chat(self, *, messages, tools, model, max_tokens, system):
        user_text = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_text = m.get("content") or ""
                break
        return SimpleNamespace(tool_calls=None, content=f"回复：{user_text}")


def _channel(bus, api, **kwargs) -> QQBotChannel:
    return QQBotChannel(bus=bus, api=api, **kwargs)


async def _wait(predicate, n=300):
    for _ in range(n):
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return False


def _scripted_connect(scripted):
    async def connect(url):
        try:
            w = next(scripted)
        except StopIteration:
            raise ConnectionError("脚本连接已耗尽")
        w.url = url
        return w

    return connect


# ── 场景 ①·消息不丢主场景：断线→resume→平台重推→回复带原 msg_id ──

def test_scenario_resume_replay_lost_message_replied_with_original_id():
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        ws1 = FakeWs([_hello(s=1),
                      {"op": 0, "t": "READY", "d": {"session_id": "S1"}},
                      ConnectionClosed(None, None)])
        ws2 = FakeWs([_hello(s=2),
                      {"op": 0, "t": "RESUMED", "d": {}},
                      _c2c_dispatch(msg_id="MISSED9",
                                    content="断线窗口里说的话")])
        channel = _channel(bus, api, reconnect_backoff_s=0.01,
                           connect=_scripted_connect(iter([ws1, ws2])))
        agent_loop = AgentLoop(bus=bus, provider=EchoProvider(),
                               tools=ToolRegistry())
        tasks = [asyncio.create_task(agent_loop.run()),
                 asyncio.create_task(bus.dispatch_outbound()),
                 asyncio.create_task(channel.run())]
        await asyncio.sleep(0.01)
        resumed = await _wait(lambda: bool(ws2.sent))  # ws2 首帧 op6
        replied = await _wait(lambda: bool(api.sent))
        agent_loop.stop()
        bus.stop()
        tasks[2].cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return resumed, replied, api.sent, channel

    resumed, replied, sent, channel = asyncio.run(flow())
    assert resumed is True
    assert replied is True
    assert sent[0]["content"] == "回复：断线窗口里说的话"  # 全链 AgentLoop 回复
    assert sent[0]["msg_id"] == "MISSED9"   # 原消息 id 被动回复（消息不丢锚）
    assert channel._session_id == "S1"      # 会话跨重连存活


# ── 场景 ②·op9 回退 IDENTIFY 后收发照常 ─────────────────────────

def test_scenario_op9_fallback_identify_roundtrip():
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        ws1 = FakeWs([_hello(s=1),
                      {"op": 0, "t": "READY", "d": {"session_id": "S1"}},
                      {"op": 9, "d": False}])
        ws2 = FakeWs([_hello(),
                      _c2c_dispatch(msg_id="AFTER9", content="回退后说话")])
        channel = _channel(bus, api, reconnect_backoff_s=0.01,
                           connect=_scripted_connect(iter([ws1, ws2])))
        agent_loop = AgentLoop(bus=bus, provider=EchoProvider(),
                               tools=ToolRegistry())
        tasks = [asyncio.create_task(agent_loop.run()),
                 asyncio.create_task(bus.dispatch_outbound()),
                 asyncio.create_task(channel.run())]
        await asyncio.sleep(0.01)
        identified = await _wait(lambda: bool(ws2.sent))  # ws2 首帧 op2
        replied = await _wait(lambda: bool(api.sent))
        agent_loop.stop()
        bus.stop()
        tasks[2].cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return identified, replied, api.sent, channel, ws2

    identified, replied, sent, channel, ws2 = asyncio.run(flow())
    assert identified is True
    assert json.loads(ws2.sent[0])["op"] == 2   # 回退全新识别
    assert channel._session_id is None           # 会话已清
    assert replied is True
    assert sent[0]["msg_id"] == "AFTER9"        # 收发照常（回退零回归）


# ── 场景 ③·首连无 READY 恒 IDENTIFY（旧路径零回归）──────────────

def test_scenario_first_connect_without_ready_always_identify():
    async def flow():
        api = FakeApi()
        ws1 = FakeWs([_hello(s=1), ConnectionClosed(None, None)])
        ws2 = FakeWs([_hello()])
        channel = _channel(MessageBus(), api, reconnect_backoff_s=0.01,
                           connect=_scripted_connect(iter([ws1, ws2])))
        task = asyncio.create_task(channel.run())
        ok = await _wait(lambda: ws2.url is not None and bool(ws2.sent))
        frames = [json.loads(s) for s in ws2.sent]
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return ok, frames, channel._session_id

    ok, frames, session_id = asyncio.run(flow())
    assert ok is True
    assert frames and frames[0]["op"] == 2      # 无会话凭据恒 IDENTIFY
    assert all(f["op"] != 6 for f in frames)    # 从未误发 RESUME
    assert session_id is None


# ── 场景 ④·止血组合：token 与 gateway 两处 httpx 超时均不退出 ────

def test_scenario_httpx_failures_at_both_stages_recover():
    async def flow():
        bus = MessageBus()
        api = FlakyNetApi(token_exc=httpx.ConnectTimeout("token 超时"),
                          gateway_exc=httpx.ConnectError("gateway 连接失败"))
        ws = FakeWs([_hello(),
                     _c2c_dispatch(msg_id="AFTERNET", content="网络恢复后说话")])
        channel = _channel(bus, api, reconnect_backoff_s=0.01,
                           connect=_scripted_connect(iter([ws])))
        agent_loop = AgentLoop(bus=bus, provider=EchoProvider(),
                               tools=ToolRegistry())
        tasks = [asyncio.create_task(agent_loop.run()),
                 asyncio.create_task(bus.dispatch_outbound()),
                 asyncio.create_task(channel.run())]
        await asyncio.sleep(0.01)
        identified = await _wait(lambda: bool(ws.sent) and api.tokens >= 2
                                 and api.gateways >= 2)
        replied = await _wait(lambda: bool(api.sent))
        agent_loop.stop()
        bus.stop()
        tasks[2].cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return identified, replied, api.sent, api

    identified, replied, sent, api = asyncio.run(flow())
    assert identified is True          # 两处 httpx 异常都被容错接住
    assert api.tokens >= 2 and api.gateways >= 2
    assert replied is True
    assert sent[0]["content"] == "回复：网络恢复后说话"
    assert sent[0]["msg_id"] == "AFTERNET"


# ── 场景 ⑤·resume 失败有界性：op6 被拒（op9）→ 必回 IDENTIFY ────

def test_scenario_resume_rejected_bounded_fallback():
    async def flow():
        api = FakeApi()
        ws1 = FakeWs([_hello(s=1),
                      {"op": 0, "t": "READY", "d": {"session_id": "S1"}},
                      ConnectionClosed(None, None)])
        # 服务端判会话失效：resume 后下发 op9
        ws2 = FakeWs([_hello(), {"op": 9, "d": False}])
        ws3 = FakeWs([_hello()])
        channel = _channel(MessageBus(), api, reconnect_backoff_s=0.01,
                           connect=_scripted_connect(iter([ws1, ws2, ws3])))
        task = asyncio.create_task(channel.run())
        ok = await _wait(lambda: ws3.url is not None and bool(ws3.sent))
        ws2_first = json.loads(ws2.sent[0]) if ws2.sent else None
        ws3_first = json.loads(ws3.sent[0]) if ok else None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return ws2_first, ws3_first, channel._session_id

    ws2_first, ws3_first, session_id = asyncio.run(flow())
    assert ws2_first == {"op": 6, "d": {"token": "QQBot TOKEN",
                                        "session_id": "S1", "seq": 1}}
    assert ws3_first is not None and ws3_first["op"] == 2  # 一次回退即复位
    assert session_id is None
    # 有界性：脚本仅 3 条连接，若存在 resume 失败循环 connect 早已耗尽
    # 抛"脚本连接已耗尽"且 ws3 不会被建立——ok=True 即无死循环证据


# ── 场景 ⑥·断线重连 _last_seq 连续、心跳携带最新 seq ─────────────

def test_scenario_seq_continuity_and_heartbeat_latest_seq():
    async def flow():
        api = FakeApi()
        ws1 = FakeWs([_hello(s=5, heartbeat_interval=30),
                      {"op": 0, "t": "GROUP_AT_MESSAGE_CREATE", "s": 6,
                       "d": {"content": "群消息"}},
                      ConnectionClosed(None, None)])
        ws2 = FakeWs([_hello(s=7, heartbeat_interval=30),
                      {"op": 0, "t": "GROUP_AT_MESSAGE_CREATE", "s": 8,
                       "d": {"content": "群消息"}}])
        channel = _channel(MessageBus(), api, reconnect_backoff_s=0.01,
                           connect=_scripted_connect(iter([ws1, ws2])))
        task = asyncio.create_task(channel.run())
        got_s6 = await _wait(lambda: channel._last_seq == 6)  # 断线前进度落地
        reconnected = await _wait(lambda: ws2.url is not None)
        got_s8 = await _wait(lambda: channel._last_seq == 8)  # 重连后单调推进
        # 停掉旋转的 recv 循环再驱动一拍真实心跳：Windows proactor 定时器
        # 在旋转等待下饥饿（sleep(1) 不到点），静止后 _heartbeat 正常到拍，
        # 断言 d 实时携带最新 s 序号（_heartbeat 每拍读 self._last_seq）
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        beat = asyncio.create_task(channel._heartbeat(ws2, 1000))
        has_hb = await _wait(
            lambda: any(json.loads(s) == {"op": 1, "d": 8} for s in ws2.sent),
            n=400)
        beat.cancel()
        await asyncio.gather(beat, return_exceptions=True)
        return got_s6, reconnected, got_s8, has_hb

    got_s6, reconnected, got_s8, has_hb = asyncio.run(flow())
    assert got_s6 is True             # 断线时刻 _last_seq 保留旧连接进度
    assert reconnected is True
    assert got_s8 is True             # 重连后跨连接单调推进（6→7→8 无回退）
    assert has_hb is True             # 心跳 d 携带最新 s 序号


# ── 场景 ⑦·preview 与 delivery 账本零回归抽样 ────────────────────

def test_scenario_preview_and_ledger_untouched_by_resume(tmp_path):
    """resume 全链不触碰 _live/_inbox 状态：无 delta 不产生 preview 帧；
    被动回复照常落账本 delivered；重启续投语义不受影响。"""
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        inbox = DeliveryInbox(tmp_path / "night31-inbox.db")
        ws1 = FakeWs([_hello(s=1),
                      {"op": 0, "t": "READY", "d": {"session_id": "S1"}},
                      ConnectionClosed(None, None)])
        ws2 = FakeWs([_hello(s=2),
                      {"op": 0, "t": "RESUMED", "d": {}},
                      _c2c_dispatch(msg_id="LEDGER1", content="账本消息")])
        channel = _channel(bus, api, reconnect_backoff_s=0.01,
                           connect=_scripted_connect(iter([ws1, ws2])),
                           stream_preview=True, inbox=inbox)
        # msg.seq 由 SessionStore 分发（无 store 则被动回复不落账本）
        agent_loop = AgentLoop(bus=bus, provider=EchoProvider(),
                               tools=ToolRegistry(),
                               session_store=SessionStore(
                                   tmp_path / "night31-session.db"))
        tasks = [asyncio.create_task(agent_loop.run()),
                 asyncio.create_task(bus.dispatch_outbound()),
                 asyncio.create_task(channel.run())]
        await asyncio.sleep(0.01)
        replied = await _wait(lambda: bool(api.sent))
        live_after = channel._live
        pending_after = inbox.load_pending(CHANNEL)
        row = inbox.get(f"qqbot|c2c:OPENID1|2")  # session 库 user=1/assistant=2
        agent_loop.stop()
        bus.stop()
        tasks[2].cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return replied, live_after, pending_after, row, api.sent

    replied, live_after, pending_after, row, sent = asyncio.run(flow())
    assert replied is True
    assert live_after is None          # 无 delta：preview 状态零触碰
    assert pending_after == []         # 账本行已 delivered，无滞留 pending
    assert row is not None and row["status"] == "delivered"
    assert sent[0]["msg_id"] == "LEDGER1"  # 被动回复语义不受 resume 影响
