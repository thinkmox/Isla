"""e8-qqbot-channel：QQBot 渠道离线测试。

FakeApi（token/gateway/发送调用记录）+ FakeWs（脚本化 recv 帧序列耗尽
后挂起 + send 帧记录）；真 MessageBus；回复侧直接调用 _on_response 置
事件，不经 AgentLoop。ensure_event_loop 垫片由 conftest 提供。
不发真实请求、不连 wss 网关、不绑端口。
"""
from __future__ import annotations

import asyncio
import json

import pytest

from agent.outbound import OutboundMessage
from bus.queue import MessageBus
from channels.qqbot import CHANNEL, INTENTS, QQBotChannel
from channels.qqbot_api import QQBotApiError
from websockets.exceptions import ConnectionClosed


class FakeApi:
    """token/gateway 计数 + C2C 发送/输入中调用记录；可注入发送失败。"""

    def __init__(self, gateway_urls=None) -> None:
        self.tokens = 0
        self.gateways = 0
        self.gateway_urls = list(gateway_urls or ["wss://fake/gateway"])
        self.sent: list[dict] = []
        self.notifies: list[tuple] = []
        self.fail_next_send: Exception | None = None

    async def get_access_token(self) -> str:
        self.tokens += 1
        return "TOKEN"

    async def get_gateway(self) -> str:
        self.gateways += 1
        if len(self.gateway_urls) > 1:
            return self.gateway_urls.pop(0)
        return self.gateway_urls[0]

    async def send_c2c_message(self, openid, content, msg_seq, msg_id=None):
        if self.fail_next_send is not None:
            err = self.fail_next_send
            self.fail_next_send = None
            raise err
        self.sent.append({"openid": openid, "content": content,
                          "msg_seq": msg_seq, "msg_id": msg_id})
        return {"id": "M"}

    async def send_input_notify(self, openid, msg_id, msg_seq):
        self.notifies.append((openid, msg_id, msg_seq))
        return {}


class FakeWs:
    """脚本化 recv 帧序列（耗尽后挂起等待）+ send 帧记录。"""

    def __init__(self, frames=None) -> None:
        self.frames = list(frames or [])
        self.sent: list[str] = []
        self.closed = False
        self.url: str | None = None

    def push(self, frame) -> None:
        self.frames.append(frame)

    async def send(self, payload: str) -> None:
        await asyncio.sleep(0)  # 让出控制权，模拟真实网络 await
        self.sent.append(payload)

    async def recv(self):
        while True:
            if self.frames:
                item = self.frames.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item if isinstance(item, str) else json.dumps(item)
            await asyncio.sleep(0.01)  # 挂起等待新帧

    async def close(self) -> None:
        self.closed = True


def _hello(s=1, heartbeat_interval=30000) -> dict:
    return {"op": 10, "d": {"heartbeat_interval": heartbeat_interval}, "s": s}


def _c2c_data(openid="OPENID1", content="你好", msg_id="MSG1") -> dict:
    return {"id": msg_id, "author": {"user_openid": openid}, "content": content}


def _c2c_dispatch(**kwargs) -> dict:
    return {"op": 0, "t": "C2C_MESSAGE_CREATE", "s": 5, "d": _c2c_data(**kwargs)}


def _channel(api=None, **kwargs) -> QQBotChannel:
    return QQBotChannel(
        bus=kwargs.pop("bus", MessageBus()),
        api=api or FakeApi(),
        **kwargs,
    )


async def _wait(predicate, n=300):
    for _ in range(n):
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return False


# ── op10 Hello → IDENTIFY + 心跳 ─────────────────────────────────

def test_op10_sends_identify_with_token_intents_shard():
    async def flow():
        ws = FakeWs([_hello()])
        async def connect(url):
            ws.url = url
            return ws
        channel = _channel(connect=connect)
        task = asyncio.create_task(channel.run())
        identified = await _wait(lambda: bool(ws.sent))
        identify = json.loads(ws.sent[0]) if identified else None
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return identify, ws.url

    identify, url = asyncio.run(flow())
    assert identify == {"op": 2, "d": {"token": "QQBot TOKEN",
                                       "intents": INTENTS, "shard": [0, 1]}}
    assert url == "wss://fake/gateway"


def test_heartbeat_sends_latest_seq():
    async def flow():
        # heartbeat_interval=30ms → max(1, 0.03)=1s 下限；期间先收一条
        # s=9 的群事件（被忽略但推进 _last_seq），心跳须携带 9
        ws = FakeWs([_hello(heartbeat_interval=30),
                     {"op": 0, "t": "GROUP_AT_MESSAGE_CREATE", "s": 9,
                      "d": {"content": "群消息"}}])
        async def connect(url):
            return ws
        channel = _channel(connect=connect)
        task = asyncio.create_task(channel.run())
        await _wait(lambda: len(ws.sent) >= 2, n=250)  # IDENTIFY + 1 次心跳
        frames = [json.loads(s) for s in ws.sent]
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return frames

    frames = asyncio.run(flow())
    assert frames[0]["op"] == 2
    assert len(frames) >= 2
    assert frames[1] == {"op": 1, "d": 9}  # 最新 s 序号，非 None 非 1


# ── C2C 入站：投递 bus + 记录 msg_id + 输入中提示 ────────────────

def test_c2c_message_inbound_records_msg_id_and_notifies():
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        channel = _channel(api, bus=bus)
        task = asyncio.create_task(
            channel.handle_dispatch("C2C_MESSAGE_CREATE", _c2c_data()))
        assert await _wait(lambda: bus.inbound_size)
        msg = await asyncio.wait_for(bus.consume_inbound(), timeout=1)
        await channel._on_response(OutboundMessage(channel=CHANNEL, text="好的"))
        handled = await asyncio.wait_for(task, timeout=1)
        return msg, handled, channel, api

    msg, handled, channel, api = asyncio.run(flow())
    assert handled is True
    assert msg.channel == CHANNEL
    assert msg.sender == "OPENID1"
    assert msg.chat_id == "c2c:OPENID1"
    assert msg.session_key == "qqbot:c2c:OPENID1"
    assert msg.content == "你好"
    assert channel._last_c2c_msg_id == {"OPENID1": "MSG1"}
    assert api.notifies == [("OPENID1", "MSG1", 1)]  # 输入中提示已发


def test_c2c_openid_falls_back_to_top_level_field():
    async def flow():
        bus = MessageBus()
        channel = _channel(bus=bus)
        data = {"id": "M2", "user_openid": "TOPLEVEL", "content": "在吗"}
        task = asyncio.create_task(channel.handle_dispatch("C2C_MESSAGE_CREATE", data))
        assert await _wait(lambda: bus.inbound_size)
        msg = await asyncio.wait_for(bus.consume_inbound(), timeout=1)
        await channel._on_response(OutboundMessage(channel=CHANNEL, text="好"))
        handled = await asyncio.wait_for(task, timeout=1)
        return msg, handled

    msg, handled = asyncio.run(flow())
    assert handled is True
    assert msg.sender == "TOPLEVEL"
    assert msg.chat_id == "c2c:TOPLEVEL"


# ── 白名单 ───────────────────────────────────────────────────────

def test_is_allowed_empty_allows_all_and_exact_match():
    assert _channel().is_allowed("任何人") is True
    channel = _channel(allow_from=["OPENID1", "OPENID2"])
    assert channel.is_allowed("OPENID1") is True
    assert channel.is_allowed("openid1") is False  # 精确匹配，大小写敏感
    assert channel.is_allowed("OTHER") is False


def test_allowlist_rejects_silently_without_inbound():
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        channel = _channel(api, bus=bus, allow_from=["OPENID1"])
        handled = await channel.handle_dispatch(
            "C2C_MESSAGE_CREATE", _c2c_data(openid="OUTSIDER"))
        return handled, bus.inbound_size, api.notifies, api.sent

    handled, inbound, notifies, sent = asyncio.run(flow())
    assert handled is False
    assert inbound == 0
    assert notifies == []
    assert sent == []


# ── 群事件与空文本忽略 ───────────────────────────────────────────

def test_group_and_unknown_events_ignored():
    async def flow():
        bus = MessageBus()
        channel = _channel(bus=bus)
        group = await channel.handle_dispatch(
            "GROUP_AT_MESSAGE_CREATE", {"content": "群里说话"})
        at_mask = await channel.handle_dispatch(
            "GROUP_ADD_ROBOT", {"content": ""})
        unknown = await channel.handle_dispatch("RESUMED", {})
        return group, at_mask, unknown, bus.inbound_size

    group, at_mask, unknown, inbound = asyncio.run(flow())
    assert (group, at_mask, unknown) == (False, False, False)
    assert inbound == 0


def test_empty_text_ignored():
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        channel = _channel(api, bus=bus)
        blank = await channel.handle_dispatch(
            "C2C_MESSAGE_CREATE", _c2c_data(content=""))
        spaces = await channel.handle_dispatch(
            "C2C_MESSAGE_CREATE", _c2c_data(content="   "))
        return blank, spaces, bus.inbound_size, api.notifies

    blank, spaces, inbound, notifies = asyncio.run(flow())
    assert blank is False and spaces is False
    assert inbound == 0
    assert notifies == []  # 空文本在记录 msg_id 之前忽略


# ── 出站路由：被动 msg_id + msg_seq 单调 + 整条不切分 ────────────

def test_outbound_routes_passive_msg_id_monotonic_seq_full_text():
    async def flow():
        api = FakeApi()
        channel = _channel(api)
        channel._last_c2c_msg_id["OPENID1"] = "MSG1"
        channel._reply_chat_id = "c2c:OPENID1"
        long_text = "长" * 5000  # QQBot 语义整条发送，不切分
        await channel._on_response(OutboundMessage(channel=CHANNEL, text=long_text))
        await channel._on_response(OutboundMessage(channel=CHANNEL, text="第二条"))
        # 无 c2c: 前缀的裸 openid：直接取值，无 msg_id 记录则不带被动字段
        channel._reply_chat_id = "BAREOPENID"
        await channel._on_response(OutboundMessage(channel=CHANNEL, text="裸 openid"))
        return api.sent

    sent = asyncio.run(flow())
    assert len(sent) == 3
    assert sent[0]["content"] == "长" * 5000  # 整条，逐字符相等
    assert sent[0]["msg_id"] == "MSG1"        # 被动回复带 msg_id
    assert sent[1] == {"openid": "OPENID1", "content": "第二条",
                       "msg_seq": 2, "msg_id": "MSG1"}
    assert sent[0]["msg_seq"] < sent[1]["msg_seq"] < sent[2]["msg_seq"]  # 单调
    assert sent[2] == {"openid": "BAREOPENID", "content": "裸 openid",
                       "msg_seq": 3, "msg_id": None}


def test_on_response_ignores_other_channel_but_sets_event():
    async def flow():
        channel = _channel()
        await channel._on_response(OutboundMessage(channel="web", text="hi"))
        return channel._response_ready.is_set()

    assert asyncio.run(flow()) is True


def test_on_response_sets_event_even_when_send_raises():
    async def flow():
        api = FakeApi()
        api.fail_next_send = QQBotApiError(status_code=403, description="forbidden")
        channel = _channel(api)
        channel._reply_chat_id = "c2c:OPENID1"
        with pytest.raises(QQBotApiError):
            await channel._on_response(OutboundMessage(channel=CHANNEL, text="hi"))
        return channel._response_ready.is_set()  # finally 置事件：不卡渠道

    assert asyncio.run(flow()) is True


# ── 出站纯文本（night30-markdown-plain）──────────────────────────

def test_outbound_markdown_converted_to_plain_by_default():
    """默认 plain_text=True：markdown 回复在发送前转纯文本。"""
    async def flow():
        api = FakeApi()
        channel = _channel(api)
        channel._reply_chat_id = "c2c:OPENID1"
        await channel._on_response(OutboundMessage(
            channel=CHANNEL,
            text="**你好**\n```python\nprint(1)\n```",
        ))
        return api.sent

    sent = asyncio.run(flow())
    assert sent[0]["content"] == "你好\nprint(1)"


def test_outbound_plain_text_false_keeps_markdown_raw():
    """plain_text=False：markdown 原文直发（E8 旧行为）。"""
    async def flow():
        api = FakeApi()
        channel = _channel(api, plain_text=False)
        channel._reply_chat_id = "c2c:OPENID1"
        await channel._on_response(OutboundMessage(
            channel=CHANNEL, text="**原样**",
        ))
        return api.sent

    sent = asyncio.run(flow())
    assert sent[0]["content"] == "**原样**"


def test_outbound_push_target_also_converted():
    """chat_id 定向推送同走转换（_send_plain 直发路径）。"""
    async def flow():
        api = FakeApi()
        channel = _channel(api)
        await channel._on_response(OutboundMessage(
            channel=CHANNEL, text="**推送**", chat_id="c2c:OPENID1",
        ))
        return api.sent

    sent = asyncio.run(flow())
    assert sent[0]["content"] == "推送"


# ── 订阅 ─────────────────────────────────────────────────────────

def test_constructor_subscribes_outbound():
    bus = MessageBus()
    channel = _channel(bus=bus)
    assert channel._on_response in bus._subscribers[CHANNEL]


# ── op7 服务器要求重连：不退出，重走 get_gateway 继续处理 ────────

def test_op7_reconnects_and_continues_processing():
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        ws1 = FakeWs([_hello(), {"op": 7, "d": None, "s": 2}])
        ws2 = FakeWs([])
        scripted = iter([ws1, ws2])

        async def connect(url):
            try:
                ws = next(scripted)
            except StopIteration:
                raise ConnectionError("脚本连接已耗尽")
            ws.url = url
            return ws

        channel = _channel(api, bus=bus, reconnect_backoff_s=0.01, connect=connect)
        run_task = asyncio.create_task(channel.run())
        # op7 → ConnectionError → 退避重连 → 重走 get_gateway
        reconnected = await _wait(lambda: api.gateways >= 2)
        # 重连后的连接上继续处理后续消息
        ws2.push(_c2c_dispatch())
        got_inbound = await _wait(lambda: bus.inbound_size == 1)
        msg = await asyncio.wait_for(bus.consume_inbound(), timeout=1)
        await channel._on_response(OutboundMessage(channel=CHANNEL, text="好的"))
        replied = await _wait(lambda: bool(api.sent))
        run_task.cancel()
        await asyncio.gather(run_task, return_exceptions=True)
        return reconnected, ws1.closed, got_inbound, replied, api, ws2

    reconnected, ws1_closed, got_inbound, replied, api, ws2 = asyncio.run(flow())
    assert reconnected is True
    assert ws1_closed is True                       # op7 断开旧连接
    assert api.gateways == 2                        # 重连重走 get_gateway
    assert ws2.url == "wss://fake/gateway"
    assert got_inbound is True
    assert replied is True
    assert api.sent == [{"openid": "OPENID1", "content": "好的",
                         "msg_seq": api.sent[0]["msg_seq"], "msg_id": "MSG1"}]


# ── recv 抛 ConnectionClosed：退避后重连不退出 ───────────────────

def test_recv_connection_closed_reconnects():
    async def flow():
        bus = MessageBus()
        api = FakeApi()
        ws1 = FakeWs([_hello(), ConnectionClosed(None, None)])
        ws2 = FakeWs([_c2c_dispatch()])
        scripted = iter([ws1, ws2])

        async def connect(url):
            try:
                ws = next(scripted)
            except StopIteration:
                raise ConnectionError("脚本连接已耗尽")
            ws.url = url
            return ws

        channel = _channel(api, bus=bus, reconnect_backoff_s=0.01, connect=connect)
        run_task = asyncio.create_task(channel.run())
        reconnected = await _wait(lambda: api.gateways >= 2)
        got_inbound = await _wait(lambda: bus.inbound_size == 1)
        msg = await asyncio.wait_for(bus.consume_inbound(), timeout=1)
        await channel._on_response(OutboundMessage(channel=CHANNEL, text="好"))
        replied = await _wait(lambda: bool(api.sent))
        run_task.cancel()
        await asyncio.gather(run_task, return_exceptions=True)
        return reconnected, ws1.closed, got_inbound, replied, api.sent

    reconnected, ws1_closed, got_inbound, replied, sent = asyncio.run(flow())
    assert reconnected is True
    assert ws1_closed is True
    assert got_inbound is True                      # 重连后继续处理消息
    assert replied is True
    assert sent[0]["content"] == "好"


# ── CancelledError 直接上抛不吞 ──────────────────────────────────

def test_cancelled_error_propagates_out_of_run():
    async def flow():
        api = FakeApi()
        ws = FakeWs()

        async def connect(url):
            return ws

        channel = _channel(api, connect=connect)
        task = asyncio.create_task(channel.run())
        started = await _wait(lambda: api.tokens >= 1)  # 已进入连接流程
        task.cancel()
        try:
            await task
            outcome = "no-raise"
        except asyncio.CancelledError:
            outcome = "cancelled"
        return started, outcome

    started, outcome = asyncio.run(flow())
    assert started is True
    assert outcome == "cancelled"


# ── 出站附加图片（表情包）上传与 fail-open 发送 ───────────────────

def test_qqbot_api_upload_and_send_media():
    from channels.qqbot_api import QQBotApi

    calls = []

    async def transport(method, url, body, auth):
        calls.append((method, url, body, auth))
        if "getAppAccessToken" in url:
            return 200, {"access_token": "tok", "expires_in": 7200}
        if url.endswith("/v2/users/OPENID1/files"):
            return 200, {"file_info": "INFO_ABC"}
        return 200, {"id": "M1"}

    async def flow():
        api = QQBotApi("app", "sec", transport=transport)
        info = await api.upload_c2c_image("OPENID1", b"\xff\xd8\xff\xe0img")
        await api.send_c2c_media("OPENID1", info, msg_seq=2, msg_id="MSG1")
        return info

    info = asyncio.run(flow())
    assert info == "INFO_ABC"
    upload_call = calls[1]
    assert upload_call[0] == "POST"
    assert upload_call[2]["file_type"] == 1
    assert upload_call[2]["srv_send_msg"] is False
    assert isinstance(upload_call[2]["file_data"], str) and upload_call[2]["file_data"]
    send_call = calls[2]
    assert send_call[2] == {
        "msg_type": 7,
        "media": {"file_info": "INFO_ABC"},
        "msg_seq": 2,
        "msg_id": "MSG1",
    }


def test_outbound_media_sends_after_text_and_is_fail_open(tmp_path):
    img = tmp_path / "oh_meh.jpg"
    img.write_bytes(b"fake-jpg-bytes")

    uploaded = []
    sent_media = []

    class MediaFakeApi(FakeApi):
        def __init__(self, fail_upload: bool = False):
            super().__init__()
            self.fail_upload = fail_upload

        async def upload_c2c_image(self, openid: str, image_bytes: bytes) -> str:
            if self.fail_upload:
                raise RuntimeError("upload boom")
            uploaded.append((openid, image_bytes))
            return "FILE_INFO_1"

        async def send_c2c_media(self, openid: str, file_info: str, msg_seq: int, msg_id=None):
            sent_media.append({"openid": openid, "file_info": file_info, "msg_seq": msg_seq, "msg_id": msg_id})
            return {"id": "IMG1"}

    async def flow_ok():
        api = MediaFakeApi()
        ch = _channel(api)
        ch._reply_chat_id = "c2c:OPENID1"
        ch._last_c2c_msg_id["OPENID1"] = "MSG1"
        await ch._on_response(OutboundMessage(channel=CHANNEL, text="行吧", media=[str(img)]))
        return api.sent

    sent_text = asyncio.run(flow_ok())
    assert len(sent_text) == 1 and sent_text[0]["content"] == "行吧"
    assert uploaded == [("OPENID1", b"fake-jpg-bytes")]
    assert len(sent_media) == 1
    assert sent_media[0]["file_info"] == "FILE_INFO_1"
    assert sent_media[0]["msg_id"] == "MSG1"
    assert sent_media[0]["msg_seq"] > sent_text[0]["msg_seq"]

    # 上传失败严格 fail-open：不影响正文送达，不抛异常
    async def flow_fail():
        api = MediaFakeApi(fail_upload=True)
        ch = _channel(api)
        ch._reply_chat_id = "c2c:OPENID1"
        ch._last_c2c_msg_id["OPENID1"] = "MSG1"
        await ch._on_response(OutboundMessage(channel=CHANNEL, text="正文照发", media=[str(img)]))
        return api.sent

    sent_text_fail = asyncio.run(flow_fail())
    assert len(sent_text_fail) == 1 and sent_text_fail[0]["content"] == "正文照发"

