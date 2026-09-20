"""night15-vision-qqbot：qqbot 附件入站（可行性硬门已过：官方
C2C_MESSAGE_CREATE 事件定义含 attachments: []MessageAttachment
{content_type,url}，多社区 SDK 交叉证实；防御式降级兜 URL 可达性风险）。

fixture 事件全离线（手法同 test_qqbot_channel/test_qqbot_preview）：
FakeApi + RecordingBus + 假 provider，handle_dispatch 单步驱动。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import agent.multimodal as multimodal_module
from agent.loop import AgentLoop
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus
from channels.qqbot import QQBotChannel


class FakeApi:
    """C2C 发送/输入中调用记录（离线）。"""

    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send_c2c_message(self, openid, content, msg_seq, msg_id=None):
        self.sent.append({"openid": openid, "content": content})
        return {"id": "M"}

    async def send_input_notify(self, openid, msg_id, msg_seq):
        return {}

    async def send_stream_message(self, openid, content, msg_seq, msg_id,
                                  index, is_final, stream_msg_id=None):
        raise AssertionError("stream preview 本轮不应触达")

    async def delete_message(self, openid, message_id):
        return {}


class RecordingBus(MessageBus):
    """记录 publish_inbound 的 bus（断言 media 填充用）。"""

    def __init__(self) -> None:
        super().__init__()
        self.inbound: list[InboundMessage] = []

    async def publish_inbound(self, msg: InboundMessage) -> None:
        self.inbound.append(msg)
        await super().publish_inbound(msg)


class FakePlainProvider:
    """记录 messages 的非流式假 provider。"""

    streams_deltas = False

    def __init__(self) -> None:
        self.messages: list[list[dict]] = []

    async def chat(self, *, messages, tools, model, max_tokens, system, **kwargs):
        self.messages.append([dict(m) for m in messages])
        return SimpleNamespace(tool_calls=None, content="收到")


def _c2c_data(content="", attachments=None, msg_id="MSG1") -> dict:
    data = {"id": msg_id, "author": {"user_openid": "O1"}, "content": content}
    if attachments is not None:
        data["attachments"] = attachments
    return data


def _run_turn(data: dict, *, vision_enabled: bool = False):
    """跑一轮 handle_dispatch（带三后台泵），返回 (bus, api, provider)。

    所有 await 均带超时护栏、收尾强制取消泵任务——竞态/回归一律快速
    失败而非挂起（承接 night2~14 教训：离线测试不得依赖真实时序）。"""

    async def flow():
        bus = RecordingBus()
        api = FakeApi()
        provider = FakePlainProvider()
        channel = QQBotChannel(bus=bus, api=api, stream_preview=False)
        agent_loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                               vision_enabled=vision_enabled)
        tasks = [
            asyncio.create_task(agent_loop.run()),
            asyncio.create_task(bus.dispatch_outbound()),
        ]
        try:
            delivered = await asyncio.wait_for(
                channel.handle_dispatch("C2C_MESSAGE_CREATE", data), 10)
        finally:
            agent_loop.stop()
            bus.stop()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return delivered, bus, api, provider

    return asyncio.run(flow())


def test_event_without_attachments_unchanged():
    """无 attachments 字段：零变化（media 空、文本路径照旧）。"""
    delivered, bus, api, provider = _run_turn(_c2c_data(content="你好"))
    assert bus.inbound[0].media == []
    assert bus.inbound[0].content == "你好"
    assert provider.messages[0][-1]["content"] == "你好"
    assert api.sent[-1]["content"] == "收到"


def test_pure_image_not_dropped_placeholder_content():
    """纯图消息（content 空 + 有图）：不丢弃，content=[图片]，media 携 URL。"""
    delivered, bus, _api, provider = _run_turn(_c2c_data(attachments=[
        {"content_type": "image/png", "url": "https://cdn.example/a.png"},
    ]))
    assert bus.inbound[0].content == "[图片]"
    assert bus.inbound[0].media == ["https://cdn.example/a.png"]
    # vision 关：文本路径（占位文本进 provider）
    assert provider.messages[0][-1]["content"] == "[图片]"


def test_mixed_image_and_text_keeps_both():
    """图文混排：content 原样 + media 携带全部图片 URL。"""
    delivered, bus, _api, _provider = _run_turn(_c2c_data(
        content="这两张哪个好看",
        attachments=[
            {"content_type": "image/jpeg", "url": "https://cdn.example/1.jpg"},
            {"content_type": "image/png", "url": "https://cdn.example/2.png"},
        ],
    ))
    assert bus.inbound[0].content == "这两张哪个好看"
    assert bus.inbound[0].media == [
        "https://cdn.example/1.jpg", "https://cdn.example/2.png",
    ]


def test_bad_attachment_elements_ignored_itemwise():
    """坏元素（非 dict/缺字段/URL 空/非 image 类型）逐条忽略，好元素保留。"""
    delivered, bus, _api, _provider = _run_turn(_c2c_data(
        content="看",
        attachments=[
            "not-a-dict",
            {"url": "https://cdn.example/no-ctype.png"},
            {"content_type": "image/png"},
            {"content_type": "application/pdf", "url": "https://cdn/x.pdf"},
            {"content_type": "image/webp", "url": "   "},
            {"content_type": "image/webp", "url": "https://cdn.example/ok.webp"},
        ],
    ))
    assert bus.inbound[0].media == ["https://cdn.example/ok.webp"]


def test_attachments_wrong_shape_treated_absent():
    """attachments 非 list（坏形状）：视同缺失，文本路径零变化。"""
    delivered, bus, api, provider = _run_turn(_c2c_data(content="你好", attachments="oops"))
    assert bus.inbound[0].media == []
    assert provider.messages[0][-1]["content"] == "你好"
    assert api.sent, "文本回复照常发送"


def test_empty_text_without_media_still_dropped():
    """空文本且无图：维持既有丢弃语义（纯图豁免不放大到空消息）。"""
    delivered, bus, _api, _provider = _run_turn(_c2c_data(content=""))
    assert delivered is False
    assert bus.inbound == []


def test_e2e_vision_on_provider_receives_image_part(monkeypatch):
    """e2e 开态：附件事件 → vision on → provider 收到 image_url part。"""

    def fake_default(url):
        assert url == "https://cdn.example/a.png"
        return b"\x89PNG", "image/png"

    monkeypatch.setattr(multimodal_module, "_download_with_urllib", fake_default)
    _delivered, _bus, _api, provider = _run_turn(
        _c2c_data(attachments=[
            {"content_type": "image/png", "url": "https://cdn.example/a.png"},
        ]),
        vision_enabled=True,
    )
    user_msg = provider.messages[0][-1]
    assert isinstance(user_msg["content"], list)
    image_parts = [p for p in user_msg["content"] if p.get("type") == "image_url"]
    assert len(image_parts) == 1
    assert image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert user_msg["content"][-1] == {"type": "text", "text": "[图片]"}


def test_e2e_vision_off_same_event_text_path():
    """e2e 关态：同一事件走文本降级路径（str content 零回归）。"""
    _delivered, _bus, api, provider = _run_turn(
        _c2c_data(attachments=[
            {"content_type": "image/png", "url": "https://cdn.example/a.png"},
        ]),
        vision_enabled=False,
    )
    user_msg = provider.messages[0][-1]
    assert user_msg["content"] == "[图片]"  # str，不触网
    assert api.sent[-1]["content"] == "收到"
