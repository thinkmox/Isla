"""night15-vision-kernel：多模态组消息内核（渠道无关）。

全离线：download 注入假实现 / 本地 tmp 图片路径；loop 集成用假
provider 断言 messages content 形态（str vs list）。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import agent.multimodal as multimodal_module
from agent.loop import AgentLoop
from agent.multimodal import build_user_content
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus


def _fake_download(data=b"IMG", mime="image/png", fail=False):
    """假 download：记录调用、返回 (bytes, mime) 或 None（失败）。"""
    calls: list[str] = []

    def download(url: str):
        calls.append(url)
        if fail:
            return None
        return data, mime

    download.calls = calls  # type: ignore[attr-defined]
    return download


# ── 纯函数面 ──────────────────────────────────────────────────────


def test_empty_media_returns_text_unchanged():
    assert build_user_content("你好", [], multimodal=True) == "你好"
    assert build_user_content("你好", None, multimodal=False) == "你好"


def test_url_download_becomes_data_uri_part():
    download = _fake_download(b"\x89PNG", "image/png")
    out = build_user_content("看图", ["https://e.example/a.png"],
                             multimodal=True, download=download)
    assert isinstance(out, list)
    # images 在前、text 在尾
    assert out[0]["type"] == "image_url"
    assert out[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert out[-1] == {"type": "text", "text": "看图"}
    assert len(out) == 2
    assert download.calls == ["https://e.example/a.png"]


def test_download_failure_degrades_to_text_ref():
    download = _fake_download(fail=True)
    out = build_user_content("看图", ["https://e.example/a.png"],
                             multimodal=True, download=download)
    assert isinstance(out, str)  # 全部失败 → 纯文本
    assert "看图" in out
    assert "[附加媒体]" in out
    assert "图片URL（下载失败）" in out


def test_non_image_and_unavailable_paths_become_file_refs(tmp_path):
    txt = tmp_path / "note.txt"
    txt.write_text("hello", encoding="utf-8")
    out = build_user_content(
        "附件", ["https://e.example/x.png", str(txt), str(tmp_path / "gone.png")],
        multimodal=True, download=_fake_download(fail=True),
    )
    assert isinstance(out, str)
    assert "文件路径" in out and "不可用媒体路径" in out


def test_local_image_path_base64(tmp_path):
    img = tmp_path / "pic.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0JFIF")
    out = build_user_content("看", [str(img)], multimodal=True,
                             download=_fake_download())
    assert isinstance(out, list)
    assert out[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert out[-1]["text"] == "看"


def test_multimodal_false_text_refs_degradation():
    out = build_user_content("看", ["https://e.example/a.png"],
                             multimodal=False)
    assert out == "看\n\n[附加媒体]\n- 图片URL: https://e.example/a.png"


def test_max_images_truncate_overflow_to_refs():
    download = _fake_download()
    media = [f"https://e.example/{i}.png" for i in range(6)]
    out = build_user_content("多图", media, multimodal=True,
                             download=download, max_images=4)
    assert isinstance(out, list)
    image_parts = [p for p in out if p["type"] == "image_url"]
    assert len(image_parts) == 4  # 截断到上限
    text = out[-1]["text"]
    assert "超出 4 张上限" in text
    for i in (4, 5):
        assert f"{i}.png" in text  # 超出者转文本引用


def test_default_download_used_when_not_injected(monkeypatch):
    """未注入 download 时用模块缺省实现（测试经 monkeypatch 保持离线）。"""
    calls: list[str] = []

    def fake_default(url):
        calls.append(url)
        return b"x", "image/webp"

    monkeypatch.setattr(multimodal_module, "_download_with_urllib", fake_default)
    out = build_user_content("t", ["https://e/w.webp"], multimodal=True)
    assert isinstance(out, list)
    assert out[0]["image_url"]["url"].startswith("data:image/webp;base64,")
    assert calls == ["https://e/w.webp"]


def test_default_urllib_rejects_non_image():
    """缺省实现拒收非 image/* Content-Type（假响应对象，不发网络）。"""
    class _FakeResp:
        def __init__(self, ctype):
            self.headers = {"Content-Type": ctype}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n):
            return b"x"

    class _FakeOpener:
        def __init__(self, ctype):
            self._ctype = ctype

        def __call__(self, req, timeout):
            return _FakeResp(self._ctype)

    orig = multimodal_module.urllib.request.urlopen
    multimodal_module.urllib.request.urlopen = _FakeOpener("text/html")
    try:
        assert multimodal_module._download_with_urllib("https://e/x") is None
        multimodal_module.urllib.request.urlopen = _FakeOpener("image/png")
        got = multimodal_module._download_with_urllib("https://e/x")
        assert got == (b"x", "image/png")
    finally:
        multimodal_module.urllib.request.urlopen = orig


def test_default_urllib_never_raises():
    """任何异常（坏 URL 等）一律返回 None，绝不抛。"""
    assert multimodal_module._download_with_urllib("not-a-url") is None


# ── loop 集成两态 ─────────────────────────────────────────────────


class _CaptureProvider:
    """记录 provider 收到的 messages；正文固定回复。"""

    streams_deltas = False

    def __init__(self) -> None:
        self.messages: list[list[dict]] = []

    async def chat(self, *, messages, tools, model, max_tokens, system, **kwargs):
        self.messages.append([dict(m) for m in messages])
        return SimpleNamespace(tool_calls=None, content="收到")


def _msg(content: str, media=None) -> InboundMessage:
    return InboundMessage(channel="cli", sender="u", chat_id="c",
                          content=content, media=list(media or []))


def _run(provider, msg, **loop_kwargs) -> None:
    async def flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         **loop_kwargs)
        await loop.handle_message(msg)

    asyncio.run(flow())


def test_loop_vision_on_builds_list_content(tmp_path, monkeypatch):
    def fake_default(url):
        return b"\x89PNG", "image/png"

    monkeypatch.setattr(multimodal_module, "_download_with_urllib", fake_default)
    provider = _CaptureProvider()
    _run(provider, _msg("这是什么", ["https://e/a.png"]), vision_enabled=True)
    user_msg = provider.messages[0][-1]
    assert isinstance(user_msg["content"], list)
    assert user_msg["content"][0]["type"] == "image_url"
    assert user_msg["content"][-1] == {"type": "text", "text": "这是什么"}


def test_loop_vision_off_same_event_str_content():
    """vision 关：同事件走现状路径（str content，media 忽略）。"""
    provider = _CaptureProvider()
    _run(provider, _msg("这是什么", ["https://e/a.png"]))
    user_msg = provider.messages[0][-1]
    assert user_msg["content"] == "这是什么"


def test_loop_vision_on_empty_text_store_placeholder(tmp_path):
    """带图正文空白：provider 收 list（text part 占位）、落库文本「[图片]」。"""
    from agent.session_store import SessionStore

    img = tmp_path / "p.png"
    img.write_bytes(b"PNG")
    store = SessionStore(tmp_path / "isla.db")
    provider = _CaptureProvider()

    async def flow():
        bus = MessageBus()
        loop = AgentLoop(bus=bus, provider=provider, tools=ToolRegistry(),
                         session_store=store, vision_enabled=True)
        await loop.handle_message(_msg("", [str(img)]))

    try:
        asyncio.run(flow())
        user_msg = provider.messages[0][-1]
        assert isinstance(user_msg["content"], list)
        assert user_msg["content"][-1]["text"] == ""
        events = store.load_history("cli")
        user_events = [e for e in events if e.role == "user"]
        assert user_events[-1].text == "[图片]"  # 落库占位
    finally:
        store._conn.close()


def test_loop_vision_on_without_media_unchanged():
    """vision 开但 media 空：现状路径逐字节（无图消息零影响）。"""
    provider = _CaptureProvider()
    _run(provider, _msg("纯文本"), vision_enabled=True)
    user_msg = provider.messages[0][-1]
    assert user_msg["content"] == "纯文本"


# ── config 键 ─────────────────────────────────────────────────────


def test_config_vision_key_default_and_validation(tmp_path):
    from agent.config import Config, _validate

    try:
        _validate({"provider": "qwen", "model": "m", "vision_enabled": "yes"})
        raised = False
    except ValueError as e:
        raised = "config.vision_enabled" in str(e)
    assert raised

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text('{"provider": "qwen", "model": "m"}', encoding="utf-8")
    cfg = Config.load(cfg_path)
    assert cfg.vision_enabled is False

    import json
    example = json.load(open("config.example.json", encoding="utf-8"))
    assert example["vision_enabled"] is False
