"""opt9-qq-images：QQ 入站图片下载存档 + 正文注记。

extract_image_urls 单元（多图/CQ 参数顺序/无图空表）+ 渠道用例
（monkeypatch _download 假实现落 tmp 文件；images=True 文件落注入目录、
正文尾注含路径逐字符断言、下载失败不阻塞文本；images=False 零回归）。
CQ 码样例沿用 tests/test_qq_utils.py 既有写法，全部离线。
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from channels.qq import QQChannel
from channels.qq_utils import extract_image_urls
from bus.queue import MessageBus


# ── extract_image_urls 单元 ───────────────────────────────────────

def test_extract_single_image_url():
    raw = "[CQ:image,file=abc.jpg,url=http://example.com/abc.jpg] 看图"
    assert extract_image_urls(raw) == ["http://example.com/abc.jpg"]


def test_extract_multiple_images_in_order():
    raw = (
        "[CQ:image,file=a.png,url=https://x/a.png]"
        "中间文字"
        "[CQ:image,file=b.gif,url=https://x/b.gif?token=1]"
    )
    assert extract_image_urls(raw) == ["https://x/a.png", "https://x/b.gif?token=1"]


def test_extract_no_image_returns_empty():
    assert extract_image_urls("[CQ:at,qq=10000] 纯文本") == []
    assert extract_image_urls("") == []


def test_extract_image_without_url_param_skipped():
    raw = "[CQ:image,file=a.png][CQ:image,file=b.png,url=https://x/b.png]"
    assert extract_image_urls(raw) == ["https://x/b.png"]


def test_extract_url_left_as_is_no_decoding():
    raw = "[CQ:image,url=https://x/a%20b.png]"
    assert extract_image_urls(raw) == ["https://x/a%20b.png"]


# ── 渠道用例 ──────────────────────────────────────────────────────

class FakeClient:
    def __init__(self) -> None:
        self.private: list[tuple] = []

    async def send_private_msg(self, user_id, message):
        self.private.append((user_id, message))
        return {}


def _private_event(raw, user_id=42):
    return {"post_type": "message", "message_type": "private",
            "user_id": user_id, "raw_message": raw}


def _fake_download_factory(saved: dict, fail_urls: set | None = None):
    fail_urls = fail_urls or set()

    async def fake_download(self, url, chat_id, seq):
        if url in fail_urls:
            return None
        path = Path(self._attachments_dir) / chat_id / f"fake-{seq}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"img")
        saved[url] = str(path)
        return str(path)

    return fake_download


def _run_handle(channel, event):
    async def flow():
        if channel._reply_chat_id is None:
            pass
        task = asyncio.create_task(channel.handle_event(event))
        await asyncio.sleep(0.01)
        channel._response_ready.set()
        return await asyncio.wait_for(task, timeout=5.0)

    return asyncio.run(flow())


def test_images_true_downloads_and_annotates(tmp_path, monkeypatch):
    saved: dict = {}
    monkeypatch.setattr(QQChannel, "_download", _fake_download_factory(saved))
    client = FakeClient()
    got = []

    async def flow():
        bus = MessageBus()
        channel = QQChannel(bus=bus, client=client, bot_uin="1", images=True,
                            attachments_dir=str(tmp_path / "att"))
        async def drain():
            got.append(await bus.consume_inbound())

        d = asyncio.create_task(drain())
        task = asyncio.create_task(channel.handle_event(_private_event(
            "[CQ:image,file=a.png,url=https://x/a.png] 看这张"
            "[CQ:image,file=b.png,url=https://x/b.png]")))
        await asyncio.sleep(0.01)
        channel._response_ready.set()
        await asyncio.wait_for(task, timeout=5.0)
        d.cancel()
        await asyncio.gather(d, return_exceptions=True)

    asyncio.run(flow())
    # 两张图都落 tmp 注入目录
    assert set(saved) == {"https://x/a.png", "https://x/b.png"}
    for path in saved.values():
        assert str(tmp_path / "att") in path
        assert Path(path).exists()
    # 正文尾注逐字符：文本 + \n（附带图片 2 张：p1, p2）
    p1 = saved["https://x/a.png"]
    p2 = saved["https://x/b.png"]
    expected = "看这张\n（附带图片 2 张：" + p1 + ", " + p2 + "）"
    assert got and got[0].content == expected


def test_images_failed_download_does_not_block_text(tmp_path, monkeypatch):
    """下载全失败：不加注记，纯文本路径原样。"""
    saved: dict = {}
    monkeypatch.setattr(
        QQChannel, "_download",
        _fake_download_factory(saved, fail_urls={"https://x/a.png"}),
    )
    client = FakeClient()
    got = []

    async def flow():
        bus = MessageBus()
        channel = QQChannel(bus=bus, client=client, bot_uin="1", images=True,
                            attachments_dir=str(tmp_path / "att"))
        async def drain():
            got.append(await bus.consume_inbound())

        d = asyncio.create_task(drain())
        task = asyncio.create_task(channel.handle_event(_private_event(
            "[CQ:image,url=https://x/a.png] 文字还在")))
        await asyncio.sleep(0.01)
        channel._response_ready.set()
        await asyncio.wait_for(task, timeout=5.0)
        d.cancel()
        await asyncio.gather(d, return_exceptions=True)

    asyncio.run(flow())
    assert got and got[0].content == "文字还在"  # 无注记、文本不受阻


def test_images_false_zero_regression(tmp_path):
    """images=False：只剥 CQ 码不下载（现状回归）。"""
    client = FakeClient()
    got = []

    async def flow():
        bus = MessageBus()
        channel = QQChannel(bus=bus, client=client, bot_uin="1")
        async def drain():
            got.append(await bus.consume_inbound())

        d = asyncio.create_task(drain())
        task = asyncio.create_task(channel.handle_event(_private_event(
            "[CQ:image,url=https://x/a.png] 纯文本")))
        await asyncio.sleep(0.01)
        channel._response_ready.set()
        await asyncio.wait_for(task, timeout=5.0)
        d.cancel()
        await asyncio.gather(d, return_exceptions=True)

    asyncio.run(flow())
    assert got and got[0].content == "纯文本"
