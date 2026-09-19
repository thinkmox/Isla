"""sec10-tg-offset-persist：telegram 轮询 offset 持久化（night10 安全轮）。

重启不重复拉取/处理近期消息（重复执行历史指令属安全相关缺陷）：
offset 原子落盘（tmp + os.replace）、启动恢复、只推进不回退、损坏
文件静默从 0、落盘失败只 debug 不抛错。tmp_path 注入 offset_path，
FakeApi 沿用 test_tg_scenarios 模式，全部离线不触网。
"""
from __future__ import annotations

import asyncio
import logging

from bus.queue import MessageBus
from channels.telegram import TelegramChannel


class FakeApi:
    """脚本化 get_updates（沿用 test_tg_scenarios 模式），记录 offset。"""

    def __init__(self, script=None) -> None:
        self.script = list(script or [])
        self.offsets: list[int] = []

    async def get_updates(self, offset: int = 0, timeout: int = 50) -> list[dict]:
        # 让出控制权：模拟真实网络 await
        await asyncio.sleep(0)
        self.offsets.append(offset)
        if not self.script:
            return []
        return self.script.pop(0)


def _channel(api, offset_path):
    return TelegramChannel(bus=MessageBus(), api=api,
                           offset_path=str(offset_path))


def test_offset_persisted_after_poll(tmp_path):
    async def flow():
        api = FakeApi(script=[[{"update_id": 5}, {"update_id": 6}]])
        channel = _channel(api, tmp_path / "telegram-offset")
        count = await channel._poll_once()
        return channel, count

    channel, count = asyncio.run(flow())
    assert count == 2
    assert channel._offset == 7
    assert (tmp_path / "telegram-offset").read_text(encoding="utf-8") == "7"
    assert not (tmp_path / "telegram-offset.tmp").exists()  # 原子替换无残留


def test_offset_restored_on_restart(tmp_path):
    offset_file = tmp_path / "telegram-offset"
    offset_file.write_text("7", encoding="utf-8")

    async def flow():
        return _channel(FakeApi(), offset_file)

    channel = asyncio.run(flow())
    assert channel._offset == 7  # 重启恢复语义


def test_offset_only_advances_never_rolls_back(tmp_path):
    offset_file = tmp_path / "telegram-offset"
    offset_file.write_text("7", encoding="utf-8")

    async def flow():
        api = FakeApi(script=[[{"update_id": 9}]])
        channel = _channel(api, offset_file)
        await channel._poll_once()
        return api, channel

    api, channel = asyncio.run(flow())
    assert api.offsets[0] == 7        # 恢复值作为 get_updates 起点
    assert channel._offset == 10      # max(7, 9+1)：只推进
    assert offset_file.read_text(encoding="utf-8") == "10"


def test_corrupted_offset_file_silently_starts_from_zero(tmp_path):
    offset_file = tmp_path / "telegram-offset"
    offset_file.write_text("not-a-number", encoding="utf-8")

    channel = _channel(FakeApi(), offset_file)  # 构造不抛
    assert channel._offset == 0

    async def flow():
        api = FakeApi(script=[[{"update_id": 1}]])
        channel = _channel(api, offset_file)
        await channel._poll_once()
        return channel

    channel = asyncio.run(flow())
    assert channel._offset == 2
    assert offset_file.read_text(encoding="utf-8") == "2"  # 被正确覆盖


def test_negative_offset_file_starts_from_zero(tmp_path):
    offset_file = tmp_path / "telegram-offset"
    offset_file.write_text("-5", encoding="utf-8")
    channel = _channel(FakeApi(), offset_file)
    assert channel._offset == 0


def test_persist_failure_debug_only_no_raise(tmp_path, caplog):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    offset_path = blocker / "telegram-offset"  # 父级是文件：落盘必败

    async def flow():
        api = FakeApi(script=[[{"update_id": 1}]])
        channel = _channel(api, offset_path)
        return await channel._poll_once(), channel

    with caplog.at_level(logging.DEBUG, logger="channels.telegram"):
        count, channel = asyncio.run(flow())
    assert count == 1
    assert channel._offset == 2  # 内存语义不受落盘失败影响
    assert any("落盘失败" in r.message for r in caplog.records
               if r.levelno == logging.DEBUG)
