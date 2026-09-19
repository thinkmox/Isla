"""共享测试垫片。"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest


def ensure_event_loop() -> None:
    """Python 3.9：asyncio.run 结束会置空当前 loop，而 asyncio.Queue
    （MessageBus 构造）等原语需要 loop；缺失时补一个新的。"""

    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())


@pytest.fixture(autouse=True)
def _event_loop_available():
    """每个用例前保证事件循环可用（night2 教训：MessageBus 构造炸无 loop）。"""
    ensure_event_loop()
    yield


@pytest.fixture(autouse=True)
def _clean_telegram_offset_file():
    """night10（sec10-tg-offset-persist）：offset 持久化上线后，既有渠道
    测试的默认 offset_path 指向仓库 data/telegram-offset——每个用例前
    清掉该文件与 .tmp，保持"无持久化文件=从 0 起步"的用例独立性（与
    落盘前语义一致）。文件在 gitignored 的 data/ 下，不入库。"""
    for name in ("data/telegram-offset", "data/telegram-offset.tmp"):
        try:
            Path(name).unlink()
        except OSError:
            pass
    yield
