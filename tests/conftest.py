"""共享测试垫片。"""
from __future__ import annotations

import asyncio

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
