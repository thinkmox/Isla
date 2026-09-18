"""e6-tg-limit：出站限速器离线测试。

真实时钟用例注入极小间隔断言真实时间差；fake clock 用例逐值断言
等待计算逻辑（monkeypatch asyncio.sleep：记录时长并推进 fake clock）。
"""
from __future__ import annotations

import asyncio
import time

import pytest

from channels.telegram_api import RetryAfter
from channels.telegram_utils import TelegramRateLimiter


class _FakeClock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def _patch_sleep(monkeypatch, clock: _FakeClock, sleeps: list[float]) -> None:
    """把 asyncio.sleep 换成记录时长并推进 fake clock 的假 sleep。"""

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)
        clock.t += s

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)


def test_same_chat_two_runs_elapsed_gte_send_interval():
    # Windows 上 loop/monotonic 时钟按 ~15.6ms 网格量化，真实睡眠最多
    # 短少一个网格：间隔放大到 0.2s 并留 0.02s 容差（精确 >= 语义由
    # fake clock 用例逐值断言，不受 OS 时钟粒度影响）。
    async def flow():
        limiter = TelegramRateLimiter(send_interval_s=0.2, global_interval_s=0.05)
        stamps = []

        async def action():
            stamps.append(time.perf_counter())
            return None

        await limiter.run(1, action)
        await limiter.run(1, action)
        return stamps

    stamps = asyncio.run(flow())
    assert stamps[1] - stamps[0] >= 0.18


def test_other_chat_skips_chat_interval_but_respects_global():
    async def flow():
        limiter = TelegramRateLimiter(send_interval_s=5.0, global_interval_s=0.2)

        async def action():
            return None

        t0 = time.perf_counter()
        await limiter.run("a", action)
        await limiter.run("b", action)  # 不等 a 的 5s，只等全局 0.2s
        return time.perf_counter() - t0

    elapsed = asyncio.run(flow())
    assert elapsed >= 0.18   # 全局间隔生效（留一个时钟网格的容差）
    assert elapsed < 5.0     # chat 间隔未跨 chat 生效


def test_retry_after_once_then_success(monkeypatch):
    clock = _FakeClock()
    sleeps: list[float] = []
    _patch_sleep(monkeypatch, clock, sleeps)
    limiter = TelegramRateLimiter(
        send_interval_s=2.0, global_interval_s=0.25,
        retry_padding_s=1.0, clock=clock,
    )
    attempts = {"n": 0}

    async def flow():
        async def action():
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RetryAfter(retry_after=3.0)
            return "done"

        return await limiter.run(7, action)

    assert asyncio.run(flow()) == "done"
    assert attempts["n"] == 2
    # 重试等待 = retry_after + retry_padding_s
    assert sleeps == [4.0]


def test_persistent_retry_after_exhausts_attempts(monkeypatch):
    clock = _FakeClock()
    sleeps: list[float] = []
    _patch_sleep(monkeypatch, clock, sleeps)
    limiter = TelegramRateLimiter(
        send_interval_s=2.0, global_interval_s=0.25,
        retry_padding_s=1.0, max_attempts=3, clock=clock,
    )
    attempts = {"n": 0}

    async def flow():
        async def action():
            attempts["n"] += 1
            raise RetryAfter(retry_after=1.0)

        await limiter.run(1, action)

    with pytest.raises(RetryAfter):
        asyncio.run(flow())
    assert attempts["n"] == 3
    # max_attempts=3：3 次执行之间 2 次退避，各 1.0+1.0s
    assert sleeps == [2.0, 2.0]


def test_fake_clock_wait_computation(monkeypatch):
    """成功后时间戳推进：同 chat 等 send 间隔（2.0 > 0.25 取大者），
    新 chat 只等全局剩余 0.25——逐值精确断言。"""
    clock = _FakeClock()
    sleeps: list[float] = []
    _patch_sleep(monkeypatch, clock, sleeps)
    limiter = TelegramRateLimiter(
        send_interval_s=2.0, global_interval_s=0.25, clock=clock,
    )

    async def flow():
        async def action():
            return None

        await limiter.run("chatA", action)   # 首次无时间戳：不等待
        await limiter.run("chatA", action)   # 等 chat 间隔 2.0
        await limiter.run("chatB", action)   # chatB 无记录：只等全局 0.25

    asyncio.run(flow())
    assert sleeps == [2.0, 0.25]


def test_per_chat_lock_serializes_concurrent_runs():
    async def flow():
        limiter = TelegramRateLimiter(send_interval_s=0.0, global_interval_s=0.0)
        events = []

        async def action(tag: str):
            events.append(("enter", tag))
            await asyncio.sleep(0.01)
            events.append(("exit", tag))
            return tag

        results = await asyncio.gather(
            limiter.run(1, lambda: action("x")),
            limiter.run(1, lambda: action("y")),
        )
        return results, events

    results, events = asyncio.run(flow())
    assert sorted(results) == ["x", "y"]
    # 同 chat 并发不交错：enter/exit 成对出现
    assert events.index(("exit", "x")) < events.index(("enter", "y"))
