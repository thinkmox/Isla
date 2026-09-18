"""opt9-embedder-breaker：embedding 故障熔断降级（修 night2 假设
第 21 条「embedding 不可达每轮报错拖垮回合」）。

Breaker 单元（clock 注入逐值推进）+ loop 集成（召回/commit 抛错达阈值
后不再被调用，冷却快进后恢复；正常路径零影响）。全部离线。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agent.loop import AgentLoop, MemoryBreaker
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus


# ── Breaker 单元 ──────────────────────────────────────────────────

def test_breaker_opens_after_threshold_failures():
    t = {"v": 1000.0}
    br = MemoryBreaker(failures=3, cooldown_s=300.0, clock=lambda: t["v"])
    assert br.allow() is True
    br.record_failure()
    br.record_failure()
    assert br.allow() is True  # 未达阈值仍放行
    br.record_failure()        # 第 3 次 → 开门
    assert br.allow() is False


def test_breaker_denies_during_cooldown_allows_after():
    t = {"v": 1000.0}
    br = MemoryBreaker(failures=3, cooldown_s=300.0, clock=lambda: t["v"])
    for _ in range(3):
        br.record_failure()
    t["v"] += 299.0
    assert br.allow() is False  # 冷却内拒绝
    t["v"] += 1.0
    assert br.allow() is True   # 冷却已过放行试探


def test_breaker_success_resets_and_probe_failure_reopens():
    t = {"v": 1000.0}
    br = MemoryBreaker(failures=3, cooldown_s=300.0, clock=lambda: t["v"])
    br.record_failure()
    br.record_failure()
    br.record_success()
    assert br.allow() is True
    br.record_failure()
    br.record_failure()
    br.record_failure()  # 清零后重新计满 → 开门
    assert br.allow() is False

    # 冷却过后试探失败 → 重新开门（继续拒绝）
    t["v"] += 300.0
    assert br.allow() is True
    br.record_failure()
    t["v"] += 10.0
    assert br.allow() is False


# ── loop 集成 ─────────────────────────────────────────────────────

class BoomMemory:
    """recall/commit 全抛错（如 embedding 服务不可用），记录调用数。"""

    def __init__(self) -> None:
        self.recall_calls = 0
        self.commit_calls = 0

    def recall(self, text):
        self.recall_calls += 1
        raise RuntimeError("embedding 服务挂了")

    def context_block(self, hits):
        return ""

    def commit_turn(self, **kwargs):
        self.commit_calls += 1
        raise RuntimeError("embedding 服务挂了")


class FakePlainProvider:
    async def chat(self, *, messages, tools, model, max_tokens, system):
        return SimpleNamespace(tool_calls=None, content="还好")


def _turn(agent_loop, text="还好吗"):
    return agent_loop.handle_message(InboundMessage(
        channel="cli", sender="u", chat_id="c", content=text,
    ))


def test_loop_skips_memory_after_repeated_failures_and_recovers():
    """召回/commit 抛错达阈值后不再被调用；冷却快进后恢复调用。"""
    t = {"v": 100.0}

    async def flow():
        bus = MessageBus()
        agent_loop = AgentLoop(
            bus=bus, provider=FakePlainProvider(), tools=ToolRegistry(),
            memory=BoomMemory(),
        )
        agent_loop._memory_breaker = MemoryBreaker(
            failures=3, cooldown_s=300.0, clock=lambda: t["v"],
        )
        memory = agent_loop.memory

        # 回合 1：recall 失败（f=1）→ commit 失败（f=2）
        await _turn(agent_loop, "第一轮")
        assert memory.recall_calls == 1 and memory.commit_calls == 1
        # 回合 2：recall 失败（f=3 → 开门）→ commit 被熔断跳过
        await _turn(agent_loop, "第二轮")
        assert memory.recall_calls == 2 and memory.commit_calls == 1
        # 回合 3：冷却期内，recall/commit 均不再被调用
        await _turn(agent_loop, "第三轮")
        assert memory.recall_calls == 2 and memory.commit_calls == 1

        # 冷却快进：放行试探（recall 再次被调用，失败后重新开门）
        t["v"] += 301.0
        await _turn(agent_loop, "第四轮")
        assert memory.recall_calls == 3 and memory.commit_calls == 1
        # 冷却期内继续跳过
        await _turn(agent_loop, "第五轮")
        assert memory.recall_calls == 3 and memory.commit_calls == 1
        return "ok"

    assert asyncio.run(flow()) == "ok"


def test_loop_normal_memory_path_unaffected():
    """正常路径零影响：每轮召回与 commit 照常，回复不变。"""

    class GoodMemory:
        def __init__(self) -> None:
            self.recall_calls = 0
            self.commit_calls = 0

        def recall(self, text):
            self.recall_calls += 1
            return []

        def context_block(self, hits):
            return ""

        def commit_turn(self, **kwargs):
            self.commit_calls += 1

    async def flow():
        bus = MessageBus()
        memory = GoodMemory()
        agent_loop = AgentLoop(
            bus=bus, provider=FakePlainProvider(), tools=ToolRegistry(),
            memory=memory,
        )
        await _turn(agent_loop, "第一轮")
        await _turn(agent_loop, "第二轮")
        return memory

    memory = asyncio.run(flow())
    assert memory.recall_calls == 2 and memory.commit_calls == 2
