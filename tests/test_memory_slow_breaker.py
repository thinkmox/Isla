"""recall-freeze-remediation 阶段4：慢调用熔断与调用面隔离的离线测试。

背景：MemoryBreaker 旧只认异常——一次 40-60 秒的"成功"召回永不触
发熔断。本轮给 breaker 增加慢调用事件（budget_timeout/pop_limit/
heap_limit/elapsed_over_budget），连续达阈值进入短暂冷却，冷却期内
**只跳过 recall**（正常对话与 commit 不阻塞）；wake recall 读端与普
通聊天共享同一 breaker 与同一引擎内预算（阶段4.3，不得另设无预算
路径、不得重复击穿）。

必须覆盖（PLAN 测试要求 10-11）：
10. MemoryPlugin 的普通聊天在 recall 冷却时仍能回复；
11. wake/exploration 与普通聊天共享预算和 breaker。

全部离线：duck-typed 引擎桩 + tmp config 的真实 build_agent 装配。
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import main as main_module
from agent.memory.model import RecallDiagnostics
from agent.plugins.base import Plugin, TurnHandle
from agent.plugins.builtin.memory_plugin import MemoryBreaker
from agent.plugins.builtin.wake_plugin import WakePlugin
from agent.prompting import PromptAssembler, behavior_rules_block
from agent.loop import AgentLoop
from bus.events import InboundMessage
from bus.queue import MessageBus
from agent.tools.registry import ToolRegistry
from conftest import ensure_event_loop


class ManualClock:
    """可快进的单调钟。"""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class SlowRecallEngine(SimpleNamespace):
    """引擎桩：recall 返回空但按脚本带截断诊断（模拟超预算慢召回），
    commit 正常记账。"""

    def __init__(self, script: list[RecallDiagnostics] | None = None) -> None:
        super().__init__()
        self.recall_calls = 0
        self.commits = 0
        self._script = list(script or [])
        self.last_recall: RecallDiagnostics | None = None

    def recall(self, query_text: str, limit: int = 8, **kwargs):
        self.recall_calls += 1
        if self._script:
            self.last_recall = self._script.pop(0)
        return []

    def context_block(self, hits, **kwargs):
        return ""

    def commit_turn(self, **kwargs):
        self.commits += 1
        return SimpleNamespace(node_id=self.commits)


def _slow_diag(**overrides) -> RecallDiagnostics:
    fields = dict(
        source="conversation", query_type="short",
        seed_count_before=311, seed_count_after=64,
        pops=256, pushes=4096, peak_heap=4096, elapsed_ms=1234.5,
        truncated=True, stop_reason="budget_timeout", hit_count=0,
        disabled=False, over_budget=True, error="",
    )
    fields.update(overrides)
    return RecallDiagnostics(**fields)


def _clean_diag() -> RecallDiagnostics:
    return _slow_diag(
        truncated=False, stop_reason="converged", over_budget=False,
        elapsed_ms=3.0, seed_count_before=3, seed_count_after=3,
        pops=55, pushes=55, peak_heap=2,
    )


def _build_loop(engine) -> AgentLoop:
    prompts = PromptAssembler()
    prompts.add(behavior_rules_block("规范"))
    return AgentLoop(
        bus=MessageBus(), provider=FakeProvider(), tools=ToolRegistry(),
        prompts=prompts, memory=engine,
    )


class FakeProvider:
    async def chat(self, *, messages, tools, model, max_tokens, system):
        return SimpleNamespace(tool_calls=None, content="好的。")


# ── 10. MemoryBreaker 慢调用面 ──────────────────────────────────


def test_breaker_slow_events_open_recall_only():
    """慢调用连续达阈值 → allow_recall 拒绝而 allow（commit/embedding
    面）不受影响；冷却过后放行试探；一次干净召回清零关门。"""

    clock = ManualClock()
    breaker = MemoryBreaker(clock=clock, slow_failures=3, slow_cooldown_s=60.0)
    assert breaker.allow_recall() and breaker.allow()

    breaker.record_slow("budget_timeout")
    breaker.record_slow("heap_limit")
    assert breaker.allow_recall() is True  # 未达阈值仍放行
    breaker.record_slow("pop_limit")
    assert breaker.allow_recall() is False  # 开门：只跳过 recall
    assert breaker.allow() is True          # commit 不受慢冷却影响
    assert breaker.slow_cooling() is True

    clock.advance(61.0)
    assert breaker.allow_recall() is True   # 冷却已过放行试探
    assert breaker.slow_cooling() is False

    # 试探再次慢 → 一次即重开（计数已满）
    breaker.record_slow("elapsed_over_budget")
    assert breaker.allow_recall() is False
    # 一次不慢的完整召回 → 清零关门
    breaker.record_recall_success()
    assert breaker.allow_recall() is True


def test_breaker_embedding_and_slow_states_independent():
    """embedding 故障门与慢调用门互相独立：任一开门都拒 recall，
    但慢冷却不拒 commit（allow 只反映 embedding 面），反之亦然。"""

    clock = ManualClock()
    breaker = MemoryBreaker(clock=clock, slow_failures=2, slow_cooldown_s=30.0)
    breaker.record_slow("budget_timeout")
    breaker.record_slow("pop_limit")
    assert breaker.allow_recall() is False  # 慢冷却开门（t=100，至 130）
    assert breaker.allow() is True          # commit 面不受影响

    clock.advance(10.0)                     # t=110：慢冷却内、embedding 关
    assert breaker.allow() is True
    assert breaker.allow_recall() is False

    clock.advance(25.0)                     # t=135：慢冷却已过
    assert breaker.allow_recall() is True

    breaker.record_failure()
    breaker.record_failure()
    breaker.record_failure()                # embedding 熔断开门（至 435）
    assert breaker.allow() is False
    assert breaker.allow_recall() is False  # 任一门开门都拒 recall
    clock.advance(301.0)                    # t=436：embedding 冷却已过
    assert breaker.allow() is True
    assert breaker.allow_recall() is True


# ── 10. MemoryPlugin：冷却期普通聊天仍能回复 ────────────────────


def _send(loop: AgentLoop, text: str):
    return asyncio.run(loop.handle_message(InboundMessage(
        channel="cli", sender="user", chat_id="default", content=text,
    )))


def test_plugin_chat_continues_during_slow_cooldown():
    """连续截断召回达阈值 → 慢冷却开门：后续消息跳过 recall（不再
    击穿昂贵召回）但回复照常、commit 照常（记忆写入不停摆）。"""

    engine = SlowRecallEngine(script=[
        _slow_diag(), _slow_diag(), _slow_diag(),
    ])
    loop = _build_loop(engine)

    for index in range(3):
        reply = _send(loop, f"消息{index}")
        assert reply.text == "好的。"
    assert engine.recall_calls == 3
    assert engine.commits == 3  # 冷却前 commit 正常

    breaker = loop._memory_breaker
    assert breaker.slow_cooling() is True

    reply = _send(loop, "冷却期消息")
    assert reply.text == "好的。"          # 普通聊天不受阻
    assert engine.recall_calls == 3        # recall 被跳过（不重复击穿）
    assert engine.commits == 4             # commit 照常（不做记忆降级）


def test_plugin_fast_recall_resets_slow_counter():
    """慢计数只在连续发生时累积：一次不慢的完整召回清零计数。"""

    engine = SlowRecallEngine(script=[
        _slow_diag(), _slow_diag(),     # 慢 ×2（未达阈值 3）
        _clean_diag(),                  # 干净召回 → 清零
        _slow_diag(), _slow_diag(),     # 重新计 2 次
    ])
    loop = _build_loop(engine)
    for index in range(5):
        _send(loop, f"消息{index}")
    breaker = loop._memory_breaker
    assert breaker.slow_cooling() is False  # 从未连续达 3 次
    assert engine.recall_calls == 5         # 冷却从未开门


def test_plugin_disabled_recall_is_neither_slow_nor_failure():
    """recall_enabled=false 的空召回既不是慢调用也不是故障：不推进
    任何熔断计数（总闸是显式运维态，不是故障态）。"""

    engine = SlowRecallEngine(script=[
        _slow_diag(disabled=True, truncated=False,
                   stop_reason="disabled", over_budget=False,
                   elapsed_ms=0.0, seed_count_before=0,
                   seed_count_after=0, pops=0, pushes=0, peak_heap=0),
    ] * 10)
    loop = _build_loop(engine)
    for index in range(10):
        _send(loop, f"消息{index}")
    breaker = loop._memory_breaker
    assert breaker.slow_cooling() is False
    assert breaker.allow_recall() is True


# ── 11. wake 与普通聊天共享预算和 breaker（真实装配链路）────────


def _write_config(tmp_path, **extra):
    config_path = tmp_path / "config.json"
    data = {
        "provider": "qwen", "model": "qwen-max", "api_key": "k",
        "db_path": str(tmp_path / "isla.db"),
        "embedding_api_key": "ek",
        "memory": {"memory_db_path": str(tmp_path / "m.db")},
    }
    data.update(extra)
    config_path.write_text(json.dumps(data), encoding="utf-8")
    return config_path


def test_wake_readend_shares_breaker_and_budget(tmp_path, monkeypatch):
    """真实 build_agent 装配：wake recall 读端与普通聊天共用
    MemoryPlugin.breaker（慢冷却期 _safe_recall 跳过召回返回空）与
    同一引擎（recall_enabled=false 时读端同样拿到空——同一总闸，
    wake 侧不存在绕过面）。"""

    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    monkeypatch.chdir(tmp_path)
    ensure_event_loop()
    config_path = _write_config(
        tmp_path,
        wake_enabled=True,
        schedule_targets=["cli:c1"],
        expression_v2_enabled=True,
    )
    loop, bus = main_module.build_agent(str(config_path))
    try:
        wake = next(
            plugin for plugin in loop._plugins.plugins
            if isinstance(plugin, WakePlugin)
        )
        engine = loop.memory
        assert engine is not None

        # 同一总闸：recall_enabled=false 时普通聊天与 wake 读端都空
        engine.config = type(engine.config)(
            **{
                **{f.name: getattr(engine.config, f.name)
                   for f in _fields(engine.config)},
                "recall_enabled": False,
            }
        )
        assert wake._safe_recall("心事文本") == ""
        first_diag = engine.last_recall
        assert first_diag is not None
        assert first_diag.disabled is True
        assert first_diag.source == "wake"  # 来源标注进诊断

        # 共享 breaker：慢冷却开门后读端短路，不再触发引擎 recall
        engine.config = type(engine.config)(
            **{
                **{f.name: getattr(engine.config, f.name)
                   for f in _fields(engine.config)},
                "recall_enabled": True,
            }
        )
        breaker = loop._memory_breaker
        assert breaker is loop._memory_plugin.breaker
        breaker.record_slow("budget_timeout")
        breaker.record_slow("budget_timeout")
        breaker.record_slow("budget_timeout")
        assert breaker.allow_recall() is False
        assert wake._safe_recall("心事文本") == ""
        assert engine.last_recall is first_diag  # recall 未被调用
    finally:
        bus.stop()


def _fields(config):
    from dataclasses import fields as dataclass_fields

    return dataclass_fields(config)
