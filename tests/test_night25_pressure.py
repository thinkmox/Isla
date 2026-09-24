"""night25-context-pressure：步循环上下文压力收尾门。

token 算术（估算规则 agent/compaction.estimate_tokens：CJK 1/字，
ASCII (n+3)//4；estimate_messages_tokens 只计 role+content）：
- role: "user"=1, "assistant"=3, "tool"=1
- 构造：user "字"*50 (50+1) + assistant 工具轮 (3) + tool "字"*30
  (30+1) = 85；window=100 × ratio=0.8 → 阈值 80 → 85>80 触发。
- 边界：tool "字"*25 → 50+1+3+25+1 = 80 == 阈值 → 不触发（>）。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent import compaction as compaction_module
from agent import loop as loop_module
from agent.config import Config
from agent.loop import AgentLoop
from agent.tools.base import Tool
from agent.tools.registry import ToolRegistry
from bus.queue import MessageBus


class EchoTool(Tool):
    """返回固定大小 CJK 内容的工具（凑 token 算术）。"""

    name = "echo"
    description = "echo"
    parameters = {"type": "object", "properties": {}}
    exec_count = 0

    def __init__(self, payload: str) -> None:
        self._payload = payload

    async def execute(self, **kwargs) -> str:
        EchoTool.exec_count += 1
        return self._payload


def _tool_call(name: str = "echo", arguments: dict | None = None):
    return SimpleNamespace(id="tc1", name=name,
                           arguments=arguments or {})


class ScriptProvider:
    """按脚本返回：SimpleNamespace(tool_calls=[...]) 或 str（final）。"""

    def __init__(self, script) -> None:
        self._script = list(script)
        self.calls: list[dict] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        import copy
        self.calls.append({
            "tools": copy.deepcopy(tools),
            "system": system,
            "history": [dict(m) for m in messages],
        })
        action = self._script.pop(0) if self._script else "收尾答复"
        if isinstance(action, str):
            return SimpleNamespace(tool_calls=None, content=action)
        return SimpleNamespace(tool_calls=[action], content="")


def _loop(provider, script, *, window: int = 100, ratio: float = 0.8,
          enabled: bool = True, tool_payload: str = "字" * 30,
          max_iterations: int = 5) -> tuple[AgentLoop, EchoTool]:
    tools = ToolRegistry()
    echo = EchoTool(tool_payload)
    tools.register(echo)
    loop = AgentLoop(
        bus=MessageBus(), provider=provider, tools=tools,
        model="fake-model", max_iterations=max_iterations,
        context_pressure_enabled=enabled,
        context_pressure_window_tokens=window,
        context_pressure_ratio=ratio,
    )
    return loop, echo


def _sys_text(call: dict) -> str:
    """无 prompts 装配时 system 为 None——断言一律经此归一为 str。"""
    return call["system"] or ""


def _run(loop: AgentLoop, user_text: str) -> str:
    from bus.events import InboundMessage
    return asyncio.run(loop.handle_message(InboundMessage(
        channel="cli", sender="user", chat_id="default",
        content=user_text,
    ))).text


# ── 超阈值触发收尾 ───────────────────────────────────────────────

def test_pressure_triggers_wrapup_no_second_tool_round():
    provider = ScriptProvider([_tool_call(), "收尾答复"])
    loop, echo = _loop(provider, [None])
    EchoTool.exec_count = 0
    reply = _run(loop, "字" * 50)
    assert reply == "收尾答复"
    assert len(provider.calls) == 2            # 工具轮 + 收尾轮
    assert EchoTool.exec_count == 1            # 只执行了一次工具
    wrapup = provider.calls[1]
    assert wrapup["tools"] == []               # 收尾轮不再提供工具 schema
    assert "上下文压力较高，请立即停止调用工具并给出最终答复" in wrapup["system"]
    # 首轮（未压压）system 无收尾指令、工具有效
    assert "上下文压力较高" not in _sys_text(provider.calls[0])
    assert provider.calls[0]["tools"]


def test_pressure_logged_with_tokens_and_threshold(caplog):
    import logging
    provider = ScriptProvider([_tool_call(), "ok"])
    loop, _ = _loop(provider, [None])
    with caplog.at_level(logging.INFO, logger="agent.loop"):
        _run(loop, "字" * 50)
    assert any(
        "context_pressure" in r.message and "85" in r.message
        and "80" in r.message
        for r in caplog.records
    )


def test_pressure_wrapup_ignores_rogue_tool_calls():
    """压力收尾轮 provider 仍返回工具调用 → 一律不执行（确定性围栏），
    取其文本（空则占位）收尾。"""
    provider = ScriptProvider([_tool_call(), _tool_call()])
    loop, echo = _loop(provider, [None])
    EchoTool.exec_count = 0
    reply = _run(loop, "字" * 50)
    assert len(provider.calls) == 2
    assert EchoTool.exec_count == 1            # 收尾轮工具未执行
    assert reply == "（无响应）"               # 空 content 占位归一化


# ── 阈值边界：等于不触发（>） ────────────────────────────────────

def test_pressure_equal_threshold_not_triggered():
    provider = ScriptProvider([_tool_call(), "普通收尾"])
    # user 50 + tool 25 + roles 5 = 80 == threshold
    loop, _ = _loop(provider, [None], tool_payload="字" * 25)
    reply = _run(loop, "字" * 50)
    assert reply == "普通收尾"
    wrapup = provider.calls[1]
    assert wrapup["tools"]                     # 非空——正常迭代非收尾
    assert "上下文压力较高" not in _sys_text(wrapup)


# ── 关态逐位零变化 ───────────────────────────────────────────────

def test_pressure_disabled_zero_change():
    provider = ScriptProvider([_tool_call(), "正常答复"])
    loop, _ = _loop(provider, [None], enabled=False)
    reply = _run(loop, "字" * 50)              # 同样超阈值的算术
    assert reply == "正常答复"
    wrapup = provider.calls[1]
    assert wrapup["tools"]                     # 工具 schema 照常提供
    assert "上下文压力较高" not in _sys_text(wrapup)
    assert "上下文压力较高" not in _sys_text(provider.calls[0])


# ── 估算与 compaction 同源 ───────────────────────────────────────

def test_estimator_is_compaction_same_function():
    assert loop_module.estimate_messages_tokens is (
        compaction_module.estimate_messages_tokens)
    assert loop_module.estimate_messages_tokens.__module__ == (
        "agent.compaction")


# ── config 三键 ──────────────────────────────────────────────────

def test_config_pressure_defaults():
    config = Config("qwen", "m", "k", "")
    assert config.context_pressure_enabled is True
    assert config.context_pressure_window_tokens == 65536
    assert config.context_pressure_ratio == 0.8


def _write_config(tmp_path, **extra):
    import json as _json
    config_path = tmp_path / "config.json"
    data = {"provider": "qwen", "model": "m", "api_key": "k"}
    data.update(extra)
    config_path.write_text(_json.dumps(data), encoding="utf-8")
    return config_path


@pytest.mark.parametrize("bad", [0, -0.5, 1.5, 2, True])
def test_config_ratio_domain_rejected(tmp_path, bad):
    from agent.config import Config as C
    with pytest.raises(ValueError) as exc:
        C.load(_write_config(tmp_path, context_pressure_ratio=bad))
    assert "config.context_pressure_ratio" in str(exc.value)


def test_config_ratio_one_accepted(tmp_path):
    config = Config.load(_write_config(tmp_path, context_pressure_ratio=1.0))
    assert config.context_pressure_ratio == 1.0


def test_config_window_positive_int(tmp_path):
    with pytest.raises(ValueError) as exc:
        Config.load(_write_config(tmp_path, context_pressure_window_tokens=0))
    assert "config.context_pressure_window_tokens" in str(exc.value)


def test_config_example_json_keys():
    import json as _json
    with open("config.example.json", encoding="utf-8") as f:
        data = _json.load(f)
    assert data["context_pressure_enabled"] is True
    assert data["context_pressure_window_tokens"] == 65536
    assert data["context_pressure_ratio"] == 0.8
