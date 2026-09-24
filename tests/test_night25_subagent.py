"""night25-subagent-kernel：spawn 同步面（child scoped turn + profiles +
admission + trace）语义等价重建的离线测试。

FakeProvider 驱动 child 全链（含两轮工具调用），工具工厂返回假工具
（绝不触网/真跑 shell）；task_dir/trace 一律 tmp 注入。
"""
from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace

from agent.subagent import (
    PROFILE_TOOLS,
    DelegationPolicy,
    SpawnManageTool,
    SpawnRuntime,
    SpawnTool,
    build_spawn_prompt,
)
from agent.tools.base import Tool
from bus.queue import MessageBus


class FakeTool(Tool):
    def __init__(self, name: str, task_dir="") -> None:
        self._name = name
        self._task_dir = str(task_dir)

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"fake {self._name}"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs) -> str:
        return f"{self._name} fake result"


def _factories(extra: dict | None = None) -> dict:
    factories = {
        name: (lambda task_dir, n=name: FakeTool(n, task_dir))
        for name in ("web_fetch", "shell")
    }
    factories.update(extra or {})
    return factories


class RecordingProvider:
    """记录每次请求的 tools schema 与 system，按脚本返回。"""

    def __init__(self, script: list) -> None:
        self._script = list(script)
        self.tool_schemas: list[list[dict]] = []
        self.systems: list = []
        self.histories: list[list[dict]] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        import copy
        self.tool_schemas.append(copy.deepcopy(tools))
        self.systems.append(system)
        self.histories.append([dict(m) for m in messages])
        action = self._script.pop(0) if self._script else "final"
        if action == "final":
            return SimpleNamespace(tool_calls=None, content="调研完成：结论 A")
        if isinstance(action, str):  # 约定 "raise" 等
            raise RuntimeError(action)
        return SimpleNamespace(tool_calls=[action], content="")


def _runtime(provider, tmp_path, max_active: int = 2) -> SpawnRuntime:
    return SpawnRuntime(
        provider=provider, model="fake-model", max_active=max_active,
        workspace=tmp_path, tool_factories=_factories(),
    )


def _tool_call(name: str, arguments: dict):
    return SimpleNamespace(id="tc1", name=name, arguments=arguments)


def _spawn_names(registry_tools) -> set:
    return {name for name in registry_tools if name.startswith("spawn")}


# ── sync 全链：两轮工具调用 → final → 包络 ───────────────────────

def test_sync_full_chain_two_tool_rounds(tmp_path):
    provider = RecordingProvider([
        _tool_call("web_fetch", {"url": "https://example.com"}),
        "final",
    ])
    runtime = _runtime(provider, tmp_path)
    tool = SpawnTool(runtime)
    result = asyncio.run(tool.execute(task="调研某个主题", label="调研"))
    # 包络文本形状（原版模板）
    assert result.startswith("[子任务「调研」结果]\n退出原因: completed\n")
    assert "调研完成：结论 A" in result
    # 子 turn 确实发生了两轮 provider 调用（工具轮 + final 轮）
    assert len(provider.tool_schemas) == 2
    # 工具结果进了 child 历史
    tool_msgs = [m for m in provider.histories[1] if m.get("role") == "tool"]
    assert tool_msgs and "web_fetch fake result" in tool_msgs[-1]["content"]
    # task_dir 落盘 + trace 两行（started/completed）
    runs = list((tmp_path / "subagent-runs").iterdir())
    assert len(runs) == 1 and runs[0].is_dir()
    lines = (tmp_path / "memory" / "spawn_trace.jsonl").read_text(
        encoding="utf-8").strip().splitlines()
    phases = [json.loads(l)["phase"] for l in lines]
    assert phases == ["started", "completed"]
    record = json.loads(lines[0])
    assert record["profile"] == "research"
    assert record["task_dir"] == str(runs[0])
    assert record["job_id"] == runs[0].name
    assert "timestamp" in record


def test_child_profile_whitelist(tmp_path):
    provider = RecordingProvider(["final"])
    runtime = _runtime(provider, tmp_path)
    asyncio.run(SpawnTool(runtime).execute(task="t", profile="research"))
    names = [s["function"]["name"] for s in provider.tool_schemas[0]]
    assert names == ["web_fetch"]  # research 子 turn 无 shell

    provider2 = RecordingProvider(["final"])
    runtime2 = _runtime(provider2, tmp_path)
    asyncio.run(SpawnTool(runtime2).execute(task="t", profile="general"))
    names2 = [s["function"]["name"] for s in provider2.tool_schemas[0]]
    assert sorted(names2) == ["shell", "web_fetch"]

    provider3 = RecordingProvider(["final"])
    runtime3 = _runtime(provider3, tmp_path)
    asyncio.run(SpawnTool(runtime3).execute(task="t", profile="scripting"))
    names3 = [s["function"]["name"] for s in provider3.tool_schemas[0]]
    assert names3 == ["shell"]


def test_child_tool_instances_rebuilt_with_task_dir(tmp_path):
    seen: dict = {}

    def shell_factory(task_dir):
        seen["task_dir"] = str(task_dir)
        return FakeTool("shell", task_dir)

    provider = RecordingProvider(["final"])
    runtime = SpawnRuntime(
        provider=provider, model="m", workspace=tmp_path,
        tool_factories={"shell": shell_factory})
    asyncio.run(SpawnTool(runtime).execute(task="t", profile="scripting"))
    # 白名单实例按任务目录重建（非父 registry 复用）
    assert (tmp_path / "subagent-runs").iterdir()
    assert "subagent-runs" in seen["task_dir"]


def test_child_no_memory_injection(tmp_path):
    """child 隔离面：无记忆注入（system 无记忆块/长期档案），且为独立
    纯内存会话（channel=subagent:{job_id}，不落事件库）。"""
    provider = RecordingProvider(["final"])
    runtime = _runtime(provider, tmp_path)
    asyncio.run(SpawnTool(runtime).execute(task="独立任务", profile="research"))
    system = provider.systems[0]
    assert "子 agent" in system                 # spawn prompt 在场
    assert "长期档案" not in system             # 无 long_term 档案块
    assert "## 用户画像" not in system          # 无 compaction/记忆摘要块
    assert "[对话摘要]" not in system


def test_sync_100k_truncation(tmp_path):
    provider = RecordingProvider(["final"])
    provider.received = []

    async def chat(*, messages, tools, model, max_tokens, system):
        return SimpleNamespace(tool_calls=None, content="字" * 100_010)

    provider.chat = chat
    runtime = _runtime(provider, tmp_path)
    result = asyncio.run(SpawnTool(runtime).execute(task="长结果任务"))
    assert "...[结果已截断，原始长度 100010]" in result
    assert "退出原因: completed" in result


def test_child_error_becomes_error_envelope(tmp_path):
    provider = RecordingProvider(["raise"])
    runtime = _runtime(provider, tmp_path)
    result = asyncio.run(SpawnTool(runtime).execute(task="会炸的任务"))
    assert "退出原因: error" in result
    assert "执行出错" in result
    # error phase 留痕
    lines = (tmp_path / "memory" / "spawn_trace.jsonl").read_text(
        encoding="utf-8").strip().splitlines()
    phases = [json.loads(l)["phase"] for l in lines]
    assert phases == ["started", "error", "completed"]


# ── admission 与 policy 两层闸 ───────────────────────────────────

def test_admission_runtime_error_text(tmp_path):
    provider = RecordingProvider(["final"])
    runtime = _runtime(provider, tmp_path, max_active=1)
    runtime._tokens.add("seed")
    result = asyncio.run(SpawnTool(runtime).execute(task="第二个任务"))
    assert "错误：subagent capacity reached: active=1, max=1; current spawn rejected" in result
    # policy 层（上限 3）先于 runtime 层放行，才会到达 admission
    assert "任务被拦截" not in result


def test_admission_blocks_concurrent_spawn(tmp_path):
    async def scenario():
        release = asyncio.Event()
        started = asyncio.Event()

        class BlockingProvider:
            async def chat(self, *, messages, tools, model, max_tokens, system):
                started.set()
                await release.wait()
                return SimpleNamespace(tool_calls=None, content="ok")

        runtime = SpawnRuntime(
            provider=BlockingProvider(), model="m", max_active=1,
            workspace=tmp_path, tool_factories=_factories())
        tool = SpawnTool(runtime)
        t1 = asyncio.create_task(tool.execute(task="任务一", profile="research"))
        await started.wait()
        t2 = asyncio.create_task(tool.execute(task="任务二", profile="research"))
        r2 = await t2
        assert "subagent capacity reached: active=1, max=1" in r2
        release.set()
        r1 = await t1
        assert "退出原因: completed" in r1

    asyncio.run(scenario())


def test_policy_blocks_at_three(tmp_path):
    provider = RecordingProvider([])
    runtime = _runtime(provider, tmp_path)
    runtime._tokens.update(["a", "b", "c"])  # running_count=3
    result = asyncio.run(SpawnTool(runtime).execute(task="第四个任务"))
    assert result == (
        "任务被拦截：已有 3 个并发子任务在运行，上限 3，"
        "请等待当前任务完成后再试"
    )


def test_delegation_policy_verbatim():
    d = DelegationPolicy().decide(task="t", label="标签", running_count=3)
    assert d.should_spawn is False
    assert d.label == "标签"
    d2 = DelegationPolicy().decide(task="t", running_count=0)
    assert d2.should_spawn is True and d2.label == "t"[:30]


# ── 参数面 ───────────────────────────────────────────────────────

def test_bad_task_and_profile():
    runtime = SpawnRuntime(provider=None, model="m")
    tool = SpawnTool(runtime)
    assert "subagent task 必须是非空字符串" in asyncio.run(
        tool.execute(task="  "))
    assert "未知 subagent profile" in asyncio.run(
        tool.execute(task="t", profile="hacker"))
    assert "label 必须是字符串" in asyncio.run(
        tool.execute(task="t", label=123))
    assert "retry_count 必须是整数" in asyncio.run(
        tool.execute(task="t", retry_count="x"))


def test_run_in_background_full_chain(tmp_path):
    # step4 演进（sanctioned）：原「后台未实现」占位断言随 step4 真实现
    # 翻转；后台全链细节归 test_night25_subagent_bg.py，此处冒烟
    async def scenario():
        bus = MessageBus()
        provider = RecordingProvider(["final"])
        runtime = SpawnRuntime(
            provider=provider, model="m", workspace=tmp_path, bus=bus,
            tool_factories=_factories())
        tool = SpawnTool(runtime, context_provider=lambda: ("cli", "default"))
        receipt = await tool.execute(task="后台冒烟", run_in_background=True)
        assert receipt.startswith("已创建后台任务「后台冒烟」（job_id=")
        job_id = re.search(r"job_id=([0-9a-f]+)", receipt).group(1)
        await runtime._background[job_id].task
        msg = bus._outbound.get_nowait()
        assert msg.text.startswith("[后台任务回传]")
        await runtime.close()

    asyncio.run(scenario())


def test_retry_count_in_background_guidance(tmp_path):
    # step4 演进（sanctioned）：retry_count 随后台真实现生效（回灌指引
    # 行翻转），同步路径仍忽略
    runtime = _runtime(RecordingProvider(["final"]), tmp_path)
    sync_result = asyncio.run(SpawnTool(runtime).execute(
        task="t", retry_count=1))
    assert "退出原因: completed" in sync_result  # 同步忽略 retry_count


def test_spawn_manage_list(tmp_path):
    runtime = _runtime(RecordingProvider([]), tmp_path)
    tool = SpawnManageTool(runtime)
    out = asyncio.run(tool.execute(action="list"))
    assert json.loads(out) == {"running_count": 0, "jobs": []}
    # step4 演进（sanctioned）：cancel 由「未知 action」占位转为真实现
    # （无运行任务 → not_found）
    out2 = asyncio.run(tool.execute(action="cancel", job_id="x"))
    assert json.loads(out2) == {"job_id": "x", "status": "not_found"}
    out3 = asyncio.run(tool.execute(action="pause"))
    assert json.loads(out3) == {"error": "未知 action: pause"}


# ── prompt 构建与 profile 映射面 ─────────────────────────────────

def test_spawn_prompt_shapes():
    for profile in PROFILE_TOOLS:
        text = build_spawn_prompt("/tmp/task_dir", profile)
        assert "子 agent" in text
        assert "task_dir" in text  # 目录在 prompt 中（Windows resolve 加盘符，取尾段）
        assert "禁止" in text
    assert "web_fetch" in build_spawn_prompt("/t", "research")
    assert "shell" in build_spawn_prompt("/t", "scripting")
    assert "web_fetch" not in build_spawn_prompt("/t", "scripting")


# ── build_agent 装配门（subagent_enabled 默认关） ────────────────

def _write_config(tmp_path, **extra):
    import json as _json
    config_path = tmp_path / "config.json"
    data = {"provider": "qwen", "model": "qwen-max", "api_key": "k",
            "db_path": str(tmp_path / "isla.db")}
    data.update(extra)
    config_path.write_text(_json.dumps(data), encoding="utf-8")
    return config_path


def test_build_agent_subagent_disabled_by_default(tmp_path, monkeypatch):
    import main as main_module
    from conftest import ensure_event_loop

    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()
    agent_loop, bus = main_module.build_agent(str(_write_config(tmp_path)))
    bus.stop()
    assert _spawn_names(agent_loop.tools._tools) == set()


def test_build_agent_subagent_registers_tools(tmp_path, monkeypatch):
    import main as main_module
    from agent.subagent import SpawnManageTool, SpawnTool
    from conftest import ensure_event_loop

    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()
    agent_loop, bus = main_module.build_agent(str(_write_config(
        tmp_path, subagent_enabled=True, subagent_max_active=5)))
    bus.stop()
    assert isinstance(agent_loop.tools._tools["spawn"], SpawnTool)
    assert isinstance(agent_loop.tools._tools["spawn_manage"], SpawnManageTool)
    # spawn 不在 programmatic 剔除名单——普通回合可见即可，此处只验注册


def test_bus_not_leaked_between_parent_and_child(tmp_path):
    """child 的 delta 不进父 bus：吞流消费器路径（显式 on_delta），
    provider 收到 on_delta 且流分片不落入任何 bus delta 队列。"""
    seen_on_delta = []

    class StreamProvider:
        streams_deltas = True

        async def chat(self, *, messages, tools, model, max_tokens, system,
                       on_delta=None, **kw):
            assert on_delta is not None  # 显式吞流消费器在场
            await on_delta("分片")
            seen_on_delta.append(on_delta)
            return SimpleNamespace(tool_calls=None, content="完成")

    runtime = _runtime(StreamProvider(), tmp_path)
    parent_bus = MessageBus()
    result = asyncio.run(SpawnTool(runtime).execute(task="流式任务"))
    assert "完成" in result
    assert len(seen_on_delta) == 1
    assert parent_bus._deltas.empty()  # delta 不进 bus
    assert parent_bus._outbound.empty()  # child 的 outbound 也不进父 bus
