"""night25-subagent-background：后台模式 + 完成回灌 + spawn_manage。

离线手法：FakeProvider 脚本化 child 行为；回灌断言直接读
MessageBus._outbound 队列（直投链路的发布点——qqbot 渠道侧 p 前缀
账本簿记为既有行为，test_wake_ledger 已覆盖，本档钉住 Outbound-
Message 的 origin 定向形状）。
"""
from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace

from agent.subagent import (
    PROFILE_TOOLS,
    SpawnManageTool,
    SpawnRuntime,
    SpawnTool,
)
from agent.tools.base import Tool
from bus.queue import MessageBus


class FakeTool(Tool):
    def __init__(self, name: str) -> None:
        self._name = name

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


class ScriptProvider:
    """按脚本返回：SimpleNamespace(tool_calls=...) 或字符串（final）。"""

    def __init__(self, script) -> None:
        self._script = list(script)

    async def chat(self, *, messages, tools, model, max_tokens, system):
        action = self._script.pop(0) if self._script else "ok"
        if isinstance(action, SimpleNamespace):
            return action
        return SimpleNamespace(tool_calls=None, content=action)


class BlockingProvider:
    """child 挂起直到 release（cancel/容量场景用）。"""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.started = asyncio.Event()

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.started.set()
        await self.release.wait()
        return SimpleNamespace(tool_calls=None, content="ok")


def _runtime(provider, tmp_path, max_active: int = 2,
             bus: "MessageBus | None" = None) -> SpawnRuntime:
    return SpawnRuntime(
        provider=provider, model="fake-model", max_active=max_active,
        workspace=tmp_path, bus=bus or MessageBus(),
        tool_factories={
            name: (lambda task_dir, n=name: FakeTool(n))
            for name in PROFILE_TOOLS.get("research", ())
        } or {},
    )


def _tool(runtime, origin: "tuple[str, str] | None" = ("cli", "default")):
    return SpawnTool(runtime, context_provider=(lambda: origin))


def _drain(bus: MessageBus):
    msgs = []
    while not bus._outbound.empty():
        msgs.append(bus._outbound.get_nowait())
    return msgs


# ── 后台完成回灌 ─────────────────────────────────────────────────

def test_background_completion_announcement(tmp_path):
    async def scenario():
        bus = MessageBus()
        provider = ScriptProvider(["调研结论内容"])
        runtime = _runtime(provider, tmp_path, bus=bus)
        tool = _tool(runtime)
        receipt = await tool.execute(task="独立长任务", label="长任务",
                                     run_in_background=True)
        assert receipt.startswith("已创建后台任务「长任务」（job_id=")
        assert "不要等待其完成" in receipt
        job_id = re.search(r"job_id=([0-9a-f]+)", receipt).group(1)
        assert receipt.endswith("完成后会继续回复。")

        state = runtime._background[job_id]
        assert state.job.origin_channel == "cli"
        assert state.job.origin_chat_id == "default"
        assert state.job.status == "running"
        await state.task  # worker 跑完 child + 回灌

        msgs = _drain(bus)
        assert len(msgs) == 1
        msg = msgs[0]
        # origin 定向形状（直投链路：qqbot 渠道侧按 chat_id 落 p 行账本）
        assert msg.channel == "cli"
        assert msg.role == "assistant"
        assert msg.chat_id == "default"
        text = msg.text
        assert text.startswith("[后台任务回传]\n")
        assert "任务标签: 长任务\n" in text
        assert "原始任务: 独立长任务\n" in text
        assert "退出原因: 正常完成\n" in text
        assert "执行结果:\n调研结论内容\n" in text
        assert "**处理指引（按顺序判断，选其一执行）**" in text
        assert "禁止在回复中提及 subagent、spawn、job_id、内部事件等内部概念。" in text
        # 完成后任务表清空
        assert runtime.list_jobs() == []
        assert runtime.running_count == 0
        await runtime.close()

    asyncio.run(scenario())


def test_background_completion_truncation_12k(tmp_path):
    async def scenario():
        bus = MessageBus()
        provider = ScriptProvider(["字" * 12_345])
        runtime = _runtime(provider, tmp_path, bus=bus)
        receipt = await _tool(runtime).execute(
            task="长结果", run_in_background=True)
        job_id = re.search(r"job_id=([0-9a-f]+)", receipt).group(1)
        await runtime._background[job_id].task
        (msg,) = _drain(bus)
        assert "...[结果已截断，原始长度 12345]" in msg.text
        assert msg.text.count("字") == 12_000
        await runtime.close()

    asyncio.run(scenario())


def test_background_retry_guidance(tmp_path):
    async def scenario():
        bus = MessageBus()
        provider = ScriptProvider(["部分结果"])
        runtime = _runtime(provider, tmp_path, bus=bus)
        receipt = await _tool(runtime).execute(
            task="重试任务", run_in_background=True, retry_count=1)
        job_id = re.search(r"job_id=([0-9a-f]+)", receipt).group(1)
        await runtime._background[job_id].task
        (msg,) = _drain(bus)
        assert "⚠️ 已重试一次，不再重试。" in msg.text
        assert "**处理指引" not in msg.text
        await runtime.close()

    asyncio.run(scenario())


# ── cancel：已取消回灌 ───────────────────────────────────────────

def test_cancel_announces_cancelled(tmp_path):
    async def scenario():
        bus = MessageBus()
        provider = BlockingProvider()
        runtime = _runtime(provider, tmp_path, bus=bus)
        receipt = await _tool(runtime).execute(
            task="挂起任务", label="挂起", run_in_background=True)
        job_id = re.search(r"job_id=([0-9a-f]+)", receipt).group(1)
        await provider.started.wait()

        cancelled = await runtime.cancel(job_id)
        assert cancelled is True
        await runtime._background[job_id].task  # worker 收尾

        (msg,) = _drain(bus)
        assert "退出原因: 已取消" in msg.text
        assert "执行结果:\n后台任务已按请求取消。" in msg.text
        # trace 留 cancelled 相
        lines = (tmp_path / "memory" / "spawn_trace.jsonl").read_text(
            encoding="utf-8").strip().splitlines()
        phases = [json.loads(l)["phase"] for l in lines]
        assert phases == ["started", "cancelled"]
        assert runtime.list_jobs() == []
        await runtime.close()

    asyncio.run(scenario())


def test_cancel_twice_second_not_found(tmp_path):
    async def scenario():
        provider = BlockingProvider()
        runtime = _runtime(provider, tmp_path)
        receipt = await _tool(runtime).execute(
            task="挂起", run_in_background=True)
        job_id = re.search(r"job_id=([0-9a-f]+)", receipt).group(1)
        await provider.started.wait()
        await runtime.cancel(job_id)
        await runtime._background[job_id].task
        assert await runtime.cancel(job_id) is False  # 已结束
        assert await runtime.cancel("不存在的") is False

    asyncio.run(scenario())


# ── spawn_manage list / cancel 工具面 ────────────────────────────

def test_spawn_manage_list_shape_with_running_job(tmp_path):
    async def scenario():
        provider = BlockingProvider()
        runtime = _runtime(provider, tmp_path)
        manage = SpawnManageTool(runtime)
        empty = json.loads(await manage.execute(action="list"))
        assert empty == {"running_count": 0, "jobs": []}

        receipt = await _tool(runtime).execute(
            task="清单任务", label="清单", profile="research",
            run_in_background=True)
        job_id = re.search(r"job_id=([0-9a-f]+)", receipt).group(1)
        await provider.started.wait()

        listing = json.loads(await manage.execute(action="list"))
        assert listing["running_count"] == 1
        (job,) = listing["jobs"]
        assert job["job_id"] == job_id
        assert job["label"] == "清单"
        assert job["task"] == "清单任务"
        assert job["profile"] == "research"
        assert job["status"] == "running"
        assert job["origin_channel"] == "cli"
        assert "task_dir" in job and "started_at" in job

        cancel_out = json.loads(await manage.execute(
            action="cancel", job_id=job_id))
        assert cancel_out == {"job_id": job_id, "status": "cancel_requested"}
        assert json.loads(await manage.execute(
            action="cancel", job_id="ghost")) == {
            "job_id": "ghost", "status": "not_found"}
        assert json.loads(await manage.execute(
            action="cancel")) == {"error": "缺少 job_id"}
        provider.release.set()
        await runtime._background[job_id].task
        await runtime.close()

    asyncio.run(scenario())


# ── origin 缺失拒绝（同原版文案） ────────────────────────────────

def test_background_rejected_without_origin(tmp_path):
    runtime = _runtime(ScriptProvider([]), tmp_path)
    tool = SpawnTool(runtime, context_provider=None)
    result = asyncio.run(tool.execute(task="t", run_in_background=True))
    assert result == "错误：当前会话上下文缺失，无法创建后台任务"
    tool2 = SpawnTool(runtime, context_provider=lambda: ("cli", ""))
    result2 = asyncio.run(tool2.execute(task="t", run_in_background=True))
    assert "上下文缺失" in result2


# ── sync + background 共享 admission ─────────────────────────────

def test_sync_and_background_share_capacity(tmp_path):
    async def scenario():
        provider = BlockingProvider()
        runtime = _runtime(provider, tmp_path, max_active=1)
        receipt = await _tool(runtime).execute(
            task="占满容量", run_in_background=True)
        await provider.started.wait()
        assert runtime.running_count == 1
        sync_result = await _tool(runtime).execute(task="同步任务")
        assert ("错误：subagent capacity reached: active=1, max=1; "
                "current spawn rejected") in sync_result
        bg2 = await _tool(runtime).execute(task="后台二", run_in_background=True)
        assert "subagent capacity reached" in bg2
        # 释放后容量回收
        job_id = re.search(r"job_id=([0-9a-f]+)", receipt).group(1)
        await runtime.cancel(job_id)
        await runtime._background[job_id].task
        assert runtime.running_count == 0
        provider.release.set()  # 最后的同步 spawn 也用 BlockingProvider，须放行
        ok = await _tool(runtime).execute(task="同步再来")
        assert "退出原因: completed" in ok

    asyncio.run(scenario())


# ── close 收敛 ───────────────────────────────────────────────────

def test_close_cancels_all_background_jobs(tmp_path):
    async def scenario():
        bus = MessageBus()
        provider = BlockingProvider()
        runtime = _runtime(provider, tmp_path, bus=bus)
        r1 = await _tool(runtime).execute(task="甲", run_in_background=True)
        r2 = await _tool(runtime).execute(task="乙", run_in_background=True)
        await provider.started.wait()
        assert runtime.running_count == 2
        await runtime.close()
        # 全部取消并收敛；两个已取消回灌都在
        texts = [m.text for m in _drain(bus)]
        assert sum("退出原因: 已取消" in t for t in texts) == 2
        assert runtime.list_jobs() == []
        assert runtime.running_count == 0

    asyncio.run(scenario())


def test_closed_runtime_rejects_admission(tmp_path):
    async def scenario():
        runtime = _runtime(ScriptProvider([]), tmp_path)
        await runtime.close()
        try:
            runtime._admit("sync")
            raise AssertionError("应当拒绝")
        except RuntimeError as exc:
            assert "已清理" in str(exc)

    asyncio.run(scenario())


# ── context provider 异常 fail-loud 缺失处理 ─────────────────────

def test_context_provider_exception_treated_as_missing(tmp_path):
    def _boom():
        raise RuntimeError("上下文炸了")

    runtime = _runtime(ScriptProvider([]), tmp_path)
    tool = SpawnTool(runtime, context_provider=_boom)
    result = asyncio.run(tool.execute(task="t", run_in_background=True))
    assert "上下文缺失" in result
