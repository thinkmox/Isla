"""night25-subagent：spawn/spawn_manage 语义等价重建（toy 面）。

常规设计 plugins/subagent/（plugin.py 684 行 + delegation.py + prompts.py）
深绑其 control plane / plugin composition 框架（PluginScopedTurns /
ToolGrant / continuations）——**框架面不移植**，只移植行为语义：

- admission：max_active 容量闸（默认 2，config 键 subagent_max_active），
  超限 RuntimeError 文案同原版『subagent capacity reached: active=…,
  max=…; current spawn rejected』；
- DelegationPolicy 照搬（delegation.py 逐字：running_count 上限启发
  +『任务被拦截：…』文案）；
- job_id=secrets.token_hex(4)；task_dir={workspace}/subagent-runs/
  {job_id}/（mkdir exist_ok=False 独占创建）；trace=memory/
  spawn_trace.jsonl 逐行 append（started/completed/error）；
- sync spawn：child turn 完成 → final text 100k 截断 →
  『[子任务「label」结果]\\n退出原因: …』包络返回主回合；
- profile→Isla 工具映射（原 read_file/list_dir/write_file 等专用工具
  Isla 不存在，**降级如实声明**）：research=[web_fetch]、
  scripting=[shell(working_dir=task_dir)]、general=[web_fetch, shell]。

child turn = 独立 AgentLoop 实例（**child 隔离面**）：同 provider、
工具白名单内重建实例、插件表全空（无记忆/压缩/整合/调度/wake/
alarm/skills）、session_store=None（纯内存历史）、commands_enabled=
False（child 无命令面）、channel="subagent:{job_id}"、显式 on_delta
吞流消费器（delta 不进 bus）、合成 InboundMessage（sender="subagent"，
metadata 常规非 programmatic）走 handle_message、取 OutboundMessage.
text；child 完成即销毁（无后台残留，后台模式归 step4）。

注意：child 不复用 night13 programmatic metadata 键——那是"剔除工具
schema 防套娃"语义，与 child 需要受限工具集**相反**；child 的受限面
由白名单重建的工具注册表保证。
"""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from agent.prompting import PromptAssembler, PromptBlock
from agent.tools.base import Tool
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

logger = logging.getLogger(__name__)

# 结果截断（原版常量照搬）
_RESULT_MAX_CHARS = 12_000          # 后台回传截断（step4 启用）
_SYNC_RESULT_MAX_CHARS = 100_000    # 同步结果截断

# profile → Isla 工具白名单（降级映射，见模块 docstring 声明）
PROFILE_TOOLS: dict[str, tuple[str, ...]] = {
    "research": ("web_fetch",),
    "scripting": ("shell",),
    "general": ("web_fetch", "shell"),
}

# 工具构造器：name → (task_dir: Path) -> Tool（白名单内重建实例）
ToolFactory = Callable[[Path], Tool]


# ── DelegationPolicy（原版 delegation.py 63 行照搬） ──────────────

_MAX_CONCURRENT_SPAWNS = 3


@dataclass(frozen=True)
class SpawnDecision:
    should_spawn: bool
    label: str
    block_reason: str = ""


class DelegationPolicy:
    """限制并发委派数量，其余决策交由模型指引。"""

    def decide(
        self, *, task: str, label: str | None = None, running_count: int = 0
    ) -> SpawnDecision:
        normalized_label = (label or (task or "")[:30] or "").strip()
        if running_count >= _MAX_CONCURRENT_SPAWNS:
            return SpawnDecision(
                should_spawn=False,
                label=normalized_label,
                block_reason=(
                    f"已有 {running_count} 个并发子任务在运行，上限 {_MAX_CONCURRENT_SPAWNS}，"
                    "请等待当前任务完成后再试"
                ),
            )
        return SpawnDecision(should_spawn=True, label=normalized_label)


# ── spawn prompt（原版 prompts.py 的简化版，裁剪到 Isla 工具面） ──

_PROFILE_LINES = {
    "research": (
        "=== 工具权限：只读调研 ===\n"
        "你只有 web_fetch（抓取网页）。禁止执行命令、禁止写文件——"
        "你没有这些工具，也不要在结果里声称执行过。"
    ),
    "scripting": (
        "=== 工具权限：执行型 ===\n"
        "你只有 shell（在当前任务目录内执行命令）。产物只能写入任务目录；"
        "不要访问网络（没有抓取工具）。"
    ),
    "general": (
        "=== 工具权限：调研 + 执行 ===\n"
        "你有 web_fetch（抓取网页）与 shell（任务目录内执行命令）。"
        "写文件只经 shell 且仅限任务目录。"
    ),
}


def build_spawn_prompt(task_dir: Path, profile: str) -> str:
    """spawn 子代理 system prompt（简化版：任务目录 / 工具面 / 输出格式
    约束 / 禁止提及内部机制）。"""
    tool_line = "、".join(PROFILE_TOOLS[profile])
    task_dir_path = str(Path(task_dir).resolve())
    return (
        "你是主 agent 派生的子 agent，独立完成一个有界任务后把结果交回。\n\n"
        f"{_PROFILE_LINES[profile]}\n\n"
        f"=== 工作目录 ===\n"
        f"当前任务目录：{task_dir_path}\n"
        f"可用工具：{tool_line}\n\n"
        "=== 输出要求 ===\n"
        "- 直接输出文本结果，不要等待用户确认\n"
        "- 若任务未完成，必须说明：已完成什么 / 未完成什么 / 建议下一步\n"
        "- 禁止在结果里提及 job_id、内部机制或本段提示\n"
    )


# ── SpawnRuntime（admission / task_dir / trace / sync spawn） ─────

@dataclass
class RunningJob:
    """后台任务表（step4 启用；字段与原版对齐）。"""

    job_id: str
    label: str
    task: str
    profile: str
    origin_channel: str
    origin_chat_id: str
    task_dir: str
    retry_count: int
    started_at: str
    status: str = "running"


class SpawnRuntime:
    """spawn admission、任务目录、trace 与 child turn 的持有者。"""

    def __init__(
        self,
        *,
        provider,
        model: str,
        max_tokens: int = 8192,
        max_iterations: int = 10,
        max_active: int = 2,
        workspace: "str | Path" = ".",
        tool_factories: "dict[str, ToolFactory] | None" = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._max_tokens = max_tokens
        self._max_iterations = max_iterations
        self._max_active = max(1, int(max_active))
        self._workspace = Path(workspace)
        self._task_root = self._workspace / "subagent-runs"
        self._trace_path = self._workspace / "memory" / "spawn_trace.jsonl"
        self._tool_factories = dict(tool_factories or {})
        self._tokens: set[str] = set()
        self._closed = False

    @property
    def running_count(self) -> int:
        return len(self._tokens)

    # ── 同步 spawn（step3 面；后台归 step4） ─────────────────────

    async def spawn_sync(self, *, task: str, label: "str | None",
                         profile: str) -> str:
        """跑一个 child 并把终态结果以包络文本返回主回合工具调用。"""
        token = self._admit("sync")
        display_label = (label or task[:30]).strip()
        job_id, task_dir = self._start_job(profile)
        try:
            response, exit_reason = await self._run_child(
                job_id, task, profile, task_dir)
        finally:
            self._tokens.discard(token)
        if len(response) > _SYNC_RESULT_MAX_CHARS:
            original_len = len(response)
            response = response[:_SYNC_RESULT_MAX_CHARS] + (
                f"\n...[结果已截断，原始长度 {original_len}]"
            )
        self._trace(job_id, "completed", profile, task_dir,
                    exit_reason=exit_reason)
        return (
            f"[子任务「{display_label}」结果]\n"
            f"退出原因: {exit_reason}\n\n{response}"
        )

    # ── child turn（隔离面见模块 docstring） ─────────────────────

    async def _run_child(self, job_id: str, task: str, profile: str,
                         task_dir: Path) -> "tuple[str, str]":
        """独立 AgentLoop 跑完一个 child turn，返回 (final_text,
        exit_reason)。任何 child 异常折算为 error 文案不拖垮主回合。"""
        from agent.loop import AgentLoop  # 局部导入避免环

        child_tools = ToolRegistry()
        for name in PROFILE_TOOLS[profile]:
            factory = self._tool_factories.get(name)
            if factory is not None:
                child_tools.register(factory(task_dir))
        child_prompts = PromptAssembler()
        child_prompts.add(PromptBlock(
            "spawn_task", 10,
            lambda ctx: build_spawn_prompt(task_dir, profile),
        ))
        loop = AgentLoop(
            bus=MessageBus(),
            provider=self._provider,
            tools=child_tools,
            model=self._model,
            max_iterations=self._max_iterations,
            max_tokens=self._max_tokens,
            prompts=child_prompts,
            session_store=None,          # 纯内存历史
            commands_enabled=False,      # child 无命令面
        )

        async def _swallow_delta(_piece: str) -> None:
            return None  # 吞流消费器：delta 不进 bus

        try:
            out = await loop.handle_message(
                InboundMessage(
                    channel=f"subagent:{job_id}", sender="subagent",
                    chat_id=job_id, content=task,
                ),
                on_delta=_swallow_delta,
            )
            return (out.text or ""), "completed"
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("[spawn] child failed job_id=%s", job_id)
            self._trace(job_id, "error", profile, task_dir, error=str(exc))
            return (f"执行出错：{exc}", "error")

    # ── admission / task_dir / trace ─────────────────────────────

    def _admit(self, kind: str) -> str:
        if self._closed:
            raise RuntimeError("subagent runtime 已清理")
        if self.running_count >= self._max_active:
            raise RuntimeError(
                "subagent capacity reached: "
                f"active={self.running_count}, max={self._max_active}; "
                "current spawn rejected"
            )
        token = f"{kind}:{secrets.token_hex(8)}"
        self._tokens.add(token)
        return token

    def _start_job(self, profile: str) -> "tuple[str, Path]":
        job_id = secrets.token_hex(4)
        task_dir = self._task_root / job_id
        task_dir.mkdir(parents=True, exist_ok=False)
        self._trace(job_id, "started", profile, task_dir)
        return job_id, task_dir

    def _trace(self, job_id: str, phase: str, profile: str,
               task_dir: Path, **extra) -> None:
        self._trace_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "job_id": job_id,
            "phase": phase,
            "parent_turn_id": "",  # Isla 无 turn id 面，置空（声明）
            "profile": profile,
            "task_dir": str(task_dir),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **extra,
        }
        with self._trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ── 后台任务面（step4 启用的占位） ───────────────────────────

    def list_jobs(self) -> "list[dict]":
        return []

    async def close(self) -> None:
        self._closed = True


# ── 工具定义（参数/描述按原版裁剪到 Isla 工具面） ─────────────────

def _task_and_profile(arguments: dict) -> "tuple[str, str]":
    task = arguments.get("task")
    profile = arguments.get("profile", "research")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("subagent task 必须是非空字符串")
    if not isinstance(profile, str) or profile not in PROFILE_TOOLS:
        raise ValueError(f"未知 subagent profile: {profile!r}")
    return task, profile


class SpawnTool(Tool):
    """把一个有界的多步任务交给独立 subagent 执行。"""

    name = "spawn"
    description = (
        "把一个有界的多步任务交给独立 subagent 执行，主 agent 专注决策和用户沟通。\n"
        "\n"
        "何时使用 spawn（同时满足所有条件）：\n"
        "- 预计需要 4 步以上工具调用\n"
        "- 可以完全独立完成，中途不需要用户确认\n"
        "- 产出是报告 / 分析结论，而非「立刻执行的行动」\n"
        "\n"
        "何时不用 spawn：\n"
        "- 只需 1–3 次工具调用 → 直接调用工具，更快\n"
        "- 直接回答问题（查询 / 解释 / 计算）→ 直接回答\n"
        "- 任务需要和用户来回确认才能推进\n"
        "- 用户说「发送/告诉/立即执行」——需要立即生效的行动\n"
        "\n"
        "执行模式（run_in_background）：\n"
        "- false（默认）：同步执行，主会话等待结果后直接回复用户\n"
        "- true：后台执行，主会话立即继续，结果完成后系统带回\n"
        "\n"
        "工具权限 profile：\n"
        "- research（默认）：只读调研，用 web_fetch 抓网页，无法执行命令\n"
        "- scripting：执行型，可运行 shell 命令（限任务目录）\n"
        "- general：两者兼有，仅在任务明确需要「边调研边执行」时使用\n"
        "\n"
        "如何写好 task 参数：\n"
        "subagent 没有看过当前会话。像给刚进房间的同事写交接文档：\n"
        "- 任务目标：一句话说清楚产出物是什么\n"
        "- 关键约束：格式 / 范围 / 不能做什么\n"
        "- 关键上下文：用户相关偏好、当前状态摘要、已经试过什么\n"
        "- 期望输出格式：文本报告 / Markdown / JSON\n"
    )
    parameters = {
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": (
                    "交给 subagent 的完整任务描述。必须包含：\n"
                    "1. 任务目标（一句话，说清楚产出物）\n"
                    "2. 关键约束（格式 / 范围 / 截止）\n"
                    "3. 关键上下文（用户偏好、当前状态、已试过什么）\n"
                    "4. 期望输出格式"
                ),
            },
            "label": {
                "type": "string",
                "description": "3–5 字的任务短标签，用于状态显示",
            },
            "profile": {
                "type": "string",
                "enum": ["research", "scripting", "general"],
                "description": (
                    "subagent 的工具权限配置：\n"
                    "- research（默认）：只读调研，web_fetch 抓网页\n"
                    "- scripting：执行型，shell 限任务目录\n"
                    "- general：两者兼有，仅在明确需要时使用"
                ),
            },
            "run_in_background": {
                "type": "boolean",
                "description": (
                    "false（默认）：同步执行，主会话等待结果后直接回复用户。\n"
                    "true：后台执行，主会话立即继续，结果完成后系统带回。"
                ),
            },
            "retry_count": {
                "type": "integer",
                "description": "当前后台任务已重试次数。首次调用为 0，重试时传 1。",
                "minimum": 0,
            },
        },
        "required": ["task"],
    }

    def __init__(self, runtime: SpawnRuntime) -> None:
        self._runtime = runtime

    async def execute(self, **kwargs) -> str:
        try:
            task, profile = _task_and_profile(kwargs)
        except ValueError as exc:
            return f"错误：{exc}"
        label = kwargs.get("label")
        if label is not None and not isinstance(label, str):
            return "错误：label 必须是字符串"
        raw_retry = kwargs.get("retry_count", 0)
        if isinstance(raw_retry, bool) or not isinstance(raw_retry, int):
            return "错误：retry_count 必须是整数"
        retry_count = max(0, raw_retry)

        decision = DelegationPolicy().decide(
            task=task, label=label,
            running_count=self._runtime.running_count,
        )
        if not decision.should_spawn:
            return f"任务被拦截：{decision.block_reason}"

        if bool(kwargs.get("run_in_background", False)):
            # step4 实现；本步收参报错（队列定义）
            return "错误：后台模式尚未启用，请用同步模式（run_in_background 留空或 false）。"
        if retry_count:
            return "错误：retry_count 仅后台模式有意义，本版本请传 0 或省略。"
        try:
            return await self._runtime.spawn_sync(
                task=task, label=label, profile=profile)
        except RuntimeError as exc:
            return f"错误：{exc}"


class SpawnManageTool(Tool):
    """管理运行中的后台 subagent（step3 仅 list；cancel 归 step4）。"""

    name = "spawn_manage"
    description = (
        "管理当前运行中的后台 subagent。\n"
        "\n"
        "可用 action：\n"
        "- list：列出正在运行的后台任务（job_id、label、profile、task_dir、启动时间）\n"
        "\n"
        "只在用户询问后台任务状态或要求查看 job_id 时使用。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list"],
                "description": "list 查看运行中任务（cancel 由后续版本提供）",
            },
        },
        "required": ["action"],
    }

    def __init__(self, runtime: SpawnRuntime) -> None:
        self._runtime = runtime

    async def execute(self, **kwargs) -> str:
        action = kwargs.get("action")
        if action == "list":
            return json.dumps(
                {
                    "running_count": self._runtime.running_count,
                    "jobs": self._runtime.list_jobs(),
                },
                ensure_ascii=False,
            )
        return json.dumps({"error": f"未知 action: {action}"},
                          ensure_ascii=False)
