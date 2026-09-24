"""
Shell 工具（Bash 命令执行）
设计参考 OpenCode internal/llm/tools/bash.go：
- 禁止命令黑名单（curl、wget、nc 等网络工具）
- 超时：默认 60s，最大 600s（10 分钟）
- 输出截断：超过 30000 字符时首尾各取一半，中间注明省略行数
- 记录执行时长
- 结构化 JSON 输出（command / exit_code / duration_ms / output）

night25-shell-safety：execute 前置两段净化（常规设计
plugins/shell_safety/plugin.py 与 plugins/shell_restore/plugin.py
保真移植，shlex posix=True 语义原样保留）——
- safety 拦截：交互编辑器 / sudo 无 -n / 包管理器写操作缺确认项
  （pacman 系 --noconfirm；apt 系 -y 为同模式平台适配，原版无）/
  systemctl edit / crontab -e，命中返回拦截文案不执行；
- restore 改写：rm（含 sudo/env/VAR=val 前缀）改写为
  `mv -- targets {restore_dir}` 软删，改写前建目录。
两段各有 config 开关（shell_safety_enabled / shell_restore_enabled，
默认开），关态 execute 行为逐位零变化。
"""
import asyncio
import json
import logging
import shlex
import time
from pathlib import Path
from typing import Any

from agent.tools.base import Tool

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 60   # 秒（OpenCode 默认 1 分钟）
_MAX_TIMEOUT = 600      # 秒（OpenCode 最大 10 分钟）
_MAX_OUTPUT = 30_000    # 字符（与 OpenCode MaxOutputLength 一致）

# 禁止命令（对应 OpenCode bannedCommands）
_BANNED = frozenset({
    "alias", "curl", "curlie", "wget", "axel", "aria2c",
    "nc", "telnet", "lynx", "w3m", "links", "httpie", "xh",
    "http-prompt", "chrome", "firefox", "safari",
})

# ── night25 shell_safety：拦截词表（原版 shell_safety/plugin.py 逐字）──
_INTERACTIVE_COMMANDS = frozenset({
    "vi", "vim", "nvim", "nano", "sudoedit", "visudo",
})
_PACKAGE_MANAGERS = frozenset({"pacman", "yay", "paru"})
_PACKAGE_WRITE_OPTIONS = frozenset({
    "--sync", "--remove", "--upgrade", "--sysupgrade",
})
# 平台适配（原版无 apt 系，同 pacman 模式补）：写操作子命令缺 -y/--yes
# 即拦截。生产服务器 Ubuntu + apt，与 pacman 系同属「缺确认项会卡在
# 交互提示」一类。
_APT_MANAGERS = frozenset({"apt-get", "apt"})
_APT_WRITE_SUBCOMMANDS = frozenset({
    "install", "remove", "purge", "upgrade", "dist-upgrade",
    "full-upgrade", "autoremove",
})


class ShellTool(Tool):
    """在 bash 中执行命令，返回结构化结果"""

    name = "shell"
    description = (
        "在 bash 中执行命令并返回输出。\n"
        "注意：\n"
        "- 使用绝对路径，避免依赖 cd 切换目录\n"
        "- 多条命令用 ; 或 && 连接，不要用换行分隔\n"
        "- 以下命令被禁止：curl、wget、nc、telnet 等网络工具\n"
        "- 输出超过 30000 字符时自动截断\n"
        "- 超时默认 60 秒，最大 600 秒"
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "要执行的 bash 命令",
            },
            "timeout": {
                "type": "integer",
                "description": f"超时秒数，默认 {_DEFAULT_TIMEOUT}，最大 {_MAX_TIMEOUT}",
                "minimum": 1,
                "maximum": _MAX_TIMEOUT,
            },
        },
        "required": ["command"],
    }

    def __init__(
        self,
        safety_enabled: bool = True,
        restore_enabled: bool = True,
        restore_dir: str = "",
        working_dir: str = "",
    ) -> None:
        # night25-shell-safety：两段净化开关（config 键
        # shell_safety_enabled / shell_restore_enabled，默认开；关态
        # execute 行为逐位零变化，有测试钉住）。restore_dir 为 rm 软删
        # 目标目录：空 = {workspace}/restore（workspace = 仓库根，与
        # config.json 同级——原版 env AKASIC_RESTORE_DIR / ~/restore
        # 惯例改 config 键 + workspace 默认，Windows 无 ~/restore）。
        # main 装配点后续步骤把 config 键传入；直连裸构造即用本默认。
        self._safety_enabled = safety_enabled
        self._restore_enabled = restore_enabled
        self._restore_dir = restore_dir or str(
            Path(__file__).resolve().parents[2] / "restore")
        # 工作目录（night25-subagent）：空 = 继承进程 cwd（现状行为）；
        # 子代理实例传任务目录，命令在其中执行
        self._working_dir = working_dir

    async def execute(self, **kwargs: Any) -> str:
        command: str = kwargs.get("command", "").strip()
        timeout: int = min(int(kwargs.get("timeout", _DEFAULT_TIMEOUT)), _MAX_TIMEOUT)

        if not command:
            return _err("命令不能为空")

        # night25 净化段一：safety 拦截（命中即返回拦截文案，不执行）
        if self._safety_enabled:
            reason = _deny_reason(command)
            if reason:
                logger.info("shell_safety 拦截: %r", command)
                return reason

        # night25 净化段二：restore 改写（rm → mv -- targets 软删目录）
        if self._restore_enabled:
            rewritten = _rewrite_rm_to_mv(command, self._restore_dir)
            if rewritten is not None:
                Path(self._restore_dir).mkdir(parents=True, exist_ok=True)
                logger.info("shell_restore rm → mv: %r", rewritten)
                command = rewritten

        # 禁止命令检查（对应 OpenCode bannedCommands 逻辑）
        base_cmd = command.split()[0].lower()
        if base_cmd in _BANNED:
            return _err(f"命令 '{base_cmd}' 不被允许（安全限制）")

        start_ms = int(time.monotonic() * 1000)
        stdout, stderr, exit_code, interrupted = await _run(
            command, timeout, self._working_dir)
        duration_ms = int(time.monotonic() * 1000) - start_ms

        stdout = _truncate(stdout)
        stderr = _truncate(stderr)

        # 合并输出（对应 OpenCode hasBothOutputs 逻辑）
        parts = []
        if stdout:
            parts.append(stdout)
        if stderr:
            if stdout:
                parts.append("")  # 两段之间空一行
            parts.append(stderr)
        if interrupted:
            parts.append("命令在完成前被中止")
        elif exit_code != 0:
            parts.append(f"Exit code {exit_code}")

        output = "\n".join(parts) if parts else "（无输出）"

        return json.dumps(
            {
                "command": command,
                "exit_code": exit_code,
                "interrupted": interrupted,
                "duration_ms": duration_ms,
                "output": output,
            },
            ensure_ascii=False,
        )


# ── 模块级工具函数 ────────────────────────────────────────────────

def _err(msg: str) -> str:
    return json.dumps({"error": msg}, ensure_ascii=False)


async def _run(command: str, timeout: int, working_dir: str = "") -> tuple[str, str, int, bool]:
    """执行命令，并发读取 stdout/stderr，返回 (stdout, stderr, exit_code, interrupted)"""
    proc = await asyncio.create_subprocess_shell(
        command,
        cwd=working_dir or None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return (
            stdout_b.decode(errors="replace"),
            stderr_b.decode(errors="replace"),
            proc.returncode or 0,
            False,
        )
    except asyncio.TimeoutError:
        proc.kill()
        stdout_b, stderr_b = await proc.communicate()
        return (
            stdout_b.decode(errors="replace"),
            stderr_b.decode(errors="replace"),
            -1,
            True,
        )


def _truncate(content: str) -> str:
    """超过阈值时首尾各取一半，中间注明省略行数（对应 OpenCode truncateOutput）"""
    if len(content) <= _MAX_OUTPUT:
        return content
    half = _MAX_OUTPUT // 2
    middle = content[half: len(content) - half]
    skipped_lines = middle.count("\n") + 1
    return (
        f"{content[:half]}\n\n"
        f"... [{skipped_lines} 行已省略] ...\n\n"
        f"{content[len(content) - half:]}"
    )


# ── night25 shell_safety 拦截（原版 plugins/shell_safety/plugin.py 保真
#    移植：函数体逐字，apt 系检查为同模式平台适配新增） ───────────────

def _deny_reason(command: str) -> str:
    """返回拦截文案；不拦截返回空串。shlex 解析失败放行（同原版）。"""
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        return ""
    if not tokens:
        return ""
    editor = _find_interactive_command(tokens)
    if editor:
        return f"shell_safety 拦截：{editor} 会打开交互式界面，请改用非交互命令。"
    if _sudo_needs_password(tokens):
        return "shell_safety 拦截：sudo 可能等待密码，请改用 sudo -n，让它在没有缓存时立即失败。"
    package_manager = _find_interactive_package_command(tokens)
    if package_manager:
        return f"shell_safety 拦截：{package_manager} 写操作需要加 --noconfirm，避免卡在确认提示。"
    apt_manager = _find_interactive_apt_command(tokens)
    if apt_manager:
        return f"shell_safety 拦截：{apt_manager} 写操作需要加 -y，避免卡在确认提示。"
    if _opens_system_editor(tokens):
        return "shell_safety 拦截：该命令会打开系统编辑器，请改用写文件或非交互参数。"
    return ""


def _find_interactive_command(tokens: list[str]) -> str:
    for token in tokens:
        name = Path(token).name
        if name in _INTERACTIVE_COMMANDS:
            return name
    return ""


def _sudo_needs_password(tokens: list[str]) -> bool:
    for index, token in enumerate(tokens):
        if Path(token).name != "sudo":
            continue
        if not _sudo_has_non_interactive_option(tokens[index + 1:]):
            return True
    return False


def _sudo_has_non_interactive_option(tokens: list[str]) -> bool:
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "--":
            return False
        if not token.startswith("-") or token == "-":
            return False
        if token == "-n" or (token.startswith("-") and not token.startswith("--") and "n" in token[1:]):
            return True
        if token in {"-u", "-g", "-p", "-C", "-D", "-R", "-T", "-h"}:
            index += 2
            continue
        index += 1
    return False


def _find_interactive_package_command(tokens: list[str]) -> str:
    for index, token in enumerate(tokens):
        name = Path(token).name
        if name not in _PACKAGE_MANAGERS:
            continue
        args = tokens[index + 1:]
        if _has_package_write_option(args) and "--noconfirm" not in args:
            return name
    return ""


def _has_package_write_option(args: list[str]) -> bool:
    for arg in args:
        if arg in _PACKAGE_WRITE_OPTIONS:
            return True
        if arg.startswith("-S") or arg.startswith("-R") or arg.startswith("-U"):
            return True
    return False


def _find_interactive_apt_command(tokens: list[str]) -> str:
    """apt 系平台适配（原版无）：写操作子命令缺 -y/--yes 即拦截。"""
    for index, token in enumerate(tokens):
        name = Path(token).name
        if name not in _APT_MANAGERS:
            continue
        args = tokens[index + 1:]
        has_write = any(arg in _APT_WRITE_SUBCOMMANDS for arg in args)
        if has_write and "-y" not in args and "--yes" not in args:
            return name
    return ""


def _opens_system_editor(tokens: list[str]) -> bool:
    for index, token in enumerate(tokens[:-1]):
        name = Path(token).name
        if name == "systemctl" and tokens[index + 1] == "edit":
            return True
        if name == "crontab" and tokens[index + 1] == "-e":
            return True
    return False


# ── night25 shell_restore 改写（原版 plugins/shell_restore/plugin.py
#    保真移植：restore 目录由 env 改 config 键传入，其余逐字） ─────────

def _rewrite_rm_to_mv(command: str, restore_dir: str) -> "str | None":
    """rm → `mv -- targets restore_dir` 改写；无需改写/解析失败返回 None。"""
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        return None
    if not tokens:
        return None
    # 读取 rm 前面的前缀（sudo、env、VAR=val 等）
    prefix: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if Path(token).name == "rm":
            break
        if token == "sudo" or token == "env" or "=" in token:
            prefix.append(token)
            i += 1
            continue
        return None
    if i >= len(tokens) or Path(tokens[i]).name != "rm":
        return None
    # 跳过 rm 名字本身
    i += 1
    # 跳过 rm 选项，收集目标路径
    targets: list[str] = []
    parsing_options = True
    while i < len(tokens):
        token = tokens[i]
        i += 1
        if parsing_options and token == "--":
            parsing_options = False
            continue
        if parsing_options and token.startswith("-") and token != "-":
            continue
        parsing_options = False
        targets.append(token)
    if not targets:
        return None
    # 改写为 mv -- targets... restore_dir
    parts = [*prefix, "mv", "--"]
    parts.extend(targets)
    parts.append(restore_dir)
    return shlex.join(parts)
