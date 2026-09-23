"""McpClient 瘦身版（night23-mcp-client，参考实现 agent/mcp/client.py）。

stdio 子进程 + 换行分隔 JSON-RPC 2.0，按 MCP 规范实现
（initialize / notifications/initialized / tools/list / tools/call）——
目标是生态第三方 stdio server 也能接，不只对拍自研 server。

精简设计（记 NOTES/tooling-assumptions.md）：
- 单协议版本提议（2025-06-18），接受 server 回落的任意版本字段；
- 无 generation host（常规设计多租户热更机制，Isla 单主人不需要）；
- 无 POSIX process group（terminate/kill 通用 API，Windows/Linux 通用）；
- 无工具契约漂移检测（重连后以新 tools/list 为准，toy 规模够用）。

安全/稳健姿态：连接 8s / 调用默认 30s（per-server config 可覆盖）/
流限 4MB；server 崩溃标记 down + 下次调用惰性重连（退避 0.25/1/3，
上限 3 次）；调用失败一律返回错误串，绝不抛穿回合。
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

_PROTOCOL_VERSION = "2025-06-18"   # 客户端提议版本（接受 server 回落）
_CONNECT_TIMEOUT = 8.0
_DISCONNECT_TIMEOUT = 5.0
_RECV_TIMEOUT = 30.0               # 握手/列表阶段的读取超时
_RECOVERY_DELAYS = (0.25, 1.0, 3.0)  # 惰性重连退避（上限 3 次尝试）
_STREAM_LIMIT = 4 * 1024 * 1024    # 4MB，防大响应触发 readline 行限


@dataclass(frozen=True)
class McpToolInfo:
    name: str
    description: str
    input_schema: dict[str, Any]


class McpToolExecutionError(RuntimeError):
    """MCP 远端工具已执行但返回失败结果（isError），连接本身健康。"""


class McpClient:
    """管理单个 MCP stdio server 子进程的连接与 JSON-RPC 通信。"""

    def __init__(
        self,
        name: str,
        command: list[str] | tuple[str, ...],
        env: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.name = name
        self.command = list(command)
        self.env = dict(env or {})
        self.timeout = float(timeout)
        self.protocol_version: str | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._next_id = 1
        self._call_lock = asyncio.Lock()
        self._tool_infos: list[McpToolInfo] = []
        self._stderr_task: asyncio.Task | None = None
        self._stopping = False
        self.last_error: str = ""

    @property
    def tool_infos(self) -> list[McpToolInfo]:
        return self._tool_infos

    @property
    def connected(self) -> bool:
        return self._process is not None and self._process.returncode is None

    # ── 连接 ─────────────────────────────────────────────────────

    async def connect(self) -> list[McpToolInfo]:
        """启动子进程并完成握手 + tools/list；失败抛异常（调用方处置）。"""
        if self._stopping:
            raise RuntimeError(f"MCP server {self.name!r} 已停止")
        if self.connected:
            raise RuntimeError(f"MCP server {self.name!r} 已连接")
        try:
            return await asyncio.wait_for(
                self._connect_impl(), timeout=_CONNECT_TIMEOUT)
        except BaseException:
            await self.disconnect()
            raise

    async def _connect_impl(self) -> list[McpToolInfo]:
        proc_env = {**os.environ, **self.env}
        logger.debug("[mcp] 启动 %r: %s", self.name, self.command)
        self._process = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=proc_env,
            limit=_STREAM_LIMIT,
        )
        self._stderr_task = asyncio.create_task(
            self._drain_stderr(self._process), name=f"mcp_stderr:{self.name}")
        try:
            await self._handshake()
        except BaseException:
            await self._kill_process()
            raise
        return self._tool_infos

    async def _handshake(self) -> None:
        init_id = self._new_id()
        await self._send({
            "jsonrpc": "2.0",
            "id": init_id,
            "method": "initialize",
            "params": {
                "protocolVersion": _PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "clientInfo": {"name": "isla", "version": "1.0"},
            },
        })
        resp = await self._recv(expected_id=init_id, stage="initialize")
        result = self._response_result(resp, "initialize")
        # 单协议提议 + 接受回落：server 返回什么版本都接受（记录备查）
        version = result.get("protocolVersion")
        self.protocol_version = version if isinstance(version, str) else None

        # initialized 通知（无 id，不等响应）
        await self._send(
            {"jsonrpc": "2.0", "method": "notifications/initialized"})

        list_id = self._new_id()
        await self._send(
            {"jsonrpc": "2.0", "id": list_id, "method": "tools/list",
             "params": {}})
        resp = await self._recv(expected_id=list_id, stage="tools/list")
        result = self._response_result(resp, "tools/list")
        raw_tools = result.get("tools", [])
        if not isinstance(raw_tools, list):
            raise RuntimeError(
                f"MCP server {self.name!r} tools/list.tools 不是 list")
        infos: list[McpToolInfo] = []
        for raw_tool in raw_tools:
            if not isinstance(raw_tool, dict):
                raise RuntimeError(
                    f"MCP server {self.name!r} 返回了无效 tool")
            name = raw_tool.get("name")
            schema = raw_tool.get("inputSchema")
            description = raw_tool.get("description", "")
            if (not isinstance(name, str) or not name
                    or not isinstance(schema, dict)):
                raise RuntimeError(
                    f"MCP server {self.name!r} 返回了无效 tool"
                    "（需要 name 与 inputSchema）")
            if schema.get("type") != "object":
                raise RuntimeError(
                    f"MCP server {self.name!r} 工具 {name!r} 的 inputSchema "
                    "顶层类型须为 object")
            if not isinstance(description, str):
                description = ""
            infos.append(McpToolInfo(
                name=name, description=description, input_schema=schema))
        self._tool_infos = infos

    # ── 调用（永不抛穿回合）──────────────────────────────────────

    async def call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        timeout: float | None = None,
    ) -> str:
        """调用远端工具；任何失败都返回错误串（连接类失败先惰性重连）。"""
        try:
            return await self._call(tool_name, arguments, timeout)
        except McpToolExecutionError as exc:
            # 远端已执行但报失败：连接健康，原样交回给模型处置
            return f"错误：{exc}"
        except Exception as exc:
            await self.disconnect()  # 标记 down，下次调用惰性重连
            return (f"错误：MCP server {self.name!r} tools/call:"
                    f"{tool_name} 失败: {exc}")

    async def _call(
        self, tool_name: str, arguments: dict[str, Any],
        timeout: float | None,
    ) -> str:
        async with self._call_lock:
            if not self.connected:
                err = await self._lazy_reconnect()
                if err is not None:
                    return (f"错误：MCP server {self.name!r} 不可用"
                            f"（重连 {len(_RECOVERY_DELAYS)} 次失败: {err}）")
            call_id = self._new_id()
            await self._send({
                "jsonrpc": "2.0",
                "id": call_id,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            })
            resp = await self._recv(
                expected_id=call_id, stage=f"tools/call:{tool_name}",
                timeout=timeout if timeout is not None else self.timeout,
            )

        if "error" in resp:
            err = resp.get("error")
            detail = err.get("message", err) if isinstance(err, dict) else err
            raise McpToolExecutionError(
                f"MCP server {self.name!r} tools/call:{tool_name} "
                f"JSON-RPC error: {detail}")

        result = self._response_result(resp, f"tools/call:{tool_name}")
        raw_content = result.get("content", [])
        if not isinstance(raw_content, list):
            raise McpToolExecutionError(
                f"MCP server {self.name!r} tools/call:{tool_name} 返回了"
                f"无效 content（{type(raw_content).__name__}）")
        rendered: list[str] = []
        for block in raw_content:
            if isinstance(block, dict) and block.get("type") == "text" \
                    and isinstance(block.get("text"), str):
                rendered.append(block["text"])
            else:
                # 非 text 内容块（image/resource 等）原样 JSON 化，不丢信息
                rendered.append(json.dumps(block, ensure_ascii=False,
                                           sort_keys=True))
        output = "\n".join(rendered)
        if result.get("isError"):
            raise McpToolExecutionError(
                f"MCP server {self.name!r} tools/call:{tool_name} 执行失败: "
                f"{output or '服务端未返回错误内容'}")
        return output

    async def _lazy_reconnect(self) -> str | None:
        """惰性重连：退避 0.25/1/3，上限 3 次；全败返回末次错误串。"""
        last = "未知错误"
        for attempt in range(len(_RECOVERY_DELAYS)):
            if attempt:
                await asyncio.sleep(_RECOVERY_DELAYS[attempt - 1])
            try:
                await self.connect()
                logger.warning(
                    "[mcp] %r 已惰性重连（第 %d 次尝试）",
                    self.name, attempt + 1)
                return None
            except Exception as exc:
                last = str(exc)
                logger.warning(
                    "[mcp] %r 惰性重连第 %d 次失败: %s",
                    self.name, attempt + 1, exc)
        self.last_error = last
        return last

    # ── 断开与收尾 ───────────────────────────────────────────────

    def mark_stopping(self) -> None:
        self._stopping = True

    async def disconnect(self) -> None:
        """关闭子进程（关闭 stdin → terminate → 超时 kill）；幂等。"""
        proc = self._process
        self._process = None
        if proc is None:
            return
        stderr_task = self._stderr_task
        self._stderr_task = None
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.terminate()
        except (ProcessLookupError, OSError):
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=_DISCONNECT_TIMEOUT)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        if stderr_task is not None:
            stderr_task.cancel()
            await asyncio.gather(stderr_task, return_exceptions=True)

    def kill_sync(self) -> None:
        """同步兜底收尾（事件循环已关时的 terminate 路径）。"""
        proc = self._process
        self._process = None
        self._stopping = True
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.terminate()
        except Exception:
            pass

    async def _kill_process(self) -> None:
        """握手失败后的进程回收（不等待优雅退出）。"""
        proc, self._process = self._process, None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass

    # ── 帧收发 ───────────────────────────────────────────────────

    def _new_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i

    async def _send(self, payload: dict[str, Any]) -> None:
        assert self._process is not None and self._process.stdin is not None
        data = json.dumps(payload, ensure_ascii=False) + "\n"
        self._process.stdin.write(data.encode("utf-8"))
        await self._process.stdin.drain()

    async def _recv(
        self,
        expected_id: int | None = None,
        stage: str = "recv",
        timeout: float | None = None,
    ) -> dict[str, Any]:
        assert self._process is not None and self._process.stdout is not None
        recv_timeout = _RECV_TIMEOUT if timeout is None else timeout
        while True:
            try:
                line = await asyncio.wait_for(
                    self._process.stdout.readline(), timeout=recv_timeout)
            except asyncio.TimeoutError as exc:
                raise TimeoutError(
                    f"MCP server {self.name!r} 阶段 {stage!r} "
                    f"等待响应超时（{recv_timeout:.0f}s）") from exc
            except ValueError as exc:
                raise ConnectionError(
                    f"MCP server {self.name!r} 响应行超过流上限"
                    f"（{_STREAM_LIMIT} 字节）") from exc
            if not line:
                raise ConnectionError(
                    f"MCP server {self.name!r} 已关闭 stdout"
                    f"（exit={self._process.returncode}）")
            text = line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                msg = json.loads(text)
            except json.JSONDecodeError:
                logger.debug("[mcp:%s] 非 JSON 输出: %s", self.name, text[:200])
                continue
            if not isinstance(msg, dict):
                continue
            # 跳过通知（有 method 无 id）与 id 不符的过期响应
            if "method" in msg and "id" not in msg:
                continue
            if expected_id is not None and msg.get("id") != expected_id:
                continue
            return msg

    def _response_result(
        self, response: dict[str, Any], stage: str,
    ) -> dict[str, Any]:
        if "error" in response:
            raise RuntimeError(
                f"MCP server {self.name!r} {stage} 失败: {response['error']}")
        result = response.get("result")
        if not isinstance(result, dict):
            raise RuntimeError(
                f"MCP server {self.name!r} {stage} 返回了无效 result")
        return result

    @staticmethod
    async def _drain_stderr(process: asyncio.subprocess.Process) -> None:
        """后台排空 stderr 防管道阻塞；内容只进 debug 日志。"""
        assert process.stderr is not None
        try:
            while True:
                line = await process.stderr.readline()
                if not line:
                    break
                logger.debug("[mcp] stderr: %s", line.decode(errors="replace").rstrip())
        except Exception:
            pass
