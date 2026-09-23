"""stdlib 假 MCP stdio server（night23-mcp-client 离线测试用）。

非 test_ 前缀，不进 pytest 收集；由测试以子进程方式启动：
    python tests/fake_mcp_server.py [--slow SECONDS] [--crash-after N] [--is-error]

行为：换行分隔 JSON-RPC——initialize 握手（返回 2025-06-18）、
tools/list（echo + ping 两个工具）、tools/call（echo 回显
"echo:{text}"，ping 回 "pong"）。
- --slow S：每次 tools/call 先 sleep S 再响应（测调用超时）；
- --crash-after N：答完第 N 次 tools/call 后立即退出（exit 70，
  测崩溃惰性重连——新进程计数重置）；
- --is-error：tools/call 返回 isError=true（测 isError 分支）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

TOOLS = [
    {
        "name": "echo",
        "description": "回显输入文本",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string",
                                    "description": "要回显的文本"}},
            "required": ["text"],
        },
    },
    {
        "name": "ping",
        "description": "连通性检查",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def emit(payload: dict) -> None:
    sys.stdout.buffer.write(
        (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slow", type=float, default=0.0)
    parser.add_argument("--crash-after", type=int, default=0)
    parser.add_argument("--is-error", action="store_true")
    args = parser.parse_args()

    call_count = 0
    for raw in sys.stdin.buffer:
        line = raw.decode("utf-8").strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(msg, dict):
            continue
        method = msg.get("method")
        if method == "initialize":
            emit({
                "jsonrpc": "2.0",
                "id": msg.get("id"),
                "result": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "fake-mcp", "version": "1.0"},
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            emit({"jsonrpc": "2.0", "id": msg.get("id"),
                  "result": {"tools": TOOLS}})
        elif method == "tools/call":
            params = msg.get("params") or {}
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if args.slow:
                time.sleep(args.slow)
            call_count += 1
            if name == "echo":
                text = "echo:" + str(arguments.get("text", ""))
            elif name == "ping":
                text = "pong"
            else:
                emit({"jsonrpc": "2.0", "id": msg.get("id"),
                      "error": {"code": -32601,
                                "message": f"未知工具: {name}"}})
                continue
            if args.is_error:
                emit({"jsonrpc": "2.0", "id": msg.get("id"), "result": {
                    "content": [{"type": "text", "text": f"boom({text})"}],
                    "isError": True,
                }})
            else:
                emit({"jsonrpc": "2.0", "id": msg.get("id"), "result": {
                    "content": [{"type": "text", "text": text}],
                    "isError": False,
                }})
            if args.crash_after and call_count >= args.crash_after:
                sys.stdout.buffer.flush()
                os._exit(70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
