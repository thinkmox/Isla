"""McpToolWrapper（night23-mcp-client，形状参考 agent/mcp/tool.py）：
把 MCP server 的远端工具包装成本地 Tool。

工具名 mcp_{server}__{tool}（命名隔离，避免与内置工具冲突且可按
server 识别）；description 加 [MCP:{server}] 前缀；parameters 直通
server 的 inputSchema；async execute 转发 client.call（错误串语义由
client 保证，不抛穿回合）。
"""
from __future__ import annotations

from typing import Any

from agent.mcp.client import McpClient, McpToolInfo
from agent.tools.base import Tool


class McpToolWrapper(Tool):

    def __init__(self, client: McpClient, info: McpToolInfo) -> None:
        self._client = client
        self._info = info

    @property
    def server_name(self) -> str:
        return self._client.name

    @property
    def remote_name(self) -> str:
        return self._info.name

    @property
    def name(self) -> str:
        return f"mcp_{self._client.name}__{self._info.name}"

    @property
    def description(self) -> str:
        return f"[MCP:{self._client.name}] {self._info.description}"

    @property
    def parameters(self) -> dict[str, Any]:
        return self._info.input_schema

    async def execute(self, **kwargs: Any) -> str:
        return await self._client.call(self._info.name, kwargs,
                                       timeout=self._client.timeout)
