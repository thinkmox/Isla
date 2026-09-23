"""McpPlugin（night23-mcp-client）：config.mcp 小节驱动的 MCP 生命周期插件。

async start（契约 v1.1 生命周期钩子，scheduler 先例）里逐 server 连接 +
tools/list + 把 McpToolWrapper 注册进构造传入的 ToolRegistry（InboxTool
装配先例）；allowed_tools 白名单过滤；工具名与既有工具冲突跳过 + warning；
启动失败的 server 保留 client（惰性重连），但本轮不产出工具。terminate
收尾关闭子进程。contribute_tools 不用（连接前无从得知工具面，工具在
start 时注册——run() 路径 start 先于首条消息，handle_message 直调路径
无 MCP 工具，见 NOTES）。
"""
from __future__ import annotations

import asyncio
import logging

from agent.mcp.client import McpClient
from agent.mcp.config import McpServerConfig
from agent.mcp.tool import McpToolWrapper
from agent.plugins.base import Plugin, PluginContext
from agent.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class McpPlugin(Plugin):

    def __init__(self, servers: tuple[McpServerConfig, ...],
                 registry: ToolRegistry) -> None:
        self._servers = servers
        self._registry = registry
        self._clients: dict[str, McpClient] = {}

    @property
    def name(self) -> str:
        return "mcp"

    @property
    def clients(self) -> dict[str, McpClient]:
        """已创建的 client（含启动失败者，供测试/诊断）。"""
        return dict(self._clients)

    async def start(self, ctx: PluginContext) -> None:
        for cfg in self._servers:
            client = McpClient(cfg.name, cfg.command, env=cfg.env,
                               timeout=cfg.timeout)
            self._clients[cfg.name] = client
            try:
                infos = await client.connect()
            except Exception as exc:
                logger.warning(
                    "[mcp] server %r 启动失败（不抛穿启动，保留惰性重连）: %s",
                    cfg.name, exc)
                continue
            self._register_wrappers(client, cfg, infos)
            logger.info("[mcp] server %r 已连接，注册工具: %s",
                        cfg.name, [i.name for i in infos])

    def _register_wrappers(self, client: McpClient, cfg: McpServerConfig,
                           infos) -> None:
        allowed = set(cfg.allowed_tools) if cfg.allowed_tools else None
        for info in infos:
            if allowed is not None and info.name not in allowed:
                logger.debug("[mcp] %r 工具 %r 不在 allowed_tools，跳过",
                             cfg.name, info.name)
                continue
            wrapper = McpToolWrapper(client, info)
            # ToolRegistry.register 同名覆盖——这里显式先查跳过（先到者
            # 胜），冲突记 warning
            if wrapper.name in self._registry._tools:
                logger.warning(
                    "[mcp] 工具 %r 与既有工具同名，跳过注册", wrapper.name)
                continue
            self._registry.register(wrapper)

    def terminate(self) -> None:
        clients, self._clients = self._clients, {}
        for client in clients.values():
            client.mark_stopping()
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None and loop.is_running():
                loop.create_task(client.disconnect())
            else:
                client.kill_sync()
