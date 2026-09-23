"""config.mcp 小节构造（night23-mcp-client）。

缺省整节缺失时不装配（零回归）；未知键显式拒绝（strict，对齐
memory/skills 小节先例）。安全姿态：config 里 owner 显式声明的命令
即信任边界，allowed_tools 可再收窄工具面。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class McpServerConfig:
    name: str
    command: tuple[str, ...]
    env: dict[str, str] = field(default_factory=dict)
    timeout: float = 30.0          # 单次 tools/call 超时（秒）
    allowed_tools: tuple[str, ...] = ()  # 空=全部放行


@dataclass(frozen=True)
class McpConfig:
    servers: tuple[McpServerConfig, ...] = ()


def mcp_config_from_dict(data: dict | None) -> McpConfig:
    """用 config.json 的 mcp dict 构造并校验 McpConfig（strict）。"""
    data = dict(data or {})
    unknown = sorted(set(data) - {"servers"})
    if unknown:
        raise ValueError(f"mcp 配置含未知字段: {unknown}")
    raw_servers = data.get("servers", [])
    if not isinstance(raw_servers, list):
        raise ValueError(
            f"mcp.servers 期望 list，实际 {type(raw_servers).__name__}")
    servers: list[McpServerConfig] = []
    for i, raw in enumerate(raw_servers):
        if not isinstance(raw, dict):
            raise ValueError(
                f"mcp.servers[{i}] 期望 dict，实际 {type(raw).__name__}")
        servers.append(_server_from_dict(raw, i))
    return McpConfig(servers=tuple(servers))


def _server_from_dict(raw: dict, index: int) -> McpServerConfig:
    prefix = f"mcp.servers[{index}]"
    unknown = sorted(set(raw) - {"name", "command", "env", "timeout",
                                 "allowed_tools"})
    if unknown:
        raise ValueError(f"{prefix} 含未知字段: {unknown}")

    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{prefix}.name 必填且为非空 str")
    command = raw.get("command")
    if (not isinstance(command, list) or not command
            or not all(isinstance(c, str) and c for c in command)):
        raise ValueError(f"{prefix}.command 必填且为非空 list[str]")

    env_raw = raw.get("env", {})
    if not isinstance(env_raw, dict):
        raise ValueError(f"{prefix}.env 期望 dict，实际 {type(env_raw).__name__}")
    env = {}
    for k, v in env_raw.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError(f"{prefix}.env 期望 dict[str, str]")
        env[k] = v

    timeout = raw.get("timeout", 30.0)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) \
            or timeout <= 0:
        raise ValueError(f"{prefix}.timeout 期望正数，实际 {timeout!r}")

    allowed_raw = raw.get("allowed_tools", [])
    if not isinstance(allowed_raw, list) or \
            not all(isinstance(t, str) and t for t in allowed_raw):
        raise ValueError(f"{prefix}.allowed_tools 期望非空 list[str]")

    return McpServerConfig(
        name=name.strip(),
        command=tuple(command),
        env=env,
        timeout=float(timeout),
        allowed_tools=tuple(allowed_raw),
    )
