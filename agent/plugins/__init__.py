"""agent.plugins：系统功能插件层（night12 立项）。

契约见 base.Plugin（冻结锚点 NOTES/plugin-assumptions.md）；分发与
外部目录加载见 loader.PluginRegistry；内置四件在 builtin/ 子包。
"""
from agent.plugins.base import Plugin, PluginContext, ToolCallContext, TurnHandle
from agent.plugins.loader import PluginRegistry

__all__ = ["Plugin", "PluginContext", "ToolCallContext", "TurnHandle", "PluginRegistry"]
