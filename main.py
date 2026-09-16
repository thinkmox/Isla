"""
入口：读取 config.json，启动 AgentLoop + CLI channel
"""
import asyncio
import logging
import sys
from pathlib import Path

from bus.queue import MessageBus
from agent.config import Config
from agent.loop import AgentLoop
from agent.persona import ensure_veda, read_veda, reset_veda
from agent.prompting import (
    PromptAssembler,
    PromptBlock,
    behavior_rules_block,
    session_context_block,
)
from agent.provider import LLMProvider
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from agent.tools.shell import ShellTool
from agent.tools.web_fetch import WebFetchTool
from channels.cli import CLIChannel

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


WORKSPACE = Path(__file__).resolve().parent


def run_veda_reset() -> None:
    """veda-reset：备份当前人格并原子恢复 prompts/VEDA.md 默认内容。"""
    result = reset_veda(WORKSPACE)
    if not result.changed:
        print(f"Veda 已是默认内容: {result.path}")
        print(f"sha256={result.default_sha256}")
        return
    print(f"Veda 已重建: {result.path}")
    if result.backup_path is not None:
        print(f"原内容备份于: {result.backup_path}")
    print(f"previous sha256={result.previous_sha256}")
    print(f"default  sha256={result.default_sha256}")


def build_agent(config_path: str = "config.json") -> tuple[AgentLoop, MessageBus]:
    config = Config.load(config_path)

    bus = MessageBus()

    tools = ToolRegistry()
    tools.register(ShellTool())
    tools.register(WebFetchTool())

    provider = LLMProvider(
        api_key=config.api_key,
        base_url=config.base_url,
    )

    # VEDA 人格：live 文件缺失时从模板初始化，损坏时抛 VedaLoadError（显式恢复入口 veda-reset）。
    # 每轮渲染时读取 live 文件，改动人格即时生效。
    ensure_veda(WORKSPACE)
    read_veda(WORKSPACE)

    # system prompt 组装块：按 priority 升序拼接
    prompts = PromptAssembler()
    prompts.add(PromptBlock(
        "veda", 10, lambda ctx: read_veda(WORKSPACE),
    ))                                                       # priority 10：人格（最高）
    prompts.add(behavior_rules_block(config.system_prompt))  # priority 100：行为规范
    prompts.add(session_context_block())                     # priority 200：渠道与时间

    loop = AgentLoop(
        bus=bus,
        provider=provider,
        tools=tools,
        model=config.model,
        max_iterations=config.max_iterations,
        max_tokens=config.max_tokens,
        prompts=prompts,
    )

    # 装配会话事件存储（append-only，路径可由 config.db_path 覆盖）
    store = SessionStore(config.db_path)
    loop.session_store = store

    return loop, bus


async def main(config_path: str = "config.json") -> None:
    agent_loop, bus = build_agent(config_path)
    cli = CLIChannel(bus)

    await asyncio.gather(
        agent_loop.run(),
        cli.run(),
        bus.dispatch_outbound(),
    )


if __name__ == "__main__":
    args = sys.argv[1:]

    # 恢复命令在加载任何运行时依赖前分发
    if args and args[0] == "veda-reset":
        run_veda_reset()
        sys.exit(0)

    path = args[0] if args else "config.json"
    if not Path(path).exists():
        print(f"找不到配置文件 {path!r}，请先复制 config.example.json 为 config.json 并填写 API Key。")
        sys.exit(1)
    asyncio.run(main(path))
