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
from agent.prompting import PromptAssembler, behavior_rules_block, session_context_block, veda_slot_block
from agent.provider import LLMProvider
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from agent.tools.shell import ShellTool
from agent.tools.web_fetch import WebFetchTool
from channels.cli import CLIChannel

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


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

    # system prompt 组装块：按 priority 升序拼接（veda 空位在 s1-veda 接入内容）
    prompts = PromptAssembler()
    prompts.add(veda_slot_block())                          # priority 10：人格（最高）
    prompts.add(behavior_rules_block(config.system_prompt)) # priority 100：行为规范
    prompts.add(session_context_block())                    # priority 200：渠道与时间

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
    path = sys.argv[1] if len(sys.argv) > 1 else "config.json"
    if not Path(path).exists():
        print(f"找不到配置文件 {path!r}，请先复制 config.example.json 为 config.json 并填写 API Key。")
        sys.exit(1)
    asyncio.run(main(path))
