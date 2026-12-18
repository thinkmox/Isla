"""End-to-end regression tests for the four pipeline-level root fixes:

1. Mid-turn context budget decompression (tool fold + prefix shrink) keeps multi-step
   tool turns alive instead of aborting on step 1.
2. Wrap-up protocol keeps tools schema + passes tool_choice="none" when supported,
   and intercepts leaked DSML tool-call markup before history/delivery/settlement.
3. PersonaExplorationPlugin shares route through final_expression -> SessionStore
   (events + share_sources) -> ExpressionSettlementCoordinator -> live history.
4. QQBot streaming preview resets buffered intermediate tool-iteration text and
   enforces the append-only prefix invariant locally.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent.context_dehydration import DehydrationConfig, HistoryDehydrator
from agent.expression_delivery import ExpressionDeliveryLedger, STATUS_DELIVERED
from agent.expression_settlement import ExpressionSettlementCoordinator
from agent.loop import AgentLoop, _is_failed_generation
from agent.outbound import OutboundMessage, SCHEDULER_DIGEST
from agent.persona_store import PersonaStore
from agent.plugins.base import PluginContext
from agent.plugins.builtin.persona_exploration_plugin import PersonaExplorationPlugin
from agent.provider import ToolCall, has_protocol_tool_leak
from agent.session_store import SessionStore
from agent.tools.base import Tool
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus
from channels import qqbot as qqbot_module
from channels.qqbot import QQBotChannel


DSML_LEAK = (
    '<｜｜DSML｜｜ calls>\n'
    '<｜｜DSML｜｜ invoke name="mcp_qqmusic__hot_songs">\n'
    '<｜｜DSML｜｜ parameter name="top_n" string="false">10</｜｜DSML｜｜ parameter>\n'
    '</｜｜DSML｜｜ invoke>\n'
    '</｜｜DSML｜｜ calls>'
)


class _StepTool(Tool):
    name = "step"
    description = "test tool"
    parameters = {"type": "object", "properties": {}}

    def __init__(self, name: str, payload: str) -> None:
        self.name = name
        self.description = f"test tool {name}"
        self.parameters = {"type": "object", "properties": {}}
        self._payload = payload
        self.calls = 0

    async def execute(self, **kwargs) -> str:
        self.calls += 1
        return self._payload


class _ToolChoiceScriptProvider:
    supports_tool_choice = True
    streams_deltas = True

    def __init__(self, script) -> None:
        self._script = list(script)
        self.calls: list[dict] = []

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   on_delta=None, tool_choice=None, **kwargs):
        self.calls.append({
            "messages": [dict(m) for m in messages],
            "tools": list(tools),
            "system": system,
            "tool_choice": tool_choice,
            "had_on_delta": on_delta is not None,
        })
        action = self._script.pop(0)
        if callable(action):
            return await action(on_delta)
        if isinstance(action, str):
            if on_delta is not None and not has_protocol_tool_leak(action):
                await on_delta(action)
            return SimpleNamespace(tool_calls=None, content=action)
        return SimpleNamespace(tool_calls=action, content="")


def test_has_protocol_tool_leak_detection():
    assert has_protocol_tool_leak(DSML_LEAK) is True
    assert has_protocol_tool_leak('<｜DSML｜function_calls><｜DSML｜invoke name="x">') is True
    assert has_protocol_tool_leak("正常的中文回复，哪怕提到 DSML 这个词也没问题") is False
    assert _is_failed_generation(DSML_LEAK) is True


def test_midturn_prefix_shrink_recovers_multi_step_tool_turn():
    """起手前缀逼近上限时，第 1 步工具触发压力后应通过回合内裁剪前缀回收空间，
    让第 2 步工具正常执行，而不是一刀切拔掉工具中止任务。"""
    step1 = _StepTool("load_skill", "技能说明" * 60)
    step2 = _StepTool("hot_songs", "热歌榜单：1. 测试曲目")
    tools = ToolRegistry()
    tools.register(step1)
    tools.register(step2)

    provider = _ToolChoiceScriptProvider([
        [ToolCall("tc1", "load_skill", {})],
        [ToolCall("tc2", "hot_songs", {})],
        "今天的热歌榜第一名是测试曲目。",
    ])
    loop = AgentLoop(
        bus=MessageBus(), provider=provider, tools=tools,
        model="deepseek-flash", max_tokens=200, max_iterations=6,
        context_pressure_enabled=True,
        context_pressure_window_tokens=1100,
        context_pressure_ratio=0.8,  # pressure_threshold = 880
        context_dehydration_enabled=True,
        dehydration_config=DehydrationConfig(
            high_watermark_tokens=2000, low_target_tokens=800,
            hot_turns=4, hot_max_tokens=2000, single_msg_cap_tokens=2000,
        ),
    )
    # 预先塞入多轮较长历史，使起手接近 pressure_threshold
    session_key = "cli:default"
    loop._history[session_key] = [
        {"role": "user", "content": "旧话题一" * 45},
        {"role": "assistant", "content": "旧回复一" * 45},
        {"role": "user", "content": "旧话题二" * 45},
        {"role": "assistant", "content": "旧回复二" * 45},
    ]
    loop._seqs[session_key] = [1, 2, 3, 4]

    reply = asyncio.run(loop.handle_message(InboundMessage(
        channel="cli", sender="user", chat_id="default",
        content="请先 load_skill 再查 hot_songs",
    ))).text

    assert reply == "今天的热歌榜第一名是测试曲目。"
    assert step1.calls == 1
    assert step2.calls == 1
    assert len(provider.calls) == 3
    # 第 2 次调用仍保留正常工具且未被强制 tool_choice="none"
    assert provider.calls[1]["tool_choice"] is None
    assert {"load_skill", "hot_songs"} <= {t["function"]["name"] for t in provider.calls[1]["tools"]}
    # 持久历史未被回合内临时裁剪破坏（原 4 条旧消息仍在）
    assert loop._history[session_key][0]["content"] == "旧话题一" * 45


def test_wrapup_uses_tool_choice_none_and_intercepts_dsml_leak():
    """真正无法继续减压进入收尾轮时：
    1) 对 supports_tool_choice=True 的 provider 保留 tools schema 并传 tool_choice='none'；
    2) 若模型仍吐出 DSML 原始标记，拦截并重试纯文本收尾，绝不把 DSML 写入历史或返回用户。"""
    big_tool = _StepTool("search", "大段检索结果" * 180)
    tools = ToolRegistry()
    tools.register(big_tool)

    provider = _ToolChoiceScriptProvider([
        [ToolCall("tc1", "search", {})],
        DSML_LEAK,          # 收尾轮仍吐出 DSML
        "这是拦截重生成的干净中文回复。",
    ])
    loop = AgentLoop(
        bus=MessageBus(), provider=provider, tools=tools,
        model="deepseek-flash", max_tokens=100, max_iterations=5,
        context_pressure_enabled=True,
        context_pressure_window_tokens=600,
        context_pressure_ratio=0.5,  # threshold = 300，单次大工具结果即可突破
        context_dehydration_enabled=True,
        dehydration_config=DehydrationConfig(),
    )

    reply = asyncio.run(loop.handle_message(InboundMessage(
        channel="cli", sender="user", chat_id="default",
        content="帮我查一下资料",
    ))).text

    assert reply == "这是拦截重生成的干净中文回复。"
    assert len(provider.calls) == 3
    # 第 2 次（收尾轮）保留 tools 且显式 tool_choice="none"
    assert provider.calls[1]["tools"]
    assert provider.calls[1]["tool_choice"] == "none"
    # 第 3 次（DSML 修复重试轮）关闭 on_delta、保留 tools + tool_choice="none"
    assert provider.calls[2]["had_on_delta"] is False
    assert provider.calls[2]["tool_choice"] == "none"
    # 历史中不得残留 DSML 文本
    for msg in loop._history["cli:default"]:
        assert not has_protocol_tool_leak(msg.get("content"))


def test_persistent_dsml_leak_becomes_failed_generation_for_digest():
    """重试后仍泄漏 DSML 时，简报回合必须判定为生成失败（不发空/代码消息、不污染历史）。"""
    provider = _ToolChoiceScriptProvider([DSML_LEAK, DSML_LEAK])
    loop = AgentLoop(
        bus=MessageBus(), provider=provider, tools=ToolRegistry(),
        model="deepseek-flash",
    )
    out = asyncio.run(loop.handle_message(InboundMessage(
        channel="qqbot", sender="scheduler", chat_id="c2c:U1",
        content="【定时播报任务·每日简报】...",
        metadata={
            "programmatic": True,
            "source_kind": SCHEDULER_DIGEST,
            "expression_id": "digest:job1:batch1",
        },
    )))
    assert out.text == ""
    assert out.metadata is None


def test_persona_exploration_share_routes_through_final_expression_into_history(tmp_path):
    """PersonaExplorationPlugin 走 final_expression 统一链：
    发出后原子写入 isla.db (events + share_sources)，收到 delivered 回执后结算并
    注入 AgentLoop 实时会话历史，下一轮用户追问“什么意思”可立即看到该条分享。"""
    share_text = "刷到个测评：JEPA 跑 PointMaze 成功率 91%，但排序第一的动作跟随机差不多。"
    store = SessionStore(tmp_path / "isla.db")
    ledger = ExpressionDeliveryLedger(tmp_path / "expression_delivery.db")
    persona_store = PersonaStore(tmp_path / "persona.db")
    async def flow():
        bus = MessageBus()
        coordinator = ExpressionSettlementCoordinator(store, ledger, bus)
        provider = _ToolChoiceScriptProvider([
            # exploration scan + settle
            '{"pick": 0}',
            '{"topic": "JEPA PointMaze 评测", "note": "PointMaze 91% 靠重规划兜底", '
            '"pin_focus": true, "cooled_note_ids": [], "want_to_share": true, '
            f'"share_text": "{share_text}"}}',
            # 用户追问“什么意思”时的回答
            "我说的是刚刚发给你的那条 JEPA PointMaze 91% 评测。",
        ])
        loop = AgentLoop(
            bus=bus, provider=provider, tools=ToolRegistry(),
            model="deepseek-flash", session_store=store,
        )
        loop._expression_ledger = ledger
        loop.set_settlement_coordinator(coordinator)

        plugin = PersonaExplorationPlugin(
            persona_store,
            embedder=None,
            veda_provider=lambda: "你是 Isla。",
            feed_provider=lambda: [{
                "title": "ARC-Bench JEPA PointMaze",
                "summary": "JEPA PointMaze 91% success rate",
                "url": "https://arxiv.org/abs/2609.05461",
            }],
            share_targets=["qqbot:c2c:U1"],
            share_enabled=True,
            expression_ledger=ledger,
            use_final_expression=True,
        )
        loop.register_plugin(plugin)
        loop._ensure_plugins_initialized()

        delivered_msgs: list[OutboundMessage] = []

        async def fake_qqbot_outbound(msg: OutboundMessage):
            delivered_msgs.append(msg)
            expr_id = (msg.metadata or {}).get("expression_id")
            if expr_id:
                await bus.emit_delivery_receipt(expr_id, STATUS_DELIVERED)
            return True

        bus.subscribe_outbound("qqbot", fake_qqbot_outbound)

        loop_task = asyncio.create_task(loop.run())
        out_task = asyncio.create_task(bus.dispatch_outbound())
        try:
            res = await plugin.run_cycle(now=1_800_000_000.0)
            assert res == {"status": "done", "shared": True}
            # 等待 inbound -> _process_final_expression -> outbound -> delivered receipt 结算
            for _ in range(50):
                if delivered_msgs and store.load_share_events("qqbot", "c2c:U1"):
                    break
                await asyncio.sleep(0.02)
            assert len(delivered_msgs) == 1
            assert delivered_msgs[0].text == share_text

            # 校验 events 与 share_sources 已落库并结算
            events = store.load_share_events("qqbot", "c2c:U1")
            assert len(events) == 1
            assert events[0].text == share_text
            expr_id = (delivered_msgs[0].metadata or {}).get("expression_id")
            assert expr_id
            src = store.get_share_source(expr_id)
            assert src is not None
            assert src["source_kind"] == "exploration"
            assert "PointMaze" in src["title"]

            # 校验用户紧接着问“什么意思”时，模型上下文里紧邻的前一条就是刚才那条分享
            reply = await loop.handle_message(InboundMessage(
                channel="qqbot", sender="U1", chat_id="c2c:U1", content="什么意思",
            ))
            assert "PointMaze" in reply.text
            last_call_msgs = provider.calls[-1]["messages"]
            assert any(
                m.get("role") == "assistant" and share_text in str(m.get("content", ""))
                for m in last_call_msgs
            )
        finally:
            loop.stop()
            bus.stop()
            await asyncio.gather(loop_task, out_task, return_exceptions=True)

    asyncio.run(flow())


def test_qqbot_preview_resets_unflushed_tool_text_and_guards_prefix(monkeypatch):
    """1) 中间工具轮吐出短文本后发 kind='reset'，清空未刷出的 buffer，终帧与预览一致不撞 40111001；
    2) 开启 plain_text 时，Markdown 链接跨帧闭合导致前缀改写，本地拦截不发 guaranteed-400 帧。"""
    monkeypatch.setattr(qqbot_module, "_LIVE_STREAM_MIN_INTERVAL_S", 0.0)

    class StrictPrefixApi:
        def __init__(self) -> None:
            self.streams: list[dict] = []
            self.sent: list[dict] = []
            self.deletes: list[tuple] = []
            self._last = ""

        async def send_stream_message(self, openid, content, msg_seq, msg_id,
                                      index, is_final, stream_msg_id=None):
            if self._last and not content.startswith(self._last):
                raise AssertionError(f"40111001 prefix violation: {self._last!r} -> {content!r}")
            self._last = content
            self.streams.append({"content": content, "index": index, "is_final": is_final})
            return {"id": "S1"}

        async def send_c2c_message(self, openid, content, msg_seq, msg_id=None):
            self.sent.append({"content": content})
            return {"id": "M1"}

        async def delete_message(self, openid, message_id):
            self.deletes.append((openid, message_id))
            return {}

    async def run_reset_case():
        api = StrictPrefixApi()
        ch = QQBotChannel(bus=MessageBus(), api=api, stream_preview=True, plain_text=True)
        ch._reply_chat_id = "c2c:U1"
        ch._last_c2c_msg_id["U1"] = "MSG1"
        # 工具轮短文本（<120 未刷出）+ reset
        await ch._on_delta(SimpleNamespace(channel="qqbot", kind="content", text="我先查一下…"))
        await ch._on_delta(SimpleNamespace(channel="qqbot", kind="reset", text=""))
        # 最终回答
        final_text = "查到了：" + "A" * 130 + "，完毕。"
        await ch._on_delta(SimpleNamespace(channel="qqbot", kind="content", text="查到了：" + "A" * 130))
        await ch._send_now(OutboundMessage(channel="qqbot", text=final_text))
        assert len(api.streams) == 2
        assert api.streams[0]["content"] == "查到了：" + "A" * 130
        assert api.streams[1]["content"] == final_text
        assert api.streams[1]["is_final"] is True
        assert api.sent == []

    async def run_markdown_prefix_guard_case():
        api = StrictPrefixApi()
        ch = QQBotChannel(bus=MessageBus(), api=api, stream_preview=True, plain_text=True)
        ch._reply_chat_id = "c2c:U1"
        ch._last_c2c_msg_id["U1"] = "MSG1"
        # 首帧发包含未闭合链接前缀的文本（[论文] 尚未闭合为 论文（url））：
        # safe_stream_prefix 会扣留 [论文]，只刷出稳定前缀 "X"*125
        part1 = "X" * 125 + "[论文]"
        await ch._on_delta(SimpleNamespace(channel="qqbot", kind="content", text=part1))
        assert len(api.streams) == 1
        assert api.streams[0]["content"] == "X" * 125
        # 第二帧补全 (https://a.b)，markdown_to_plain 变为 "...论文（https://a.b）..."，
        # 仍严格以 "X"*125 为前缀，原位推进零回退、零 40111001
        part2 = "(https://a.b)" + "Y" * 125
        await ch._on_delta(SimpleNamespace(channel="qqbot", kind="content", text=part2))
        assert len(api.streams) == 2
        await ch._send_now(OutboundMessage(channel="qqbot", text=part1 + part2))
        assert api.streams[-1]["is_final"] is True
        assert "论文（https://a.b）" in api.streams[-1]["content"]
        assert api.sent == []

    async def run_forced_prefix_divergence_guard_case():
        api = StrictPrefixApi()
        ch = QQBotChannel(bus=MessageBus(), api=api, stream_preview=True, plain_text=False)
        ch._reply_chat_id = "c2c:U1"
        ch._last_c2c_msg_id["U1"] = "MSG1"
        await ch._on_delta(SimpleNamespace(channel="qqbot", kind="content", text="A" * 130))
        assert len(api.streams) == 1
        # 终帧正文被外部改写（不再以已发前缀开头）时，本地守卫拦截不撞 40111001，回退普通发送
        await ch._send_now(OutboundMessage(channel="qqbot", text="完全改写的终帧"))
        assert len(api.streams) == 1
        assert len(api.sent) == 1
        assert api.sent[0]["content"] == "完全改写的终帧"

    asyncio.run(run_reset_case())
    asyncio.run(run_markdown_prefix_guard_case())
    asyncio.run(run_forced_prefix_divergence_guard_case())
