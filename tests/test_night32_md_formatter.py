"""night32-md-formatter：结构化纯文本排版器 + qq 渠道接入 + 渲染探针。

排版内核迁驻 channels/qq_text_format（qqbot_utils 薄壳 re-export，
import 面零破坏）；无 Markdown 构造逐字符恒等不变；qq（NapCat）出
站接同一排版（qq_plain_text 默认 true）。全部离线（RecordingClient
/ 探针 transport 注入）。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from bus.queue import MessageBus
from channels.qq import QQChannel
from agent.outbound import OutboundMessage
from channels.qq_text_format import markdown_to_plain
from channels.qqbot_utils import markdown_to_plain as reexported
from tools.md_render_probe import (
    MASTER_MD,
    QQBotApi,
    build_samples,
    run_probe,
)


# ── 排版快照 ───────────────────────────────────────────────────────


def test_reexport_shell_is_same_function():
    """qqbot_utils 薄壳 re-export：import 面零破坏（同一函数对象）。"""
    assert reexported is markdown_to_plain


def test_heading_bracketed_with_blank_line_inline_stripped():
    assert markdown_to_plain("# 标题") == "【标题】"
    assert markdown_to_plain("## 带 **粗体** 的标题") == "【带 粗体 的标题】"
    # 标题后已有空行不重复（标题行 + 空行 + 正文 → 恰一空行）
    assert markdown_to_plain("# t\n\n正文") == "【t】\n\n正文"


def test_nested_bullets_two_space_indent():
    text = "- 顶\n  - 子\n    - 孙"
    assert markdown_to_plain(text) == "• 顶\n  • 子\n    • 孙"


def test_table_becomes_key_value_vertical():
    text = "| 方法 | 效果 |\n|---|---|\n| RLHF | 中等 |\n| RLAIF | 更好 |"
    assert markdown_to_plain(text) == (
        "方法：RLHF\n效果：中等\n方法：RLAIF\n效果：更好")


def test_table_without_separator_falls_back_to_joined_rows():
    text = "| a | b |\n| 1 | 2 |"
    assert markdown_to_plain(text) == "a  b\n1  2"


def test_quote_becomes_corner_brackets():
    assert markdown_to_plain("> 一句") == "「一句」"
    assert markdown_to_plain(">> 嵌套") == "「嵌套」"


def test_hr_becomes_three_em_dashes():
    assert markdown_to_plain("上\n\n---\n\n下") == "上\n\n———\n\n下"


def test_code_fence_preserved_with_indent():
    text = "看：\n```python\ndef f():\n    return '**原样**'\n```\n完"
    assert markdown_to_plain(text) == "看：\ndef f():\n    return '**原样**'\n完"


def test_no_markdown_identity_preserved():
    """无 Markdown 构造文本逐字符恒等（night30 既有钉不变）。"""
    for text in (
        "你好",
        "今天聊到强化学习的奖励错设问题",
        "第一行\n第二行\n第三行",
        "普通文本 with English, 3 * 4 算式, shell_safety_dir",
        "已有【书名号】与「引号」的文本",
        "a\n\nb\n\nc",
    ):
        assert markdown_to_plain(text) == text
    assert markdown_to_plain("") == ""


def test_master_sample_structured_snapshot():
    """主样张（探针①③同源）结构化输出快照——标题/列表/引用/表格竖
    排/代码逐段排版。"""
    assert markdown_to_plain(MASTER_MD) == (
        "【今日分享：强化学习的奖励错设】\n"
        "\n"
        "今天读到一篇讲 reward hacking 的文章，核心观点：\n"
        "\n"
        "• 模型会找 奖励函数 的漏洞\n"
        "• 参考 这篇论文（https://example.com/rm）\n"
        "• 结论：奖励即目标 奖励只是代理\n"
        "\n"
        "「摘要：代理目标偏移是对齐的核心难题。」\n"
        "\n"
        "方法：RLHF\n"
        "效果：中等\n"
        "方法：RLAIF\n"
        "效果：更好\n"
        "\n"
        "reward = compute_reward(trajectory)\n"
        "\n"
        "以上就是今天的分享——有问题随时问！"
    )


def test_stray_markers_still_stripped():
    """游离不配对标记剥除保留（night30 止血语义不动）。"""
    assert markdown_to_plain("**没配对") == "没配对"
    assert markdown_to_plain("~~没配对") == "没配对"
    assert markdown_to_plain("游离`反引号") == "游离反引号"


# ── qq（NapCat）渠道接入 ───────────────────────────────────────────


class RecordingClient:
    def __init__(self) -> None:
        self.private_sent: list[tuple] = []
        self.group_sent: list[tuple] = []

    async def send_private_msg(self, user_id, message):
        self.private_sent.append((user_id, message))

    async def send_group_msg(self, group_id, message):
        self.group_sent.append((group_id, message))


def _out(text: str) -> OutboundMessage:
    return OutboundMessage(channel="qq", text=text)


def test_qq_channel_outbound_formatted_by_default():
    async def flow():
        client = RecordingClient()
        channel = QQChannel(bus=MessageBus(), client=client, bot_uin="1")
        channel._reply_chat_id = "42"
        await channel._on_response(_out("# 标题\n\n- 项目一\n- 项目二"))
        return client

    client = asyncio.run(flow())
    assert client.private_sent == [(
        42, "【标题】\n\n• 项目一\n• 项目二",
    )]


def test_qq_channel_plain_text_off_sends_raw():
    async def flow():
        client = RecordingClient()
        channel = QQChannel(
            bus=MessageBus(), client=client, bot_uin="1", plain_text=False)
        channel._reply_chat_id = "42"
        await channel._on_response(_out("**原样** 直发"))
        return client

    client = asyncio.run(flow())
    assert client.private_sent == [(42, "**原样** 直发")]


# ── 渲染探针（offline，transport 注入）─────────────────────────────


class FakeTransport:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    async def __call__(self, method, url, body, auth):
        if "getAppAccessToken" in url:
            return 200, {"access_token": "tok", "expires_in": 7200}
        self.calls.append((method, url, body))
        return 200, {}


def test_probe_sends_six_samples_and_logs_manifest(tmp_path):
    log_path = tmp_path / "probe.jsonl"

    async def flow():
        transport = FakeTransport()
        api = QQBotApi(app_id="a", client_secret="s", transport=transport)
        results = await run_probe(api, "OPENID-X", log_path, interval_s=0)
        return results, transport

    results, transport = asyncio.run(flow())
    assert len(results) == 6
    assert all(r["ok"] for r in results)
    # 六次发送全部 msg_type=2 markdown 直发到目标 openid
    assert len(transport.calls) == 6
    for _method, url, body in transport.calls:
        assert url.endswith("/v2/users/OPENID-X/messages")
        assert body["msg_type"] == 2
        assert "markdown" in body
    # 样张③ = 排版内核现算输出（与运行时同源）
    labels = [r["label"] for r in results]
    assert labels == [s[0] for s in build_samples()]
    assert results[2]["content"] == markdown_to_plain(MASTER_MD)
    # jsonl：首行 manifest + 六条留痕（含完整 content 供对账）
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 7
    manifest = json.loads(lines[0])
    assert manifest["type"] == "manifest"
    assert manifest["target"] == "OPENID-X"
    assert len(manifest["samples"]) == 6
    rows = [json.loads(x) for x in lines[1:]]
    assert [r["no"] for r in rows] == [1, 2, 3, 4, 5, 6]
    assert rows[0]["content"] == MASTER_MD


def test_probe_api_error_recorded_not_raised(tmp_path):
    class FailTransport:
        async def __call__(self, method, url, body, auth):
            if "getAppAccessToken" in url:
                return 200, {"access_token": "t", "expires_in": 7200}
            return 400, {"message": "forbidden"}

    log_path = tmp_path / "probe.jsonl"

    async def flow():
        api = QQBotApi(app_id="a", client_secret="s",
                       transport=FailTransport())
        return await run_probe(api, "OPENID", log_path, interval_s=0)

    results = asyncio.run(flow())
    assert len(results) == 6
    assert all(not r["ok"] for r in results)
    assert all("error" in r for r in results)


# ── config 键 ──────────────────────────────────────────────────────


def test_config_qq_plain_text_defaults_and_validation():
    from agent.config import Config, _validate

    cfg = Config.load("config.example.json")
    assert cfg.qq_plain_text is True  # 默认开（排版器即默认生效）
    _validate({"provider": "qwen", "model": "m", "qq_plain_text": False})
    import pytest
    with pytest.raises(ValueError) as ei:
        _validate({"provider": "qwen", "model": "m", "qq_plain_text": "yes"})
    assert "config.qq_plain_text" in str(ei.value)
