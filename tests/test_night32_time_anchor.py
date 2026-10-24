"""night32-time-anchor：历史时间锚（跨日日期锚 + 间隔标记）。

锚判定在 user 消息进史前完成，标记写进 content 字符串本体（compaction
摘要输入与 memory commit 的 user_text 自动继承）；基准 = 本会话上一
次 user append wall-clock，内存无基准时从 events created_at 恢复
（load_history 读路径顺手带回）。开关关逐字节同旧。全部离线
（CapturingProvider + tmp 事件库，时间基准直接操纵 _last_user_append）。
"""
from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from agent.config import Config, _validate
from agent.loop import AgentLoop
from agent.prompting import session_context_block
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus


class CapturingProvider:
    """恒返回「收到」；记录每轮收到的 messages。"""

    streams_deltas = False

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls.append([dict(m) for m in messages])
        return SimpleNamespace(tool_calls=None, content="收到")


def _make_loop(store=None, **kwargs) -> tuple[AgentLoop, CapturingProvider]:
    bus = MessageBus()
    provider = CapturingProvider()
    loop = AgentLoop(
        bus=bus, provider=provider, tools=ToolRegistry(),
        session_store=store, **kwargs)
    return loop, provider


def _user_msg(content: str, **kw) -> InboundMessage:
    return InboundMessage(
        channel="cli", sender="u", chat_id="c", content=content, **kw)


def _send(loop: AgentLoop, msg: InboundMessage):
    async def flow():
        reply = await loop.handle_message(msg)
        loop.bus.stop()
        return reply
    return asyncio.run(flow())


def _last_user_texts(store: SessionStore, channel: str = "cli"):
    return [e.text for e in store.load_history(channel) if e.role == "user"]


# ── 锚判定纯逻辑（_time_anchor_prefix）────────────────────────────


def test_no_baseline_no_marker():
    loop, _ = _make_loop()
    assert loop._time_anchor_prefix("cli:c", "cli", now=time.time()) == ""


def test_gap_threshold_boundary():
    loop, _ = _make_loop(history_gap_marker_minutes=30)
    key = "cli:c"
    now = _midday()  # 正午基准：now-Δ 与 now 恒同日（跨午夜跑不翻转锚）
    loop._last_user_append[key] = now - 30 * 60  # 恰好等于阈值 → ≥ 触发
    assert loop._time_anchor_prefix(key, "cli", now=now) == \
        "[距上条消息 30 分]\n"
    loop._last_user_append[key] = now - (30 * 60 - 1)  # 差 1 秒 → 不触发
    assert loop._time_anchor_prefix(key, "cli", now=now) == ""


def _midday() -> float:
    """今天本地正午的 epoch（NOTES 挂账修复：真实时钟跨午夜前后跑，
    now-Δ 与 now 落在不同日期导致期望锚翻转——基准取正午保证同日）。"""
    return datetime.now().replace(hour=12, minute=0, second=0,
                                  microsecond=0).timestamp()


def _freeze_noon(monkeypatch) -> float:
    """全循环路径的时钟冻结：agent.loop 的 time.time 冻到当日正午。

    handle_message 路径无法注入 now（loop 内部 time.time() 取时），
    冻钟后 now 与基准 noon-Δ 恒同日——跨午夜跑套件不再把间隔标记
    翻转成日期锚（2026-10-25 00:0x 实测 4 例红）。monkeypatch 结束
    自动还原，不影响其他用例。"""
    noon = _midday()
    monkeypatch.setattr("agent.loop.time.time", lambda: noon)
    return noon


def test_gap_format_hours_and_minutes():
    loop, _ = _make_loop()
    key = "cli:c"
    now = _midday()
    loop._last_user_append[key] = now - (5 * 3600 + 19 * 60)
    assert loop._time_anchor_prefix(key, "cli", now=now) == \
        "[距上条消息 5 小时 19 分]\n"
    loop._last_user_append[key] = now - 45 * 60
    assert loop._time_anchor_prefix(key, "cli", now=now) == \
        "[距上条消息 45 分]\n"


def test_cross_day_anchor_overrides_gap():
    loop, _ = _make_loop()
    key = "cli:c"
    now = datetime(2026, 10, 12, 15, 0, 0)
    baseline = now - timedelta(days=3)  # 跨日 + 巨大间隔 → 只注日期锚
    loop._last_user_append[key] = baseline.timestamp()
    prefix = loop._time_anchor_prefix(key, "cli", now=now.timestamp())
    assert prefix == "[今天 2026-10-12]\n"


def test_gap_disabled_keeps_date_anchor_only():
    loop, _ = _make_loop(history_gap_marker_minutes=0)
    key = "cli:c"
    now = _midday()
    loop._last_user_append[key] = now - 5 * 3600  # 同日大间隔 → 无标记
    assert loop._time_anchor_prefix(key, "cli", now=now) == ""
    now_dt = datetime.fromtimestamp(now)
    yesterday = datetime.fromtimestamp(now) - timedelta(days=1)
    loop._last_user_append[key] = yesterday.timestamp()
    assert loop._time_anchor_prefix(key, "cli", now=now) == \
        f"[今天 {now_dt:%Y-%m-%d}]\n"


# ── 进史/落库集成面 ────────────────────────────────────────────────


def test_first_message_ever_has_no_marker():
    store = SessionStore(":memory:")
    loop, provider = _make_loop(store)
    _send(loop, _user_msg("你好"))
    user_contents = [m["content"] for m in provider.calls[0]
                     if m["role"] == "user"]
    assert user_contents[-1] == "你好"
    assert _last_user_texts(store)[-1] == "你好"


def test_gap_marker_enters_history_and_store(monkeypatch):
    noon = _freeze_noon(monkeypatch)
    store = SessionStore(":memory:")
    loop, provider = _make_loop(store)
    _send(loop, _user_msg("第一条"))
    # 人为把基准拨回 2 小时前（真实场景：距上条消息 2 小时）
    loop._last_user_append["cli:c"] = noon - 2 * 3600
    _send(loop, _user_msg("在吗"))
    user_contents = [m["content"] for m in provider.calls[-1]
                     if m["role"] == "user"]
    assert user_contents[-1].startswith("[距上条消息 2 小时 0 分]\n在吗")
    # 落库带标记（重启回放持久）
    assert _last_user_texts(store)[-1].startswith("[距上条消息 2 小时 0 分]\n在吗")


def test_cross_day_anchor_in_real_flow():
    store = SessionStore(":memory:")
    loop, provider = _make_loop(store)
    _send(loop, _user_msg("昨晚的事"))
    today = f"{datetime.now():%Y-%m-%d}"
    loop._last_user_append["cli:c"] = (
        datetime.now() - timedelta(days=1)).timestamp()
    _send(loop, _user_msg("早上好"))
    user_contents = [m["content"] for m in provider.calls[-1]
                     if m["role"] == "user"]
    assert user_contents[-1] == f"[今天 {today}]\n早上好"


def test_programmatic_injection_gets_anchor(monkeypatch):
    """wake 补分享连发（5 分钟间隔 <30min）不触发，跨夜恢复触发。"""
    noon = _freeze_noon(monkeypatch)
    store = SessionStore(":memory:")
    loop, provider = _make_loop(store)
    _send(loop, _user_msg("夜 02:31 分享一", metadata={"programmatic": True}))
    # 5 分钟后的连发：间隔 <30min → 无标记
    loop._last_user_append["cli:c"] = noon - 5 * 60
    _send(loop, _user_msg("夜 02:36 分享二", metadata={"programmatic": True}))
    user_contents = [m["content"] for m in provider.calls[-1]
                     if m["role"] == "user"]
    assert user_contents[-1] == "夜 02:36 分享二"
    # 跨夜恢复：基准拨回昨晚 → 日期锚
    loop._last_user_append["cli:c"] = noon - 24 * 3600
    _send(loop, _user_msg("早 08:01 分享", metadata={"programmatic": True}))
    user_contents = [m["content"] for m in provider.calls[-1]
                     if m["role"] == "user"]
    assert user_contents[-1].startswith(f"[今天 {datetime.now():%Y-%m-%d}]\n")


def test_restart_baseline_recovered_from_store(tmp_path, monkeypatch):
    """重启回放基准恢复：内存无基准时从 events created_at 恢复。"""
    noon = _freeze_noon(monkeypatch)

    async def flow():
        store = SessionStore(tmp_path / "isla.db")
        loop1, _ = _make_loop(store)
        await loop1.handle_message(_user_msg("两小时前的话"))
        loop1.bus.stop()
        # 把该事件 created_at 改成 2 小时前（模拟两小时前落库）
        old_iso = datetime.fromtimestamp(noon - 2 * 3600).isoformat(
            timespec="milliseconds")
        store._conn.execute(
            "UPDATE events SET created_at = ? WHERE role = 'user'",
            (old_iso,))
        store._conn.commit()
        # 「重启」：全新 loop 实例（空内存基准），同一事件库
        loop2, provider = _make_loop(store)
        await loop2.handle_message(_user_msg("重启后的新消息"))
        loop2.bus.stop()
        return provider

    provider = asyncio.run(flow())
    user_contents = [m["content"] for m in provider.calls[-1]
                     if m["role"] == "user"]
    assert user_contents[-1] == "[距上条消息 2 小时 0 分]\n重启后的新消息"


def test_restart_recovers_date_anchor_across_days(tmp_path):
    async def flow():
        store = SessionStore(tmp_path / "isla.db")
        loop1, _ = _make_loop(store)
        await loop1.handle_message(_user_msg("昨晚最后一条"))
        loop1.bus.stop()
        old_iso = (datetime.now() - timedelta(days=1)).isoformat(
            timespec="milliseconds")
        store._conn.execute(
            "UPDATE events SET created_at = ? WHERE role = 'user'",
            (old_iso,))
        store._conn.commit()
        loop2, provider = _make_loop(store)
        await loop2.handle_message(_user_msg("今天第一条"))
        loop2.bus.stop()
        return provider

    provider = asyncio.run(flow())
    user_contents = [m["content"] for m in provider.calls[-1]
                     if m["role"] == "user"]
    assert user_contents[-1].startswith(
        f"[今天 {datetime.now():%Y-%m-%d}]\n")


def test_corrupt_created_at_fails_open_without_marker(tmp_path):
    async def flow():
        store = SessionStore(tmp_path / "isla.db")
        loop1, _ = _make_loop(store)
        await loop1.handle_message(_user_msg("基准损坏"))
        loop1.bus.stop()
        store._conn.execute("UPDATE events SET created_at = 'not-a-date'")
        store._conn.commit()
        loop2, provider = _make_loop(store)
        await loop2.handle_message(_user_msg("损坏后的新消息"))  # 不抛即 fail-open
        loop2.bus.stop()
        return provider

    provider = asyncio.run(flow())
    user_contents = [m["content"] for m in provider.calls[-1]
                     if m["role"] == "user"]
    assert user_contents[-1] == "损坏后的新消息"


def test_disabled_flag_byte_identical():
    """开关关：距上条 2 小时也不加任何标记，逐字节同旧。"""
    store = SessionStore(":memory:")
    loop, provider = _make_loop(
        store, history_time_markers_enabled=False)
    _send(loop, _user_msg("第一条"))
    loop._last_user_append["cli:c"] = time.time() - 2 * 3600
    _send(loop, _user_msg("第二条"))
    user_contents = [m["content"] for m in provider.calls[-1]
                     if m["role"] == "user"]
    assert user_contents[-1] == "第二条"
    assert _last_user_texts(store)[-1] == "第二条"


def test_multimodal_list_content_keeps_marker_in_text_part(tmp_path, monkeypatch):
    """多模态 content=list 不破坏：标记落在 text part，结构照旧。"""
    import mimetypes
    noon = _freeze_noon(monkeypatch)
    image = tmp_path / "pic.png"
    image.write_bytes(b"\x89PNG fake")
    mime, _ = mimetypes.guess_type(str(image))
    assert mime and mime.startswith("image/")
    store = SessionStore(":memory:")
    loop, provider = _make_loop(store, vision_enabled=True)
    _send(loop, _user_msg("第一条"))
    loop._last_user_append["cli:c"] = noon - 2 * 3600
    _send(loop, _user_msg("看这张图", media=[str(image)]))
    content = [m["content"] for m in provider.calls[-1]
               if m["role"] == "user"][-1]
    assert isinstance(content, list)
    text_parts = [p["text"] for p in content if p.get("type") == "text"]
    assert any(t.startswith("[距上条消息 2 小时 0 分]\n看这张图")
               for t in text_parts)
    # 落库仍是纯文本（标记随正文）
    assert _last_user_texts(store)[-1].startswith(
        "[距上条消息 2 小时 0 分]\n看这张图")


def test_empty_content_media_message_no_marker_placeholder_kept(tmp_path):
    """纯图空正文：不加锚、不破「[图片]」占位落库契约。"""
    import mimetypes
    image = tmp_path / "pic.png"
    image.write_bytes(b"\x89PNG fake")
    mime, _ = mimetypes.guess_type(str(image))
    assert mime and mime.startswith("image/")
    store = SessionStore(":memory:")
    loop, _ = _make_loop(store, vision_enabled=True)
    _send(loop, _user_msg("铺垫"))
    loop._last_user_append["cli:c"] = time.time() - 2 * 3600
    _send(loop, _user_msg("", media=[str(image)]))
    assert _last_user_texts(store)[-1] == "[图片]"


# ── 时间纪律行（prompting）─────────────────────────────────────────


def test_session_context_time_discipline_line():
    block = session_context_block()
    text = block.render_block({"channel": "cli"})
    assert "- 当前时间：" in text
    assert "时间判断纪律" in text
    assert "[今天]/[距上条消息]" in text
    assert "不得从对话内容或记忆推断" in text


# ── config 两键 ────────────────────────────────────────────────────


def test_config_defaults_and_example_sync():
    cfg = Config.load("config.example.json")
    assert cfg.history_time_markers_enabled is True
    assert cfg.history_gap_marker_minutes == 30


def test_config_gap_marker_zero_allowed_negative_rejected():
    _validate({"provider": "qwen", "model": "m",
               "history_gap_marker_minutes": 0})  # 0 = 禁用间隔标记，合法
    with pytest.raises(ValueError) as ei:
        _validate({"provider": "qwen", "model": "m",
                   "history_gap_marker_minutes": -1})
    assert "config.history_gap_marker_minutes" in str(ei.value)
    with pytest.raises(ValueError) as ei:
        _validate({"provider": "qwen", "model": "m",
                   "history_gap_marker_minutes": "30"})
    assert "config.history_gap_marker_minutes" in str(ei.value)
    with pytest.raises(ValueError) as ei:
        _validate({"provider": "qwen", "model": "m",
                   "history_gap_marker_minutes": True})  # bool 不是合法 int
    assert "config.history_gap_marker_minutes" in str(ei.value)


def test_config_markers_enabled_bool_validated():
    with pytest.raises(ValueError) as ei:
        _validate({"provider": "qwen", "model": "m",
                   "history_time_markers_enabled": "yes"})
    assert "config.history_time_markers_enabled" in str(ei.value)
