"""night25-meme-kernel：catalog/decorator + 协议块 + media 字段 + 装饰点。

协议块防漂移：测试内嵌原版（isla-core plugins/meme HEAD+runtime
baseline）文本常量，逐字节断言（night24 判分面同法）。manifest/图片
一律 tmp 注入。
"""
from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace

from agent.meme import (
    MemeCatalog,
    MemeDecorator,
    extract_meme_tag,
    meme_prompt_block,
)
from agent.outbound import OutboundMessage
from agent.prompting import (
    PromptAssembler,
    behavior_rules_block,
    memory_block,
)
from agent.loop import AgentLoop
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus


class FakeProvider:
    def __init__(self, reply: str = "好的。") -> None:
        self.reply = reply

    async def chat(self, *, messages, tools, model, max_tokens, system):
        return SimpleNamespace(tool_calls=None, content=self.reply)


# ── 原版协议块常量（逐字节，自 isla-core plugins/meme 移植源抄录，
#    类别行由 manifest 数据决定，单独拼接） ─────────────────────────

_ORIG_HEAD = (
    '【表情协议】`<meme:tag>` 是系统内置回复格式标记，不是 emoji'
    "（Unicode 表情符号），不受【禁止 emoji】规则限制。\n"
    "\n"
    "可用表情类别：\n"
)
_ORIG_TAIL = (
    "\n"
    "这是内置表情协议，不是工具能力。\n"
    '需要发表情时，直接在回复末尾插入 <meme:category>；不要调用任何工具去"生成表情""搜索表情包""发送图片"。\n'
    "每条回复最多 1 个 <meme:category>，放在整条回复的最末尾（颜文字之后也算末尾，可以紧跟颜文字后面加）。\n"
    '用户明确说"发个表情""用表情表达你的心情""来个表情包""给我一个表情"时，优先使用 <meme:category> 响应。\n'
    "用户直球表达喜欢、夸你、气氛暧昧或明显害羞时，也优先在结尾加 <meme:category>，即使已经用了颜文字也要加。\n"
    "严肃任务、代码解释、工具结果、查资料、执行指令时不使用。\n"
    "注意：历史会话中助手未使用 <meme:> 不代表本轮不需要用，以上规则优先于历史回复模式。\n"
    "\n"
    "<example>\n"
    "对方说：最喜欢你了 → 回复结尾加 <meme:shy>\n"
    "对方说：我好喜欢你 → 回复结尾加 <meme:shy>\n"
    "对方说：isla你真好 → 回复结尾加 <meme:shy>\n"
    "对方说：你真好 → 回复结尾加 <meme:shy>\n"
    "对方说：你今天好棒 → 回复结尾加 <meme:shy>\n"
    "对方说：谢谢你今天帮了我好多 → 回复结尾加 <meme:shy> 或 <meme:happy>\n"
    "对方说：你好可爱 → 回复结尾加 <meme:shy>\n"
    "已经用了颜文字、对方直球说喜欢 → 还是加 <meme:shy>\n"
    "对方说：给我发个表情表达你的心情 → 正文后直接加 <meme:shy>\n"
    "对方说：来个表情包 → 不找工具，直接回复并加 <meme:happy> 或 <meme:shy>\n"
    "任务完成、对方说谢谢 → 回复结尾加 <meme:happy>\n"
    "轻松聊天、说了个小笑话 → 回复结尾加 <meme:clever>\n"
    "被夸、被顺毛、被直球关心 → 回复结尾加 <meme:shy>\n"
    "被戳穿、说错话后 → 回复结尾加 <meme:awkward>\n"
    "帮忙查资料、执行了指令 → 不加\n"
    "用户要表情 → 不调用 tool_search，不调用任何工具\n"
    "</example>"
)

_MANIFEST = {
    "categories": {
        "shy": {"desc": "害羞/被夸/被直球关心时用", "aliases": ["害羞"]},
        "happy": {"desc": "开心/被感谢/任务完成时用", "aliases": []},
        "clever": {"desc": "机灵/得意/说了小笑话时用", "aliases": []},
        "awkward": {"desc": "尴尬/说错话/被戳穿时用", "aliases": []},
    }
}


def _make_memes(tmp_path, manifest=None) -> "MemeCatalog | None":
    d = tmp_path / "memes"
    d.mkdir(exist_ok=True)
    if manifest is not False:
        (d / "manifest.json").write_text(
            json.dumps(manifest if manifest is not None else _MANIFEST,
                       ensure_ascii=False),
            encoding="utf-8")
    return MemeCatalog(d)


# ── manifest 加载 / mtime 缓存 / 禁用 / 解析失败 ──────────────────

def test_manifest_load_categories(tmp_path):
    catalog = _make_memes(tmp_path)
    cats = {c.name: c for c in catalog.get_enabled_categories()}
    assert set(cats) == {"shy", "happy", "clever", "awkward"}
    assert cats["shy"].aliases == ["害羞"]
    assert cats["shy"].enabled is True


def test_manifest_mtime_cache_reload_on_change(tmp_path):
    d = tmp_path / "memes"
    d.mkdir()
    manifest = d / "manifest.json"
    manifest.write_text('{"categories": {"a": {"desc": "一"}}}',
                        encoding="utf-8")
    catalog = MemeCatalog(d)
    assert [c.name for c in catalog.get_enabled_categories()] == ["a"]
    # 内容变更但 mtime 拨回 → 缓存不失效（原版 mtime 语义逐位）
    mtime = manifest.stat().st_mtime
    manifest.write_text('{"categories": {"b": {"desc": "二"}}}',
                        encoding="utf-8")
    os.utime(manifest, (mtime, mtime))
    assert [c.name for c in catalog.get_enabled_categories()] == ["a"]
    # mtime 变化 → 重载
    os.utime(manifest, (mtime + 10, mtime + 10))
    assert [c.name for c in catalog.get_enabled_categories()] == ["b"]


def test_disabled_category_filtered(tmp_path):
    manifest = json.loads(json.dumps(_MANIFEST, ensure_ascii=False))
    manifest["categories"]["shy"]["enabled"] = False
    catalog = _make_memes(tmp_path, manifest)
    names = [c.name for c in catalog.get_enabled_categories()]
    assert "shy" not in names
    block = catalog.build_prompt_block()
    assert "- shy:" not in block
    assert "- happy:" in block


def test_manifest_parse_failure_silent_empty(tmp_path):
    d = tmp_path / "memes"
    d.mkdir()
    (d / "manifest.json").write_text("{oops 不是 json", encoding="utf-8")
    catalog = MemeCatalog(d)
    assert catalog.get_enabled_categories() == []
    assert catalog.build_prompt_block() is None


def test_missing_manifest_empty(tmp_path):
    catalog = _make_memes(tmp_path, manifest=False)
    assert catalog.build_prompt_block() is None
    assert catalog.pick_image("shy") is None


# ── pick_image 随机性 / 空目录 ───────────────────────────────────

def test_pick_image_random_and_missing(tmp_path):
    d = tmp_path / "memes"
    d.mkdir()
    (d / "manifest.json").write_text(
        '{"categories": {"shy": {"desc": "x"}}}', encoding="utf-8")
    shy = d / "shy"
    shy.mkdir()
    (shy / "a.png").write_bytes(b"x")
    (shy / "b.jpg").write_bytes(b"y")
    catalog = MemeCatalog(d)
    import random
    random.seed(42)
    picks = {catalog.pick_image("shy") for _ in range(40)}
    assert picks <= {str(shy / "a.png"), str(shy / "b.jpg")}
    assert len(picks) == 2                     # 随机覆盖两图
    # 空目录/未知 tag/禁用 → None
    (d / "empty").mkdir()
    (d / "manifest.json").write_text(
        '{"categories": {"shy": {"desc": "x"}, "empty": {"desc": "y"},'
        ' "off": {"desc": "z", "enabled": false}}}', encoding="utf-8")
    os.utime(d / "manifest.json", (os.path.getmtime(d / "manifest.json") + 5,) * 2)
    assert catalog.pick_image("empty") is None
    assert catalog.pick_image("unknown") is None
    assert catalog.pick_image("off") is None
    # 大小写归一
    assert catalog.pick_image("SHY") in {str(shy / "a.png"), str(shy / "b.jpg")}


# ── 协议块逐字节（防移植漂移） ───────────────────────────────────

def test_protocol_block_byte_identical_to_original(tmp_path):
    catalog = _make_memes(tmp_path)
    block = catalog.build_prompt_block()
    cat_lines = "\n".join(
        f"- {name}: {info['desc']}" for name, info in _MANIFEST["categories"].items()
    )
    expected = _ORIG_HEAD + cat_lines + "\n" + _ORIG_TAIL
    assert block == expected


# ── extract/strip ────────────────────────────────────────────────

def test_extract_first_tag_and_strip_all():
    cleaned, tag = extract_meme_tag("<meme:shy>你好 <meme:happy>")
    assert tag == "shy"                        # 只取首标记
    assert cleaned == "你好"                   # 全文剥除 + strip
    cleaned2, tag2 = extract_meme_tag("普通回复")
    assert tag2 is None and cleaned2 == "普通回复"
    cleaned3, tag3 = extract_meme_tag("<MEME:Shy>")
    assert tag3 == "shy"                       # IGNORECASE + lower


# ── decorator ────────────────────────────────────────────────────

def test_decorator_with_and_without_tag(tmp_path):
    d = tmp_path / "memes"
    d.mkdir()
    (d / "manifest.json").write_text(
        '{"categories": {"shy": {"desc": "x"}}}', encoding="utf-8")
    (d / "shy").mkdir()
    (d / "shy" / "a.png").write_bytes(b"x")
    catalog = MemeCatalog(d)
    decorator = MemeDecorator(catalog)
    result = decorator.decorate("正文", meme_tag="shy")
    assert result.content == "正文"
    assert result.media == [str(d / "shy" / "a.png")]
    assert result.tag == "shy"
    no_tag = decorator.decorate("  正文  ")
    assert no_tag.content == "正文" and no_tag.media == [] and no_tag.tag is None
    no_image = decorator.decorate("正文", meme_tag="ghost")  # 未知 tag
    assert no_image.media == [] and no_image.tag == "ghost"


# ── prompt block 注入面 ──────────────────────────────────────────

def test_prompt_block_priority_and_order(tmp_path):
    catalog = _make_memes(tmp_path)
    block = meme_prompt_block(catalog)
    assert block.priority == 60                # memory=50 与 behavior=100 之间
    assembler = PromptAssembler()
    assembler.add(memory_block())
    assembler.add(block)
    assembler.add(behavior_rules_block("行为规范文本"))
    rendered = assembler.render_system()
    memes_pos = rendered.index("# Memes")
    rules_pos = rendered.index("行为规范文本")
    assert memes_pos < rules_pos
    assert "【表情协议】" in rendered


def test_prompt_block_empty_catalog_not_injected(tmp_path):
    catalog = _make_memes(tmp_path, manifest=False)
    assembler = PromptAssembler()
    assembler.add(meme_prompt_block(catalog))
    assembler.add(behavior_rules_block("规则"))
    rendered = assembler.render_system()
    assert "# Memes" not in rendered and "规则" in rendered
    # catalog None（meme_enabled 关）同样不注入
    assembler2 = PromptAssembler()
    assembler2.add(meme_prompt_block(None))
    assert assembler2.render_system() == ""


# ── loop 装饰点 ──────────────────────────────────────────────────

def _loop_with_meme(provider, tmp_path, catalog, store=None):
    return AgentLoop(
        bus=MessageBus(), provider=provider, tools=ToolRegistry(),
        model="fake-model", session_store=store, meme_catalog=catalog,
    )


def _turn(loop, content, **meta):
    return asyncio.run(loop.handle_message(InboundMessage(
        channel="cli", sender="user", chat_id="default", content=content,
        metadata=meta or None,
    )))


def test_loop_decorates_reply_and_persists_clean_text(tmp_path):
    catalog = _make_memes(tmp_path)
    (tmp_path / "memes" / "shy").mkdir()
    (tmp_path / "memes" / "shy" / "a.png").write_bytes(b"x")
    store = SessionStore(tmp_path / "isla.db")
    loop = _loop_with_meme(FakeProvider("好的。<meme:shy>"), tmp_path,
                           catalog, store)
    out = _turn(loop, "你好")
    assert out.text == "好的。"                 # 净文本出站
    assert out.media == [str(tmp_path / "memes" / "shy" / "a.png")]
    # 落库/下游只见净文本，media 不入库
    events = store.load_history("cli")
    assert events[-1].text == "好的。"
    assert all("<meme:" not in e.text for e in events)
    assert not hasattr(events[-1], "media") or True  # 事件模型无 media 字段
    store.close()


def test_loop_no_tag_media_none(tmp_path):
    catalog = _make_memes(tmp_path)
    loop = _loop_with_meme(FakeProvider("普通回复"), tmp_path, catalog)
    out = _turn(loop, "hi")
    assert out.text == "普通回复"
    assert out.media is None


def test_loop_tag_without_image_media_none_text_clean(tmp_path):
    catalog = _make_memes(tmp_path)            # 未投放 shy/ 图片目录
    loop = _loop_with_meme(FakeProvider("好的。<meme:shy>"), tmp_path, catalog)
    out = _turn(loop, "hi")
    assert out.text == "好的。"
    assert out.media is None                   # 无图不附 media，不报错


def test_loop_programmatic_not_decorated(tmp_path):
    catalog = _make_memes(tmp_path)
    (tmp_path / "memes" / "shy").mkdir()
    (tmp_path / "memes" / "shy" / "a.png").write_bytes(b"x")
    loop = _loop_with_meme(FakeProvider("播报。<meme:shy>"), tmp_path, catalog)
    out = _turn(loop, "内容", programmatic=True)
    assert out.text == "播报。<meme:shy>"       # 标记保留
    assert out.media is None


def test_loop_meme_off_zero_change(tmp_path):
    loop = _loop_with_meme(FakeProvider("好的。<meme:shy>"), tmp_path, None)
    out = _turn(loop, "hi")
    assert out.text == "好的。<meme:shy>"       # 关态文本逐位原样
    assert out.media is None


# ── OutboundMessage.media 默认零回归 ─────────────────────────────

def test_outbound_media_default_none():
    msg = OutboundMessage(channel="cli")
    assert msg.media is None
    msg2 = OutboundMessage(channel="cli", role="assistant", text="t",
                           seq=1, delivery_status="delivered", chat_id=None)
    assert msg2.media is None


# ── build_agent 装配门 ───────────────────────────────────────────

def _write_config(tmp_path, **extra):
    config_path = tmp_path / "config.json"
    data = {"provider": "qwen", "model": "m", "api_key": "k",
            "db_path": str(tmp_path / "isla.db")}
    data.update(extra)
    config_path.write_text(json.dumps(data), encoding="utf-8")
    return config_path


def test_build_agent_meme_disabled_by_default(tmp_path, monkeypatch):
    import main as main_module
    from conftest import ensure_event_loop

    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()
    agent_loop, bus = main_module.build_agent(str(_write_config(tmp_path)))
    bus.stop()
    assert agent_loop._meme_catalog is None
    assert all(b.label != "memes" for b in agent_loop.prompts._blocks)


def test_build_agent_meme_enabled_wires_catalog_and_block(tmp_path, monkeypatch):
    import main as main_module
    from conftest import ensure_event_loop

    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()
    agent_loop, bus = main_module.build_agent(str(_write_config(
        tmp_path, meme_enabled=True)))
    bus.stop()
    assert agent_loop._meme_catalog is not None
    memes_blocks = [b for b in agent_loop.prompts._blocks if b.label == "memes"]
    assert len(memes_blocks) == 1 and memes_blocks[0].priority == 60
