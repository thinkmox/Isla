import asyncio
from dataclasses import replace
import json
import re
import sqlite3
import time
from types import SimpleNamespace

import pytest

from agent.config import Config
from agent.loop import AgentLoop
from agent.memory import sparse
from agent.memory.engine import MemoryEngine
from agent.memory.model import RecallHit, Turn
from agent.memory_gate import (
    MemoryGate, classify_query, extract_content_terms, extract_user_remark, strip_turn_anchors,
)
from agent.outbound import OutboundMessage
from agent.plugins.base import TurnHandle
from agent.plugins.builtin.compaction_plugin import CompactionPlugin
from agent.plugins.builtin.memory_plugin import MemoryPlugin
from agent.session_store import SessionStore
from bus.events import InboundMessage


@pytest.fixture
def store():
    session = SessionStore(":memory:")
    try:
        yield session
    finally:
        session.close()


def event(store, text, role="user", *, channel="cli", chat="a", status="delivered", kind=None):
    return store.append_event(
        OutboundMessage(channel=channel, chat_id=chat, role=role, text=text, delivery_status=status),
        event_kind=kind,
    )


def hit(node, user, assistant="简短回答", *, seed=0.8, score=0.5, protected=False):
    return RecallHit(node, f"turn-{node}", user, assistant, "", score,
                     seed=seed, direct=seed > 0, protected=protected)


def select(query, hits=(), history=(), *, store=None, before_seq=None, corpus=None, budget=4000):
    return MemoryGate(inject_max_chars=budget).select_and_render(
        query, hits, history, store=store, channel="cli", chat_id="a",
        before_seq=before_seq, corpus=corpus,
    )


def full_ids(block):
    return [int(eid) for eid in re.findall(r"\[完整原文 event_id=(\d+)，", block)]


def test_strip_stacked_anchors_and_keep_unrelated_text_unchanged():
    body = "  保留缩进\r\n[今天 2026-11-25]\n尾"
    assert strip_turn_anchors(body) == body
    assert strip_turn_anchors("[今天 2026-11-25]\r\n[距上条消息 2 小时 5 分]\n" + body) == body
    assert strip_turn_anchors("[距上条消息 30 分]正文") == "正文"
    assert strip_turn_anchors("[今天 2026-1-5]\n保留") == "[今天 2026-1-5]\n保留"
    assert strip_turn_anchors("[距上条消息]\n保留") == "[距上条消息]\n保留"


def test_extract_remark_separates_inline_quote_and_fenced_code():
    raw = (
        "[今天 2026-11-25]\n[引用消息]\n> 之前的内容\n>\n> 原表\n\n"
        "这样能看见吗？\n\n````text\n记得\n```\n[引用消息]\n> 代码行\n````\n"
        "以及\n~~~sh\n原来的\n~~~\n这一行"
    )
    remark, material = extract_user_remark(raw)
    assert remark == "这样能看见吗？\n\n以及\n这一行"
    assert all(text in material for text in ("之前的内容", "原表", "代码行", "原来的"))
    assert extract_user_remark("前言\n```text\n未闭合") == ("前言", "```text\n未闭合")
    assert extract_user_remark("> 独立 Markdown 引用") == ("> 独立 Markdown 引用", "")


def test_content_terms_preserve_words_and_substantive_cjk_pairs():
    assert extract_content_terms("I MEAN, hostname_3 / 72; x") == {"mean", "hostname_3", "72"}
    assert extract_content_terms("阿克曼和道德经的计划呢？以前知道") == {
        "阿克", "克曼", "道德", "德经", "计划",
    }
    assert not extract_content_terms("的了着过吗呢吧我你他的，一次三条，可能已经")
    assert extract_content_terms("数据库与缓存") == {"数据", "据库", "缓存"}


@pytest.mark.parametrize("raw", [
    "好的！", "[距上条消息 45 分]\n收到。", "谢谢你", "晚安", "嗯嗯", "Okay!", "谢谢，晚安",
    "[引用消息]\n> 你之前提过的段落\n\n你现在能看到这段吗？",
    "[引用消息]\n> 当前引文\n\n你这么 mean 吗",
    "[引用消息]\n\n> 当前引文\n\n这样呢？\n```\n原来的\n```",
])
def test_pre_recall_fast_path(raw):
    assert MemoryGate.should_skip_recall(raw, [])


@pytest.mark.parametrize("raw", [
    "好的，请帮我比较这两件事", "[引用消息]\n> 当前引文\n\n请找之前的原表",
    "[引用消息]\n> \n\n你现在能看见吗", "```\n[引用消息]\n> 不是消息引用\n```",
    "你可以看看这些参数吗？",
])
def test_nontrivial_or_unquoted_messages_do_not_fast_skip(raw):
    assert not MemoryGate.should_skip_recall(raw, [])


def test_ack_with_media_or_pasted_code_is_not_self_contained():
    history = [{"role": "user", "content": [
        {"type": "text", "text": "收到"}, {"type": "image_url", "image_url": {"url": "example"}},
    ]}]
    assert not MemoryGate.should_skip_recall("收到", history)
    assert not MemoryGate.should_skip_recall("收到\n```\ncode\n```", [])


@pytest.mark.parametrize(("query", "intent"), [
    ("我上次的水培方案是什么", "explicit_recall"),
    ("我的航拍清单", "explicit_recall"),
    ("还是那个吗？", "explicit_recall"),
    ("我每天需要补充多少盐？", "personal_implicit"),
    ("那改成另一款呢？", "personal_implicit"),
    ("我现在能把它放在窗边吗？", "personal_implicit"),
    ("为何地板潮湿时发胀，即使我把它晾干也一样？", "general_unanchored"),
    ("猫是哺乳动物吗？", "general_unanchored"),
    ("港湾和码头区别在哪？", "general_unanchored"),
])
def test_structural_intents(query, intent):
    assert classify_query(query) == intent


@pytest.mark.parametrize("query", [
    "道德经多少个字", "阿克曼是谁", "硬盘和固态盘区别在哪",
    "影印机是什么东西", "冷凝和凝结是同一个过程吗",
])
def test_pure_encyclopedic_and_comparison_never_inject(query):
    assert select(query, [hit(1, query, "相关回答", seed=10)]) == ""


def test_general_gate_requires_lexical_and_seed_signals():
    query = "为什么潮湿地板会膨胀，即使我把它晾干也一样？"
    relevant = hit(1, "潮湿地板膨胀的机理", seed=6)
    assert select(query, [relevant, hit(2, "火星表面", seed=1)])
    assert select(query, [replace(relevant, seed=1.2), hit(2, "火星表面", seed=1)]) == ""
    assert select(query, [hit(4, "面包为什么会膨松", "面包的发酵与形变机理", seed=8)]) == ""
    assert select(query, [hit(5, "面包制作", "潮湿地板膨胀的机理", seed=8)]) == ""
    assert select("为什么 mean 影响输出", [hit(6, "hostname 设置", seed=8)]) == ""


def test_rare_whole_word_can_admit_only_a_prominent_direct_seed():
    query = "为什么 zephyr 变得很慢？"
    relevant = hit(1, "Zephyr 项", seed=4)
    assert select(query, [relevant], corpus=["zephyr", "zephyr_suffix", "OTHER"])
    assert select(query, [relevant], corpus=["zephyr"] * 4) == ""
    assert select(query, [replace(relevant, seed=0.1)], corpus=["zephyr"]) == ""
    assert select(query, [replace(relevant, direct=False)], corpus=["zephyr"]) == ""
    assert select("那我还需要胶带吗？", [hit(2, "面包", seed=0.01, score=0.01)]) == ""


def test_echo_questions_rank_below_user_facts_and_are_capped():
    echoes = [hit(i, question, seed=8 + i, protected=True) for i, question in enumerate(
        ("原型采用什么材料呢？", "原型的材料是什么？", "原型材料在哪里？"), 1
    )]
    fact = hit(10, "我现在原型采用铜合金，厚度 3 mm", seed=0.7)
    numeric = hit(11, "原型材料厚度设为 3 mm 吗？", seed=0.6)
    block = select("我之前的原型材料是什么？", [*echoes, numeric, fact])
    assert block.index("[mem:10]") < block.index("[mem:3]")
    assert block.index("[mem:11]") < block.index("[mem:3]")
    assert "[mem:1]" not in block and "[mem:2]" not in block
    assert "厚度 3 mm" in block


def test_scoped_structured_source_and_later_amendments_are_complete(store):
    plan = event(store, "[今天 2026-11-20]\n实验计划\n\n|步骤|设置|\n|---|---|\n|光圈|2 mm|\n|曝光|30 ms|")
    first = event(store, "我先把光圈改成 3 mm，再应用遮光片。")
    second = event(store, "曝光 40 ms。")
    event(store, "摄影计划\n|曝光|999 ms|\n|光圈|9 mm|", chat="b")
    event(store, "摄影计划\n|曝光|888 ms|\n|光圈|8 mm|", channel="other")
    event(store, "曝光改成 888 ms。", kind="programmatic_task")
    current = event(store, "我的摄影计划是什么？")
    event(store, "我决定把曝光改成 999 ms。")
    block = select(current.text, store=store, before_seq=current.seq)
    assert full_ids(block) == [plan.event_id, first.event_id, second.event_id]
    assert all(row.text in block for row in (plan, first, second))
    assert "888" not in block and "999" not in block

    visible = [{"role": "user", "content": strip_turn_anchors(plan.text)}]
    block = select(current.text, history=visible, store=store, before_seq=current.seq)
    assert full_ids(block) == [first.event_id, second.event_id]


def test_one_character_structured_head_and_personal_reply_can_link_updates(store):
    primary = event(store, "摄影方案\n|设备|设置|\n|灯|暖白|\n|镜头|广角|")
    update = event(store, "我现在每天只拍一组，晚上再拍可行吗？")
    event(store, "按你的摄影方案，暖白光和广角镜头适合夜间。", "assistant")
    irrelevant = event(store, "我现在读书一小时。")
    assert primary.event_id in full_ids(select("我的灯是什么？", store=store))
    block = select("我的摄影方案是什么？", store=store)
    assert full_ids(block) == [primary.event_id, update.event_id]
    assert irrelevant.text not in block


def test_deduplication_placeholders_and_trusted_exact_tags(store):
    user = event(store, "[今天 2026-11-24]\n暂存旧稿")
    assistant = event(store, "保存完成", "assistant")
    other = event(store, "不同会话的回复", "assistant", chat="b")
    undelivered = event(store, "未送达的回复", "assistant", status="pending")
    historical = hit(1, "暂存旧稿", "保存完成")
    failed = hit(2, "过去的草稿", "（无响应）")
    task = hit(3, "[距上条消息 2 小时]\n【后台探索任务】", "任务结果")
    record = hit(4, "临时记录", other.text)
    pending = hit(5, "尝试发送", undelivered.text)
    block = select("原来的草稿呢？", [historical, failed, task, record, pending], store=store)
    assert full_ids(block) == [user.event_id, assistant.event_id]
    assert "[完整记录 mem:4]" in block and "[完整记录 mem:5]" in block
    assert "无响应" not in block and "任务结果" not in block
    visible = [
        {"role": "user", "content": [{"type": "text", "text": user.text}]},
        {"role": "assistant", "content": assistant.text},
    ]
    assert not select("原来的草稿呢？", [historical], history=visible, store=store)


def test_excerpts_have_exact_source_counts_and_bounded_total(store):
    user = event(store, "光谱结果")
    long = event(store, "甲" * 7200 + "光谱" + "乙" * 500, "assistant")
    block = select("之前的光谱呢？", [hit(1, user.text, long.text)], store=store, budget=600)
    assert len(block) <= 600
    assert full_ids(block) == [user.event_id]
    match = re.search(r"\[原文摘录 (\d+)/(\d+)字[^\]]+event_id=(\d+)\)[^\]]+\]\nassistant: ([^\n]+)", block)
    assert match and tuple(map(int, match.groups()[:3])) == (
        len(match[4]), len(long.text), long.event_id,
    )
    assert "光谱" in match[4]
    assert not select("之前的光谱呢？", [hit(1, user.text, long.text)], budget=600)
    noisy = [hit(i, f"记录编号 {i}", str(i), seed=0.05) for i in range(2, 9)]
    noisy.append(hit(9, "孤立扩散", "无直接信号", seed=0))
    records = select("之前的记录呢？", noisy)
    assert len(re.findall(r"\[完整记录 mem:", records)) == 4
    assert "孤立扩散" not in records


def test_keyword_search_matches_whole_ascii_and_centers_earliest_hit(store):
    event(store, "hostname admin meaning MEANING")
    event(store, "MEAN is elsewhere", chat="b")
    prefix = "İ" + "甲" * 799
    long = event(store, prefix + "MEAN 光谱 " + "甲" * 6900)
    page, = store.recall_history("cli", "a", query="mean")
    assert page["event_id"] == long.event_id
    assert page["offset"] == 680
    assert page["content"] == long.text[680:1280]
    assert page["next_offset"] == 1280
    assert page["total_chars"] == len(long.text)
    assert page["is_complete"] is False
    assert store.recall_history("cli", "a", query="mean 光谱")[0] == page
    short = event(store, "光谱")
    assert store.recall_history("cli", "a", query="光谱", limit=1)[0]["event_id"] == short.event_id
    assert store.recall_history("cli", "a", query="光谱", limit=1)[0]["is_complete"] is True
    tail = event(store, "甲" * 800 + "terminal")
    assert store.recall_history("cli", "a", query="terminal")[0]["offset"] == len(tail.text) - 600
    first, = store.recall_history("cli", "a", event_id=long.event_id)
    second, = store.recall_history("cli", "a", event_id=long.event_id, offset=first["next_offset"])
    assert first["next_offset"] == 6000
    assert first["content"] + second["content"] == long.text
    assert second["next_offset"] is None
    assert store.recall_history("cli", "a", event_id=long.event_id, before_seq=long.seq) == []


def test_fused_bm25_strips_anchors_and_is_identical_for_clean_inputs():
    turns = [
        Turn(1, "one", "cli", "水循环", "水循环条件", None, None, "", "", None),
        Turn(2, "two", "cli", "工艺流程", "工艺流程条件", None, None, "", "", None),
    ]
    engine = MemoryEngine.__new__(MemoryEngine)
    engine.config = SimpleNamespace(sparse_weight=0.4)
    engine.store = SimpleNamespace(load_turns=lambda: turns)
    docs = [sparse.turn_terms(row.user_text, row.assistant_text) for row in turns]
    expected = sparse.tail_surprisal(sparse.bm25_scores(docs, sparse.tokenize("水循环")))
    assert engine._recall_seeds_fused("水循环", ()) == {
        index + 1: value * 0.4 for index, value in enumerate(expected) if value > 0
    }
    plain = engine._recall_seeds_fused("水循环", ())
    assert plain
    turns[1] = replace(turns[1], user_text="[距上条消息 45 分]\n" + turns[1].user_text)
    assert engine._recall_seeds_fused("[距上条消息 45 分]\n水循环", ()) == plain


class FakeEngine:
    def __init__(self, hits):
        self.hits = hits
        self.recalled = []
        self.commits = []
        self.store = SimpleNamespace(record_usage=lambda *args, **kwargs: None)

    def recall(self, text):
        self.recalled.append(text)
        return self.hits

    def context_block(self, hits):
        assert hits is self.hits
        return "legacy"

    def commit_turn(self, **kwargs):
        self.commits.append(kwargs)


def make_turn(text):
    msg = InboundMessage("cli", "user", "a", text)
    turn = TurnHandle(msg=msg, session_key=msg.session_key, channel=msg.channel,
                      history=[{"role": "user", "content": text}], seqs=[None], ctx={})
    turn.reply = "回复"
    return turn


def test_plugin_skips_recall_but_commits_and_retains_raw_hits_for_learning():
    hits = [hit(1, "旧事实", seed=0.7), hit(2, "旧问题", "（无响应）", seed=0.8)]
    engine = FakeEngine(hits)
    plugin = MemoryPlugin(engine, gate_enabled=True)
    fast = make_turn("[引用消息]\n> 一段内容\n\n你能看见吗")
    asyncio.run(plugin.before_turn(fast))
    assert fast.ctx["memory_block"] == "" and engine.recalled == []
    asyncio.run(plugin.after_turn(fast))
    assert engine.commits[-1]["evidence"] == engine.commits[-1]["reserve"] == {}
    assert engine.commits[-1]["user_text"] == fast.msg.content

    query = make_turn("阿克曼是谁")
    asyncio.run(plugin.before_turn(query))
    assert engine.recalled == [query.msg.content]
    assert query.ctx["memory_block"] == "" and query.scratch["recall_hits"] is hits
    asyncio.run(plugin.after_turn(query))
    assert engine.commits[-1]["evidence"] == {1: 0.7, 2: 0.8}
    assert engine.commits[-1]["reserve"] == {1: 0.5, 2: 0.5}

    legacy = MemoryPlugin(engine)
    asyncio.run(legacy.before_turn(fast))
    assert fast.ctx["memory_block"] == "legacy"


def test_config_default_and_boolean_validation(tmp_path):
    path = tmp_path / "config.json"
    data = {"provider": "openai", "model": "test", "api_key": "unused"}
    path.write_text(json.dumps(data))
    assert Config.load(path).memory_gate_enabled is True
    path.write_text(json.dumps({**data, "memory_gate_enabled": False}))
    assert Config.load(path).memory_gate_enabled is False
    path.write_text(json.dumps({**data, "memory_gate_enabled": "false"}))
    with pytest.raises(ValueError, match=r"config\.memory_gate_enabled"):
        Config.load(path)
    loop = AgentLoop(None, None, None, "test", memory=FakeEngine([]))
    assert loop._memory_plugin._gate is None


def test_compaction_estimate_does_not_pin_provisional_projection(monkeypatch):
    class Manager:
        config = SimpleNamespace(summary_max_tokens=100)

        async def compact_if_needed(self, *, history, projected_history, **kwargs):
            assert "长回复已折叠" in projected_history[1]["content"]
            return history[-1:]

    from agent.tools.registry import ToolRegistry

    loop = AgentLoop(None, None, ToolRegistry(), "test", context_dehydration_enabled=True)
    plugin = CompactionPlugin(Manager(), project_history=loop._project_history)
    monkeypatch.setattr(plugin, "_summarizer", lambda: None)
    turn = make_turn("现在的问题")
    turn.history[:0] = [{"role": "user", "content": "旧问题"},
                        {"role": "assistant", "content": "长" * 4500}]
    turn.seqs[:0] = [1, 2]
    asyncio.run(plugin.transform_history(turn))
    assert loop._dehydrator._pinned == {}
    assert turn.history == [{"role": "user", "content": "现在的问题"}]


@pytest.mark.parametrize("wal", [False, True])
def test_eval_clones_snapshot_without_mutating_archive(tmp_path, wal):
    from tools.context_dehydration_eval import open_snapshot

    path = tmp_path / "snapshot.db"
    original = SessionStore(path)
    try:
        if wal:
            original._conn.execute("PRAGMA journal_mode=WAL")
            original._conn.execute("PRAGMA wal_autocheckpoint=0")
        else:
            original._conn.execute("PRAGMA journal_mode=DELETE")
        archived = event(original, "归档正文")
        before = {file.name: file.read_bytes() for file in tmp_path.iterdir()}
        copied = open_snapshot(SessionStore, path)
        try:
            assert copied.recall_history("cli", "a", event_id=archived.event_id)[0]["content"] == archived.text
            event(copied, "模拟会话")
            assert len(copied.recall_history_source_rows("cli", "a")) == 2
        finally:
            copied.close()
        assert {file.name: file.read_bytes() for file in tmp_path.iterdir()} == before
        assert original._conn.execute("SELECT count(*) FROM events").fetchone()[0] == 1
    finally:
        original.close()


def test_eval_missing_snapshot_cannot_create_an_empty_database(tmp_path):
    from tools.context_dehydration_eval import open_snapshot

    path = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError):
        open_snapshot(SessionStore, path)
    assert not path.exists()


def test_eval_recovers_deepseek_cache_usage_and_first_token_from_raw_stream():
    from tools.context_dehydration_eval import MeteredProvider, live_turn_metrics

    provider = MeteredProvider.__new__(MeteredProvider)
    provider.requests = []
    provider.started = time.perf_counter()

    async def fake_create(**kwargs):
        assert kwargs["extra_headers"]["Accept-Encoding"] == "identity"
        if kwargs["messages"][-1]["role"] == "tool":
            assert kwargs["extra_headers"] == {"Accept-Encoding": "identity", "X-Test": "preserved"}

        async def stream():
            yield {"choices": [{"delta": {"role": "assistant"}}]}
            yield {"choices": [{"delta": {"reasoning_content": "first token"}}]}
            yield {"choices": [{"delta": {"content": "answer"}}], "usage": {
                "prompt_tokens": 100, "prompt_cache_hit_tokens": 80, "completion_tokens": 10,
            }}
        return stream()

    async def run():
        provider._create = fake_create
        for role, tools in (("user", []), ("user", [{}]), ("tool", [{}])):
            options = {}
            if role == "tool":
                options["extra_headers"] = {"accept-encoding": "br", "X-Test": "preserved"}
            stream = await provider._metered_create(messages=[{"role": role}], tools=tools, **options)
            assert len([chunk async for chunk in stream]) == 3

    asyncio.run(run())
    totals = live_turn_metrics(provider.requests, (1, 2, 3))
    assert totals["first_prompt_tokens"] == 100
    assert (totals["prompt_tokens"], totals["cached_tokens"], totals["completion_tokens"]) == (300, 240, 30)
    assert totals["tool_continuations"] == 1
    assert totals["compaction_calls"] == 1
    assert totals["estimated_cost_usd"] == pytest.approx(0.00045)
    assert 0 <= totals["provider_ttft_ms"] <= totals["ttft_ms"]
    assert all(request["ttft_ms"] <= request["first_text_ms"] <= request["latency_ms"]
               for request in provider.requests)


@pytest.mark.parametrize("history_mode", [None, "restored"])
def test_eval_dataset_only_and_live_policy_paths_use_snapshot_profiles_and_exact_tools(
    tmp_path, monkeypatch, history_mode,
):
    from tools import context_dehydration_eval as evaluation
    from agent.memory.store import MemoryStore
    from agent.provider import LLMResponse, ToolCall

    snapshot = tmp_path / "snapshot"
    profiles = snapshot / "memory"
    profiles.mkdir(parents=True)
    (profiles / "MEMORY.md").write_text("Archived profile", encoding="utf-8")
    (profiles / "SELF.md").write_text("Archived self", encoding="utf-8")
    session = SessionStore(snapshot / "isla.db")
    original = event(session, "光学记录：曝光 3 ms")
    event(session, "记下了", "assistant")
    recent = [
        event(session, "Recent question 1"), event(session, "Recent answer 1", "assistant"),
        event(session, "Recent question 2"), event(session, "Recent answer 2", "assistant"),
    ]
    other = event(session, "Different chat", chat="b")
    current = event(session, "我之前的光学记录是什么？")
    later = event(session, "未来记录")
    session.close()
    memory = MemoryStore(snapshot / "memory.db")
    memory.close()
    (tmp_path / "dataset-v1.json").write_text(json.dumps({"questions": [{
        "id": "synthetic", "scope": ["cli", "a"], "category": "explicit",
        "query": current.text, "event_id": current.event_id, "required_sources": [original.event_id],
    }]}), encoding="utf-8")
    cfg = Config(provider="deepseek", model="deepseek-flash", api_key="unused", system_prompt="")
    argv = ["--live", "--snapshot-dir", str(snapshot), "--private-dir", str(tmp_path)]
    if history_mode is not None:
        argv.extend(["--history-mode", history_mode])
    args = evaluation.build_parser().parse_args(argv)
    assert args.history_mode == (history_mode or "four")
    with evaluation.closing(evaluation.open_snapshot(SessionStore, snapshot / "isla.db")) as clone:
        cases, provenance = evaluation.archive_cases(tmp_path, clone)
        base = evaluation.baseline_blocks(args, cases, clone, cfg)
        report = evaluation.offline_eval(args, cases, clone, cfg, base, provenance)
    assert report["case_count"] == 1 and provenance["mode"] == "engine_replay"
    assert cases[0].visible_ids == [row.event_id for row in recent]

    class FakeProvider:
        def __init__(self, config):
            self._client = self
            self.requests = []

        async def close(self):
            pass

        async def chat(self, messages, tools, model, max_tokens, system=None, **kwargs):
            assert "Archived profile" in system and "Archived self" in system
            continuation = messages[-1]["role"] == "tool"
            self.requests.append({
                "kind": "tool_continuation" if continuation else "initial",
                "prompt_tokens": 100, "cached_tokens": 60, "completion_tokens": 10,
                "ttft_ms": 1, "turn_ttft_ms": 2,
            })
            if continuation:
                result = json.loads(messages[-1]["content"])
                assert result["items"][0]["event_id"] == original.event_id
                assert result["items"][0]["content"] == original.text
                return LLMResponse(content="曝光 3 ms")
            contents = [message["content"] for message in messages]
            assert (original.text in contents) == (history_mode == "restored")
            assert all(row.text in contents for row in recent)
            assert contents.count(current.text) == 1
            assert later.text not in contents and other.text not in contents
            return LLMResponse(content=None, tool_calls=[
                ToolCall("call", "recall_history", {"event_id": original.event_id})
            ])

    monkeypatch.setattr(evaluation, "MeteredProvider", FakeProvider)
    for baseline in (True, False):
        result = asyncio.run(evaluation.live_eval(args, cases, cfg, baseline=baseline))
        turn, = result["cases"]["synthetic"]["turns"]
        assert turn["answer"] == "曝光 3 ms"
        assert turn["tool_continuations"] == 1 and turn["cached_tokens"] == 120
        assert turn["compaction_calls"] == 0
    with evaluation.closing(sqlite3.connect(snapshot / "isla.db")) as db:
        assert db.execute("SELECT count(*) FROM events").fetchone()[0] == 9
