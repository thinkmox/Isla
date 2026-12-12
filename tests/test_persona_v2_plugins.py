import asyncio
import json
import random
from collections import deque
from datetime import datetime
from types import SimpleNamespace

import pytest

from agent.outbound import OutboundMessage
from agent.persona_store import NOTE_MAX_CHARS, PersonaStore
from agent.plugins.base import PluginContext, TurnHandle
from agent.plugins.builtin.persona_exploration_plugin import (
    SCAN_SYSTEM,
    SETTLE_SYSTEM,
    PersonaExplorationPlugin,
    is_quiet_time,
    sample_serendipity_candidates,
)
from agent.plugins.builtin.persona_v2_plugin import (
    CONSOLIDATE_SYSTEM,
    REFLECT_SYSTEM,
    PersonaV2Plugin,
    is_trivial_message,
    render_persona_v2_context,
)
from agent.plugins.loader import PluginRegistry
from bus.events import InboundMessage
from bus.queue import MessageBus

NOW = datetime(2026, 12, 12, 10).timestamp()
DAY = 86400
VEDA = "观察细节，保留自己的判断。"
FEED = {"title": "雨声地图", "summary": "城市居民记录檐下雨声。", "url": "https://example.com/rain"}
SHARE_TEXT = "刚看到有人在做雨声地图，居然能沿着屋檐认出街区。"


class FakeProvider:
    def __init__(self, *responses):
        self.responses = deque(responses)
        self.calls = []

    async def chat(self, *, messages, tools, model, max_tokens, system, thinking_enabled):
        assert tools == []
        assert model == "fake-model"
        assert thinking_enabled is False
        self.calls.append((system, json.loads(messages[0]["content"]), max_tokens))
        assert self.responses, "unexpected structured chat call"
        return SimpleNamespace(content=json.dumps(self.responses.popleft(), ensure_ascii=False))


class FakeEmbedder:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def embed(self, text):
        self.calls.append(text)
        if self.error:
            raise self.error
        return (1.0, 0.0)


class AsyncFakeEmbedder(FakeEmbedder):
    async def embed(self, text):
        return super().embed(text)


class FakeSearchTool:
    def __init__(self, *results):
        self.results = results
        self.calls = []

    async def execute(self, *, query, count, need_content):
        self.calls.append((query, count, need_content))
        return "External data\n\n" + json.dumps({"results": self.results})


class FakeFetchTool:
    def __init__(self):
        self.calls = []

    async def execute(self, *, url, format):
        self.calls.append((url, format))
        return "External data\n\n" + json.dumps({"text": "现场调查比较了不同形状的屋檐。"})


@pytest.fixture
def store(tmp_path):
    db = PersonaStore(tmp_path / "persona.db")
    yield db
    db.close()


def context(provider, bus=None):
    return PluginContext(bus=MessageBus() if bus is None else bus, provider=provider,
                         model="fake-model", max_tokens=4096)


def conversation(store, provider, **options):
    plugin = PersonaV2Plugin(store, veda_provider=lambda: VEDA,
                             **({"embedder": FakeEmbedder(), "clock": lambda: NOW} | options))
    plugin.initialize(context(provider))
    return plugin


def exploration(store, provider, **options):
    plugin = PersonaExplorationPlugin(store, veda_provider=lambda: VEDA,
                                      **({"embedder": FakeEmbedder(), "clock": lambda: NOW,
                                          "rng": random.Random(1)} | options))
    plugin.initialize(context(provider))
    return plugin


def turn_for(text, *, programmatic=False, isolated=False):
    msg = InboundMessage(channel="telegram", sender="user", chat_id="42", content=text,
                         metadata={"programmatic": programmatic})
    turn = TurnHandle(msg=msg, session_key=msg.session_key, channel=msg.channel,
                      history=[], seqs=[], ctx={}, isolated=isolated)
    turn.reply = "我倒是更想知道檐下的雨声为什么不一样。"
    return turn


def log_rows(store, kind):
    with store.connect() as db:
        return [dict(row) for row in db.execute(
            "SELECT * FROM exploration_log WHERE kind = ? ORDER BY log_id", (kind,)
        )]


def snapshots(store):
    with store.connect() as db:
        return [dict(row) for row in db.execute("SELECT * FROM persona_snapshots ORDER BY snapshot_id")]


def test_before_turn_renders_hot_and_limited_warm_and_controls_sharing(store):
    core = store.add_note("细节", "地图上被省去的边角往往更有意思。", tier="core_trait",
                          confirmed_in_chat=True, now=NOW)
    focus = store.set_active_focus("屋檐", "正在琢磨不同形状的屋檐。", origin="exploration", now=NOW)
    expired = store.set_active_focus("旧焦点", "这个焦点已经到期。", origin="conversation",
                                     now=NOW - 8 * DAY)
    warm = store.add_note("雨声", "下雨时巷子有自己的节拍。", embedding=(1, 0), now=NOW)
    store.add_note("回声", "这个例子排在雨声之后。", embedding=(0.8, 0.6), now=NOW)
    store.add_note("纸船", "无关笔记。", embedding=(0, 1), now=NOW)
    embedder = AsyncFakeEmbedder()
    plugin = conversation(store, FakeProvider(), embedder=embedder, warm_limit=1, warm_min_similarity=0.9)

    async def run():
        turn = turn_for("想聊聊巷子里下雨时的声音")
        await plugin.before_turn(turn)
        assert embedder.calls == [turn.msg.content]
        block = turn.ctx["persona_v2"]
        for title, note in zip(("我的长期倾向", "我最近在琢磨", "相关过往想法"), (core, focus, warm)):
            assert f"## {title}\n- {note['topic']}：{note['content']}" in block
        assert all(topic not in block for topic in ("回声", "纸船", "旧焦点"))
        assert [note["note_id"] for note in turn.scratch["recalled_warm"]] == [warm["note_id"]]
        assert store.get_note(expired["note_id"])["tier"] == "warm"

        await plugin.before_turn(turn_for("他说不要再推送"))
        assert not store.is_share_stopped()
        await plugin.before_turn(turn_for(" STOP SENDING PROACTIVE MESSAGES! "))
        assert store.is_share_stopped()
        await plugin.before_turn(turn_for("恢复推送", programmatic=True))
        await plugin.before_turn(turn_for("请问可以恢复推送吗？"))
        assert store.is_share_stopped()
        await plugin.before_turn(turn_for("恢复推送。"))
        assert not store.is_share_stopped()

    asyncio.run(run())


def test_embedding_failure_keeps_hot_context_and_still_records_notes(store):
    store.add_note("屋檐", "不同形状的屋檐各有声线。", tier="core_trait", confirmed_in_chat=True, now=NOW)
    store.add_note("雨声", "有向量的温层笔记。", embedding=(1, 0), now=NOW)
    provider = FakeProvider({"new_notes": [{"topic": "环境声", "content": "喜欢有方向感的底噪。"}]})
    plugin = conversation(store, provider, embedder=FakeEmbedder(RuntimeError("unavailable")),
                          defer_to_post_turn=False, consolidate_min_activity=10)

    async def run():
        turn = turn_for("对比两条巷子的雨声")
        await plugin.before_turn(turn)
        assert "## 我的长期倾向" in turn.ctx["persona_v2"]
        assert "相关过往想法" not in turn.ctx["persona_v2"]
        assert turn.scratch["recalled_warm"] == []
        await plugin.after_turn(turn)
        await plugin.post_turn(turn)

    asyncio.run(run())
    assert len(provider.calls) == 1
    assert store.list_active_notes("warm", now=NOW)[-1]["embedding"] is None
    assert render_persona_v2_context({"core_traits": [], "active_focuses": []}, []) == ""


@pytest.mark.parametrize("text", ["", "  …  ", "好。", "哈 哈 哈！", "O.K.A.Y!", "yes!", "知道了。"])
def test_trivial_message(text):
    assert is_trivial_message(text)


def test_deferred_reflection_validates_updates_and_skips_trivial_or_nonhuman_turns(store):
    touched = store.add_note("屋檐", "雨打瓦片像短促的小鼓。", embedding=(1, 0), now=NOW)
    cooled = store.set_active_focus("旧猜测", "越宽的檐声音越低。", origin="exploration", now=NOW)
    hidden = store.add_note("隐藏", "本轮没有召回这条。", embedding=(0, 1), now=NOW)
    touch_id, cool_id, hidden_id = (note["note_id"] for note in (touched, cooled, hidden))
    provider = FakeProvider({
        "touched_note_ids": [touch_id, touch_id, hidden_id, "unknown", {}],
        "cooled_note_ids": [cool_id, cool_id, hidden_id, "unknown"],
        "new_notes": [{"topic": "空洞回声", "content": "瓦片与空腔一起发声。"},
                      {"topic": "街区", "content": "雨" * 130},
                      {"topic": "超出条数", "content": "不应出现。"}],
        "curiosity": {"question": "瓦下的空腔怎么放大声音？", "context": "想继续弄清机制。"},
    })
    plugin = conversation(store, provider, consolidate_min_activity=20)

    async def run():
        for turn in (turn_for("知道了。"), turn_for("聊聊雨声", isolated=True),
                     turn_for("聊聊雨声", programmatic=True)):
            await plugin.after_turn(turn)
            assert "pending_reflect" not in turn.scratch
            await plugin.post_turn(turn)
        assert provider.calls == []

        turn = turn_for("我很喜欢大雨，但这条巷子的声音不太一样。")
        assert not is_trivial_message(turn.msg.content)
        await plugin.before_turn(turn)
        await plugin.after_turn(turn)
        assert turn.scratch["pending_reflect"][:2] == (turn.msg.content, turn.reply)
        assert provider.calls == []
        await plugin.post_turn(turn)
        await plugin.post_turn(turn)

    asyncio.run(run())
    [(system, payload, max_tokens)] = provider.calls
    assert (system, max_tokens) == (REFLECT_SYSTEM, 512)
    assert "UserContext" in system
    assert payload["veda"] == VEDA
    assert payload["recalled_warm"][0]["note_id"] == touch_id
    assert store.get_note(touch_id)["confirmed_in_chat"] == 1
    assert store.get_note(touch_id)["lfu_score"] == pytest.approx(7.0)
    assert store.get_note(cool_id)["lfu_score"] == pytest.approx(2.5)
    assert store.get_note(hidden_id) == hidden
    new_notes = store.list_active_notes("warm", now=NOW)[-2:]
    assert [note["topic"] for note in new_notes] == ["空洞回声", "街区"]
    assert all(note["origin"] == "conversation" and note["confirmed_in_chat"] for note in new_notes)
    assert all(note["embedding"] == (1, 0) for note in new_notes)
    assert len(new_notes[1]["content"]) == NOTE_MAX_CHARS
    [curiosity] = store.list_curiosities()
    assert (curiosity["question"], curiosity["context"], curiosity["origin"]) == (
        "瓦下的空腔怎么放大声音？", "想继续弄清机制。", "conversation",
    )


def test_incremental_consolidation_checks_activity_and_interval_and_filters_promotions(store):
    confirmed = store.add_note("瓦檐", "保留一点能被雨声改变的空间。", confirmed_in_chat=True,
                               embedding=(1, 0), now=NOW)
    independent = store.add_note("探索想法", "自己遇到的还没有聊过。", origin="exploration", now=NOW)
    confirmed_id, independent_id = confirmed["note_id"], independent["note_id"]
    provider = FakeProvider({}, {"touched_note_ids": [confirmed_id]},
                            {"promote": [independent_id, "unknown", confirmed_id]}, {}, {}, {})
    clock = [NOW]
    plugin = conversation(store, provider, consolidate_min_activity=3, defer_to_post_turn=False,
                          clock=lambda: clock[0])

    async def converse():
        turn = turn_for("继续说说瓦檐雨声")
        await plugin.before_turn(turn)
        await plugin.after_turn(turn)

    async def run():
        await converse()
        assert snapshots(store) == []
        assert [system for system, _, _ in provider.calls] == [REFLECT_SYSTEM]
        await converse()
        assert len(snapshots(store)) == 1
        assert store.get_note(confirmed_id)["tier"] == "core_trait"
        assert store.get_note(independent_id)["tier"] == "warm"

        for i in range(3):
            store.add_note(f"记录 {i}", "积累新活动。", now=NOW)
        clock[0] = NOW + 3 * DAY - 1
        await converse()
        assert len(snapshots(store)) == 1
        clock[0] = NOW + 3 * DAY
        await converse()
        assert len(snapshots(store)) == 2

    asyncio.run(run())
    assert [call[0] for call in provider.calls] == [REFLECT_SYSTEM, REFLECT_SYSTEM, CONSOLIDATE_SYSTEM,
                                                   REFLECT_SYSTEM, REFLECT_SYSTEM, CONSOLIDATE_SYSTEM]
    first_patch_prompt = provider.calls[2][1]
    assert all({"note_id", "topic", "content", "confirmed_in_chat", "effective_lfu"} == note.keys()
               for note in first_patch_prompt["warm"])
    assert store.get_meta("last_consolidated_at") == NOW + 3 * DAY


def test_consolidation_rolls_back_invalid_patch_and_supports_async_merge_embedding(store, caplog):
    a = store.add_note("瓦片", "瓦片声有颗粒感。", confirmed_in_chat=True, now=NOW)
    b = store.add_note("雨点", "较大的雨点打出更多低音。", now=NOW)
    ids = [a["note_id"], b["note_id"]]
    for i in range(14):
        store.add_note(f"低活跃度 {i}", "补充说明。", lfu_score=1.0, now=NOW)
    merge = {"source_ids": ids, "topic": "屋檐上的雨", "content": "雨点大小改变瓦片的音色。", "tier": "warm"}
    provider = FakeProvider(
        {"promote": [ids[0]], "merge": [dict(merge, content="雨" * 121)]},
        {"merge": [merge]},
    )
    embedder = AsyncFakeEmbedder()
    plugin = conversation(store, provider, embedder=embedder)
    assert asyncio.run(plugin.run_consolidation()) is None
    assert "Persona consolidation failed" in caplog.text
    assert len(provider.calls[0][1]["warm"]) == 15
    assert snapshots(store) == []
    assert store.get_note(ids[0]) == a
    assert store.get_note(ids[1]) == b

    assert asyncio.run(plugin.run_consolidation())["merged"] == 1
    assert embedder.calls == [merge["content"]]
    [synthesized] = [note for note in store.list_active_notes(now=NOW) if note["origin"] == "synthesis"]
    assert synthesized["embedding"] == (1, 0)
    assert synthesized["confirmed_in_chat"] == 1


def test_serendipity_is_random_for_cold_start_or_missing_vectors():
    candidates = [dict(title=str(i), summary="摘要", embedding=(1, 0)) for i in range(12)]
    expected = random.Random(23).sample(candidates, 4)
    active = [dict(embedding=(1, 0), effective_lfu=50)] * 4
    assert sample_serendipity_candidates(candidates, active, rng=random.Random(23)) == expected
    assert sample_serendipity_candidates(candidates, [{}] * 5, rng=random.Random(23)) == expected
    assert sample_serendipity_candidates([], active, rng=random.Random(23)) == []


def test_serendipity_mixes_lfu_weighted_similarity_with_random_slots_and_deduplicates():
    notes = [dict(embedding=(1, 0, 0), effective_lfu=30)] + [
        dict(embedding=(0, 1, 0), effective_lfu=5)
    ] * 4
    exploit = [dict(title=f"引力 {i}", summary="摘要", embedding=(0.8, 0.6, 0)) for i in range(7)]
    exploit[0]["url"] = "https://example.com/shared"
    remaining = [dict(title=f"其他 {i}", summary="摘要", embedding=(0, 1, 0)) for i in range(5)]
    remaining += [dict(title=f"无向量 {i}", summary="摘要") for i in range(6)]
    duplicate = dict(exploit[0], title="重复来源")
    candidates = exploit + remaining + [duplicate]
    chosen = sample_serendipity_candidates(candidates, notes, k=10, rng=random.Random(27))
    assert chosen[:7] == exploit
    assert chosen[7:] == random.Random(27).sample(remaining, 3)
    assert len({candidate["title"] for candidate in chosen}) == 10


@pytest.mark.parametrize(("window", "hour", "expected"), [
    ("23:00-08:00", 23, True), ("23:00-08:00", 0, True), ("23:00-08:00", 8, False),
    ("01:00-06:00", 1, True), ("01:00-06:00", 6, False), ("01:00-06:00", 23, False),
    ("", 0, False),
])
def test_quiet_time(window, hour, expected):
    assert is_quiet_time(window, datetime(2026, 12, 12, hour)) is expected


def test_exploration_quiet_and_exhausted_budget_preserve_curiosity(store):
    question = store.add_curiosity("为什么瓦檐的雨声不一样？", now=NOW)
    provider = FakeProvider()
    search = FakeSearchTool(FEED)
    plugin = exploration(store, provider, quiet_hours="23:00-08:00", search_tool=search, daily_search_cap=1)
    midnight = datetime(2026, 12, 12, 0).timestamp()
    day = datetime.fromtimestamp(NOW).date().isoformat()
    assert asyncio.run(plugin.run_cycle(now=midnight)) == {"status": "quiet"}
    assert log_rows(store, "search_reserved") == []
    assert store.reserve_search_budget(day, 1, now=NOW)
    assert asyncio.run(plugin.run_cycle()) == {"status": "budget_exhausted"}
    assert store.list_curiosities() == [question]
    assert provider.calls == search.calls == []


def test_feed_scan_no_interest_uses_no_search_budget(store):
    provider = FakeProvider({"pick": None})
    embedder = FakeEmbedder()

    async def feed():
        return [FEED]

    plugin = exploration(store, provider, feed_provider=feed, embedder=embedder)
    assert asyncio.run(plugin.run_cycle()) == {"status": "skipped", "reason": "no_interest"}
    [(system, payload, tokens)] = provider.calls
    assert system == SCAN_SYSTEM and tokens < 512
    assert payload["candidates"] == [dict(FEED, index=0)]
    assert embedder.calls == [f"{FEED['title']}\n{FEED['summary']}"]
    assert log_rows(store, "search_reserved") == []


def test_feed_can_win_over_pending_curiosity(store):
    question = store.add_curiosity("为什么瓦檐的雨声不一样？", now=NOW)
    provider = FakeProvider({"pick": 0}, {})
    plugin = exploration(store, provider, feed_provider=lambda: [FEED], rng=random.Random(2))
    assert asyncio.run(plugin.run_cycle()) == {"status": "done", "shared": False}
    assert store.list_curiosities() == [question]


def test_search_budget_logs_and_deduplicates_queries_with_three_step_limit(store):
    question = "为什么瓦檐的雨声不一样？"
    store.add_curiosity(question, context="想搞懂材料差异。", now=NOW)
    results = [dict(FEED, url=f"https://example.com/material/{i}") for i in range(3)]
    search = FakeSearchTool(*results)
    fetch = FakeFetchTool()
    provider = FakeProvider({})
    plugin = exploration(store, provider, search_tool=search, fetch_tool=fetch)

    async def run():
        assert await plugin.run_cycle() == {"status": "done", "shared": False}
        assert search.calls == [(question, 3, False)]
        assert fetch.calls == [(result["url"], "text") for result in results[:2]]
        [(system, payload, _)] = provider.calls
        assert system == SETTLE_SYSTEM
        assert payload["context"] == "想搞懂材料差异。"
        assert payload["materials"][0]["text"] == "现场调查比较了不同形状的屋檐。"
        assert "text" not in payload["materials"][2]
        assert [(row["query"], row["outcome"]) for row in log_rows(store, "search")] == [(question, "ok")]
        assert [row["url"] for row in log_rows(store, "read")] == [item["url"] for item in results[:2]]

        next_item = store.add_curiosity(question, now=NOW + 1)
        assert await plugin.run_cycle(now=NOW + 1) == {"status": "skipped", "reason": "no_material"}
        assert len(search.calls) == len(provider.calls) == 1
        assert store.list_curiosities() == [next_item]

    asyncio.run(run())


def test_feed_settlement_pins_focus_and_sharing_enforces_cooldown_cap_and_stop(store):
    old = store.add_note("旧联想", "熟悉的联想。", now=NOW)
    old_id = old["note_id"]
    settlement = {"topic": "雨声", "note": "雨声地图让人从听觉上重新认识街区。", "pin_focus": True,
                  "cooled_note_ids": [old_id, old_id, "unseen"], "want_to_share": True, "share_text": SHARE_TEXT}
    share = {"want_to_share": True, "share_text": SHARE_TEXT}
    provider = FakeProvider({"pick": 0}, settlement, *([{"pick": 0}, share] * 5))
    fetch = FakeFetchTool()
    plugin = exploration(store, provider, feed_provider=lambda: [FEED], fetch_tool=fetch,
                         share_enabled=True, share_targets=["telegram:tggroup:42"],
                         daily_search_cap=6, share_daily_cap=2, share_cooldown_seconds=3600)
    bus = MessageBus()
    plugin.initialize(context(provider, bus))
    boundary = conversation(store, FakeProvider(), embedder=None)
    published = []

    async def receive(msg):
        assert isinstance(msg, OutboundMessage)
        published.append((msg.channel, msg.chat_id, msg.text))
        if len(published) == 3:
            bus.stop()

    bus.subscribe_outbound("telegram", receive)

    async def run():
        assert (await plugin.run_cycle())["shared"] is True
        assert [n for n in store.list_active_notes(tier="warm", now=NOW) if n["origin"] == "exploration"] == []
        [focus] = store.list_hot(now=NOW)["active_focuses"]
        assert (focus["topic"], focus["content"], focus["origin"]) == ("雨声", settlement["note"], "exploration")
        assert focus["embedding"] == (1, 0)
        assert not focus["confirmed_in_chat"]
        assert focus["expires_at"] == NOW + 7 * DAY
        assert store.get_note(old_id)["lfu_score"] == pytest.approx(2.5)
        assert provider.calls[1][1]["materials"] == [FEED]
        assert fetch.calls == []

        assert (await plugin.run_cycle(now=NOW + 1800))["shared"] is False
        assert (await plugin.run_cycle(now=NOW + 3600))["shared"] is True
        assert (await plugin.run_cycle(now=NOW + 7200))["shared"] is False
        await boundary.before_turn(turn_for("停止推送"))
        assert (await plugin.run_cycle(now=NOW + DAY))["shared"] is False
        await boundary.before_turn(turn_for("恢复推送"))
        assert (await plugin.run_cycle(now=NOW + DAY + 1))["shared"] is True
        await asyncio.wait_for(bus.dispatch_outbound(), timeout=2)

    asyncio.run(run())
    assert published == [("telegram", "tggroup:42", SHARE_TEXT)] * 3
    assert [(row["created_at"], row["outcome"]) for row in log_rows(store, "share")] == [
        (NOW, SHARE_TEXT), (NOW + 3600, SHARE_TEXT), (NOW + DAY + 1, SHARE_TEXT),
    ]


def test_injected_share_sender_only_records_success(store):
    sent = []

    async def send(msg):
        sent.append(msg.text)
        return len(sent) > 1

    provider = FakeProvider(*([{"pick": 0}, {"want_to_share": True, "share_text": "雨" * 100}] * 2))
    plugin = exploration(store, provider, feed_provider=lambda: [FEED], share_enabled=True,
                         share_targets=[("telegram", "42")], share_sender=send)

    async def run():
        assert (await plugin.run_cycle())["shared"] is False
        assert log_rows(store, "share") == []
        assert (await plugin.run_cycle(now=NOW + 1))["shared"] is True

    asyncio.run(run())
    assert sent == ["雨" * 100] * 2
    assert [row["outcome"] for row in log_rows(store, "share")] == ["雨" * 80]


def test_background_cycle_retries_then_terminates(store, monkeypatch):
    provider = FakeProvider()
    plugin = exploration(store, provider, loop_interval_s=0.001)

    async def run():
        ran = asyncio.Event()
        count = 0

        async def cycle():
            nonlocal count
            count += 1
            if count == 1:
                raise RuntimeError("transient failure")
            ran.set()
            await asyncio.Future()

        monkeypatch.setattr(plugin, "run_cycle", cycle)
        ctx = context(provider)
        await plugin.start(ctx)
        task = plugin._task
        await plugin.start(ctx)
        assert plugin._task is task
        await asyncio.wait_for(ran.wait(), timeout=2)
        plugin.terminate()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert count == 2

    asyncio.run(run())


def test_explore_recall_confirm_and_promote_end_to_end(store):
    curiosity = store.add_curiosity("屋檐形状为什么改变雨声？", now=NOW)
    provider = FakeProvider({"topic": "雨声地图", "note": "雨声能帮人辨认街区，我想留住这种听法。"})
    discover = exploration(store, provider, search_tool=FakeSearchTool(FEED),
                           feed_provider=lambda: pytest.fail("seeded curiosity should win"))

    async def run():
        assert await discover.run_cycle() == {"status": "done", "shared": False}
        [note] = store.list_active_notes(tier="warm", now=NOW)
        assert note["origin"] == "exploration" and not note["confirmed_in_chat"]
        assert store.list_curiosities() == []
        assert store.list_curiosities("done")[0]["curiosity_id"] == curiosity["curiosity_id"]
        note_id = note["note_id"]

        talk_provider = FakeProvider({"touched_note_ids": [note_id]}, {}, {"promote": [note_id]})
        clock = [NOW]
        talk = conversation(store, talk_provider, clock=lambda: clock[0], consolidate_min_activity=2)
        store.set_meta("last_consolidated_at", NOW)
        registry = PluginRegistry()
        registry.register(talk)
        registry.initialize_all(context(talk_provider))

        turn = turn_for("你说用雨声辨认街区，听起来就像另一种地图。")
        await registry.dispatch_before_turn(turn)
        assert note["content"] in turn.ctx["persona_v2"]
        assert turn.scratch["recalled_warm"][0]["note_id"] == note_id
        await registry.dispatch_after_turn(turn)
        await registry.dispatch_post_turn(turn)
        assert store.get_note(note_id)["confirmed_in_chat"] == 1
        assert store.get_note(note_id)["tier"] == "warm"
        assert snapshots(store) == []

        clock[0] += 3 * DAY
        turn = turn_for("后来我也听出这两条街下雨声音不一样。")
        await registry.dispatch_before_turn(turn)
        await registry.dispatch_after_turn(turn)
        await registry.dispatch_post_turn(turn)
        [trait] = store.list_hot(now=clock[0])["core_traits"]
        assert trait["note_id"] == note_id
        assert trait["origin"] == "exploration"
        [snapshot] = snapshots(store)
        [before_promotion] = json.loads(snapshot["payload_json"])
        assert before_promotion["tier"] == "warm" and before_promotion["confirmed_in_chat"] == 1

    asyncio.run(run())
