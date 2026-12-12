import json
import sqlite3
from array import array
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent.persona_store import (
    ACTIVE_FOCUS_CAP,
    CORE_TRAIT_CAP,
    CURIOSITY_QUEUE_CAP,
    LFU_INIT,
    LFU_MAX,
    NOTE_MAX_CHARS,
    PersonaStore,
    cool_down_lfu,
    cosine_similarity,
    effective_lfu,
    pack_embedding,
    reinforce_lfu,
    unpack_embedding,
)

DAY = 86_400.0
NOW = 1_700_000_000.25


@pytest.fixture
def store(tmp_path):
    db = PersonaStore(tmp_path / "persona.db")
    yield db
    db.close()


def note_ids(notes):
    return [note["note_id"] for note in notes]


def snapshot_count(store):
    with store.connect() as db:
        return db.execute("SELECT count(*) FROM persona_snapshots").fetchone()[0]


@pytest.mark.parametrize(
    ("elapsed", "expected"),
    [(-DAY, 5.0), (0, 5.0), (1, 5.0 - 1 / (3 * DAY)), (1.5 * DAY, 4.5),
     (3 * DAY, 4.0), (15 * DAY, 0.0), (30 * DAY, 0.0)],
)
def test_lfu_decay_is_continuous_and_floored(elapsed, expected):
    assert effective_lfu(LFU_INIT, NOW, NOW + elapsed) == pytest.approx(expected, abs=1e-12)
    assert effective_lfu(4.0, NOW, NOW + DAY, decay_days=2.0) == 3.5


def test_lfu_reinforcement_decays_first_and_has_diminishing_returns():
    assert reinforce_lfu(6.0, NOW, NOW + 3 * DAY) == 7.0
    assert reinforce_lfu(4.0, NOW, NOW, 1.0) == 5.0
    assert reinforce_lfu(9.0, NOW, NOW) == 10.0
    assert reinforce_lfu(49.99, NOW, NOW) == LFU_MAX
    assert reinforce_lfu(LFU_MAX, NOW, NOW) == LFU_MAX
    assert reinforce_lfu(10.0, NOW, NOW + DAY, gain=3.0, decay_days=1.0,
                         alpha=0.5, init_val=5.0, max_val=9.5) == 9.5
    gains = [reinforce_lfu(score, NOW, NOW) - score for score in (5.0, 10.0, 25.0)]
    assert gains[0] > gains[1] > gains[2] > 0.0


def test_lfu_cooldown_applies_factor_after_decay():
    assert cool_down_lfu(10.0, NOW, NOW + 3 * DAY) == 4.5
    assert cool_down_lfu(10.0, NOW, NOW + DAY, decay_days=2.0, factor=0.25) == 2.375
    assert cool_down_lfu(1.0, NOW, NOW + 4 * DAY) == 0.0


def test_embeddings_use_float32_and_cosine_handles_edges():
    vector = (0.125, -0.3, 2.0)
    blob = pack_embedding(iter(vector))
    assert blob == array("f", vector).tobytes()
    assert unpack_embedding(blob) == pytest.approx(vector)
    assert pack_embedding([]) is pack_embedding(None) is None
    assert unpack_embedding(b"") is unpack_embedding(None) is None
    assert cosine_similarity((1.0, 2.0), (2.0, 4.0)) == pytest.approx(1.0)
    assert cosine_similarity((1.0, 2.0), (-2.0, -4.0)) == pytest.approx(-1.0)
    assert cosine_similarity((1.0, 0.0), (0.0, 1.0)) == 0.0
    assert cosine_similarity((1.0, 0.0), (0.0, 0.0)) == 0.0
    assert cosine_similarity((1.0, 0.0), (1.0,)) == 0.0
    assert cosine_similarity((), ()) == cosine_similarity(None, vector) == 0.0


def test_file_persistence_schema_metadata_and_connection_lifecycle(tmp_path):
    path = tmp_path / "nested" / "persona.db"
    store = PersonaStore(str(path))
    assert store.get_meta("missing", 42) == 42
    assert not store.is_share_stopped()
    store.set_meta("arbitrary", {"中文": [True, None, 1.5]})
    store.set_share_stopped(True)
    note = store.add_note("topic", "content", embedding=(0.5, 0.25), now=NOW)
    with store.connect() as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {"self_notes", "curiosities", "persona_meta", "persona_snapshots", "exploration_log"} <= tables
        row = db.execute("SELECT embedding, typeof(created_at) FROM self_notes").fetchone()
        assert tuple(row) == (pack_embedding((0.5, 0.25)), "real")
    with pytest.raises(sqlite3.ProgrammingError):
        db.execute("SELECT 1")
    store.close()

    reopened = PersonaStore(path)
    assert reopened.get_note(note["note_id"]) == note
    assert reopened.get_meta("arbitrary") == {"中文": [True, None, 1.5]}
    assert reopened.is_share_stopped()
    reopened.set_share_stopped(False)
    assert reopened.is_share_stopped() is False
    assert reopened.get_note("unknown") is None
    reopened.close()


def test_in_memory_store_persists_between_operations_and_closes():
    store = PersonaStore(":memory:")
    note = store.add_note("topic", "text", now=0.0)
    assert store.get_note(note["note_id"])["created_at"] == 0.0
    store.close()
    store.close()
    with pytest.raises(sqlite3.ProgrammingError):
        store.count_active_notes()


@pytest.mark.parametrize(
    ("topic", "content", "kwargs"),
    [(" ", "text", {}), (None, "text", {}), ("topic", "\t", {}),
     ("topic", "探" * (NOTE_MAX_CHARS + 1), {}), ("topic", "text", {"tier": "cold"}),
     ("topic", "text", {"origin": "serendipity"}), ("topic", "text", {"tier": "core_trait"}),
     ("topic", "text", {"lfu_score": -1.0}), ("topic", "text", {"lfu_score": float("nan")})],
    ids=["blank-topic", "missing-topic", "blank-content", "long-content", "tier", "origin",
         "unconfirmed-core", "negative-lfu", "nan-lfu"],
)
def test_add_note_validates_inputs_without_mutation(store, topic, content, kwargs):
    with pytest.raises(ValueError):
        store.add_note(topic, content, now=NOW, **kwargs)
    assert store.count_active_notes() == 0
    assert store.get_meta("activity_since_consolidation", 0) == 0


def test_touch_and_cooldown_update_timestamps_without_eager_decay(store):
    note = store.add_note("topic", "探" * NOTE_MAX_CHARS, now=NOW)
    note_id = note["note_id"]
    assert note["status"] == "active"
    assert note["lfu_score"] == LFU_INIT
    assert note["lfu_updated_at"] == note["created_at"] == note["updated_at"] == NOW
    assert note["confirmed_in_chat"] == 0
    assert store.list_active_notes("warm", now=NOW + 3 * DAY)[0]["effective_lfu"] == 4.0
    assert store.get_note(note_id) == note
    touched = store.touch_note(note_id, gain=1.0, confirm_in_chat=True, now=NOW + 3 * DAY)
    assert touched["lfu_score"] == 5.0
    assert touched["confirmed_in_chat"] == 1
    assert touched["lfu_updated_at"] == touched["updated_at"] == NOW + 3 * DAY
    touched_again = store.touch_note(note_id, now=NOW + 3 * DAY)
    assert touched_again["confirmed_in_chat"] == 1
    assert touched_again["lfu_score"] == 7.0
    cooled = store.cool_down_note(note_id, factor=0.25, now=NOW + 6 * DAY)
    assert cooled["lfu_score"] == 1.5
    assert cooled["lfu_updated_at"] == cooled["updated_at"] == NOW + 6 * DAY
    assert cooled["created_at"] == NOW
    assert store.get_note(note_id) == cooled
    assert store.get_meta("activity_since_consolidation") == 3
    with pytest.raises(ValueError):
        store.touch_note("unknown", now=NOW)
    with pytest.raises(ValueError):
        store.cool_down_note("unknown", now=NOW)
    with pytest.raises(ValueError):
        store.list_active_notes("cold", now=NOW)


def fill_core(store):
    oldest = store.add_note("old core", "text", tier="core_trait", confirmed_in_chat=True,
                            embedding=(1.0, 0.5), lfu_score=7.0, now=NOW - 9 * DAY)
    others = [store.add_note(f"core {i}", "text", tier="core_trait", confirmed_in_chat=True,
                             lfu_score=5.0 + i, now=NOW) for i in range(CORE_TRAIT_CAP - 1)]
    return oldest, others


@pytest.mark.parametrize("via_patch", [False, True])
def test_full_core_evicts_lowest_effective_lfu(store, via_patch):
    victim, others = fill_core(store)
    if via_patch:
        incoming = store.add_note("incoming", "text", confirmed_in_chat=True, now=NOW)
        result = store.apply_consolidation_patch({"promote": [incoming["note_id"]]}, now=NOW)
        assert result["promoted"] == 1
    else:
        incoming = store.add_note("incoming", "text", tier="core_trait", confirmed_in_chat=True, now=NOW)
    hot = store.list_hot(now=NOW)
    assert len(hot["core_traits"]) == CORE_TRAIT_CAP
    assert hot["active_focuses"] == []
    assert note_ids(hot["core_traits"])[0] == others[-1]["note_id"]
    assert incoming["note_id"] in note_ids(hot["core_traits"])
    assert store.get_note(victim["note_id"]) == {**victim, "tier": "warm", "updated_at": NOW}
    assert store.count_active_notes() == CORE_TRAIT_CAP + 1


def test_focus_protects_last_exploration_and_breaks_lfu_ties_by_age(store):
    independent = store.add_note("independent", "text", tier="active_focus", origin="exploration",
                                 lfu_score=1.0, expires_at=NOW + 7 * DAY, now=NOW - 5)
    oldest = store.set_active_focus("old", "text", origin="conversation", now=NOW)
    newest = store.set_active_focus("new", "text", origin="conversation", now=NOW)
    incoming = store.set_active_focus("incoming", "text", origin="conversation",
                                      confirmed_in_chat=True, embedding=(0.25,), now=NOW)
    assert incoming["expires_at"] == NOW + 7 * DAY
    assert incoming["confirmed_in_chat"] == 1
    assert incoming["embedding"] == (0.25,)
    focuses = store.list_hot(now=NOW)["active_focuses"]
    assert len(focuses) == ACTIVE_FOCUS_CAP
    assert set(note_ids(focuses)) == set(note_ids([independent, newest, incoming]))
    assert focuses[-1]["effective_lfu"] < focuses[0]["effective_lfu"]
    assert store.get_note(oldest["note_id"]) == {**oldest, "tier": "warm", "expires_at": None}


def test_focus_can_replace_an_exploration_slot_when_another_remains(store):
    weakest = store.add_note("weak", "text", origin="exploration", tier="active_focus", lfu_score=1, now=NOW)
    strongest = store.add_note("strong", "text", origin="exploration", tier="active_focus", lfu_score=7, now=NOW)
    store.set_active_focus("chat", "text", origin="conversation", now=NOW)
    store.set_active_focus("synthesis", "text", origin="synthesis", now=NOW)
    assert store.get_note(weakest["note_id"])["tier"] == "warm"
    assert store.get_note(strongest["note_id"])["tier"] == "active_focus"


def test_exploration_can_enter_when_all_focuses_are_from_conversation(store):
    original = [store.set_active_focus(str(i), "text", origin="conversation", now=NOW)
                for i in range(ACTIVE_FOCUS_CAP)]
    exploration = store.set_active_focus("exploration", "text", origin="exploration", now=NOW)
    assert store.get_note(original[0]["note_id"])["tier"] == "warm"
    assert exploration["note_id"] in note_ids(store.list_active_notes("active_focus", now=NOW))


def test_focus_expiry_is_inclusive_and_insertion_reuses_expired_slot(store):
    expiring = store.set_active_focus("expiring", "text", origin="exploration", ttl_days=1.0, now=NOW)
    permanent = store.add_note("permanent", "text", tier="active_focus", lfu_score=1, now=NOW)
    live = store.set_active_focus("live", "text", origin="conversation", now=NOW)
    assert store.expire_focuses(NOW + DAY - 0.001) == 0
    expiry = NOW + DAY
    new = store.set_active_focus("new", "text", origin="conversation", now=expiry)
    assert store.get_note(expiring["note_id"]) == {
        **expiring, "tier": "warm", "expires_at": None, "updated_at": expiry,
    }
    assert note_ids(store.list_active_notes("active_focus", now=expiry)) == note_ids([permanent, live, new])
    assert store.expire_focuses(NOW + 7 * DAY) == 1
    assert store.expire_focuses(NOW + 7 * DAY) == 0
    assert store.get_note(permanent["note_id"])["tier"] == "active_focus"


def test_warm_search_filters_status_tier_embedding_and_similarity(store):
    weak = store.add_note("tie weak", "text", embedding=(1, 0), lfu_score=5, now=NOW)
    strong = store.add_note("tie strong", "text", embedding=(2, 0), lfu_score=7, now=NOW)
    similar = store.add_note("similar", "text", embedding=(1, 1), lfu_score=50, now=NOW)
    for topic, vector in [("orthogonal", (0, 1)), ("opposite", (-1, 0)), ("mismatch", (1,)),
                          ("zero", (0, 0)), ("missing", None)]:
        store.add_note(topic, "text", embedding=vector, now=NOW)
    store.set_active_focus("hot", "text", origin="exploration", embedding=(1, 0), now=NOW)
    archived = store.add_note("archived", "text", embedding=(1, 0), now=NOW)
    store.apply_consolidation_patch({"retire": [archived["note_id"]]}, now=NOW)

    matches = store.search_warm((1, 0), now=NOW + 3 * DAY)
    assert note_ids(matches) == note_ids([strong, weak, similar])
    assert [note["similarity"] for note in matches] == pytest.approx([1, 1, 2 ** -0.5])
    assert [note["effective_lfu"] for note in matches] == [6, 4, 49]
    assert note_ids(store.search_warm((1, 0), limit=1, min_similarity=1.0, now=NOW)) == note_ids([strong])
    assert store.search_warm((1, 0), min_similarity=1.01, now=NOW) == []
    assert store.search_warm((1, 0), limit=0, now=NOW) == []
    assert store.search_warm(None, now=NOW) == store.search_warm([], now=NOW) == []
    assert store.count_active_notes() == 9


def test_snapshot_restores_all_note_fields_and_exact_embedding_bytes(store):
    warm = store.add_note("warm", "发现", embedding=(-0.0, 0.3), now=NOW)
    hot = store.set_active_focus("hot", "text", origin="exploration", now=NOW)
    old = store.add_note("archived", "text", embedding=(0.125, 2.5), now=NOW)
    store.apply_consolidation_patch({"retire": [old["note_id"]]}, now=NOW + 1)
    archived = store.get_note(old["note_id"])
    snapshot_id = store.create_snapshot("before changes", now=NOW + 2)
    with store.connect() as db:
        saved = db.execute("SELECT * FROM persona_snapshots WHERE snapshot_id = ?", (snapshot_id,)).fetchone()
        assert saved["reason"] == "before changes"
        assert saved["created_at"] == NOW + 2

    store.touch_note(warm["note_id"], confirm_in_chat=True, now=NOW + 3)
    store.expire_focuses(NOW + 7 * DAY)
    later = store.add_note("later", "text", now=NOW + 8 * DAY)
    store.add_curiosity("Unaffected?", now=NOW)
    assert store.rollback_snapshot(snapshot_id, now=NOW + 9 * DAY) == {"snapshot_id": snapshot_id, "restored": 3}
    assert [store.get_note(n["note_id"]) for n in (warm, hot, archived)] == [warm, hot, archived]
    assert store.get_note(later["note_id"]) is None
    assert store.get_meta("activity_since_consolidation") == 2
    assert len(store.list_curiosities()) == 1
    with store.connect() as db:
        blob = db.execute("SELECT embedding FROM self_notes WHERE note_id = ?", (warm["note_id"],)).fetchone()[0]
        assert blob == pack_embedding((-0.0, 0.3))
    with pytest.raises(ValueError, match="unknown persona snapshot"):
        store.rollback_snapshot(-1, now=NOW)


def test_restore_rolls_back_deleted_and_partially_inserted_rows_on_failure(store):
    first = store.add_note("first", "text", now=NOW)
    store.add_note("second", "text", now=NOW)
    snapshot = store.create_snapshot("before", now=NOW)
    store.touch_note(first["note_id"], now=NOW + 1)
    before = store.list_active_notes(now=NOW + 1)
    with store.connect() as db:
        payload = db.execute("SELECT payload_json FROM persona_snapshots").fetchone()[0]
        notes = json.loads(payload)
        notes[-1]["content"] = None
        db.execute("UPDATE persona_snapshots SET payload_json = ?", (json.dumps(notes),))
    with pytest.raises(sqlite3.IntegrityError):
        store.rollback_snapshot(snapshot, now=NOW + 1)
    assert store.list_active_notes(now=NOW + 1) == before


def merge_patch(sources, *, tier="warm", content="merged text"):
    return {"source_ids": note_ids(sources), "topic": "merged", "content": content, "tier": tier}


def test_consolidation_applies_all_operations_and_inherits_decayed_lfu(store):
    promote = store.set_active_focus("promote", "text", origin="exploration", confirmed_in_chat=True, now=NOW)
    demote = store.set_active_focus("demote", "text", origin="conversation", now=NOW)
    retire = store.add_note("retire", "text", now=NOW)
    first = store.add_note("old source", "text", lfu_score=9, confirmed_in_chat=True, now=NOW - 9 * DAY)
    second = store.add_note("fresh source", "text", lfu_score=7, now=NOW)

    class Embedder:
        def embed(self, content):
            assert content == "merged text"
            return (0.5, 1.0)

    result = store.apply_consolidation_patch({
        "promote": note_ids([promote]), "demote": note_ids([demote]), "retire": note_ids([retire]),
        "merge": [merge_patch([first, second], tier="core_trait")],
    }, embedder=Embedder(), now=NOW)
    assert result == {"snapshot_id": 1, "promoted": 1, "merged": 1, "demoted": 1, "retired": 1}
    merged, promoted = store.list_hot(now=NOW)["core_traits"]
    assert promoted["note_id"] == promote["note_id"]
    assert promoted["expires_at"] is None
    assert merged["origin"] == "synthesis"
    assert merged["confirmed_in_chat"] == 1
    assert merged["lfu_score"] == merged["effective_lfu"] == 7.0
    assert merged["lfu_updated_at"] == NOW
    assert merged["embedding"] == (0.5, 1.0)
    assert store.get_note(demote["note_id"]) == {**demote, "tier": "warm", "expires_at": None}
    assert [store.get_note(note_id)["status"] for note_id in note_ids([first, second, retire])] == ["archived"] * 3
    assert store.count_active_notes() == 3
    assert store.get_meta("activity_since_consolidation") == 0
    assert store.get_meta("last_consolidated_at") == NOW
    assert store.rollback_snapshot(result["snapshot_id"])["restored"] == 5
    assert store.get_note(merged["note_id"]) is None
    assert [store.get_note(n["note_id"]) for n in (promote, demote, retire, first, second)] == [
        promote, demote, retire, first, second,
    ]


def test_core_merge_uses_slot_freed_by_archived_source(store):
    victim, others = fill_core(store)
    warm = store.add_note("warm", "text", now=NOW)
    store.apply_consolidation_patch({"merge": [merge_patch([warm, others[-1]], tier="core_trait")]}, now=NOW)
    assert store.get_note(victim["note_id"])["tier"] == "core_trait"
    assert store.get_note(others[-1]["note_id"])["status"] == "archived"
    assert len(store.list_hot(now=NOW)["core_traits"]) == CORE_TRAIT_CAP


def test_core_merge_evicts_lowest_trait_when_no_source_frees_a_slot(store):
    victim, _ = fill_core(store)
    source = store.add_note("source", "text", confirmed_in_chat=True, now=NOW)
    other = store.add_note("other", "text", now=NOW)
    store.apply_consolidation_patch(
        {"merge": [merge_patch([source, other], tier="core_trait")]},
        embedder=lambda _: (0.25,), now=NOW,
    )
    assert store.get_note(victim["note_id"])["tier"] == "warm"
    traits = store.list_hot(now=NOW)["core_traits"]
    assert len(traits) == CORE_TRAIT_CAP
    assert next(trait for trait in traits if trait["origin"] == "synthesis")["embedding"] == (0.25,)


def test_warm_merge_with_unconfirmed_sources_and_no_embedder(store):
    notes = [store.add_note(f"source {i}", "text", lfu_score=i, now=NOW) for i in range(3)]
    store.apply_consolidation_patch({"merge": [merge_patch(notes)]}, now=NOW)
    merged, = store.list_active_notes(now=NOW)
    assert merged["confirmed_in_chat"] == 0
    assert merged["lfu_score"] == 2
    assert merged["embedding"] is None


@pytest.mark.parametrize("error", ["unconfirmed", "missing", "archived", "missing_source", "archived_source",
                                    "single_source", "duplicate_source", "long_content", "merge_tier",
                                    "unconfirmed_merge", "embedder", "late_retire"])
def test_invalid_patch_rolls_back_every_operation_and_snapshot(store, error):
    old_core, _ = fill_core(store)
    good = store.add_note("confirmed", "text", confirmed_in_chat=True, now=NOW)
    first = store.add_note("first", "text", now=NOW)
    second = store.add_note("second", "text", now=NOW)
    archived = store.add_note("archived", "text", now=NOW)
    store.apply_consolidation_patch({"retire": note_ids([archived])}, now=NOW)
    store.touch_note(first["note_id"], now=NOW)
    before = store.list_active_notes(now=NOW)
    snapshots = snapshot_count(store)
    patch = {"promote": note_ids([good])}
    merge = merge_patch([first, second])
    embedder = None
    exception = ValueError

    if error in ("unconfirmed", "missing", "archived"):
        patch["promote"].append({"unconfirmed": first["note_id"], "missing": "unknown",
                                 "archived": archived["note_id"]}[error])
    else:
        patch["merge"] = [merge]
        if error == "missing_source":
            merge["source_ids"][1] = "unknown"
        elif error == "archived_source":
            merge["source_ids"][1] = archived["note_id"]
        elif error == "single_source":
            merge["source_ids"].pop()
        elif error == "duplicate_source":
            merge["source_ids"][1] = first["note_id"]
        elif error == "long_content":
            merge["content"] = "字" * (NOTE_MAX_CHARS + 1)
        elif error == "merge_tier":
            merge["tier"] = "active_focus"
        elif error == "unconfirmed_merge":
            merge["tier"] = "core_trait"
        elif error == "embedder":
            exception = RuntimeError

            def embedder(_):
                raise RuntimeError("embedding service failed")
        elif error == "late_retire":
            patch["retire"] = ["unknown"]

    with pytest.raises(exception):
        store.apply_consolidation_patch(patch, embedder=embedder, now=NOW + 1)
    assert store.list_active_notes(now=NOW) == before
    assert store.get_note(old_core["note_id"])["tier"] == "core_trait"
    assert store.get_note(archived["note_id"])["status"] == "archived"
    assert snapshot_count(store) == snapshots
    assert store.get_meta("last_consolidated_at") == NOW
    assert store.get_meta("activity_since_consolidation") == 1


@pytest.mark.parametrize(("tier", "cap"), [("core_trait", CORE_TRAIT_CAP), ("active_focus", ACTIVE_FOCUS_CAP)])
def test_patch_checks_final_caps_even_if_rows_were_written_outside_api(store, tier, cap):
    for i in range(cap + 1):
        store.add_note(str(i), "text", confirmed_in_chat=True, now=NOW)
    with store.connect() as db:
        db.execute("UPDATE self_notes SET tier = ?", (tier,))
    with pytest.raises(ValueError, match="count exceeds"):
        store.apply_consolidation_patch({}, now=NOW)
    assert snapshot_count(store) == 0
    assert store.count_active_notes() == cap + 1


def test_consolidation_requires_activity_and_elapsed_interval(store):
    assert not store.needs_consolidation(now=NOW)
    for i in range(4):
        note = store.add_note(str(i), "text", now=NOW)
    assert not store.needs_consolidation(now=NOW + 10 * DAY)
    store.touch_note(note["note_id"], now=NOW)
    assert store.needs_consolidation(now=NOW)
    store.apply_consolidation_patch({}, now=NOW)
    assert not store.needs_consolidation(now=NOW + 10 * DAY)
    for _ in range(5):
        store.touch_note(note["note_id"], now=NOW + 1)
    assert not store.needs_consolidation(now=NOW + 3 * DAY - 0.001)
    assert store.needs_consolidation(now=NOW + 3 * DAY)
    assert store.needs_consolidation(now=NOW + DAY, interval_days=1.0, min_activity=5)
    assert not store.needs_consolidation(now=NOW + DAY, interval_days=1.0, min_activity=6)


def test_curiosity_deduplicates_pending_with_casefold_and_whitespace(store):
    first = store.add_curiosity("  Straße   sounds? ", context="original", now=NOW)
    assert first["question"] == "Straße   sounds?"
    duplicate = store.add_curiosity("STRASSE\tsounds?", context="other", origin="serendipity", now=NOW + 1)
    assert duplicate == first
    assert store.list_curiosities() == [first]


def test_curiosity_queue_overflow_fifo_origin_filter_and_finish(store):
    assert store.pop_next_curiosity() is None
    entries = [store.add_curiosity(f"Question {i}?", origin="conversation" if i < 5 else "serendipity",
                                   now=NOW) for i in range(CURIOSITY_QUEUE_CAP + 1)]
    assert store.list_curiosities() == entries[1:]
    assert store.list_curiosities("dropped") == [{**entries[0], "status": "dropped"}]
    assert store.pop_next_curiosity() == entries[1]
    assert store.pop_next_curiosity(origin="serendipity") == entries[5]
    assert store.pop_next_curiosity(origin="conversation") == entries[1]
    assert store.finish_curiosity(entries[1]["curiosity_id"], now=NOW + 1) == {
        **entries[1], "status": "done", "updated_at": NOW + 1,
    }
    dropped = store.finish_curiosity(entries[5]["curiosity_id"], status="dropped", now=NOW + 2)
    assert dropped["status"] == "dropped"
    assert store.pop_next_curiosity() == entries[2]
    assert store.pop_next_curiosity(origin="serendipity") == entries[6]
    assert len(store.list_curiosities("done")) == 1
    assert len(store.list_curiosities("dropped")) == 2


def test_curiosities_reject_invalid_questions_states_origins_and_ids(store):
    with pytest.raises(ValueError):
        store.add_curiosity("\n\t", now=NOW)
    with pytest.raises(ValueError):
        store.add_curiosity("Question?", origin="exploration", now=NOW)
    with pytest.raises(ValueError):
        store.pop_next_curiosity(origin="exploration")
    with pytest.raises(ValueError):
        store.list_curiosities("active")
    with pytest.raises(ValueError):
        store.finish_curiosity("unknown", now=NOW)
    item = store.add_curiosity("Question?", now=NOW)
    with pytest.raises(ValueError):
        store.finish_curiosity(item["curiosity_id"], status="pending", now=NOW)
    assert store.list_curiosities() == [item]


def test_search_budget_tracks_reservations_once_and_resets_per_day(store):
    day, tomorrow = "2026-12-12", "2026-12-13"
    assert not store.reserve_search_budget(day, 0, now=NOW)
    assert store.reserve_search_budget(day, 2, now=NOW)
    first_log = store.record_exploration_log(day, "search", query="  Straße\tMaps  ",
                                            url="https://example.com/", outcome="ok", now=NOW)
    assert store.reserve_search_budget(day, 2, now=NOW + 1)
    assert not store.reserve_search_budget(day, 2, now=NOW + 2)
    assert store.reserve_search_budget(tomorrow, 1, now=NOW + DAY)
    with store.connect() as db:
        row = db.execute("SELECT * FROM exploration_log WHERE log_id = ?", (first_log,)).fetchone()
        assert (row["url"], row["outcome"], row["created_at"]) == ("https://example.com/", "ok", NOW)
    assert not store.is_recent_query("STRASSE maps", now=NOW - 1)
    assert store.is_recent_query("strasse  maps", now=NOW + 72 * 3600)
    assert not store.is_recent_query("strasse maps", now=NOW + 72 * 3600 + 0.001)
    assert not store.is_recent_query("strasse", now=NOW)
    assert not store.is_recent_query(" ", now=NOW)
    assert store.is_recent_query("strasse MAPS", within_hours=0, now=NOW)


def test_budget_and_note_mutations_are_serialized_across_connections(store):
    def write(i):
        store.add_note(f"note {i}", "text", tier="core_trait", confirmed_in_chat=True, now=NOW)
        return store.reserve_search_budget("2026-12-12", 3, now=NOW)

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(write, range(12))) == 3
    assert store.get_meta("activity_since_consolidation") == 12
    assert store.count_active_notes() == 12
    assert len(store.list_hot(now=NOW)["core_traits"]) == CORE_TRAIT_CAP


def test_share_respects_opt_out_daily_cap_and_cross_day_cooldown(store):
    day, next_day = "2026-12-12", "2026-12-13"
    settings = {"daily_cap": 1, "cooldown_seconds": 60}
    assert store.can_share_now(day, now=NOW, **settings)
    assert not store.can_share_now(day, daily_cap=0, cooldown_seconds=0, now=NOW)
    store.set_share_stopped(True)
    assert not store.can_share_now(day, now=NOW, **settings)
    store.set_share_stopped(False)
    log_id = store.record_share(day, summary="Discovery", now=NOW)
    assert not store.can_share_now(day, now=NOW + 90, **settings)
    assert not store.can_share_now(next_day, now=NOW + 59.999, **settings)
    assert store.can_share_now(next_day, now=NOW + 60, **settings)
    assert store.can_share_now(day, daily_cap=2, cooldown_seconds=60, now=NOW + 60)
    with store.connect() as db:
        row = db.execute("SELECT day, kind, outcome, created_at FROM exploration_log WHERE log_id = ?",
                         (log_id,)).fetchone()
        assert tuple(row) == (day, "share", "Discovery", NOW)
