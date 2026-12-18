from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from agent.autonomy import AutonomyStore
from agent.autonomy_attention import current_attention
from agent.plugins.builtin.autonomy_attention_plugin import AutonomyAttentionPlugin
from agent.self_state import SelfStateStore


@pytest.mark.parametrize(("status_order", "victim_index"), [
    (["expressed"] * 8, 0),
    (["expressed", "fading"] + ["simmering"] * 6, 1),
    (["simmering"] * 7 + ["expressed"], 7),
    (["simmering"] * 8, None),
])
def test_capacity_recycles_old_shares_and_protects_active_priority(
        tmp_path, status_order, victim_index):
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    authority = AutonomyStore(tmp_path / "authority.db")
    states = SelfStateStore(tmp_path / "self_states.db")
    plugin = AutonomyAttentionPlugin(SimpleNamespace(authority=authority), states)
    existing_ids = []
    for index, status in enumerate(status_order):
        updated_at = now.timestamp() - 100 + index
        row = states.create_state(
            content=f"Existing thought {index}", origin="feed", now=updated_at,
            metadata={"experience_ids": [100 + index], "attention_priority": 0.8},
            dedup=False)
        sid = row["state_id"]
        existing_ids.append(sid)
        states.update_state(sid, status="simmering", now=updated_at)
        if status == "expressed":
            states.update_state(sid, status="active", now=updated_at)
            states.mark_expressed(sid, now=updated_at)
        elif status == "fading":
            states.update_state(sid, status="fading", now=updated_at)

    content = "A fresh discovery"
    plugin.apply({"attention": [{"content": content, "reason": "A new angle",
                                 "priority": 0.45}]},
                 1, content, now, current_attention(states), origin="feed")

    live = current_attention(states)
    assert len(live) == 8
    dropped = states.list_states(status="dropped")
    if victim_index is None:
        assert dropped == []
        assert all(row["content"] != content for row in live)
    else:
        assert [row["state_id"] for row in dropped] == [existing_ids[victim_index]]
        assert dropped[0]["metadata"]["replaced_by_experience"] == 1
        assert any(row["content"] == content and row["status"] == "simmering"
                   for row in live)
