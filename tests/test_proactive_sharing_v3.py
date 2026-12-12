"""Proactive sharing v3 regression tests (M1 slot ratchet, M2 pacing/top-K, M3 rewrite, M4 prompt)."""
from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from agent.affect import AffectStore
from agent.autonomy import AutonomyStore
from agent.autonomy_profile import VersionedProfileStore
from agent.config import Config
from agent.consolidation import ProfileStore
from agent.eventmail import EventMailStore
from agent.expression_delivery import ExpressionDeliveryLedger
from agent.plugins.base import PluginContext
from agent.plugins.builtin.autonomy_attention_plugin import AutonomyAttentionPlugin
from agent.plugins.builtin.wake_plugin import WakePlugin
from agent.proactive_governance import ProactiveGovernance
from agent.self_expression import (
    NATURAL_EXPRESSION_SYSTEM,
    build_expression_prompt,
)
from agent.self_state import SelfStateStore
from agent.wake import WakeState

BASE = time.mktime(time.strptime("2026-12-12 12:00:00", "%Y-%m-%d %H:%M:%S"))
OLD = BASE - 25 * 3600
TARGET = "qqbot:c2c:owner"

REACTION_OK = (
    "<entry_reaction>\n"
    "noticed: yes\n"
    "noticed_why: 有意思的技术切口\n"
    "stance: 17亿行机器证明但人读不懂挺值得聊\n"
    "doubt: 这算真正被人类证明了吗\n"
    "memory_link: none\n"
    "related_memory_ids: \n"
    "continue_thinking: yes\n"
    "expression_motive: self_reaction\n"
    "</entry_reaction>"
)
REACTION_SKIP = (
    "<entry_reaction>\n"
    "noticed: no\n"
    "noticed_why: 无感\n"
    "stance: \n"
    "doubt: \n"
    "memory_link: none\n"
    "related_memory_ids: \n"
    "continue_thinking: no\n"
    "expression_motive: none\n"
    "</entry_reaction>"
)


class _Bus:
    def __init__(self) -> None:
        self.inbound = []

    async def publish_inbound(self, msg) -> None:
        self.inbound.append(msg)


class _Provider:
    streams_deltas = False

    def __init__(self, reactions=(), drafts=()) -> None:
        self.reactions = list(reactions)
        self.drafts = list(drafts)
        self.calls = []

    async def chat(self, *, messages, tools, model, max_tokens, system, **kwargs):
        prompt = messages[-1]["content"]
        self.calls.append({"prompt": prompt, "system": system})
        if system == NATURAL_EXPRESSION_SYSTEM:
            text = self.drafts.pop(0) if self.drafts else "谷歌今天放了个17亿行的Lean证明，机器验过但人读不懂，你觉得这算被证明了吗？"
        else:
            text = self.reactions.pop(0) if self.reactions else REACTION_OK
        return SimpleNamespace(tool_calls=None, content=text)


def _make_wake(tmp_path, *, provider, min_interval=0, daily_cap=4, items=None):
    mail = EventMailStore(tmp_path / "eventmail.db")
    if items is None:
        items = [
            ("谷歌用AI发布17.8亿行Lean代码证明", "解决余氏对称Q稳定性猜想"),
            ("马斯克警告数据中心债务危机", "算力资本开支与融资成本错配"),
            ("OpenAI发布新模型", "多模态推理更新"),
        ]
    events = [
        {
            "event_id": f"ev-{idx}",
            "revision": "1",
            "title": title,
            "summary": summary,
            "url": f"https://example.com/{idx}",
        }
        for idx, (title, summary) in enumerate(items, 1)
    ]
    mail.submit_content("feeds:zhihu_hot", "batch-1", events, now=OLD)
    affect = AffectStore(tmp_path / "affect.db")
    states = SelfStateStore(tmp_path / "states.db")
    ledger = ExpressionDeliveryLedger(tmp_path / "ledger.db")
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=0, clock=lambda: BASE)
    plugin = WakePlugin(
        targets=[TARGET],
        governance=gov,
        wake_state=WakeState(tmp_path / "wake.db"),
        eventmail=mail,
        daily_cap=daily_cap,
        wake_min_interval_seconds=min_interval,
        residence_hours=0,
        serendipity_every=0,
        clock=lambda: BASE,
        expression_v2_enabled=True,
        natural_expression_enabled=True,
        affect_enabled=True,
        affect_store=affect,
        self_state_store=states,
        delivery_ledger=ledger,
        expression_log_path=tmp_path / "expr.jsonl",
    )
    plugin.initialize(PluginContext(bus=_Bus(), provider=provider, model="test-model", max_tokens=512))
    return plugin, states, ledger


def test_m1_attention_evicts_high_priority_expressed_slot_for_lower_priority_new_item(tmp_path):
    """8 full expressed slots (0.70..0.88) must not block a new 0.45 feed item."""
    contract = tmp_path / "ROLE_CONTRACT.md"
    contract.write_text("# Role Contract\nBe honest.\n", encoding="utf-8")
    (tmp_path / "SELF.md").write_text("# Self\nIsla.\n", encoding="utf-8")
    profile = VersionedProfileStore(
        ProfileStore(tmp_path / "MEMORY.md", tmp_path / "SELF.md", tmp_path / "backups"),
        AutonomyStore(tmp_path / "autonomy.db"),
        contract,
    )
    states = SelfStateStore(tmp_path / "states.db")
    plugin = AutonomyAttentionPlugin(profile, states)
    plugin.initialize(PluginContext(bus=_Bus(), provider=_Provider(), model="m", max_tokens=256))

    now_dt = datetime.fromtimestamp(BASE, tz=timezone.utc)
    for idx in range(8):
        st = states.create_state(
            content=f"old expressed topic {idx}",
            stance="old stance",
            origin="feed",
            source_ref=f"experience:{idx + 1}:0",
            metadata={"experience_ids": [idx + 1], "attention_priority": 0.70 + idx * 0.02},
            now=BASE - 86400 * (idx + 1),
            dedup=False,
        )
        states.update_state(st["state_id"], status="simmering", now=BASE - 86400 * (idx + 1))
        states.update_state(st["state_id"], status="active", now=BASE - 86400 * (idx + 1))
        states.update_state(st["state_id"], status="expressed", now=BASE - 86400 * (idx + 1))

    existing = states.list_states()
    assert len(existing) == 8
    draft = {
        "attention": [{
            "content": "谷歌17.8亿行Lean代码证明",
            "stance": "机器验证但人看不懂很有意思",
            "reason": "核心AI数学话题",
            "priority": 0.45,
            "focus": {"subject": "self", "attraction": "17.8亿行人类不可读"},
        }],
        "retire_ids": [],
        "relationship": [],
    }
    plugin.apply(draft, 999, "谷歌17.8亿行Lean代码证明", now_dt, existing, origin="feed")

    live = [s for s in states.list_states() if s["status"] != "dropped"]
    assert len(live) == 8
    assert any(999 in (s.get("metadata") or {}).get("experience_ids", []) for s in live)


def test_m2_wake_min_interval_config_and_pacing(tmp_path):
    """wake_min_interval_seconds validates cleanly and throttles rapid consecutive shares."""
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        '{"provider": "deepseek", "model": "deepseek-flash", "api_key": "k", "wake_min_interval_seconds": 10800}',
        encoding="utf-8",
    )
    cfg = Config.load(str(cfg_path))
    assert cfg.wake_min_interval_seconds == 10800

    cfg_zero = tmp_path / "config0.json"
    cfg_zero.write_text(
        '{"provider": "deepseek", "model": "deepseek-flash", "api_key": "k", "wake_min_interval_seconds": 0}',
        encoding="utf-8",
    )
    assert Config.load(str(cfg_zero)).wake_min_interval_seconds == 0

    provider = _Provider(reactions=[REACTION_OK, REACTION_OK])
    items = [(f"AI 话题 {i}", f"技术摘要 {i}") for i in range(6)]
    plugin, _states, _ledger = _make_wake(tmp_path, provider=provider, min_interval=10800, items=items)
    assert asyncio.run(plugin.tick(BASE)) == 1
    expr_id = plugin._ctx.bus.inbound[0].metadata["expression_id"]
    asyncio.run(plugin._on_delivery_receipt(expr_id, "delivered"))

    # Within 3 hours -> blocked by interval cooldown
    assert asyncio.run(plugin.tick(BASE + 3600)) == 0
    # After 3 hours -> allowed again
    assert asyncio.run(plugin.tick(BASE + 10801)) == 1


def test_m2_topk_fallback_shares_second_candidate_when_first_not_noticed(tmp_path):
    """If top-1 candidate is not_noticed, WakePlugin falls through to top-2 in the same tick."""
    provider = _Provider(reactions=[REACTION_SKIP, REACTION_OK])
    plugin, _states, _ledger = _make_wake(tmp_path, provider=provider)
    assert asyncio.run(plugin.tick(BASE)) == 1
    assert len(plugin._ctx.bus.inbound) == 1


def test_m3_targeted_rewrite_recovers_rejected_draft(tmp_path):
    """When first draft violates check_expression, one targeted rewrite recovers and sends."""
    dirty = "我们之前提到的那个Lean证明又出事了。"
    clean = "谷歌今天放了个17.8亿行的Lean证明，机器验过但人根本读不完，你觉得这算真正被证明了吗？"
    provider = _Provider(reactions=[REACTION_OK], drafts=[dirty, clean])
    plugin, _states, _ledger = _make_wake(tmp_path, provider=provider)
    assert asyncio.run(plugin.tick(BASE)) == 1
    assert len(plugin._ctx.bus.inbound) == 1
    assert "17.8亿行" in plugin._ctx.bus.inbound[0].content
    natural_calls = [c for c in provider.calls if c["system"] == NATURAL_EXPRESSION_SYSTEM]
    assert len(natural_calls) == 2


def test_m4_prompt_includes_casual_topic_and_anti_repetition_guidance():
    prompt = build_expression_prompt(
        content="17.8亿行Lean证明人类读不懂",
        title="谷歌用AI发布17.8亿行Lean代码证明",
        summary="宣称解决余氏对称Q稳定性猜想",
        recent_shares="「旧话题」你说过：「刚看到一条离职纠纷，细节挺离谱的」",
        current_time="2026-12-12 16:00 周六",
    )
    assert "60–160" in NATURAL_EXPRESSION_SYSTEM and "QQ" in NATURAL_EXPRESSION_SYSTEM
    assert "避开" in prompt or "重复" in prompt
