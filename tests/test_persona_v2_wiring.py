import asyncio
import json
import os
import time

import pytest

import main
from agent.autonomy import AutonomyStore, token_bound
from agent.config import Config
from agent.plugins.base import PluginContext, TurnHandle
from agent.plugins.builtin.persona_v2_plugin import REFLECT_SYSTEM
from agent.plugins.builtin.user_context_plugin import SYSTEM as USER_CONTEXT_SYSTEM
from agent.plugins.builtin.user_context_plugin import UserContextPlugin
from agent.prompting import (
    PromptAssembler,
    PromptBlock,
    behavior_rules_block,
    memory_block,
    persona_v2_block,
    session_context_block,
    user_context_block,
)
from agent.provider import LLMResponse
from agent.user_context import UserContext
from bus.events import InboundMessage
from bus.queue import MessageBus


PERSONA_DEFAULTS = {
    "persona_v2_enabled": False,
    "persona_v2_db_path": "data/persona.db",
    "persona_v2_exploration_enabled": False,
    "persona_v2_exploration_daily_cap": 2,
    "persona_v2_exploration_share_enabled": False,
    "persona_v2_exploration_share_daily_cap": 1,
    "persona_v2_exploration_share_cooldown_seconds": 14400,
    "persona_v2_exploration_quiet_hours": "",
}
VEDA = "Veda speaks with curiosity and care."
AGREEMENT = {
    "kind": "agreement", "key": "style", "body": "Use short paragraphs.",
    "quote": "Please always use short paragraphs.", "strength": "hard",
    "conflict_verdict": "clear", "lifetime": "persistent",
}


def write_config(workspace, **settings):
    path = workspace / "config.json"
    path.write_text(json.dumps({
        "provider": "qwen", "model": "test", "api_key": "test",
        "db_path": str(workspace / "data" / "isla.db"),
        **settings,
    }), encoding="utf-8")
    return path


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "WORKSPACE", tmp_path)
    monkeypatch.chdir(tmp_path)
    memory = tmp_path / "memory"
    memory.mkdir()
    (memory / "VEDA.md").write_text(VEDA, encoding="utf-8")
    return tmp_path


def test_config_persona_defaults_and_round_trip(tmp_path):
    config = Config.load(write_config(tmp_path))
    assert {key: getattr(config, key) for key in PERSONA_DEFAULTS} == PERSONA_DEFAULTS
    overrides = {
        "persona_v2_enabled": True,
        "persona_v2_db_path": "profiles/custom.db",
        "persona_v2_exploration_enabled": True,
        "persona_v2_exploration_daily_cap": 0,
        "persona_v2_exploration_share_enabled": True,
        "persona_v2_exploration_share_daily_cap": 0,
        "persona_v2_exploration_share_cooldown_seconds": 0,
        "persona_v2_exploration_quiet_hours": "23:00-07:00",
    }
    config = Config.load(write_config(tmp_path, user_context_mode="active", **overrides))
    assert {key: getattr(config, key) for key in overrides} == overrides
    assert config.user_context_mode == "active"


@pytest.mark.parametrize(("key", "bad_value"), [
    ("persona_v2_enabled", "false"),
    ("persona_v2_db_path", 42),
    ("persona_v2_exploration_enabled", 1),
    ("persona_v2_exploration_daily_cap", False),
    ("persona_v2_exploration_share_enabled", "true"),
    ("persona_v2_exploration_share_daily_cap", 1.5),
    ("persona_v2_exploration_share_cooldown_seconds", "14400"),
    ("persona_v2_exploration_quiet_hours", []),
    ("persona_v2_exploration_daily_cap", -1),
    ("persona_v2_exploration_share_daily_cap", -1),
    ("persona_v2_exploration_share_cooldown_seconds", -1),
])
def test_config_rejects_invalid_persona_values(tmp_path, key, bad_value):
    with pytest.raises(ValueError, match=rf"config\.{key} "):
        Config.load(write_config(tmp_path, **{key: bad_value}))


@pytest.mark.parametrize(("settings", "error"), [
    ({"persona_v2_enabled": True, "autonomy_profile_enabled": True},
     "persona_v2_enabled cannot be combined with legacy autonomy_profile_enabled"),
    ({"persona_v2_exploration_enabled": True},
     "persona_v2_exploration_enabled requires persona_v2_enabled"),
    ({"user_context_mode": "active"}, "user context requires autonomy_profile_enabled"),
])
def test_config_checks_persona_dependencies(tmp_path, settings, error):
    with pytest.raises(ValueError, match=error):
        Config.load(write_config(tmp_path, **settings))


class OfflineProvider:
    def __init__(self, **kwargs):
        self.calls = []

    async def chat(self, *, messages, system, **kwargs):
        self.calls.append((system, messages))
        if system == USER_CONTEXT_SYSTEM:
            payload = json.loads(messages[0]["content"])
            assert payload["contract"] == VEDA
            return LLMResponse(json.dumps({"changes": [AGREEMENT]}))
        if system == REFLECT_SYSTEM:
            payload = json.loads(messages[0]["content"])
            assert payload["veda"] == VEDA
            return LLMResponse("{}")
        return LLMResponse("I’ll keep it concise.")


class OfflineEmbeddingClient:
    def __init__(self, *, dimensions, **kwargs):
        self.identity = f"test:{dimensions}"
        self.vector = (1.0, 0.0)

    def embed_batch(self, texts):
        return [self.vector for _ in texts]


def test_render_user_only_reuses_applicability_and_budgets(tmp_path):
    service = UserContext(AutonomyStore(tmp_path / "autonomy.db"))
    assert service.render_user_only("cli:reader") == (
        "", {"total": 0, "agreements": 0, "overview": 0},
    )
    changes = [
        AGREEMENT,
        {**AGREEMENT, "key": "examples", "strength": "soft", "scope": "technical",
         "body": "Use examples."},
        {**AGREEMENT, "key": "too_long", "strength": "soft", "body": "例" * 199},
        {"kind": "fact", "key": "occupation", "body": "Software engineer.",
         "quote": "I work in software.", "overview": True},
        {"kind": "fact", "key": "field", "body": "例" * 67,
         "quote": "I work in software.", "overview": True},
    ]
    service.update(
        "cli:reader", changes, expected_version=0, request="preferences",
        source="cli:default", message=AGREEMENT["quote"] + " I work in software.",
    )
    assert "Use examples." not in service.render_user_only("cli:reader")[0]
    text, report = service.render_user_only(
        "cli:reader", scope="technical", applicable_keys=("too_long",),
    )
    assert text == (
        "# Applicable user agreements\nUse short paragraphs.\nUse examples.\n\n"
        "# User overview (background only; use when relevant)\nSoftware engineer."
    )
    assert report == {
        "total": token_bound(text),
        "agreements": token_bound("Use short paragraphs.\nUse examples."),
        "overview": token_bound("Software engineer."),
    }


def test_user_context_plugin_standalone(tmp_path):
    service = UserContext(AutonomyStore(tmp_path / "autonomy.db"))
    provider = OfflineProvider()
    plugin = UserContextPlugin(service, mode="active", standalone=True, contract_provider=lambda: VEDA)
    msg = InboundMessage(channel="cli", chat_id="default", sender="reader", content=AGREEMENT["quote"])
    turn = TurnHandle(msg=msg, session_key=msg.session_key, channel=msg.channel,
                      history=[], seqs=[], ctx={"autonomy_persona": "preserve"})

    async def run():
        plugin.initialize(PluginContext(bus=MessageBus(), provider=provider, model="test", max_tokens=512))
        try:
            await plugin.before_turn(turn)
        finally:
            await plugin.after_turn(turn)

    asyncio.run(run())
    text, report = service.render_user_only("cli:reader")
    assert text == "# Applicable user agreements\nUse short paragraphs."
    assert turn.ctx["user_context_block"] == text
    assert turn.ctx["user_context_shadow_report"]["total"] == report["total"]
    assert turn.ctx["autonomy_persona"] == "preserve"
    assert len(provider.calls) == 1


def test_prompt_order_and_request_local_split():
    veda = PromptBlock("veda", 10, lambda ctx: VEDA)
    persona = persona_v2_block()
    user = user_context_block()
    memory = memory_block()
    rules = behavior_rules_block("Rules marker")
    session = session_context_block()
    blocks = [veda, persona, user, memory, rules, session]
    assert [(block.label, block.priority) for block in blocks] == [
        ("veda", 10), ("persona_v2", 15), ("user_context", 25), ("memory", 50),
        ("behavior_rules", 100), ("session_context", 200),
    ]
    prompts = PromptAssembler()
    for block in reversed(blocks):
        prompts.add(block)
    ctx = dict(persona_v2="Persona marker", user_context_block="User marker", memory_block="Memory marker")
    assert prompts.render_system(ctx) == "\n\n".join(block.render_block(ctx) for block in blocks)
    stable, local = prompts.render_request(ctx)
    assert stable.startswith(VEDA + "\n\nRules marker")
    assert local.startswith("Persona marker\n\nUser marker\n\nMemory marker\n\n")
    assert VEDA not in local
    assert stable == prompts.render_request({})[0]


def test_build_agent_persona_requires_embedding(workspace):
    config = write_config(workspace, persona_v2_enabled=True)
    with pytest.raises(ValueError, match="persona_v2_enabled requires embedding_api_key configured"):
        main.build_agent(config)
    assert not (workspace / "data" / "persona.db").exists()


def test_build_agent_default_keeps_legacy_prompt(workspace, monkeypatch):
    monkeypatch.setattr(main, "LLMProvider", OfflineProvider)
    memory = workspace / "memory"
    (memory / "SELF.md").write_text("Legacy SELF marker", encoding="utf-8")
    (memory / "MEMORY.md").write_text("Legacy MEMORY marker", encoding="utf-8")
    config = write_config(workspace)

    async def run():
        loop, bus = main.build_agent(config)
        try:
            reply = await loop.handle_message(InboundMessage(
                channel="cli", chat_id="default", sender="reader", content="Hello",
            ))
            await loop.drain_post_turn()
            assert reply.text
            stable, _ = loop.provider.calls[0]
            assert stable.startswith(VEDA)
            assert "Legacy SELF marker" in stable and "Legacy MEMORY marker" in stable
            assert {"persona_v2", "persona_exploration", "user_context"}.isdisjoint(
                plugin.name for plugin in loop._plugins.plugins
            )
        finally:
            loop.stop()
            bus.stop()
            loop.session_store.close()
            loop.compaction.store.close()

    asyncio.run(run())
    assert not (workspace / "data" / "persona.db").exists()


@pytest.mark.parametrize("sidecar_async", [False, True])
def test_build_agent_persona_complete_turn(workspace, monkeypatch, caplog, sidecar_async):
    monkeypatch.setattr(main, "EmbeddingClient", OfflineEmbeddingClient)
    monkeypatch.setattr(main, "LLMProvider", OfflineProvider)
    memory = workspace / "memory"
    (memory / "SELF.md").write_text("Legacy SELF marker", encoding="utf-8")
    (memory / "MEMORY.md").write_text("Legacy MEMORY marker", encoding="utf-8")
    stale = time.time() - 4 * 86400
    for name in ("SELF.md", "MEMORY.md"):
        os.utime(memory / name, (stale, stale))
    config = write_config(
        workspace, persona_v2_enabled=True, persona_v2_db_path="profiles/persona.db",
        persona_v2_exploration_enabled=True, persona_v2_exploration_daily_cap=3,
        persona_v2_exploration_share_enabled=True, persona_v2_exploration_share_daily_cap=2,
        persona_v2_exploration_share_cooldown_seconds=900,
        persona_v2_exploration_quiet_hours="23:00-07:00",
        user_context_mode="active", embedding_api_key="offline", embedding_dimensions=2,
        web_search_enabled=True, schedule_targets=["cli:default"], wake_enabled=True,
        autonomy_review_enabled=True, autonomy_communication_enabled=True, exploration_enabled=True,
        affect_enabled=True, expression_v2_enabled=True, natural_expression_enabled=True,
        self_state_enabled=True, persona_evolution_enabled=True, persona_drift_watch_enabled=True,
        consolidation_every_turns=1, sidecar_async_enabled=sidecar_async,
    )

    async def run():
        loop, bus = main.build_agent(config)
        try:
            plugins = {plugin.name: plugin for plugin in loop._plugins.plugins}
            persona = plugins["persona_v2"]
            exploration = plugins["persona_exploration"]
            user_context = plugins["user_context"]
            consolidation = plugins["consolidation"]
            assert user_context.standalone and user_context.profile is None
            assert loop.tools._tools["user_background"].service is user_context.service
            assert {
                "autonomy_review", "autonomy_attention", "autonomy_delivery_boundary", "exploration",
            }.isdisjoint(plugins)
            assert persona.store.db_path == workspace / "profiles" / "persona.db"
            assert persona.defer_to_post_turn is sidecar_async
            assert exploration.store is persona.store
            assert exploration.embedder is persona.embedder
            assert exploration.search_tool is loop.tools._tools["web_search"]
            assert exploration.fetch_tool is loop.tools._tools["web_fetch"]
            assert exploration.share_targets == ("cli:default",)
            assert exploration.daily_search_cap == 3
            assert exploration.share_enabled and exploration.share_daily_cap == 2
            assert exploration.share_cooldown_seconds == 900
            assert exploration.quiet_hours == "23:00-07:00"
            assert consolidation._every == 0
            assert not consolidation.persona_evolution_enabled
            assert not consolidation.persona_drift_watch_enabled
            assert plugins["wake"]._affect_store is None
            persona.store.add_note("Typography", "Persona warm marker", embedding=(1.0, 0.0))

            reply = await loop.handle_message(InboundMessage(
                channel="cli", chat_id="default", sender="reader", content=AGREEMENT["quote"],
            ))
            await loop.drain_post_turn()
            assert reply.text == "I’ll keep it concise."
            calls = loop.provider.calls
            assert len(calls) == 3
            assert calls[0][0] == USER_CONTEXT_SYSTEM
            stable, messages = calls[1]
            assert stable.startswith(VEDA)
            assert "Persona warm marker" not in stable and AGREEMENT["body"] not in stable
            local = "\n".join(message["content"] for message in messages)
            assert "Persona warm marker" in local and AGREEMENT["body"] in local
            assert local.index("Persona warm marker") < local.index(AGREEMENT["body"])
            assert "Legacy SELF marker" not in stable + local
            assert "Legacy MEMORY marker" not in stable + local
            assert calls[2][0] == REFLECT_SYSTEM
        finally:
            loop.stop()
            bus.stop()
            loop.session_store.close()
            loop.compaction.store.close()
            loop.memory.store.close()

    asyncio.run(run())
    assert not (memory / "ROLE_CONTRACT.md").exists()
    assert not (memory / "persona_drift.jsonl").exists()
    assert not (workspace / "data" / "affect.db").exists()
    assert (memory / "SELF.md").read_text(encoding="utf-8") == "Legacy SELF marker"
    assert (memory / "MEMORY.md").read_text(encoding="utf-8") == "Legacy MEMORY marker"
    assert not [record for record in caplog.records if record.levelname in {"WARNING", "ERROR"}]
