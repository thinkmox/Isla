"""Keep business dependencies out of the agent loop."""

import ast
from importlib.util import resolve_name
from pathlib import Path


LOOP = Path(__file__).resolve().parents[1] / "agent" / "loop.py"

CORE_ALLOWED_IMPORTS = {
    "__future__",
    "asyncio",
    "contextvars",
    "dataclasses",
    "datetime",
    "json",
    "logging",
    "time",
    "typing",
    "bus.events",
    "bus.queue",
    "agent.interrupt",
    "agent.outbound",
    "agent.multimodal",
    "agent.prompting",
    "agent.provider",
    "agent.session_store",
    "agent.tools.registry",
    "agent.plugins.base",
    "agent.plugins.loader",
    "agent.context_dehydration",
    "agent.expression_delivery",
}

# Existing dependencies at the time of sealing, including lazy and typing imports.
LEGACY_FROZEN_IMPORTS = {
    "agent.commands",
    "agent.compaction",
    "agent.consolidation",
    "agent.meme",
    "agent.memory.engine",
    "agent.plugins.builtin.alarm_plugin",
    "agent.plugins.builtin.compaction_plugin",
    "agent.plugins.builtin.consolidation_plugin",
    "agent.plugins.builtin.memory_plugin",
    "agent.plugins.builtin.scheduler_plugin",
    "agent.tools.share_recall",
    "agent.tools.user_background",
}

# Package imports like `from agent import commands` name modules in the aliases.
_ALLOWED_IMPORTS = CORE_ALLOWED_IMPORTS | LEGACY_FROZEN_IMPORTS
_PACKAGE_PREFIXES = {
    module.rsplit(".", depth)[0]
    for module in _ALLOWED_IMPORTS
    for depth in range(1, module.count(".") + 1)
}

FORBIDDEN_BUSINESS_IMPORTS = {
    "agent.autonomy",
    "agent.autonomy_attention",
    "agent.autonomy_boundary",
    "agent.autonomy_delivery",
    "agent.autonomy_profile",
    "agent.affect",
    "agent.self_state",
    "agent.self_expression",
    "agent.exploration",
    "agent.eventmail",
    "agent.interest_search",
    "agent.user_context",
    "agent.share_context",
    "feeds",
    "channels",
    "web",
}


def _import_targets(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, node.lineno
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = resolve_name("." * node.level + module, "agent")
            if module in _PACKAGE_PREFIXES:
                for alias in node.names:
                    yield f"{module}.{alias.name}", node.lineno
            else:
                yield module, node.lineno


def test_loop_imports_stay_within_architecture_boundary():
    tree = ast.parse(LOOP.read_text(encoding="utf-8"), filename=str(LOOP))
    imports = sorted(_import_targets(tree), key=lambda target: (target[1], target[0]))
    violations = []
    for module, line in imports:
        location = f"  agent/loop.py:{line}: {module}"
        if any(module == root or module.startswith(root + ".")
               for root in FORBIDDEN_BUSINESS_IMPORTS):
            violations.append(f"{location} (forbidden business import)")
        elif module not in _ALLOWED_IMPORTS:
            violations.append(f"{location} (outside the core and frozen legacy imports)")

    assert not violations, (
        "Agent loop dependency gate failed. Move business dependencies to a plugin "
        "and use the middleware hooks. Keep LEGACY_FROZEN_IMPORTS frozen.\n"
        + "\n".join(violations)
    )
