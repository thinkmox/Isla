"""Local checks for the release CLI, which is outside the production payload."""

import os
import stat
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools import release_context_dehydration as release


@pytest.mark.parametrize(("directory", "file"), [("data", "memory"), ("memory", "data")])
def test_run_smoke_cleans_existing_data_and_memory(tmp_path, monkeypatch, directory, file):
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setattr(release, "ROOT", root)

    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / directory).mkdir()
    (stage / directory / "pytest-output").write_bytes(b"stale")
    (stage / file).write_bytes(b"stale")

    def check_smoke_directories(*args, cwd, **kwargs):
        assert cwd == stage
        for name in ("data", "memory"):
            path = stage / name
            assert list(path.iterdir()) == []
            if os.name != "nt":
                assert stat.S_IMODE(path.stat().st_mode) == 0o700

    smoke_command = Mock(side_effect=check_smoke_directories)
    monkeypatch.setattr(release, "run_remote_command", smoke_command)

    release.run_smoke(stage, b"{}")

    smoke_command.assert_called_once()
    assert list(stage.iterdir()) == []


def test_normalize_lf_preserves_other_bytes():
    raw = b"one\r\ntwo\nthree\r\nfour\r\xff"
    assert release.normalize_lf(raw) == b"one\ntwo\nthree\nfour\r\xff"
    assert release.normalize_lf(b"") == b""


@pytest.mark.parametrize(("mode", "memory", "exit_code"), [
    (None, "legacy memory", None),
    ("active", "", None),
    ("active", "legacy memory", 29),
])
def test_smoke_checks_exploration_memory_in_active_mode(monkeypatch, mode, memory, exit_code):
    profile = SimpleNamespace()
    if mode is not None:
        profile.user_context_mode = mode
    plugins = [
        SimpleNamespace(name="autonomy_attention", defer_to_post_turn=True),
        SimpleNamespace(name="exploration", defer_to_post_turn=True, _memory_reader=lambda: memory),
        SimpleNamespace(name="user_context", fast_gate_enabled=True),
    ]
    loop = SimpleNamespace(
        _context_projection_enabled=True, _conversation_isolation_enabled=True,
        _sidecar_async_enabled=True, _dehydrator=object(), _plugins=SimpleNamespace(plugins=plugins),
        consolidation=profile, stop=Mock(),
        compaction=SimpleNamespace(config=SimpleNamespace(min_saving_tokens=4000)),
    )
    bus = SimpleNamespace(stop=Mock())
    monkeypatch.setitem(sys.modules, "main", SimpleNamespace(build_agent=lambda path: (loop, bus)))
    monkeypatch.setattr(sys, "path", sys.path[:])

    if exit_code is None:
        exec(release.SMOKE_SCRIPT, {})
    else:
        with pytest.raises(SystemExit) as exc:
            exec(release.SMOKE_SCRIPT, {})
        assert exc.value.code == exit_code
    loop.stop.assert_called_once()
    bus.stop.assert_called_once()


def test_release_file_lists_cover_runtime_and_installed_tests():
    assert release.BASELINE_REV == "2debfe79b8a79b39c8a7ebd56a2832aca3efe046"
    assert len(release.MODIFIED_FILES) == 24
    assert set(release.MODIFIED_FILES) == {
        "agent/compaction.py",
        "agent/config.py",
        "agent/context_dehydration.py",
        "agent/history_terms.py",
        "agent/loop.py",
        "agent/memory/engine.py",
        "agent/memory_gate.py",
        "agent/plugins/base.py",
        "agent/plugins/builtin/autonomy_attention_plugin.py",
        "agent/plugins/builtin/autonomy_plugin.py",
        "agent/plugins/builtin/compaction_plugin.py",
        "agent/plugins/builtin/consolidation_plugin.py",
        "agent/plugins/builtin/exploration_plugin.py",
        "agent/plugins/builtin/memory_plugin.py",
        "agent/plugins/builtin/user_context_plugin.py",
        "agent/plugins/loader.py",
        "agent/prompting.py",
        "agent/provider.py",
        "agent/session_store.py",
        "agent/tools/history_recall.py",
        "config.example.json",
        "main.py",
        "tests/test_context_dehydration.py",
        "tests/test_memory_gate.py",
    }
    assert len(set(release.CODE_FILES)) == 22
    assert len(set(release.RELEASE_FILES)) == 25
    assert release.ADDITIVE_FILES == ("tests/test_sidecar_optimization.py",)
    assert "tests/test_sidecar_optimization.py" in release.REQUIRED_TESTS
    assert "tests/test_night28_exploration_plugin.py" in release.STAGE_TESTS
    assert set(release.MODIFIED_FILES).isdisjoint(release.ADDITIVE_FILES)
    assert set(release.RELEASE_FILES) == set(release.MODIFIED_FILES) | set(release.ADDITIVE_FILES)
    assert set(release.CODE_FILES) == set(release.RELEASE_FILES) - set(release.TEST_FILES)
    assert set(release.TEST_FILES) <= set(release.REQUIRED_TESTS)
    assert set(release.STAGE_SUPPORT_FILES).isdisjoint(release.RELEASE_FILES)
    assert "config.json" not in release.RELEASE_FILES


@pytest.fixture
def manifest():
    digest = "a" * 64
    return {
        "stage": "/tmp/isla-context-dehydration-20261125T120000123456Z",
        "git_head": "b" * 40,
        "baseline_raw_sha256": dict.fromkeys(release.MODIFIED_FILES, digest),
        "baseline_lf_sha256": dict.fromkeys(release.MODIFIED_FILES, digest),
        "release_sha256": dict.fromkeys(release.RELEASE_FILES, digest),
        "config_sha256": digest,
        "pytest": {"returncode": 0, "files": list(release.REQUIRED_TESTS)},
        "smoke_check_pass": True,
    }


def test_manifest_accepts_passed_checks_and_optional_tests(manifest):
    release.validate_manifest(manifest)
    manifest["pytest"]["files"] = list(release.STAGE_TESTS)
    release.validate_manifest(manifest)


@pytest.mark.parametrize(("field", "value"), [
    ("stage", "/tmp/isla-context-dehydration-../other"),
    ("git_head", "c69a934"),
    ("config_sha256", "z" * 64),
    ("pytest", {"returncode": 0, "files": list(release.TEST_FILES)}),
    ("pytest", {"returncode": 1, "files": list(release.REQUIRED_TESTS)}),
    ("smoke_check_pass", False),
])
def test_manifest_rejects_invalid_field(manifest, field, value):
    manifest[field] = value
    with pytest.raises(release.ReleaseError):
        release.validate_manifest(manifest)


@pytest.mark.parametrize("field", ["baseline_raw_sha256", "baseline_lf_sha256", "release_sha256"])
def test_manifest_rejects_incomplete_hash_map(manifest, field):
    del manifest[field]["main.py"]
    with pytest.raises(release.ReleaseError):
        release.validate_manifest(manifest)


def test_manifest_rejects_extra_paths(manifest):
    manifest["release_sha256"]["../config.json"] = "a" * 64
    with pytest.raises(release.ReleaseError):
        release.validate_manifest(manifest)
