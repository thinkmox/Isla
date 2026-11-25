"""Local checks for the release CLI, which is outside the production payload."""

import os
import stat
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


def test_release_file_lists_cover_runtime_and_installed_tests():
    assert len(set(release.MODIFIED_FILES)) == 14
    assert set(release.MODIFIED_FILES) == {
        "agent/compaction.py",
        "agent/config.py",
        "agent/loop.py",
        "agent/memory/engine.py",
        "agent/plugins/base.py",
        "agent/plugins/builtin/compaction_plugin.py",
        "agent/plugins/builtin/consolidation_plugin.py",
        "agent/plugins/builtin/memory_plugin.py",
        "agent/prompting.py",
        "agent/provider.py",
        "agent/session_store.py",
        "agent/tools/history_recall.py",
        "config.example.json",
        "main.py",
    }
    assert len(set(release.CODE_FILES)) == 17
    assert len(set(release.RELEASE_FILES)) == 19
    assert len(release.ADDITIVE_FILES) == 5
    assert set(release.ADDITIVE_FILES) == {
        "agent/context_dehydration.py",
        "agent/history_terms.py",
        "agent/memory_gate.py",
        "tests/test_context_dehydration.py",
        "tests/test_memory_gate.py",
    }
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
