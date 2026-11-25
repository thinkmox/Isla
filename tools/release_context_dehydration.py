"""Stage, deploy, verify, or roll back Isla's context-dehydration release."""

import argparse
import base64
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time


HOST = "user@your-server"
ROOT = Path("/opt/isla")
PYTHON = "/opt/isla/.venv/bin/python"
STAGE_PREFIX = "/tmp/isla-context-dehydration-"
BACKUP_PREFIX = "/opt/isla/deployment-backups/context-dehydration-"
DEFAULT_OUT_DIR = ".deploy-artifacts/context-dehydration"
BASELINE_REV = "2debfe79b8a79b39c8a7ebd56a2832aca3efe046"
QQBOT = "isla-qqbot"
FEEDS = "isla-feeds"
STAMP_PATTERN = r"[0-9]{8}T[0-9]{12}Z"

MODIFIED_FILES = (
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
)
ADDITIVE_FILES = ("tests/test_sidecar_optimization.py",)
TEST_FILES = (
    "tests/test_context_dehydration.py", "tests/test_memory_gate.py", *ADDITIVE_FILES,
)
CODE_FILES = tuple(name for name in MODIFIED_FILES if name not in TEST_FILES)
RELEASE_FILES = MODIFIED_FILES + ADDITIVE_FILES
STAGE_SUPPORT_FILES = ("tools/context_dehydration_eval.py",)
REQUIRED_TESTS = TEST_FILES + ("tests/test_compaction_core.py", "tests/test_compaction_loop.py")
STAGE_TESTS = REQUIRED_TESTS + (
    "tests/test_memory_config_wiring.py",
    "tests/test_night11_scenarios.py",
    "tests/test_night28_exploration_plugin.py",
    "tests/test_shell_gate.py",
)
STAGE_DIRS = ("agent", "bus", "channels", "feeds", "prompts", "skills",
              "tools", "automation", "tests")
VERIFY_DATABASES = ("isla.db", "memory.db", "compaction.db", "autonomy.db")
JOURNAL_ERRORS = ("Traceback", "ImportError", "ModuleNotFoundError", "NameError", "database is locked")
RESULT_MARKERS = {"stage": "MANIFEST_JSON", "deploy": "DEPLOY_JSON",
                  "verify": "VERIFY_JSON", "rollback": "ROLLBACK_JSON"}


class ReleaseError(Exception):
    """An operator-facing error whose message contains no production data."""


def require(ok, message):
    if not ok:
        raise ReleaseError(message)


def normalize_lf(data):
    return data.replace(b"\r\n", b"\n")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def valid_hex(value, width):
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{width}}}", value) is not None


def stamped_path(value, prefix):
    require(isinstance(value, str) and re.fullmatch(re.escape(prefix) + STAMP_PATTERN, value),
            "Invalid release directory")
    return Path(value)


def validate_hashes(hashes, paths, label):
    require(isinstance(hashes, dict) and set(hashes) == set(paths)
            and all(valid_hex(value, 64) for value in hashes.values()),
            f"Invalid {label} hash map")


def validate_manifest(manifest):
    require(isinstance(manifest, dict) and set(manifest) == {
        "stage", "git_head", "baseline_raw_sha256", "baseline_lf_sha256",
        "release_sha256", "config_sha256", "pytest", "smoke_check_pass",
    }, "Invalid manifest fields")
    stamped_path(manifest["stage"], STAGE_PREFIX)
    head = manifest["git_head"]
    require(valid_hex(head, 40) or valid_hex(head, 64), "Invalid Git HEAD")
    require(valid_hex(manifest["config_sha256"], 64), "Invalid config SHA-256")
    validate_hashes(manifest["baseline_raw_sha256"], MODIFIED_FILES, "raw baseline")
    validate_hashes(manifest["baseline_lf_sha256"], MODIFIED_FILES, "LF baseline")
    validate_hashes(manifest["release_sha256"], RELEASE_FILES, "release")
    summary = manifest["pytest"]
    require(isinstance(summary, dict) and set(summary) == {"returncode", "files"}
            and type(summary["returncode"]) is int and summary["returncode"] == 0
            and isinstance(summary["files"], list)
            and summary["files"] == [name for name in STAGE_TESTS if name in summary["files"]]
            and all(name in summary["files"] for name in REQUIRED_TESTS),
            "Manifest lacks a passing stage pytest result")
    require(manifest["smoke_check_pass"] is True, "Manifest lacks a passing smoke check")


def utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def path_present(path):
    return path.exists() or path.is_symlink()


def plain_path(path):
    require(path.resolve() == path, f"Symlink or noncanonical path at {path.name}")
    return path


def regular_file(path):
    require(plain_path(path).is_file(), f"Missing regular file {path.name}")
    return path


def file_hash(path):
    return sha256(regular_file(path).read_bytes())


def private_dir(path):
    path.mkdir(mode=0o700)
    path.chmod(0o700)
    return path


def atomic_write(path, data, *, metadata=None, mode=0o600, create=False):
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            if metadata is not None:
                os.fchown(out.fileno(), metadata.st_uid, metadata.st_gid)
                os.fchmod(out.fileno(), stat.S_IMODE(metadata.st_mode))
            elif os.name != "nt":
                os.fchmod(out.fileno(), mode)
            os.fsync(out.fileno())
        if create:
            os.link(temp, path)
        else:
            os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def copy_preserving(source, destination):
    regular_file(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(destination, source.read_bytes(), metadata=source.stat())


def check_hashes(directory, expected, label):
    for name, digest in expected.items():
        require(file_hash(directory / name) == digest, f"{label} hash mismatch for {name}")


def check_absent_additives():
    for name in ADDITIVE_FILES:
        path = plain_path(ROOT / name)
        require(not path_present(path), f"Additive path already exists: {name}")


def run_remote_command(args, label, *, cwd=None, capture=False, script=None, timeout=None):
    try:
        result = subprocess.run(
            args, cwd=cwd, input=script, stdin=subprocess.DEVNULL if script is None else None,
            stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise ReleaseError(f"{label} timed out") from None
    require(result.returncode == 0, f"{label} failed with exit status {result.returncode}")
    return result.stdout


def service_states(*, running):
    states = {}
    for unit in (QQBOT, FEEDS):
        data = run_remote_command(
            ["systemctl", "show", "-p", "ActiveState", "-p", "SubState",
             "-p", "MainPID", "-p", "NRestarts", unit],
            f"Reading {unit} status", capture=True,
        )
        props = dict(line.split("=", 1) for line in data.decode().splitlines())
        require(props.get("ActiveState") == "active", f"{unit} is not active")
        if running:
            require(props.get("SubState") == "running"
                    and re.fullmatch(r"[1-9][0-9]*", props.get("MainPID", ""))
                    and props.get("NRestarts") == "0", f"{unit} is not running without restarts")
        states[unit] = props
    return states


def check_journal(pid, errors):
    journal = run_remote_command(
        ["journalctl", "-b", "--no-pager", "-u", QQBOT, f"_PID={pid}"],
        "Reading isla-qqbot journal", capture=True,
    )
    for error in errors:
        require(error.encode() not in journal, f"isla-qqbot journal contains {error}")


def qqbot(action):
    run_remote_command(["systemctl", action, QQBOT], f"systemctl {action} {QQBOT}")


def quick_check(connection, name):
    require(connection.execute("PRAGMA quick_check").fetchall() == [("ok",)],
            f"SQLite quick_check failed for {name}")


def open_readonly(path):
    return sqlite3.connect(regular_file(path).as_uri() + "?mode=ro", uri=True)


def backup_databases(destination, *, check):
    private_dir(destination)
    deadline = time.monotonic() + 300

    def check_deadline(_status, _remaining, _total):
        require(time.monotonic() < deadline, "SQLite backup timed out")

    for source in sorted(plain_path(ROOT / "data").glob("*.db")):
        target = destination / source.name
        atomic_write(target, b"")
        with closing(open_readonly(source)) as src, closing(sqlite3.connect(target)) as dst:
            src.backup(dst, pages=256, progress=check_deadline)
            if check:
                quick_check(dst, source.name)


def copy_stage_code(stage):
    def ignore_private(directory, names):
        return [name for name in names if (Path(directory) / name).is_symlink()
                or name in {"__pycache__", ".pytest_cache", ".git", "config.json", ".env"}
                or name.endswith((".pyc", ".db", ".db-wal", ".db-shm", ".sqlite3"))]

    for name in STAGE_DIRS:
        source = plain_path(ROOT / name)
        if source.is_dir():
            shutil.copytree(source, stage / name, ignore=ignore_private)
    for source in [*ROOT.glob("*.py"), ROOT / "pytest.ini", ROOT / "config.example.json"]:
        if path_present(source):
            shutil.copyfile(regular_file(source), stage / source.name)


SMOKE_SCRIPT = """\
import sys
from pathlib import Path

stage = Path.cwd()
sys.path.insert(0, str(stage))
import main

loop, bus = main.build_agent(str(stage / "config.smoke.json"))
try:
    if loop._context_projection_enabled is not True:
        sys.exit(21)
    if loop._dehydrator is None:
        sys.exit(22)
    if loop._conversation_isolation_enabled is not True:
        sys.exit(23)
    if any(plugin.name == "memory" and plugin._gate is None for plugin in loop._plugins.plugins):
        sys.exit(24)
    if loop.compaction.config.min_saving_tokens != 4000:
        sys.exit(25)
    if loop._sidecar_async_enabled is not True:
        sys.exit(26)
    plugins = {plugin.name: plugin for plugin in loop._plugins.plugins}
    attention = plugins.get("autonomy_attention")
    if attention is not None and attention.defer_to_post_turn is not True:
        sys.exit(27)
    exploration = plugins.get("exploration")
    if exploration is not None:
        if exploration.defer_to_post_turn is not True:
            sys.exit(28)
        user_context_mode = getattr(loop.consolidation, "user_context_mode", "off")
        if user_context_mode == "active" and exploration._memory_reader() != "":
            sys.exit(29)
    user_context = plugins.get("user_context")
    if user_context is not None and user_context.fast_gate_enabled is not True:
        sys.exit(30)
finally:
    try:
        loop.stop()
    finally:
        bus.stop()
"""


def rebase_config(value, stage):
    if isinstance(value, str):
        if value == str(ROOT):
            return str(stage)
        return value.replace(f"{ROOT}/", f"{stage}/")
    if isinstance(value, list):
        return [rebase_config(item, stage) for item in value]
    if isinstance(value, dict):
        return {key: rebase_config(item, stage) for key, item in value.items()}
    return value


def run_smoke(stage, config_data):
    for name in ("data", "memory"):
        path = stage / name
        if not path.is_symlink() and path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)

    config_path = stage / "config.smoke.json"
    try:
        backup_databases(stage / "data", check=False)
        memory = private_dir(stage / "memory")
        for source in sorted(plain_path(ROOT / "memory").glob("*.md")):
            atomic_write(memory / source.name, regular_file(source).read_bytes())
        write_json(config_path, rebase_config(json.loads(config_data), stage))
        try:
            run_remote_command([PYTHON, "-I", "-"], "Agent build smoke check",
                               cwd=stage, script=SMOKE_SCRIPT.encode(), timeout=120)
        except ReleaseError as exc:
            raise ReleaseError(f"{exc} (21 projection, 22 dehydration, 23 isolation, "
                               "24 memory gate, 25 compaction minimum of 4000, "
                               "26 sidecar async, 27 attention deferral, 28 exploration "
                               "deferral, 29 active-mode memory input, 30 user context gate)") from None
    finally:
        config_path.unlink(missing_ok=True)
        for name in ("data", "memory"):
            if (stage / name).is_dir():
                shutil.rmtree(stage / name)


def stage_release(request):
    service_states(running=False)
    check_absent_additives()
    expected = request["baseline_lf_sha256"]
    validate_hashes(expected, MODIFIED_FILES, "expected LF baseline")
    baseline_raw = {}
    for name in MODIFIED_FILES:
        data = regular_file(ROOT / name).read_bytes()
        require(sha256(normalize_lf(data)) == expected[name], f"LF baseline mismatch for {name}")
        baseline_raw[name] = sha256(data)
    validate_hashes(request["release_sha256"], RELEASE_FILES, "release")
    validate_hashes(request["stage_support_sha256"], STAGE_SUPPORT_FILES, "stage test support")
    uploaded_hashes = request["release_sha256"] | request["stage_support_sha256"]
    config_data = regular_file(ROOT / "config.json").read_bytes()
    stage = private_dir(Path(STAGE_PREFIX + utc_stamp()))
    try:
        copy_stage_code(stage)
        for name, digest in uploaded_hashes.items():
            data = base64.b64decode(request["payloads"][name], validate=True)
            require(data == normalize_lf(data) and sha256(data) == digest,
                    f"Invalid uploaded payload for {name}")
            target = plain_path(stage / name)
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(target, data)
        tests = [name for name in STAGE_TESTS if (stage / name).is_file()]
        require(all(name in tests for name in REQUIRED_TESTS), "Missing a required stage test file")
        run_remote_command([PYTHON, "-m", "pytest", "-q", *tests], "Stage pytest",
                           cwd=stage, timeout=600)
        run_smoke(stage, config_data)
        check_hashes(ROOT, baseline_raw, "Production baseline")
        check_absent_additives()
        check_hashes(stage, request["release_sha256"], "Staged release")
        config_hash = sha256(config_data)
        require(file_hash(ROOT / "config.json") == config_hash, "Production config changed during stage")
        manifest = {
            "stage": str(stage),
            "git_head": request["git_head"],
            "baseline_raw_sha256": baseline_raw,
            "baseline_lf_sha256": expected,
            "release_sha256": request["release_sha256"],
            "config_sha256": config_hash,
            "pytest": {"files": tests, "returncode": 0},
            "smoke_check_pass": True,
        }
        validate_manifest(manifest)
        write_json(stage / "manifest.json", manifest)
        return manifest
    except BaseException:
        shutil.rmtree(stage)
        raise


def preflight(manifest):
    require(file_hash(ROOT / "config.json") == manifest["config_sha256"],
            "Production config hash changed")
    check_hashes(ROOT, manifest["baseline_raw_sha256"], "Production baseline")
    check_absent_additives()
    stage = plain_path(stamped_path(manifest["stage"], STAGE_PREFIX))
    stage_stat = stage.stat()
    require(stat.S_ISDIR(stage_stat.st_mode) and stage_stat.st_uid == os.geteuid()
            and stat.S_IMODE(stage_stat.st_mode) == 0o700,
            "Stage directory ownership or permissions changed")
    require(json.loads(regular_file(stage / "manifest.json").read_bytes()) == manifest,
            "Local manifest differs from the staged manifest")
    check_hashes(stage, manifest["release_sha256"], "Staged release")
    regular_file(ROOT / "VERSION")
    return stage


def create_backup(backup, manifest):
    for name in (*MODIFIED_FILES, "VERSION"):
        copy_preserving(ROOT / name, backup / name)
    if path_present(ROOT / "CHANGELOG.md"):
        copy_preserving(ROOT / "CHANGELOG.md", backup / "CHANGELOG.md")
    atomic_write(backup / "config.json", regular_file(ROOT / "config.json").read_bytes())
    source_memory = plain_path(ROOT / "memory")
    if source_memory.is_dir():
        shutil.copytree(source_memory, backup / "memory",
                        ignore=shutil.ignore_patterns("backups", "veda-backups"), symlinks=True)
    backup_databases(backup / "data", check=True)
    check_hashes(backup, manifest["baseline_raw_sha256"], "Backup baseline")
    require(file_hash(backup / "config.json") == manifest["config_sha256"], "Backup config hash mismatch")
    write_json(backup / "rollback-manifest.json", {
        **manifest["baseline_raw_sha256"], "VERSION": file_hash(backup / "VERSION"),
    })


def compile_files(paths):
    run_remote_command([PYTHON, "-m", "compileall", "-q", "-f",
                        *(str(ROOT / name) for name in paths if name.endswith(".py"))],
                       "compileall", cwd=ROOT)


def check_rollback_backup(backup):
    require(plain_path(backup).is_dir() and backup.stat().st_uid == os.geteuid()
            and stat.S_IMODE(backup.stat().st_mode) == 0o700, "Invalid backup directory")
    hashes = json.loads(regular_file(backup / "rollback-manifest.json").read_bytes())
    validate_hashes(hashes, (*MODIFIED_FILES, "VERSION"), "rollback")
    check_hashes(backup, hashes, "Rollback backup")
    for name in (*RELEASE_FILES, "VERSION"):
        plain_path(ROOT / name)


def restore_code(backup, additives):
    for name in (*MODIFIED_FILES, "VERSION"):
        copy_preserving(backup / name, ROOT / name)
    for name in additives:
        (ROOT / name).unlink(missing_ok=True)


def deploy_release(manifest):
    validate_manifest(manifest)
    stage = preflight(manifest)
    stamp = utc_stamp()
    backup = Path(BACKUP_PREFIX + stamp)
    plain_path(backup.parent).mkdir(mode=0o700, exist_ok=True)
    private_dir(backup)
    tag = f" +context-dehydration {stamp} ({manifest['git_head'][:7]})"
    installed_additives = []
    mutation_started = False
    try:
        qqbot("stop")
        preflight(manifest)
        create_backup(backup, manifest)
        preflight(manifest)
        main_metadata = (ROOT / "main.py").stat()
        mutation_started = True
        for name in RELEASE_FILES:
            target = ROOT / name
            additive = name in ADDITIVE_FILES
            data = regular_file(stage / name).read_bytes()
            require(sha256(data) == manifest["release_sha256"][name],
                    f"Stage payload changed for {name}")
            atomic_write(target, data, metadata=main_metadata if additive else target.stat(), create=additive)
            if additive:
                installed_additives.append(name)
        version = ROOT / "VERSION"
        old_version = regular_file(version).read_bytes()
        version_line = old_version.removesuffix(b"\n").removesuffix(b"\r")
        atomic_write(version, version_line + tag.encode() + b"\n", metadata=version.stat())
        compile_files(RELEASE_FILES)
        check_hashes(ROOT, manifest["release_sha256"], "Installed release")
        require(file_hash(ROOT / "config.json") == manifest["config_sha256"],
                "Production config hash changed during deploy")
        qqbot("start")
        time.sleep(8)
        states = service_states(running=True)
        check_journal(states[QQBOT]["MainPID"], ("Traceback (most recent call last)",))
        report = {"backup": str(backup), "git_head": manifest["git_head"],
                  "version_tag": tag, "services": states}
        write_json(backup / "deployment.json", report)
        return report
    except BaseException as error:
        status = {"backup": str(backup), "error": safe_error(error), "restored": False,
                  "qqbot_active": False}
        try:
            qqbot("stop")
            if mutation_started:
                check_rollback_backup(backup)
                restore_code(backup, installed_additives)
                try:
                    compile_files(MODIFIED_FILES)
                except (OSError, ReleaseError) as compile_error:
                    status["compile_error"] = safe_error(compile_error)
            status["restored"] = True
            qqbot("start")
            run_remote_command(["systemctl", "is-active", "--quiet", QQBOT], "Rollback service check")
            status["qqbot_active"] = True
        except BaseException as rollback_error:
            status["rollback_error"] = safe_error(rollback_error)
        write_json(backup / "rollback-triggered.json", status)
        print("ROLLBACK_TRIGGERED_JSON:" + json.dumps(status), flush=True)
        raise


def verify_release(manifest):
    validate_manifest(manifest)
    check_hashes(ROOT, manifest["release_sha256"], "Installed release")
    require(file_hash(ROOT / "config.json") == manifest["config_sha256"],
            "Production config hash changed")
    version = regular_file(ROOT / "VERSION").read_bytes()
    tag_pattern = rf" \+context-dehydration {STAMP_PATTERN} \({manifest['git_head'][:7]}\)"
    tag = re.search(tag_pattern.encode() + rb"(?=\r?$)", version, re.MULTILINE)
    require(tag is not None, "VERSION is missing the release tag")
    states = service_states(running=True)
    check_journal(states[QQBOT]["MainPID"], JOURNAL_ERRORS)
    databases = {}
    for name in VERIFY_DATABASES:
        path = ROOT / "data" / name
        if path_present(path):
            with closing(open_readonly(path)) as connection:
                quick_check(connection, name)
            databases[name] = "ok"
    return {"git_head": manifest["git_head"], "version_tag": tag.group().decode(),
            "release_sha256": manifest["release_sha256"], "config_sha256": manifest["config_sha256"],
            "services": states, "journal_errors": 0, "sqlite_quick_check": databases}


def rollback_release(directory):
    backup = stamped_path(directory, BACKUP_PREFIX)
    check_rollback_backup(backup)
    qqbot("stop")
    restore_code(backup, ADDITIVE_FILES)
    compile_files(MODIFIED_FILES)
    qqbot("start")
    run_remote_command(["systemctl", "is-active", "--quiet", QQBOT], "Rollback service check")
    return {"backup": str(backup), "qqbot_active": True}


def safe_error(error):
    return str(error) if isinstance(error, ReleaseError) else type(error).__name__


def remote_main(request):
    import fcntl

    os.umask(0o077)
    command = request["command"]
    try:
        require(plain_path(ROOT).is_dir(), "Production directory is missing")
        # Lock the directory inode without creating a file on the host.
        fd = os.open(ROOT, os.O_RDONLY | os.O_DIRECTORY)
        try:
            lock = fcntl.LOCK_SH if command == "verify" else fcntl.LOCK_EX
            fcntl.flock(fd, lock)
            operations = {"stage": stage_release, "deploy": deploy_release,
                          "verify": verify_release, "rollback": rollback_release}
            report = operations[command](request["data"])
        finally:
            os.close(fd)
        print(f"{RESULT_MARKERS[command]}:" + json.dumps(report, sort_keys=True), flush=True)
        return 0
    except BaseException as error:
        print("RELEASE_ERROR:" + safe_error(error), flush=True)
        return 1


def git_bytes(*args):
    repo = Path(__file__).resolve().parents[1]
    return subprocess.run(["git", *args], cwd=repo, check=True, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL).stdout


def stage_request():
    repo = Path(__file__).resolve().parents[1]
    head = git_bytes("rev-parse", "HEAD").decode("ascii").strip()
    baseline = {name: sha256(normalize_lf(git_bytes("show", f"{BASELINE_REV}:{name}")))
                for name in MODIFIED_FILES}
    payloads = {name: normalize_lf((repo / name).read_bytes())
                for name in (*RELEASE_FILES, *STAGE_SUPPORT_FILES)}
    return {"git_head": head, "baseline_lf_sha256": baseline,
            "release_sha256": {name: sha256(payloads[name]) for name in RELEASE_FILES},
            "stage_support_sha256": {name: sha256(payloads[name]) for name in STAGE_SUPPORT_FILES},
            "payloads": {name: base64.b64encode(data).decode("ascii") for name, data in payloads.items()}}


def remote_source(command, data):
    # Import this same implementation on the remote host without creating a remote script file.
    source = Path(__file__).read_text(encoding="utf-8")
    return (f"_REMOTE_REQUEST = {dict(command=command, data=data)!r}\n" + source).encode("utf-8")


def ssh_request(command, data):
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, f"sudo -n {PYTHON} -"],
                            input=remote_source(command, data), stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    # Forward protocol records only. Child commands and application output may contain secrets.
    lines = result.stdout.decode("utf-8", errors="replace").splitlines()
    for line in lines:
        if line.startswith(("RELEASE_ERROR:", "ROLLBACK_TRIGGERED_JSON:")):
            print(line, file=sys.stderr)
    require(result.returncode == 0, f"Remote {command} failed with exit status {result.returncode}")
    marker = RESULT_MARKERS[command] + ":"
    payloads = [line[len(marker):] for line in lines if line.startswith(marker)]
    require(len(payloads) == 1, f"Expected one {marker} record")
    return json.loads(payloads[0])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR))
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in RESULT_MARKERS:
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--out-dir", type=Path, default=argparse.SUPPRESS,
                               help="Local directory for the manifest and release reports")
        if command == "rollback":
            subparser.add_argument("--backup", required=True, help="Remote release backup directory")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    command = args.command
    local_names = {"stage": "manifest.json", "deploy": "deployment.json", "verify": "post-verify.json"}
    try:
        if command == "stage":
            args.out_dir.mkdir(parents=True, exist_ok=True)
            request = stage_request()
        elif command == "rollback":
            stamped_path(args.backup, BACKUP_PREFIX)
            request = args.backup
        else:
            request = json.loads((args.out_dir / "manifest.json").read_bytes())
            validate_manifest(request)
        result = ssh_request(command, request)
        if command == "stage":
            validate_manifest(result)
        print(f"{RESULT_MARKERS[command]}:" + json.dumps(result, sort_keys=True), flush=True)
        if command in local_names:
            write_json(args.out_dir / local_names[command], result)
        return 0
    except (OSError, ValueError, subprocess.SubprocessError, ReleaseError) as error:
        print(f"{command} failed: {safe_error(error)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(remote_main(_REMOTE_REQUEST) if "_REMOTE_REQUEST" in globals() else main())
