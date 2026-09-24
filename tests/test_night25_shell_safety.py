"""night25-shell-safety：ShellTool 前置两段净化（safety 拦截 + restore 改写）。

常规设计 plugins/shell_safety/plugin.py 与 plugins/shell_restore/plugin.py
保真移植进 agent/tools/shell.py（shlex posix=True 语义原样；apt 系 -y
为同模式平台适配）。全部离线：execute 测试以 monkeypatch 假 _run 捕获
实际执行的命令，绝不真跑 shell。
"""
from __future__ import annotations

import json

import pytest

from agent.config import Config
from agent.tools import shell as shell_mod
from agent.tools.shell import ShellTool, _deny_reason, _rewrite_rm_to_mv

RESTORE_DIR = "/tmp/restore-test"


# ── safety 拦截：逐类正反例 ───────────────────────────────────────

@pytest.mark.parametrize("editor", ["vi", "vim", "nvim", "nano", "sudoedit", "visudo"])
def test_editor_denied(editor):
    assert _deny_reason(f"{editor} file.txt") == (
        f"shell_safety 拦截：{editor} 会打开交互式界面，请改用非交互命令。")


def test_editor_by_absolute_path_denied():
    assert "vim" in _deny_reason("/usr/bin/vim file.txt")


def test_similar_name_not_denied():
    # basename 不在词表即放行（view ≠ vim）
    assert _deny_reason("view file.txt") == ""


def test_sudo_without_n_denied():
    assert _deny_reason("sudo apt-get update") == (
        "shell_safety 拦截：sudo 可能等待密码，请改用 sudo -n，"
        "让它在没有缓存时立即失败。")


def test_sudo_with_n_allowed():
    assert _deny_reason("sudo -n apt-get update") == ""


def test_sudo_cluster_option_with_n_allowed():
    # 短选项簇含 n 即视为非交互（原版语义）
    assert _deny_reason("sudo -sn ls") == ""


def test_sudo_option_with_value_denied():
    # -u 消费一个参数，其后无 -n → 仍需密码（原版语义）
    assert _deny_reason("sudo -u root ls") != ""


@pytest.mark.parametrize("pm", ["pacman", "yay", "paru"])
def test_pacman_family_write_without_noconfirm_denied(pm):
    assert _deny_reason(f"{pm} -S foo") == (
        f"shell_safety 拦截：{pm} 写操作需要加 --noconfirm，避免卡在确认提示。")


@pytest.mark.parametrize("cmd", [
    "pacman -S foo --noconfirm",
    "pacman --sync --noconfirm foo",
    "yay -Syu --noconfirm",
    "paru -R x --noconfirm",
])
def test_pacman_family_with_noconfirm_allowed(cmd):
    assert _deny_reason(cmd) == ""


def test_pacman_query_allowed():
    assert _deny_reason("pacman -Q") == ""


@pytest.mark.parametrize("cmd", ["apt-get install foo", "apt install foo",
                                 "apt remove x", "apt-get purge y"])
def test_apt_write_without_y_denied(cmd):
    pm = cmd.split()[0]
    assert _deny_reason(cmd) == (
        f"shell_safety 拦截：{pm} 写操作需要加 -y，避免卡在确认提示。")


@pytest.mark.parametrize("cmd", [
    "apt-get install -y foo",
    "apt install --yes foo",
    "apt-get -y remove x",
    "apt-get update",          # update 非写操作子命令
    "apt list --installed",    # 查询类
])
def test_apt_with_y_or_nonwrite_allowed(cmd):
    assert _deny_reason(cmd) == ""


def test_systemctl_edit_denied():
    assert _deny_reason("systemctl edit nginx") == (
        "shell_safety 拦截：该命令会打开系统编辑器，请改用写文件或非交互参数。")


def test_systemctl_restart_allowed():
    assert _deny_reason("systemctl restart nginx") == ""


def test_crontab_e_denied():
    assert _deny_reason("crontab -e") == (
        "shell_safety 拦截：该命令会打开系统编辑器，请改用写文件或非交互参数。")


def test_crontab_l_allowed():
    assert _deny_reason("crontab -l") == ""


def test_parse_failure_allowed():
    # shlex 解析失败放行（同原版）
    assert _deny_reason('vim "unclosed') == ""


# ── restore 改写：逐字段 ─────────────────────────────────────────

def test_rewrite_simple():
    assert _rewrite_rm_to_mv("rm a.txt", RESTORE_DIR) == f"mv -- a.txt {RESTORE_DIR}"


def test_rewrite_options_skipped():
    assert _rewrite_rm_to_mv("rm -rf a b", RESTORE_DIR) == f"mv -- a b {RESTORE_DIR}"


def test_rewrite_double_dash_stops_option_parsing():
    # -- 之后的 -weird 是目标不是选项（原版语义）
    assert _rewrite_rm_to_mv("rm -- -weird f2", RESTORE_DIR) == (
        f"mv -- -weird f2 {RESTORE_DIR}")


def test_rewrite_sudo_prefix_kept():
    assert _rewrite_rm_to_mv("sudo rm x", RESTORE_DIR) == f"sudo mv -- x {RESTORE_DIR}"


def test_rewrite_env_prefix_kept():
    assert _rewrite_rm_to_mv("env rm x", RESTORE_DIR) == f"env mv -- x {RESTORE_DIR}"


def test_rewrite_var_val_prefix_kept():
    assert _rewrite_rm_to_mv("FOO=bar rm x", RESTORE_DIR) == (
        f"FOO=bar mv -- x {RESTORE_DIR}")


def test_rewrite_quoting_preserved_by_shlex_join():
    assert _rewrite_rm_to_mv("rm 'my file.txt'", RESTORE_DIR) == (
        f"mv -- 'my file.txt' {RESTORE_DIR}")


def test_rewrite_non_rm_none():
    assert _rewrite_rm_to_mv("ls x", RESTORE_DIR) is None
    # rm 前出现非前缀 token → 不改写（echo rm x 不是删文件）
    assert _rewrite_rm_to_mv("echo rm x", RESTORE_DIR) is None


def test_rewrite_rm_without_targets_none():
    assert _rewrite_rm_to_mv("rm", RESTORE_DIR) is None
    assert _rewrite_rm_to_mv("rm -rf", RESTORE_DIR) is None


def test_rewrite_parse_failure_none():
    assert _rewrite_rm_to_mv('rm "unclosed', RESTORE_DIR) is None


# ── ShellTool.execute 全链（假 _run 捕获，绝不真跑） ─────────────

class _FakeRun:
    def __init__(self):
        self.commands: list[str] = []

    async def __call__(self, command, timeout, working_dir=""):
        self.commands.append(command)
        return ("", "", 0, False)


def _make_tool(**kw) -> tuple[ShellTool, _FakeRun]:
    fake = _FakeRun()
    tool = ShellTool(**kw)
    return tool, fake


def _run_command(tool: ShellTool, fake: _FakeRun, command: str) -> str:
    original = shell_mod._run
    shell_mod._run = fake
    try:
        import asyncio
        return asyncio.run(tool.execute(command=command))
    finally:
        shell_mod._run = original


def test_execute_safety_denies_before_run():
    tool, fake = _make_tool(restore_dir=RESTORE_DIR)
    out = _run_command(tool, fake, "vim /etc/hosts")
    assert out == "shell_safety 拦截：vim 会打开交互式界面，请改用非交互命令。"
    assert fake.commands == []  # 未执行


def test_execute_rewrites_rm_and_creates_dir(tmp_path):
    import shlex as _shlex
    restore_dir = str(tmp_path / "restore")
    tool, fake = _make_tool(restore_dir=restore_dir)
    _run_command(tool, fake, "rm -rf a.txt b.txt")
    # 期望值经 shlex.join 构造（Windows tmp_path 反斜杠会被引号包裹）
    assert fake.commands == [_shlex.join(["mv", "--", "a.txt", "b.txt", restore_dir])]
    assert (tmp_path / "restore").is_dir()  # 改写前建目录


def test_execute_zero_change_when_both_switches_off(tmp_path):
    tool, fake = _make_tool(safety_enabled=False, restore_enabled=False,
                            restore_dir=str(tmp_path / "restore"))
    assert _run_command(tool, fake, "vim x") .startswith('{"command": "vim x"')
    assert _run_command(tool, fake, "rm -rf a") .startswith('{"command": "rm -rf a"')
    assert fake.commands == ["vim x", "rm -rf a"]  # 原样执行，未建目录
    assert not (tmp_path / "restore").exists()


def test_execute_safety_off_restore_on_still_rewrites(tmp_path):
    import shlex as _shlex
    restore_dir = str(tmp_path / "r")
    tool, fake = _make_tool(safety_enabled=False, restore_dir=restore_dir)
    _run_command(tool, fake, "rm x")
    assert fake.commands == [_shlex.join(["mv", "--", "x", restore_dir])]


def test_execute_parse_failure_passthrough():
    tool, fake = _make_tool(restore_dir=RESTORE_DIR)
    _run_command(tool, fake, 'rm "unclosed')
    # 解析失败放行原命令（同原版）
    assert fake.commands == ['rm "unclosed']


def test_execute_intercept_logged(caplog):
    import logging
    tool, fake = _make_tool(restore_dir=RESTORE_DIR)
    with caplog.at_level(logging.INFO, logger="agent.tools.shell"):
        _run_command(tool, fake, "nano x")
    assert any("shell_safety 拦截" in r.message for r in caplog.records)


def test_execute_rewrite_logged(tmp_path, caplog):
    import logging
    tool, fake = _make_tool(restore_dir=str(tmp_path / "r"))
    with caplog.at_level(logging.INFO, logger="agent.tools.shell"):
        _run_command(tool, fake, "rm x")
    assert any("rm → mv" in r.message for r in caplog.records)


# ── config 三键 ──────────────────────────────────────────────────

def test_config_dataclass_defaults():
    config = Config("qwen", "m", "k", "")
    assert config.shell_safety_enabled is True
    assert config.shell_restore_enabled is True
    assert config.shell_restore_dir == ""


def _write_config(tmp_path, **extra):
    config_path = tmp_path / "config.json"
    data = {"provider": "qwen", "model": "qwen-max", "api_key": "k"}
    data.update(extra)
    config_path.write_text(json.dumps(data), encoding="utf-8")
    return config_path


def test_config_load_defaults_restore_dir_empty(tmp_path):
    # 空键/缺省 load 后保持空串（与 config.example.json 对齐不变式）；
    # {config 所在目录}/restore 的解析在 main.build_agent 装配点
    config = Config.load(_write_config(tmp_path))
    assert config.shell_safety_enabled is True
    assert config.shell_restore_enabled is True
    assert config.shell_restore_dir == ""


def test_config_load_explicit_restore_dir(tmp_path):
    config = Config.load(_write_config(
        tmp_path, shell_restore_dir="/data/restore"))
    assert config.shell_restore_dir == "/data/restore"


def test_config_validation_bad_types(tmp_path):
    with pytest.raises(ValueError) as exc:
        Config.load(_write_config(tmp_path, shell_safety_enabled=3,
                                  shell_restore_dir=5))
    msg = str(exc.value)
    assert "config.shell_safety_enabled" in msg
    assert "config.shell_restore_dir" in msg


def test_config_example_json_keys():
    with open("config.example.json", encoding="utf-8") as f:
        data = json.load(f)
    assert data["shell_safety_enabled"] is True
    assert data["shell_restore_enabled"] is True
    assert data["shell_restore_dir"] == ""


# ── ShellTool 总关（enable_shell_tool=False）时全链无效 ──────────

def test_build_agent_without_shell_tool_registers_nothing(tmp_path, monkeypatch):
    import main as main_module
    from conftest import ensure_event_loop

    config_path = _write_config(tmp_path, db_path=str(tmp_path / "isla.db"))
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()
    agent_loop, bus = main_module.build_agent(str(config_path))
    bus.stop()
    assert "shell" not in agent_loop.tools._tools


def test_build_agent_shell_tool_defaults_switches_on(tmp_path, monkeypatch):
    # enable_shell_tool=True 时注册的裸 ShellTool：两开关默认开、
    # restore 目录 = {workspace}/restore（config 键 → 装配传参在
    # main.py 所属步骤接线，默认值与构造默认一致）
    import main as main_module
    from conftest import ensure_event_loop

    config_path = _write_config(
        tmp_path, db_path=str(tmp_path / "isla.db"), enable_shell_tool=True)
    monkeypatch.setattr(main_module, "WORKSPACE", tmp_path)
    ensure_event_loop()
    agent_loop, bus = main_module.build_agent(str(config_path))
    bus.stop()
    tool = agent_loop.tools._tools["shell"]
    assert isinstance(tool, ShellTool)
    assert tool._safety_enabled is True
    assert tool._restore_enabled is True


def test_default_restore_dir_is_workspace_restore():
    from pathlib import Path
    tool = ShellTool()
    expected = str(Path(shell_mod.__file__).resolve().parents[2] / "restore")
    assert tool._restore_dir == expected
