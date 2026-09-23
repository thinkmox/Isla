"""SKILL 技能目录加载器（night23-skills-loader，参考实现 agent/skills.py）。

- 双源扫描：workspace（WORKSPACE/skills/，同名 workspace 胜）+ builtin
  （仓内 skills/），源不存在=空集不报错；
- frontmatter 解析 stdlib（禁 PyYAML）：`---` 围栏内行式 `key: value`
  （首冒号切分、两侧 strip），metadata 值按 JSON 解析——与常规设计技能
  文件格式兼容（原版文件可直接拷贝）；
- 能力检查：requires.bins 走 shutil.which、requires.env 走 os.environ，
  缺失进 missing 报告且 available=False；
- 目录 mtime 签名缓存：源目录 mtime + 各 SKILL.md mtime 组成签名，任
  何读取先比对，变化即重扫——workspace 热加/编辑进程内即时生效。

config.skills 小节经 skills_config_from_dict 构造（strict：未知键拒绝，
对齐 memory 小节先例）。
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# 仓内内置技能目录（<repo>/skills）
BUILTIN_SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"


# ── config.skills 小节（strict，对齐 memory_config_from_dict 先例）──

@dataclass(frozen=True)
class SkillsConfig:
    """skills 小节：enabled 默认 False（不装配=零回归）。"""

    enabled: bool = False
    builtin_dir: str = ""      # 可选覆盖仓内 skills/（空=默认）
    workspace_dir: str = ""    # 可选覆盖 WORKSPACE/skills/（空=默认）


def skills_config_from_dict(data: dict | None) -> SkillsConfig:
    """用 config.json 的 skills dict 构造并校验 SkillsConfig。"""
    data = dict(data or {})
    allowed = {f.name for f in SkillsConfig.__dataclass_fields__.values()}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"skills 配置含未知字段: {unknown}")
    enabled = data.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(
            f"skills.enabled 期望 bool，实际 {type(enabled).__name__}")
    for key in ("builtin_dir", "workspace_dir"):
        value = data.get(key, "")
        if not isinstance(value, str):
            raise ValueError(
                f"skills.{key} 期望 str，实际 {type(value).__name__}")
    return SkillsConfig(
        enabled=enabled,
        builtin_dir=data.get("builtin_dir", ""),
        workspace_dir=data.get("workspace_dir", ""),
    )


# ── 技能记录 ──────────────────────────────────────────────────────

@dataclass(frozen=True)
class SkillRecord:
    name: str                  # 目录名（load_skill 的键）
    source: str                # "workspace" | "builtin"
    root_dir: Path             # 技能目录（相对路径的拼接基准）
    content: str               # SKILL.md 全文（含 frontmatter）
    description: str
    when_to_use: str
    always: bool
    requires_bins: tuple[str, ...]
    requires_env: tuple[str, ...]
    available: bool
    missing: str               # 缺失依赖报告（"，"连接；空=无缺失）


def parse_frontmatter(content: str) -> tuple[dict[str, str], str]:
    """行式 frontmatter 解析，返回 (meta, 正文)。

    `---` 围栏内每行 `key: value`（首冒号切分——值为 JSON 时原样保留，
    由 _parse_skill_config 解析；值内含冒号的键如 homepage 会被截断，
    本加载器只消费 name/description/when_to_use/metadata/always，均不
    受影响，属原版格式的兼容子集）。围栏缺失/未闭合时视为无 frontmatter。
    """
    lines = content.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, content
    # 先确认围栏闭合（找不到闭合行 → 整体视为无 frontmatter，保守
    # 不误吞正文）；围栏内再严格逐行解析
    close = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            close = i
            break
    if close is None:
        return {}, content
    meta: dict[str, str] = {}
    for i in range(1, close):
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"SKILL frontmatter 行缺少冒号: {line!r}")
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, "\n".join(lines[close + 1:]).strip()


def _parse_skill_config(meta: dict[str, str], skill_file: Path) -> dict[str, Any]:
    """metadata 值（JSON 字符串）→ dict；isla/skill 包装层剥开（原版语义）。"""
    raw = meta.get("metadata", "")
    if not raw:
        return {}
    try:
        parsed: Any = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Skill metadata 不是有效 JSON: {skill_file}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Skill metadata 必须是 JSON 对象: {skill_file}")
    for key in ("isla", "skill"):
        value = parsed.get(key)
        if isinstance(value, dict):
            return value
    return parsed


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "on"}
    return False


def _string_list(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(item for item in value if isinstance(item, str))


def _escape_xml(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ── 加载器 ────────────────────────────────────────────────────────

class SkillsLoader:
    """双源技能目录扫描 + 能力检查 + mtime 签名缓存。"""

    def __init__(
        self,
        builtin_dir: str | Path | None = None,
        workspace_dir: str | Path | None = None,
    ) -> None:
        # builtin 缺省=仓内 skills/；workspace_dir None=无 workspace 源
        self.builtin_dir = Path(builtin_dir) if builtin_dir else BUILTIN_SKILLS_DIR
        self.workspace_dir = Path(workspace_dir) if workspace_dir else None
        self._sig: Any = None
        self._records: dict[str, SkillRecord] = {}

    # ── 公共读取面（全部先过签名比对，热加/编辑即时生效）────────

    def list_skill_records(
        self, filter_unavailable: bool = True,
    ) -> list[SkillRecord]:
        records = list(self._index().values())
        if filter_unavailable:
            return [r for r in records if r.available]
        return records

    def load_skill_record(self, name: str) -> SkillRecord | None:
        return self._index().get(name)

    def load_skill_body(self, name: str) -> str | None:
        record = self.load_skill_record(name)
        if record is None:
            return None
        return parse_frontmatter(record.content)[1]

    def load_skills_for_context(self, skill_names: list[str]) -> str:
        parts: list[str] = []
        for name in skill_names:
            content = self.load_skill_body(name)
            if content:
                parts.append(f"### Skill: {name}\n\n{content}")
        return "\n\n---\n\n".join(parts) if parts else ""

    def get_always_skills(self) -> list[str]:
        return [
            r.name for r in self.list_skill_records(filter_unavailable=True)
            if r.always
        ]

    def build_skills_summary(self) -> str:
        """`<skills>` 目录摘要（XML 形状照搬原版）；空集返回空串。"""
        records = self.list_skill_records(filter_unavailable=False)
        if not records:
            return ""
        lines = ["<skills>"]
        for record in records:
            name = _escape_xml(record.name)
            source = _escape_xml(record.source)
            available = str(record.available).lower()
            desc = _escape_xml(record.description)
            lines.append(
                f'  <skill name="{name}" available="{available}" source="{source}">'
            )
            lines.append(f"    <description>{desc}</description>")
            if record.when_to_use:
                lines.append(
                    f"    <when_to_use>{_escape_xml(record.when_to_use)}</when_to_use>"
                )
            if not record.available and record.missing:
                lines.append(
                    f"    <requires>{_escape_xml(record.missing)}</requires>"
                )
            lines.append("  </skill>")
        lines.append("</skills>")
        return "\n".join(lines)

    def refresh(self) -> None:
        """强制下次读取重扫（测试用；正常路径签名比对已自动覆盖）。"""
        self._sig = None

    # ── 内部 ─────────────────────────────────────────────────────

    def _index(self) -> dict[str, SkillRecord]:
        sig = self._signature()
        if sig != self._sig:
            records: dict[str, SkillRecord] = {}
            # workspace 先扫（setdefault 首者胜=同名 workspace 胜，原版语义），
            # builtin 只补缺席名
            for source, d in (
                ("workspace", self.workspace_dir),
                ("builtin", self.builtin_dir),
            ):
                if d is None:
                    continue
                for record in self._scan_skills_dir(d, source):
                    records.setdefault(record.name, record)
            self._records = records
            self._sig = sig
        return self._records

    def _signature(self) -> tuple:
        """缓存签名：源目录 mtime + 各 SKILL.md mtime（目录 mtime 捕捉
        新增/删除/改名，文件 mtime 捕捉就地编辑）。"""
        parts: list[tuple] = []
        for d in (self.workspace_dir, self.builtin_dir):
            if d is None:
                continue
            parts.append(self._dir_signature(d))
        return tuple(parts)

    @staticmethod
    def _dir_signature(d: Path) -> tuple:
        try:
            dir_mtime = d.stat().st_mtime
        except OSError:
            return (str(d), "missing", ())
        entries: list[tuple[str, float]] = []
        try:
            children = sorted(d.iterdir(), key=lambda item: item.name)
        except OSError:
            children = []
        for child in children:
            skill_file = child / "SKILL.md"
            if child.is_dir() and skill_file.exists():
                try:
                    entries.append((child.name, skill_file.stat().st_mtime))
                except OSError:
                    pass
        return (str(d), dir_mtime, tuple(entries))

    def _scan_skills_dir(self, skills_dir: Path, source: str) -> list[SkillRecord]:
        if not skills_dir.exists():
            return []
        records: list[SkillRecord] = []
        for skill_dir in sorted(skills_dir.iterdir(), key=lambda item: item.name):
            if not skill_dir.is_dir():
                continue
            skill_file = skill_dir / "SKILL.md"
            if not skill_file.exists():
                continue
            records.append(self._build_record(
                name=skill_dir.name, root_dir=skill_dir,
                skill_file=skill_file, source=source,
            ))
        return records

    @staticmethod
    def _build_record(
        *, name: str, root_dir: Path, skill_file: Path, source: str,
    ) -> SkillRecord:
        content = skill_file.read_text(encoding="utf-8")
        meta, _body = parse_frontmatter(content)
        config = _parse_skill_config(meta, skill_file)
        requires = config.get("requires", {})
        requires = requires if isinstance(requires, dict) else {}
        bins = _string_list(requires.get("bins"))
        envs = _string_list(requires.get("env"))
        missing = [f"CLI: {b}" for b in bins if not shutil.which(b)]
        missing += [f"ENV: {e}" for e in envs if not os.environ.get(e)]
        return SkillRecord(
            name=name,
            source=source,
            root_dir=root_dir,
            content=content,
            description=meta.get("description") or name,
            when_to_use=meta.get("when_to_use", ""),
            always=_as_bool(config.get("always")) or _as_bool(meta.get("always")),
            requires_bins=bins,
            requires_env=envs,
            available=not missing,
            missing=", ".join(missing),
        )
