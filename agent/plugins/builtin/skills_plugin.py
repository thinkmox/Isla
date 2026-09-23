"""SkillsPlugin（night23-skills-loader）：技能目录进 prompt + load_skill
渐进披露——契约贡献面 contribute_tools / contribute_prompt_blocks 的首次
真实使用（冻结面本身不变，MemoryPlugin 两方法保持空）。

prompt 块（priority 遵循渲染序）：
- skills_catalog（20）：触发规则 + `<skills>` 目录摘要；技能空集渲染
  空串不进 prompt（Isla PromptBlock 空串=块缺席）；
- active_skills（45）：always 技能全文注入（无则缺席）。
"""
from __future__ import annotations

from typing import Any

from agent.plugins.base import Plugin
from agent.prompting import PromptBlock
from agent.skills import SkillsLoader
from agent.tools.base import Tool


class LoadSkillTool(Tool):
    """按名称加载 SKILL.md 全文（照搬原版三分支错误文案）。"""

    def __init__(self, skills: SkillsLoader) -> None:
        self._skills = skills

    @property
    def name(self) -> str:
        return "load_skill"

    @property
    def description(self) -> str:
        return (
            "按 skill 名称加载完整 SKILL.md 指令。凡是用户明确提到某个 skill，"
            "或说“有一个 skill 可以帮助你”“去看看那个 skill”，都应先调用本工具，"
            "不要先自己猜、不要先用 read_file/find/shell 去找 SKILL.md。"
            "反例：用户说“差不太多 有一个skill 可以帮助你进一步了解 你去看看呢”，"
            "这就是应该立刻 load_skill(\"weather\") 的场景。"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "skill": {
                    "type": "string",
                    "description": "要加载的 skill 名称，例如 weather",
                },
            },
            "required": ["skill"],
        }

    async def execute(self, skill: str = "", **kwargs: Any) -> str:
        name = (skill or "").strip()
        if not name:
            return "错误：缺少 skill 名称。"

        record = self._skills.load_skill_record(name)
        if record is None:
            available = [
                item.name
                for item in self._skills.list_skill_records(filter_unavailable=False)
            ]
            if not available:
                return f"错误：未找到 skill：{name}。当前没有可用的 skill。"
            return f"错误：未找到 skill：{name}。\n已发现 skill：{', '.join(available)}"

        if not record.available:
            return f"错误：skill 不可用：{name}。\n缺失依赖：{record.missing}"

        content = self._skills.load_skill_body(name)
        if not content:
            return f"错误：skill 内容为空：{name}。"

        return (
            f"# Skill: {record.name}\n\n"
            f"Source: {record.source}\n"
            f"Base directory: {record.root_dir.resolve()}\n\n"
            "如果本 skill 提到相对路径，请按 Base directory 拼接后读取。\n\n"
            "---\n\n"
            f"{content}"
        )


# 目录块前言：触发规则参考 build_skills_catalog_prompt（行为对齐）
_CATALOG_PREAMBLE = """# Skills

以下技能扩展了你的能力范围。

**触发规则（强制，不可跳过）**
- 用户消息中出现技能名称（含 `$技能名` 语法），或任务明显与某技能描述匹配 → 该轮**必须**使用该技能
- 使用方式：先调用 `load_skill(skill="技能名")` 读取完整 SKILL.md 指令，再执行；不得在未读取指令的情况下执行
- 不要自己猜测或用其他工具读取 SKILL.md 路径；skill 的根目录由 `load_skill` 返回
- 同时匹配多个技能时，全部使用，说明执行顺序
- 跳过了明显匹配的技能时，必须说明理由
- 技能不跨轮沿用，除非用户再次提及
- `available="false"` 的技能表示依赖未安装，不要加载正文；先根据 `<requires>` 排查依赖"""


class SkillsPlugin(Plugin):
    """技能目录插件：load_skill 工具 + 目录/always 两个 prompt 块。"""

    def __init__(self, loader: SkillsLoader) -> None:
        self._loader = loader

    @property
    def name(self) -> str:
        return "skills"

    def contribute_tools(self) -> list:
        return [LoadSkillTool(self._loader)]

    def contribute_prompt_blocks(self) -> list:
        return [
            PromptBlock("skills_catalog", 20, self._render_catalog),
            PromptBlock("active_skills", 45, self._render_active),
        ]

    def _render_catalog(self, ctx: dict) -> str:
        summary = self._loader.build_skills_summary()
        if not summary:
            return ""
        return f"{_CATALOG_PREAMBLE}\n\n{summary}"

    def _render_active(self, ctx: dict) -> str:
        names = self._loader.get_always_skills()
        if not names:
            return ""
        content = self._loader.load_skills_for_context(names)
        if not content:
            return ""
        return f"# Active Skills\n\n{content}"
