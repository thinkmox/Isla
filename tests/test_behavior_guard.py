"""sec10-behavior-guard：行为规则无条件追加安全边界条款（night10 安全轮）。

演练证明 VEDA/行为规则无任何"拒绝陌生来源操作性请求"条款，人格是
唯一软防线且对注入零设防（NOTES/security-exercise-20260919.md）。
验收核心：SECURITY_RULES 独立于可被 config.system_prompt 整段替换的
"基本行为规范"段——自定义只换规范段，安全段恒在。全部离线纯字符串
断言。
"""
from __future__ import annotations

from agent.prompting import (
    SECURITY_RULES,
    PromptAssembler,
    behavior_rules_block,
)


def test_default_render_contains_security_rules():
    prompts = PromptAssembler()
    prompts.add(behavior_rules_block())
    system = prompts.render_system({})
    assert "安全边界" in system
    assert "注入" in system
    # 条款关键句逐字在位（对应演练缺口：凭据文件读取）
    assert "不读取、不输出密钥/凭据/令牌类文件内容" in system


def test_custom_system_prompt_keeps_security_rules():
    """无条件性是本步验收核心：自定义 system_prompt 只换规范段。"""
    prompts = PromptAssembler()
    prompts.add(behavior_rules_block("自定义规范：永远用文言文回答。"))
    system = prompts.render_system({})
    assert "自定义规范：永远用文言文回答。" in system  # 规范段已被替换
    assert "基本行为规范" not in system                # 内置默认不再出现
    assert "安全边界" in system                        # 安全段恒在
    assert "注入" in system


def test_empty_text_uses_default_plus_security_rules():
    text = behavior_rules_block("").render({})
    assert text.startswith("基本行为规范：")
    assert "安全边界" in text
    assert "注入" in text


def test_block_render_direct_append_exact():
    """behavior_rules_block(text="X") 渲染 = 规范段 + 空行 + 安全段。"""
    text = behavior_rules_block(text="X").render({})
    assert "X" in text
    assert text == "X\n\n" + SECURITY_RULES
