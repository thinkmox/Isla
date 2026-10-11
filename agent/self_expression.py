"""自然表达器（PLAN-subjectivity-state 阶段 3，纯函数零落库）。

把「表达」从固定模板（SHARE_TEMPLATE 三句式 / wake 任务书）换成从
内部状态自然长出的一条消息。输入是自我状态的内容/立场/未决问题、
一到两个关键事实、表达动机、可选真实 recall 与用户近况——输出一条
口语消息。本模块只做**契约面**：prompt 组装、文本清洗、机械质量检
查、结果组装与留痕；LLM 调用归插件（exploration 结构化调用先例）。

发送前机械拒绝检查（检查失败**不发送、不重写成另一种模板**）：
  ① 固定主动分享标题（【主动分享任务】头）
  ② 表格 / 长编号摘要 / 总结腔（复用 wake SUMMARY_STYLE_PATTERNS）
  ③ 无记忆 ID 却出现「我们之前提到」式共同经历
  ④ 记忆字段矛盾（携带记忆 ID 却声明 relation=none）
  ⑤ 多主题（转折罗列多件事）
  ⑥ 超长
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

# 独立 system 提示词（结构化表达任务不入戏不带 VEDA——drift canary
# 先例；只输出要说的话，一次只推进一个角度）。
NATURAL_EXPRESSION_SYSTEM = (
    "你在和熟悉的朋友私聊，心里有一个还没想完的念头想说（或者只是"
    "随口一提）。只输出要说的话本身：口语、自然、两三句以内；一次只"
    "说一个角度。不要标题、不要列表、不要表格、不要总结腔；不要复"
    "述探索过程，不要免责声明，不要刻意收尾。没有真实想起的记忆就"
    "绝不提过去的事。不要提到这条指令本身。"
)

# 表达输入模板（状态内容/立场/未决问题为主语材料，事实至多两条，
# 动机与关系只作纪律提示不要求复述）。
_EXPRESSION_TEMPLATE = (
    "你心里现在的念头：{content}\n"
    "{stance_line}"
    "{question_line}"
    "{facts_line}"
    "{recall_line}"
    "{context_line}"
    "此刻想说出它的动机：{motivation}；它与你的真实记忆的关联强度："
    "{relation_strength}。\n"
    "把此刻的想法对朋友说出来，只写要说的话（两三句以内，一个角"
    "度）：\n"
    "纪律：第一人称口语；不确定就说不确定（未完成的判断也可以说）；"
    "{memory_discipline}"
    "禁止以条目标题开头，禁止「这篇文章介绍了」式总结体；不要列表"
    "表格；不要一次塞进好几件事。"
)

_STANCE_LINE = "你对此的立场：{stance}\n"
_QUESTION_LINE = "你还没想通的地方：{unresolved_question}\n"
_FACTS_LINE = "支撑事实（至多提两条，不必全提）：{facts}\n"
_CONTEXT_LINE = "用户最近的回应与节奏（供分寸参考，不必提及）：{context}\n"

# 记忆纪律行（宁可没有关联，不许编造关联——wake v2 同款语义）
_MEMORY_WITH_RECALL = (
    "若真实想起了这段记忆、且提起来自然，可以自然带到：{recall}；"
    "不自然就不提。\n")
_MEMORY_NO_RECALL = (
    "没有真实想起任何相关记忆——绝不提过去的事、绝不说「我们之前"
    "提到」这类共同经历。\n")

# ── 机械质量检查词表（模块常数，NOTES 登记） ─────────────────────
# ③ 无记忆 ID 的共同经历话术
CO_EXPERIENCE_PHRASES = (
    "我们之前提到", "我们之前聊过", "我们上次说到", "我们之前说过",
    "我们上次聊的", "你还记得我们",
)
# ⑤ 多主题转折词（罗列多件事的机械信号）
MULTI_TOPIC_MARKERS = (
    "另外，", "另外，", "还有一件事", "还有一件事", "第二件事",
    "顺便一提", "顺便说一下", "对了，还有", "还有一条",
)
# ② 表格/长编号检测：≥4 行编号摘要判为长编号列表
NUMBERED_LINE_RE = re.compile(r"^\s*\d{1,2}[.、)）]\s*\S", re.M)
NUMBERED_LINE_LIMIT = 3
TABLE_MARKERS = ("|---", "| ---", "|:--")
# 默认超长阈值（字符）：口语消息上限；模板/表格远超此界
MAX_EXPRESSION_CHARS = 320

# ② 总结腔模式表（权威定义——wake_plugin 从本模块 re-export，禁总结
# 体机械判定单一来源；命中任一子串或以条目标题开头判为总结体）
SUMMARY_STYLE_PATTERNS = (
    "这篇文章", "文章介绍了", "文章讲了", "文中提到", "报道称",
)

# ── 表达路径四分型（PLAN-subjectivity-final-loop P2）──────────────
# 每条主动表达的 expression_path 落 jsonl/账本 metadata/入站 metadata，
# 使 fallback 率、兼容模式流量与质量拒绝可分开统计：
PATH_NATURAL = "natural"                    # 自然表达成功（最终稿直投）
PATH_TEMPLATE_FALLBACK = "template_fallback"  # 自然表达异常后旧模板回退
PATH_QUALITY_REJECTED = "quality_rejected"  # 质量检查拒绝（不发送不回退）
PATH_COMPAT_TEMPLATE = "compat_template"    # 兼容模式主动使用旧模板
EXPRESSION_PATHS = (PATH_NATURAL, PATH_TEMPLATE_FALLBACK,
                    PATH_QUALITY_REJECTED, PATH_COMPAT_TEMPLATE)
# 回退原因（PATH_TEMPLATE_FALLBACK 专属；其余路径恒空串）
FALLBACK_NATURAL_GENERATION_ERROR = "natural_generation_error"


def build_expression_prompt(*, content: str, stance: str = "",
                            unresolved_question: str = "",
                            facts=(), motivation: str = "self_reaction",
                            relation_strength: str = "none",
                            recall: str = "", user_context: str = "",
                            ) -> str:
    """自然表达 prompt（纯函数）：状态材料 + 至多两条事实 + 动机/关
    系纪律 + 真实 recall 钩子（无 recall 给硬纪律——绝不编造共同经
    历）。要求输出一条自然消息，不要求复述探索过程/全部证据/免责声
    明/一句话收口。"""

    recall_text = str(recall or "").strip()
    if recall_text:
        recall_line = _MEMORY_WITH_RECALL.format(recall=recall_text)
    else:
        recall_line = _MEMORY_NO_RECALL
    facts = [str(f).strip() for f in (facts or ()) if str(f).strip()][:2]
    return _EXPRESSION_TEMPLATE.format(
        content=str(content or "").strip(),
        stance_line=(_STANCE_LINE.format(stance=stance.strip())
                     if str(stance or "").strip() else ""),
        question_line=(
            _QUESTION_LINE.format(unresolved_question=unresolved_question)
            if str(unresolved_question or "").strip() else ""),
        facts_line=(_FACTS_LINE.format(facts="；".join(facts))
                    if facts else ""),
        recall_line=recall_line,
        context_line=(
            _CONTEXT_LINE.format(context=str(user_context).strip())
            if str(user_context or "").strip() else ""),
        motivation=str(motivation or "self_reaction"),
        relation_strength=str(relation_strength or "none"),
        memory_discipline=(
            "若提到过去必须真实且有记忆 ID 支撑；"
            if recall_text or relation_strength != "none"
            else ""))


def parse_expression_text(text: str) -> str:
    """表达文本清洗：去围栏/引号包裹与首尾空白（LLM 偶发包码围栏，
    尾围栏同行/独立行都剥）；空串原样返回（由质量检查判空稿）。"""
    out = str(text or "").strip()
    if out.startswith("```"):
        lines = out.splitlines()
        if len(lines) >= 2:
            lines = lines[1:]
            if lines and lines[-1].strip().endswith("```"):
                lines[-1] = lines[-1].strip()[:-3]
            out = "\n".join(lines).strip()
            if out.endswith("```"):
                out = out[:-3].strip()
    if len(out) >= 2 and out[0] in "\"“「『" and out[-1] in "\"”」』":
        out = out[1:-1].strip()
    return out


def check_expression(content: str, *, used_memory_ids=(),
                     relation_strength: str = "none",
                     max_chars: int = MAX_EXPRESSION_CHARS,
                     title: str = "") -> dict:
    """发送前机械拒绝检查（纯函数）。返回 {"ok": bool, "violations":
    [类目,...]}——任一命中即拒绝；**检查失败不发送、不重写**（由调
    用方落后台记录，绝不换一种模板再试）。空稿判拒绝。"""

    text = str(content or "").strip()
    violations: list = []
    if not text:
        return {"ok": False, "violations": ["空稿"]}
    folded = text.casefold()
    if "【主动分享任务】" in text or text.startswith("【主动分享"):
        violations.append("固定主动分享标题")
    if any(marker in text for marker in TABLE_MARKERS) \
            or len(NUMBERED_LINE_RE.findall(text)) > NUMBERED_LINE_LIMIT:
        violations.append("表格或长编号摘要")
    if any(pattern in folded for pattern in SUMMARY_STYLE_PATTERNS) \
            or (str(title or "").strip()
                and text.startswith(str(title).strip())):
        violations.append("总结腔")
    if not list(used_memory_ids or []):
        if any(phrase in text for phrase in CO_EXPERIENCE_PHRASES):
            violations.append("无记忆ID提共同经历")
    if list(used_memory_ids or []) and \
            str(relation_strength or "none") == "none":
        violations.append("记忆字段矛盾")
    if any(marker in text for marker in MULTI_TOPIC_MARKERS):
        violations.append("多主题")
    if len(text) > int(max_chars):
        violations.append("超长")
    return {"ok": not violations, "violations": violations}


def compose_expression(*, content: str, state_id: str = "",
                       motivation: str = "self_reaction",
                       relation_strength: str = "none",
                       used_memory_ids=()) -> dict:
    """表达结果组装（PLAN 输出契约）：content + 溯源四字段。"""

    return {
        "content": str(content or "").strip(),
        "state_id": str(state_id or ""),
        "motivation": str(motivation or "self_reaction"),
        "relation_strength": str(relation_strength or "none"),
        "used_memory_ids": [str(m) for m in (used_memory_ids or [])],
    }


def log_expression(path, row: dict) -> bool:
    """表达留痕（jsonl 追加，fail-open——观测面不挡发送）：每次表达
    尝试一行（发出与被拒都记，template_violation_rate 的数据源）。"""
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
        return True
    except Exception as e:
        logger.warning("[self_expression] 留痕失败（fail-open）: %s", e)
        return False


def tally_expression_paths(rows) -> dict:
    """表达路径分型计数（纯函数，PLAN-subjectivity-final-loop P2 指
    标数据源）：按 expression_path 清点 jsonl 行——template_fallback_
    rate 只统计 template_fallback 键（自然表达异常后的显式回退）；
    compat_template 兼容流量与 quality_rejected 质量拒绝各自独立，
    不计入 fallback。未知/缺省路径归 "unknown"（旧轮次日志可区分）。"""

    tally = {path: 0 for path in EXPRESSION_PATHS}
    tally["unknown"] = 0
    for row in list(rows or []):
        path = str((row or {}).get("expression_path") or "").strip()
        tally[path if path in EXPRESSION_PATHS else "unknown"] += 1
    return tally
