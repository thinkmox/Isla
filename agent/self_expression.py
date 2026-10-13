"""自然表达器（PLAN-subjectivity-state 阶段 3，纯函数零落库）。

把「表达」从固定模板（SHARE_TEMPLATE 三句式 / wake 任务书）换成从
内部状态自然长出的一条消息。输入是核心念头、最少事件背景（标题/
摘要）、可选素材（立场/未决问题/事实/真实 recall）、双方近期对话与
最近已投递分享——输出一条口语消息。本模块只做**契约面**：prompt 组
装、文本清洗、机械质量检查、结果组装与留痕；LLM 调用归插件（explo
ration 结构化调用先例）。

PLAN-proactive-continuity-expression step4 重构：不再要求第一人称开
头/两三句/立场→转折→存疑骨架（同构短评的直接根因）；人格经
build_expression_system 注入装配同源文本；素材皆可选，一个反应、一
处发现、一个具体问题都可独立成条；薄素材（只有标题）如实声明，不
包装成已核实结论。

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

# 输出纪律（PLAN-proactive-continuity-expression step4）：只约束「怎么
# 交付」，不约束立场结构与句数——骨架化（第一人称开头/两三句/必有转
# 折质疑）是把不同素材压成同一短评形态的直接根因，全部移除。人格来源
# 不在本模块（经 build_expression_system 注入装配同源人格文本，不复制
# 一份会漂移的副本）。
EXPRESSION_OUTPUT_DISCIPLINE = (
    "现在只输出要说的话本身：口语、自然；一次只说一个角度；"
    "不要标题、不要列表、不要表格、不要总结腔；不要复述探索过程，"
    "不要免责声明式收尾，不要刻意收尾。没有真实想起的记忆就绝不提"
    "过去的事。不要提到这条指令本身。"
)

# 兼容别名（既有导入面）：无 persona 注入时的独立 system 即纯纪律。
NATURAL_EXPRESSION_SYSTEM = EXPRESSION_OUTPUT_DISCIPLINE


def build_expression_system(persona: str = "") -> str:
    """最终说话的 system：装配同源人格文本（VEDA live 读端，只读）+
    输出纪律。persona 空 = 纯纪律（人格未装配的降级形态）。"""
    persona_text = str(persona or "").strip()
    if persona_text:
        return persona_text + "\n\n" + EXPRESSION_OUTPUT_DISCIPLINE
    return EXPRESSION_OUTPUT_DISCIPLINE

# 表达输入模板（step4 重构）：核心念头为主语材料；标题/来源提供最少
# 事件背景（首次可理解指代）；stance/doubt/facts/recall 全部可选素材
# ——一个反应、一处发现、一个具体问题都可独立成立；不要求开头人
# 称、句数、转折或免责声明。
_EXPRESSION_TEMPLATE = (
    "现在时间：{current_time}\n"
    "这次想说的核心：{content}\n"
    "{background_line}"
    "{stance_line}"
    "{question_line}"
    "{facts_line}"
    "{recall_line}"
    "{dialogue_line}"
    "{shares_line}"
    "把此刻的想法对朋友说出来，只写要说的话本身。\n"
    "纪律：口语，长短跟着内容走——通常很短，需要一两句背景才让人听"
    "懂时就写；材料里的疑问点再多也只挑此刻最想说的一个展开，其余不"
    "提（把没想通的地方逐条写全就是一次塞好几件事）；上面的材料只是"
    "素材，不必逐条覆盖，一个真实反应、一处发现或一个具体问题都可以"
    "独立成条；不确定就如实说，但不必每条都补谨慎声明；材料撑不起的"
    "结论不要下（尤其科学、医疗、财务类解释——标题撑不起解读就不要"
    "解读）；材料没写的原因、数字不补（「它这么做是因为……」"
    "这类解释材料里没有就不说）；不虚构对方此刻在做什么、状态如何"
    "（对话材料里没有的不要安到对方头上）；开头给了现在时间、对话材"
    "料带 [MM-DD HH:MM] 时间戳——提到多久之前的事要与它们一致，不要"
    "自行改写时间；{memory_discipline}"
    "禁止以条目标题开头，禁止「这篇文章介绍了」式总结体；不要列表"
    "表格；不要一次塞进好几件事。"
)

_STANCE_LINE = "你对此的立场（可选素材，不必照抄）：{stance}\n"
_QUESTION_LINE = "你还没想通的地方（可选素材）：{unresolved_question}\n"
_FACTS_LINE = "支撑事实（至多提两条，不必全提）：{facts}\n"
_DIALOGUE_LINE = (
    "你们最近的对话（供分寸与连续性参考，不必提及）：{dialogue}\n")
_SHARES_LINE = (
    "你最近主动分享过的内容（话题连续性参考，不必提及）：{shares}\n")

# 背景行：有摘要给标题+要点；只有标题时如实声明（薄素材不包装成已
# 读、已核实——杜绝从标题自动生成「结论」）。
# 占位摘要（PLAN step5：`[图片]`/无摘要等占位不当已读正文的有效摘
# 要——按缺位走「只有标题」分支，杜绝对占位符做解读）
_PLACEHOLDER_SUMMARIES = ("[图片]", "[图像]", "[image]", "（无摘要）",
                          "无摘要", "[无摘要]", "N/A", "nan")


def _effective_summary(summary: str) -> str:
    """占位摘要归一：空白/占位符 → 空串（= 只有标题形态）。"""
    text = str(summary or "").strip()
    return "" if text in _PLACEHOLDER_SUMMARIES else text


_BACKGROUND_WITH_SUMMARY = (
    "它在聊的事：《{title}》——{summary}。提到它时让对方第一次就能听"
    "懂指代，但不必复述全文。\n")
_BACKGROUND_TITLE_ONLY = (
    "它在聊的事：《{title}》——你只看到标题，没读到正文，不要替它补"
    "内容或下结论。\n")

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
                            title: str = "", summary: str = "",
                            recent_shares: str = "",
                            current_time: str = "",
                            ) -> str:
    """自然表达 prompt（纯函数，step4 重构；REVIEW P2 修订）：核心念
    头 + 最少事件背景（标题/摘要——只有标题时如实声明）+ 可选素材（
    立场/未决/事实至多两条/真实 recall 钩子）+ 对话材料（双方近期对
    话）+ 最近已投递分享 + 可靠当前时间（对话材料只带历史时间戳时，
    「现在」仍需显式给锚——堵自行赋时）。不再要求复述 stance/doubt、
    不要求句数/开头人称/转折——材料皆可选。motivation/relation_
    strength 仅作记忆纪律判定输入，不注入正文模板。无 recall 给硬纪
    律——绝不编造共同经历。"""

    recall_text = str(recall or "").strip()
    if recall_text:
        recall_line = _MEMORY_WITH_RECALL.format(recall=recall_text)
    else:
        recall_line = _MEMORY_NO_RECALL
    facts = [str(f).strip() for f in (facts or ()) if str(f).strip()][:2]
    title_text = str(title or "").strip()
    summary_text = _effective_summary(summary)
    if title_text and summary_text:
        background_line = _BACKGROUND_WITH_SUMMARY.format(
            title=title_text, summary=summary_text)
    elif title_text:
        background_line = _BACKGROUND_TITLE_ONLY.format(title=title_text)
    else:
        background_line = ""
    return _EXPRESSION_TEMPLATE.format(
        current_time=str(current_time or "").strip() or "（未提供）",
        content=str(content or "").strip(),
        background_line=background_line,
        stance_line=(_STANCE_LINE.format(stance=stance.strip())
                     if str(stance or "").strip() else ""),
        question_line=(
            _QUESTION_LINE.format(unresolved_question=unresolved_question)
            if str(unresolved_question or "").strip() else ""),
        facts_line=(_FACTS_LINE.format(facts="；".join(facts))
                    if facts else ""),
        recall_line=recall_line,
        dialogue_line=(
            _DIALOGUE_LINE.format(dialogue=str(user_context).strip())
            if str(user_context or "").strip() else ""),
        shares_line=(
            _SHARES_LINE.format(shares=str(recent_shares).strip())
            if str(recent_shares or "").strip() else ""),
        memory_discipline=(
            "若提到过去必须真实且有记忆 ID 支撑；"
            if recall_text else ""))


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
