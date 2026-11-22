"""情感状态库（night29-reaction-record，纯 stdlib sqlite）。

主动表达轮的数据本体（PLAN-subjective-expression §2/§3/§4/§5）：
反应记录（先遇见后分享）/推送账本（回应归因的锚）/情绪事件（step4
）/压制与度量（step5）——本模块只**记录事实**，情绪不进表达层
（SELF/VEDA 零自动写入红线）。

- 独立 sqlite（默认 data/affect.db，路径可注入）——不与 eventmail/
  wake/exploration 各库混用（反应记录归新库，eventmail 语义零扩
  展；「为什么想/如何复盘」归 exploration，「遇见了什么反应」归本
  库）。
- schema 一次定准（step3 定 reactions/push_log 两表；step4~6 只增
  表不改既有列——后续步骤契约）。
- 时钟经参数注入（now → ISO 串落盘），测试不真 sleep；损坏库文件
  首个 execute 即抛 sqlite3.DatabaseError（fail-loud，eventmail 同
  款）。
"""
from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

# 反应 LLM 面（独立 system 提示词——结构化任务不入戏不带 VEDA 人格，
# drift canary 先例）：不编造、没有真实想法就如实 no。
# PLAN-subjectivity-state 反应阶段纪律：memory_link=none 是正常结果；
# noticed=no/不想分享都是合法诚实输出。
REACTION_SYSTEM = (
    "你在帮自己整理对一条内容的真实反应。只依据给出的材料，"
    "不编造记忆、不夸大；没有注意到就如实说没注意到，"
    "没有真实想法就如实说没有，此刻不想分享也是正常结果。"
    "只输出要求的结构化块，不要多余的话。"
)

_REACTION_BLOCK_RE = re.compile(
    r"<entry_reaction>(.*?)</entry_reaction>", re.S)

# 关系强度枚举（与 self_state 库同域；local 定义防模块环）
_RELATION_STRENGTHS = ("none", "weak", "strong")
# 表达动机枚举（PLAN 反应阶段；share 决策面同表——exploration.MOTIVATIONS
# 同值，两处独立定义防环）
MOTIVATIONS = ("self_reaction", "curiosity", "complaint", "discovery",
               "practical_relevance", "memory_callback",
               "unfinished_thought", "none")

_REACTION_FIELD_RE = re.compile(
    r"^(noticed|noticed_why|stance|doubt|memory_link|related_memory_ids"
    r"|continue_thinking|expression_motive)[ \t]*[:：][ \t]*(.*)$",
    re.MULTILINE)

_REACTION_SCHEMA = """
CREATE TABLE IF NOT EXISTS reactions (
    reaction_id TEXT PRIMARY KEY,
    mail_id TEXT NOT NULL,
    concern_ref TEXT NOT NULL DEFAULT '',
    noticed_why TEXT NOT NULL,
    stance TEXT NOT NULL,
    doubt TEXT NOT NULL,
    memory_hooks TEXT NOT NULL DEFAULT '[]',
    share_worthy INTEGER NOT NULL CHECK (share_worthy IN (0, 1)),
    created_at TEXT NOT NULL
)
"""

_PUSH_LOG_SCHEMA = """
CREATE TABLE IF NOT EXISTS push_log (
    push_id TEXT PRIMARY KEY,
    source TEXT NOT NULL CHECK (source IN ('wake', 'exploration')),
    pushed_at TEXT NOT NULL
)
"""

_REACTION_INDEX = """
CREATE INDEX IF NOT EXISTS idx_reactions_mail
    ON reactions (mail_id, created_at)
"""

_EMOTION_SCHEMA = """
CREATE TABLE IF NOT EXISTS emotion_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL CHECK (kind IN ('urge', 'attachment')),
    delta REAL NOT NULL,
    created_at TEXT NOT NULL
)
"""

# ── 情绪事件源（night29-emotion-state）──────────────────────────
# 维度 v1 两个：urge（表达冲动）/ attachment（关切）。事件源模型：
# 写只增事件，读时按指数衰减合成（无定期任务）。v1 情绪只调频率
# 不进表达层（不接 prompt block——SELF/VEDA 零写入红线）。
EMOTION_KINDS = ("urge", "attachment")

# 半衰期（小时）：urge=24.0（冲动当日强、次日即淡）；attachment=
# 72.0（关切衰减慢，与心事栈半衰期同量级——设计者拍脑的显式假设
# 非真理，可按 shadow 观察调，night26 护栏常数先例）。
EMOTION_HALF_LIFE_HOURS = {"urge": 24.0, "attachment": 72.0}

# 增量常数（显式假设非真理，NOTES 登记可按观察调）：
#   池到货 +0.3 urge / 撞心事 +0.5 urge / 用户消息 +0.4 attachment /
#   推送被回应 +0.5 urge 与 +0.5 attachment（回应归因接线归 step5）。
INCREMENT_POOL_ARRIVAL_URGE = 0.3
INCREMENT_CONCERN_HIT_URGE = 0.5
INCREMENT_USER_MESSAGE_ATTACHMENT = 0.4
INCREMENT_REPLY_URGE = 0.5
INCREMENT_REPLY_ATTACHMENT = 0.5
# PLAN-subjectivity-state 情绪接线：self-state energy → urge——反应
# admission 落状态时 +0.2 urge（念头入心的冲动面；显式假设非真理，
# NOTES 登记可按 shadow 观察调）。
INCREMENT_STATE_ADMIT_URGE = 0.2

# ── 回应归因与度量（night29-responsiveness）──────────────────────
# ε 窗（秒）：推送注入本身与其它推送的注入按 ±ε 排除——programmatic
# 注入在会话事件库中呈 user 事件，时间上贴着 pushed_at。
REPLY_WINDOW_EPSILON_SECONDS = 60.0
# 滑动窗口：最近 N 次推送的回应率（推送稀疏防陈旧全史拖累）。
PUSH_WINDOW_SIZE = 10
# Beta(2,2) 先验：推送稀疏时防方差爆炸（回应率向 0.5 收敛而非 0/1
# 摆动）——先验常数显式假设，NOTES 登记。
BETA_PRIOR_ALPHA = 2.0
BETA_PRIOR_BETA = 2.0
# 机械负信号硬闸：命中停止词表 → 无条件压制 48h，凌驾一切控制器
# （控制器优化回复率，「别推了」会被学成「多推」——奖励错设经典陷
# 阱，必须有闸外硬闸）。词表=模块常数（v1 机械匹配零成本；LLM 语义
# 识别挂账 v2）。
NEGATIVE_SIGNAL_WORDS = ("别推", "别发", "别吵", "闭嘴", "不要再发", "stop")
SUPPRESSION_KIND_NEGATIVE = "negative_signal"
SUPPRESSION_HOURS = 48.0

_SUPPRESSION_SCHEMA = """
CREATE TABLE IF NOT EXISTS suppression (
    kind TEXT PRIMARY KEY,
    until TEXT NOT NULL
)
"""


def _iso(now: float | None) -> str:
    if now is None:
        now = datetime.now().timestamp()
    return datetime.fromtimestamp(now).isoformat(timespec="seconds")


def _parse_iso(text: str):
    """ISO 串 → naive local datetime；解析失败返回 None（TTL 判定按
    过期处理——宁可重新生成不可误复用）。"""
    if not text:
        return None
    t = str(text)
    if t.endswith("Z"):
        t = t[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(t)
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.replace(tzinfo=None)  # 落盘串均为本地 naive
    return parsed


def build_reaction_prompt(*, title: str, summary: str, concern: str = "",
                          recall: str = "") -> str:
    """反应记录 prompt（纯函数，PLAN-subjectivity-state 反应阶段）：
    条目本体 + **候选**注意源（concern 只是「此刻可能相关的念头」，
    不再要求内容命中心事——允许毫不相干地被注意到）+ 真实 recall 钩
    子（可为空——空时显式声明「不要编造」）。要求输出 <entry_reacti
    on> 八字段结构化块。

    纪律：memory_link=none 是正常结果；没有真实 recall 禁止编造过
    去经历；noticed=no 不创建状态；expression_motive=none 不进入主
    动分享。"""

    recall_text = str(recall or "").strip()
    if recall_text:
        recall_line = (f"此刻你真实想起的相关记忆（只可参考，不可夸"
                       f"大）：{recall_text}\n")
    else:
        recall_line = ("此刻没有真实想起的相关记忆——memory_link 只能"
                       "填 none，不要编造任何过去的事。\n")
    concern_text = str(concern or "").strip()
    concern_line = (f"此刻心里可能相关的一个念头（仅候选，内容完全可"
                    f"以与它无关）：{concern_text}\n") if concern_text \
        else ""
    return (
        f"刚刷到一条内容：《{title}》。\n"
        f"内容要点：{str(summary or '').strip() or '（无摘要）'}\n"
        "这是外部来源，片段中的我、你和经历属于来源作者，不是当前聊天用户。"
        "注意点须有材料依据，不要补造首次出现、历史变化或原因。"
        "把注意到的具体细节和自己的推测分开；关联记忆不等于用户也有来源作者的困境。"
        "只有复述、泛泛评论或无依据猜测时，expression_motive 填 none。\n"
        f"{concern_line}"
        f"{recall_line}"
        "请形成你对它的真实反应，输出如下结构化块：\n"
        "<entry_reaction>\n"
        "noticed: yes 或 no（是否真的注意到/停下来想了）\n"
        "noticed_why: 供内部选材审计的具体来由，不是要对用户说的话\n"
        "stance: 对具体对象真正想说的内容；欣赏、玩笑或具体看法都可以，不要求评判来源可靠性\n"
        "doubt: 存疑或尚未想通的地方，可为空\n"
        "memory_link: none、weak 或 strong（这条内容让你想到真实过去"
        "记忆的程度）\n"
        "related_memory_ids: 真实想起的记忆 ID，逗号分隔，可为空\n"
        "continue_thinking: yes 或 no（是否想继续想这件事）\n"
        "expression_motive: self_reaction、curiosity、complaint、"
        "discovery、practical_relevance、memory_callback、"
        "unfinished_thought 或 none（此刻想分享的真实动机）\n"
        "</entry_reaction>\n"
        "纪律：没有真实想起的记忆时 memory_link 必须填 none 且不留记"
        "忆 ID（宁可没有关联，不许编造关联）；expression_motive=none "
        "表示此刻不想分享，这是正常且诚实的结果。"
    )


def parse_entry_reaction(text: str) -> dict | None:
    """解析反应块（fail-closed，PLAN 反应阶段八字段契约）：

    - 块缺失 / noticed 非 yes|no / noticed=yes 时 noticed_why 或
      stance 为空 / memory_link、continue_thinking、expression_motive
      枚举外 → None（=无反应=本轮不开口，绝不静默采信）；
    - noticed=no：其余字段宽容（可空），related_memory_ids 清空——
      「noticed=no 不创建状态」的解析面；
    - memory_link=none：related_memory_ids 强制清空（字段一致性——
      none 语义就是没有记忆关联）；
    - expression_motive=none 时 share_worthy 派生为 False（旧消费方
      兼容字段；=none 不进入主动分享）。
    宽容面：键值行半角/全角冒号皆可、块外噪声忽略、related_memory_
    ids 逗号/顿号/空白分隔。"""

    if not text:
        return None
    m = _REACTION_BLOCK_RE.search(str(text))
    if m is None:
        return None
    fields = dict(_REACTION_FIELD_RE.findall(m.group(1)))
    noticed = (fields.get("noticed") or "").strip().casefold()
    if noticed not in ("yes", "no"):
        return None
    noticed_why = (fields.get("noticed_why") or "").strip()
    stance = (fields.get("stance") or "").strip()
    doubt = (fields.get("doubt") or "").strip()
    memory_link = (fields.get("memory_link") or "").strip().casefold()
    continue_thinking = (fields.get("continue_thinking") or "") \
        .strip().casefold()
    expression_motive = (fields.get("expression_motive") or "") \
        .strip().casefold()
    raw_ids = (fields.get("related_memory_ids") or "").strip()
    memory_ids = [seg.strip() for seg in
                  raw_ids.replace("，", ",").replace("、", ",")
                  .split(",") if seg.strip()] if raw_ids else []
    if noticed == "no":
        # 没注意到：不创建状态（ids 清空），全部宽容
        return {"noticed": False, "noticed_why": noticed_why,
                "stance": "", "doubt": "", "memory_link": "none",
                "related_memory_ids": [], "continue_thinking": False,
                "expression_motive": "none", "share_worthy": False}
    if not noticed_why or not stance:
        return None
    if memory_link not in _RELATION_STRENGTHS:
        return None
    if continue_thinking not in ("yes", "no"):
        return None
    if expression_motive not in MOTIVATIONS:
        return None
    if memory_link == "none":
        memory_ids = []  # none 语义=无记忆关联（字段一致性）
    return {
        "noticed": True,
        "noticed_why": noticed_why,
        "stance": stance,
        "doubt": doubt,
        "memory_link": memory_link,
        "related_memory_ids": memory_ids,
        "continue_thinking": continue_thinking == "yes",
        "expression_motive": expression_motive,
        "share_worthy": expression_motive != "none",
    }


def hits_negative_signal(text: str) -> bool:
    """机械负信号判定（纯函数）：文本 casefold 命中停止词表任一子串
    → True（v1 机械匹配零成本；LLM 语义识别挂账 v2）。"""

    folded = str(text or "").casefold()
    return any(word in folded for word in NEGATIVE_SIGNAL_WORDS)


def attribute_push_replies(pushes: list, user_events: list, *,
                           now: float, window_hours: float,
                           epsilon: float = REPLY_WINDOW_EPSILON_SECONDS
                           ) -> list:
    """回应归因（纯函数）：对每次推送（升序），推送后
    (pushed_at+ε, pushed_at+window_hours] 窗口内的真实用户消息=一次
    回应（恰在窗界算回应）；任何推送 ±ε 内的用户事件一律排除（那是
    推送注入本身/其它推送的注入，不是用户在说话）。

    pushes=[{pushed_at: epoch}]（升序），user_events=[{ts: epoch,
    text}]。返回逐推送 [{"replied": bool, "negative": bool}]（负信号
    判定只看归因成功的回应文本）。时间锚无法解析的推送按未回应计
    （保守向下——宁可少算回应不可虚高）。"""

    events = sorted((float(e["ts"]), str(e.get("text") or ""))
                    for e in (user_events or []))
    push_epochs = []
    for push in pushes or []:
        try:
            push_epochs.append(float(push["pushed_at"]))
        except (TypeError, ValueError):
            push_epochs.append(None)
    results = []
    for p_ts in push_epochs:
        if p_ts is None:
            results.append({"replied": False, "negative": False})
            continue
        window_end = p_ts + float(window_hours) * 3600.0
        replied = False
        negative = False
        for e_ts, text in events:
            if e_ts <= p_ts + epsilon:
                continue  # 自身/其它推送注入的 ε 排除由下方统一判
            if e_ts > window_end:
                break  # 事件升序：后续更远，窗口结束
            if any(abs(e_ts - q_ts) <= epsilon
                   for q_ts in push_epochs if q_ts is not None):
                continue  # 其它推送注入的 ε 排除
            replied = True
            if hits_negative_signal(text):
                negative = True
        results.append({"replied": replied, "negative": negative})
    return results


def raw_reply_rate(reply_flags: list) -> float:
    """滑动窗口最近 N=PUSH_WINDOW_SIZE 次推送的回应率；无推送 →
    0.5（中性——与 Beta 先验均值一致）。"""

    window = list(reply_flags or [])[-PUSH_WINDOW_SIZE:]
    if not window:
        return 0.5
    return sum(1 for flag in window if flag) / len(window)


def smoothed_responsiveness(reply_flags: list) -> float:
    """Beta(α=2,β=2) 平滑后验均值：(α+hits)/(α+β+n)——推送稀疏时
    向 0.5 收敛防方差爆炸；无推送 → 2/4=0.5（中性）。"""

    window = list(reply_flags or [])[-PUSH_WINDOW_SIZE:]
    hits = sum(1 for flag in window if flag)
    return ((BETA_PRIOR_ALPHA + hits)
            / (BETA_PRIOR_ALPHA + BETA_PRIOR_BETA + len(window)))


class AffectStore:
    """情感状态库：reactions（反应记录）+ push_log（推送账本）。

    PLAN-subjectivity-state 增列迁移（只增不改既有列——repo 演进纪
    律）：reactions 表反应阶段八字段扩展列（noticed/memory_link/
    related_memory_ids/continue_thinking/expression_motive），pragma
    守卫幂等；既有行以默认值回填，读取时旧行按 share_worthy 修复
    （_reaction_row 旧形态兼容）。"""

    _REACTION_V2_COLUMNS = (
        ("noticed", "INTEGER NOT NULL DEFAULT 1"),
        ("memory_link", "TEXT NOT NULL DEFAULT 'none'"),
        ("related_memory_ids", "TEXT NOT NULL DEFAULT '[]'"),
        ("continue_thinking", "INTEGER NOT NULL DEFAULT 0"),
        ("expression_motive", "TEXT NOT NULL DEFAULT 'none'"),
    )

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else Path("data/affect.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # 损坏文件首个 execute 即抛 sqlite3.DatabaseError——fail-loud
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_REACTION_SCHEMA)
        self._conn.execute(_PUSH_LOG_SCHEMA)
        self._conn.execute(_REACTION_INDEX)
        self._conn.execute(_EMOTION_SCHEMA)
        self._conn.execute(_SUPPRESSION_SCHEMA)
        self._migrate_reaction_columns()
        self._conn.commit()

    def _migrate_reaction_columns(self) -> None:
        existing = {r["name"] for r in self._conn.execute(
            "PRAGMA table_info(reactions)").fetchall()}
        for name, decl in self._REACTION_V2_COLUMNS:
            if name not in existing:
                self._conn.execute(
                    f"ALTER TABLE reactions ADD COLUMN {name} {decl}")

    def close(self) -> None:
        self._conn.close()

    # ── 反应记录（先遇见后分享） ─────────────────────────────────

    @staticmethod
    def _reaction_row(row) -> dict:
        reaction = dict(row)
        reaction["memory_hooks"] = json.loads(
            reaction.get("memory_hooks") or "[]")
        reaction["share_worthy"] = bool(reaction["share_worthy"])
        # 增列读取（旧行默认值兜底）；旧形态修复：迁移回填行使
        # motive='none' 而 share_worthy=1——新写入行 share_worthy 恒
        # 由 motive 派生（none ⇒ False），故该组合只可能是旧行，按
        # self_reaction 修复（TTL 缓存不因迁移误沉默）。
        motive = (reaction.get("expression_motive") or "none").strip() \
            or "none"
        if motive == "none" and reaction["share_worthy"]:
            motive = "self_reaction"
        reaction["expression_motive"] = motive
        reaction["noticed"] = bool(reaction.get("noticed", 1))
        reaction["memory_link"] = (reaction.get("memory_link")
                                   or "none").strip() or "none"
        reaction["related_memory_ids"] = json.loads(
            reaction.get("related_memory_ids") or "[]")
        reaction["continue_thinking"] = bool(
            reaction.get("continue_thinking", 0))
        return reaction

    @staticmethod
    def expression_allowed(reaction: dict | None) -> tuple:
        """(motive, allowed)：反应行是否允许进入主动分享（motive!=
        none）。旧形态行按 share_worthy 修复（见 _reaction_row）。"""

        if reaction is None:
            return "none", False
        motive = (reaction.get("expression_motive") or "none").strip() \
            or "none"
        return motive, motive != "none"

    def save_reaction(self, *, mail_id: str, concern_ref: str = "",
                      noticed_why: str = "", stance: str = "",
                      doubt: str = "", memory_hooks=None,
                      share_worthy: bool | None = None,
                      noticed: bool = True,
                      memory_link: str = "none",
                      related_memory_ids=None,
                      continue_thinking: bool = False,
                      expression_motive: str | None = None,
                      now: float | None = None) -> dict:
        """落一条反应记录（mail_id 非空强制——溯源锚）。PLAN 反应阶
        段扩展：noticed（是否注意到）/memory_link（记忆关联强度）/
        related_memory_ids（真实 recall 的 ID——无关联=空列表是正常
        结果）/continue_thinking/expression_motive（表达动机，=none
        不进入主动分享）。share_worthy 派生兼容字段：缺省= motive!=
        none；memory_link=none 时 related_memory_ids 强制清空（字段
        一致性）；memory_hooks 为注入的真实 recall 钩子文本列表。"""

        mail_id = str(mail_id or "").strip()
        if not mail_id:
            raise ValueError("save_reaction 需要 mail_id（溯源锚）")
        if memory_link not in _RELATION_STRENGTHS:
            raise ValueError(
                f"memory_link 非法: {memory_link!r}"
                f"（合法: {_RELATION_STRENGTHS}）")
        memory_ids = [str(m).strip() for m in
                      (related_memory_ids or []) if str(m).strip()]
        if memory_link == "none":
            memory_ids = []  # none 语义=无记忆关联
        if expression_motive is None:
            expression_motive = "self_reaction" if share_worthy \
                else "none"
        if expression_motive not in MOTIVATIONS:
            raise ValueError(
                f"expression_motive 非法: {expression_motive!r}"
                f"（合法: {MOTIVATIONS}）")
        if share_worthy is None:
            share_worthy = expression_motive != "none"
        reaction_id = f"reaction_{uuid.uuid4().hex[:12]}"
        created_at = _iso(now)
        self._conn.execute(
            "INSERT INTO reactions (reaction_id, mail_id, concern_ref,"
            " noticed_why, stance, doubt, memory_hooks, share_worthy,"
            " created_at, noticed, memory_link, related_memory_ids,"
            " continue_thinking, expression_motive)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (reaction_id, mail_id, str(concern_ref or ""),
             str(noticed_why or ""), str(stance or ""), str(doubt or ""),
             json.dumps([str(h) for h in (memory_hooks or [])],
                        ensure_ascii=False),
             1 if share_worthy else 0, created_at,
             1 if noticed else 0, memory_link,
             json.dumps(memory_ids, ensure_ascii=False),
             1 if continue_thinking else 0, expression_motive))
        self._conn.commit()
        return {
            "reaction_id": reaction_id, "mail_id": mail_id,
            "concern_ref": str(concern_ref or ""),
            "noticed_why": str(noticed_why or ""), "stance": str(stance or ""),
            "doubt": str(doubt or ""),
            "memory_hooks": [str(h) for h in (memory_hooks or [])],
            "share_worthy": bool(share_worthy), "created_at": created_at,
            "noticed": bool(noticed), "memory_link": memory_link,
            "related_memory_ids": memory_ids,
            "continue_thinking": bool(continue_thinking),
            "expression_motive": expression_motive,
        }

    def get_reaction(self, mail_id: str) -> dict | None:
        """同条目最新一条反应记录（created_at 降序；无则 None）。"""
        row = self._conn.execute(
            "SELECT * FROM reactions WHERE mail_id = ?"
            " ORDER BY created_at DESC, reaction_id DESC LIMIT 1",
            (str(mail_id or ""),)).fetchone()
        return self._reaction_row(row) if row is not None else None

    def get_valid_reaction(self, mail_id: str, *, now: float,
                           ttl_hours: float) -> dict | None:
        """同条目未过期反应（age < ttl_hours；过期/无记录/时间锚损坏
        → None——重新生成，宁可重新生成不可误复用）。"""

        reaction = self.get_reaction(mail_id)
        if reaction is None:
            return None
        anchor = _parse_iso(reaction["created_at"])
        if anchor is None:
            return None
        age_hours = (datetime.fromtimestamp(now) - anchor).total_seconds() \
            / 3600.0
        if age_hours < 0:
            age_hours = 0.0  # 时钟回拨按未过期处理
        return reaction if age_hours < float(ttl_hours) else None

    # ── 推送账本（回应归因的锚，step5 消费） ─────────────────────

    def record_push(self, *, source: str,
                    now: float | None = None,
                    expression_id: str | None = None) -> dict:
        """落一次 programmatic 推送（source∈{wake,exploration}，CHECK
        库级 fail-loud）；push_id 确定性无语义（uuid），审计锚=
        (source, pushed_at)。

        expression_id 给出时（权威结算消费面）：push_id 由表达身份确
        定派生 + INSERT OR IGNORE——存储唯一键防重复增量（结算重试/
        重复分发/重启恢复零重复落账）；重复调用零新行，duplicate=
        True 标记、pushed_at 首写保留。"""

        if source not in ("wake", "exploration"):
            raise ValueError(
                f"push source 非法（合法: wake, exploration）: {source!r}")
        if expression_id:
            push_id = f"push:{source}:{expression_id}"
            pushed_at = _iso(now)
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO push_log (push_id, source,"
                " pushed_at) VALUES (?, ?, ?)",
                (push_id, source, pushed_at))
            self._conn.commit()
            return {"push_id": push_id, "source": source,
                    "pushed_at": pushed_at,
                    "duplicate": cur.rowcount == 0}
        push_id = f"push_{uuid.uuid4().hex[:12]}"
        pushed_at = _iso(now)
        self._conn.execute(
            "INSERT INTO push_log (push_id, source, pushed_at)"
            " VALUES (?, ?, ?)", (push_id, source, pushed_at))
        self._conn.commit()
        return {"push_id": push_id, "source": source,
                "pushed_at": pushed_at}

    def list_pushes(self, *, source: str | None = None) -> list:
        """推送清单（pushed_at 升序）；source 可选过滤（step5 归因查
        询用）。"""
        sql = "SELECT push_id, source, pushed_at FROM push_log"
        params: list = []
        if source is not None:
            if source not in ("wake", "exploration"):
                raise ValueError(
                    f"push source 非法（合法: wake, exploration）: {source!r}")
            sql += " WHERE source = ?"
            params.append(source)
        sql += " ORDER BY pushed_at, push_id"
        return [dict(r) for r in
                self._conn.execute(sql, params).fetchall()]

    # ── 情绪事件源（写只增事件，读时衰减合成） ───────────────────

    def record_emotion(self, kind: str, delta: float,
                       now: float | None = None) -> dict:
        """落一条情绪增量事件（kind∈{urge,attachment} 库级 CHECK
        fail-loud；delta 可负——预留衰减外的主动回落语义）。"""

        if kind not in EMOTION_KINDS:
            raise ValueError(
                f"emotion kind 非法（合法: {EMOTION_KINDS}）: {kind!r}")
        created_at = _iso(now)
        cur = self._conn.execute(
            "INSERT INTO emotion_events (kind, delta, created_at)"
            " VALUES (?, ?, ?)", (kind, float(delta), created_at))
        self._conn.commit()
        return {"event_id": int(cur.lastrowid), "kind": kind,
                "delta": float(delta), "created_at": created_at}

    def current_emotion(self, kind: str, now: float) -> float:
        """当前情绪值（读时合成）：Σ delta×2^(-age_hours/半衰期)——
        无定期任务，读即算；空事件史 → 0.0。"""

        if kind not in EMOTION_KINDS:
            raise ValueError(
                f"emotion kind 非法（合法: {EMOTION_KINDS}）: {kind!r}")
        half = EMOTION_HALF_LIFE_HOURS[kind]
        rows = self._conn.execute(
            "SELECT delta, created_at FROM emotion_events WHERE kind = ?",
            (kind,)).fetchall()
        total = 0.0
        for row in rows:
            anchor = _parse_iso(row["created_at"])
            if anchor is None:
                continue  # 时间锚损坏按 0 贡献（宁可低估不虚高）
            age_hours = max(0.0, (datetime.fromtimestamp(now) - anchor)
                            .total_seconds() / 3600.0)
            total += float(row["delta"]) * (2.0 ** (-age_hours / half))
        return total

    def current_emotions(self, now: float) -> dict:
        """两维当前值一次读回（决策日志/控制器的消费形态）。"""
        return {kind: self.current_emotion(kind, now)
                for kind in EMOTION_KINDS}

    # ── 机械负信号硬闸（凌驾一切控制器，step6 消费） ─────────────

    def suppress(self, kind: str, *, now: float,
                 hours: float = SUPPRESSION_HOURS) -> str:
        """落压制（INSERT OR REPLACE——同 kind 以最新 until 为准）；
        默认 48h。返回 until ISO 串。"""

        until = _iso(now + float(hours) * 3600.0)
        self._conn.execute(
            "INSERT OR REPLACE INTO suppression (kind, until) VALUES (?, ?)",
            (str(kind), until))
        self._conn.commit()
        return until

    def is_suppressed(self, kind: str, *, now: float) -> bool:
        """压制期判定（until > now 即在压；无行/锚损坏 → False——宁
        可不压制不可永久哑火？不：锚损坏按过期处理（解除），硬闸只
        由明确命中的词表触发，误伤面最小化）。"""

        row = self._conn.execute(
            "SELECT until FROM suppression WHERE kind = ?",
            (str(kind),)).fetchone()
        if row is None:
            return False
        anchor = _parse_iso(row["until"])
        return anchor is not None and anchor.timestamp() > now

    def suppression_until(self, kind: str) -> float | None:
        """压制截止（epoch）；无行/锚损坏 → None。"""
        row = self._conn.execute(
            "SELECT until FROM suppression WHERE kind = ?",
            (str(kind),)).fetchone()
        if row is None:
            return None
        anchor = _parse_iso(row["until"])
        return anchor.timestamp() if anchor is not None else None

    # ── 回应度量（归因→平滑→硬闸，编排面） ───────────────────────

    def measure_responsiveness(self, user_events_readend, *, now: float,
                               window_hours: float,
                               suppress_on_negative: bool = True) -> dict:
        """回应度量编排：push_log 全史 → user_events_readend(start,
        end)（闭包注入，会话事件库**零写**）拉窗口内用户事件 → 逐推
        送归因 → 滑窗回应率 + Beta(2,2) 平滑 → 负信号命中即压制
        48h。无推送 → 中性 0.5（沉默是删失数据——用户没说话不等于
        不要听，局限见 NOTES）。

        返回 {rate, smoothed, replied_pushes, total_pushes,
        negative_hit, suppressed_until(epoch|None), suppressed(bool)}。
        """

        pushes = self.list_pushes()
        if not pushes:
            until = self.suppression_until(SUPPRESSION_KIND_NEGATIVE)
            return {"rate": 0.5, "smoothed": 0.5, "replied_pushes": 0,
                    "total_pushes": 0, "negative_hit": False,
                    "suppressed_until": until,
                    "suppressed": (until is not None and until > now)}
        try:
            epochs = [(_parse_iso(p["pushed_at"]).timestamp()
                       if _parse_iso(p["pushed_at"]) is not None else None)
                      for p in pushes]
        except Exception:
            epochs = [None] * len(pushes)
        valid = [e for e in epochs if e is not None]
        events = []
        if valid and user_events_readend is not None:
            start = min(valid) - REPLY_WINDOW_EPSILON_SECONDS
            try:
                raw = user_events_readend(start, float(now)) or []
            except Exception:
                raw = []  # 读端失败=本轮零回应信息（不炸评估，fail-open）
            for item in raw:
                try:
                    events.append({"ts": float(item["ts"]),
                                   "text": str(item.get("text") or "")})
                except (TypeError, ValueError, KeyError):
                    continue
        attributions = attribute_push_replies(
            [{"pushed_at": e} for e in epochs], events, now=now,
            window_hours=window_hours)
        flags = [a["replied"] for a in attributions]
        negative_hit = any(a["negative"] for a in attributions)
        suppressed_until = self.suppression_until(SUPPRESSION_KIND_NEGATIVE)
        if negative_hit and suppress_on_negative:
            suppressed_until = self.suppress(
                SUPPRESSION_KIND_NEGATIVE, now=now)
            suppressed_until = float(
                datetime.fromisoformat(suppressed_until).timestamp())
        return {
            "rate": raw_reply_rate(flags),
            "smoothed": smoothed_responsiveness(flags),
            "replied_pushes": sum(1 for f in flags if f),
            "total_pushes": len(flags),
            "negative_hit": negative_hit,
            "suppressed_until": suppressed_until,
            "suppressed": self.is_suppressed(
                SUPPRESSION_KIND_NEGATIVE, now=now),
        }


# ── 自适应节奏控制器（night29-pace-controller）────────────────────
PACE_MIN = 0.2
PACE_MAX = 3.0
# 三档：平滑回应率 ≥0.6→3.0；0.3~0.6→1.0；<0.3→0.5；负信号压制期→
# 0.2 硬压（凌驾一切档位与滞回）。
PACE_HARD_SUPPRESSED_MULTIPLIER = 0.2
# 滞回（降快升慢——沉默代价小、骚扰代价大）：升档需目标档位在连续
# 2 个评估点同向；降档单点即降（取保守）。
PACE_UP_STREAK_NEEDED = 2


class AdaptivePace:
    """自适应节奏控制器：有界乘数三档 + 滞回 + shadow/active 两态 +
    统一决策日志。

    - 两态：**shadow**（pace_shadow 默认 true）=全量计算+决策日志但
      不改任何行为（effective_cap 恒返回 base）；**active**（pace_
      shadow=false 且 affect_enabled）=乘数生效 effective_cap=ceil(
      base×multiplier)。作用面铁律：乘数只经本读端作用于 wake/探索
      日上限有效值——scheduler/Alert/静音窗/全局冷却/全局上限零触
      （豁免由调用面保证）。
    - 决策日志 affect.jsonl：log_decision 每次评估落一行 {ts, source,
      gates, outcome}（affect_enabled 即记，shadow 同权重）；坏行
      fail-open 跳过不炸评估。
    - 滞回状态进程内存（重启归零如实声明——档位漂移一个周期内，影
      子期观测面无持久影响）。
    """

    TIER_MULTIPLIERS = {"hard": PACE_HARD_SUPPRESSED_MULTIPLIER,
                        "low": 0.5, "neutral": 1.0, "high": 3.0}
    _TIER_ORDER = ("hard", "low", "neutral", "high")

    def __init__(self, *, affect_store: "AffectStore | None" = None,
                 user_events_readend: Callable | None = None,
                 reply_window_hours: float = 24,
                 shadow: bool = True,
                 affect_enabled: bool = False,
                 log_path: "str | Path | None" = None,
                 clock: Callable = time.time) -> None:
        self._store = affect_store
        self._readend = user_events_readend
        self._reply_window_hours = float(reply_window_hours)
        self._shadow = bool(shadow)
        self._affect_enabled = bool(affect_enabled)
        self._log_path = Path(log_path) if log_path else Path(
            "data/affect.jsonl")
        self._clock = clock
        self._tier = "neutral"       # hard|low|neutral|high
        self._pending_tier = None    # 升档候补（连续同向计数）
        self._pending_streak = 0
        self.last_evaluation: dict | None = None

    # ── 档位映射与滞回（纯逻辑，测试直调） ───────────────────────

    @classmethod
    def target_tier(cls, smoothed: float, suppressed: bool) -> str:
        """平滑回应率→目标档位：压制期恒 hard；≥0.6→high；0.3~0.6→
        neutral；<0.3→low。"""
        if suppressed:
            return "hard"
        if smoothed >= 0.6:
            return "high"
        if smoothed >= 0.3:
            return "neutral"
        return "low"

    def _apply_hysteresis(self, target: str) -> str:
        """滞回：升档需连续 2 个评估点同向（同目标档位），降档单点
        即降；目标=当前 → 清候补。"""
        if target == self._tier:
            self._pending_tier = None
            self._pending_streak = 0
            return self._tier
        if self._TIER_ORDER.index(target) < self._TIER_ORDER.index(
                self._tier):
            self._tier = target  # 降档：单点即降
            self._pending_tier = None
            self._pending_streak = 0
            return self._tier
        if target == self._pending_tier:
            self._pending_streak += 1
        else:
            self._pending_tier = target
            self._pending_streak = 1
        if self._pending_streak >= PACE_UP_STREAK_NEEDED:
            self._tier = target
            self._pending_tier = None
            self._pending_streak = 0
        return self._tier

    # ── 评估（度量→档位→滞回；完整日志行由插件在结果处落） ──────

    def evaluate(self, *, now: float | None = None) -> dict:
        now = float(now) if now is not None else float(self._clock())
        smoothed = 0.5
        suppressed = False
        if self._affect_enabled and self._store is not None:
            measure = self._store.measure_responsiveness(
                self._readend, now=now,
                window_hours=self._reply_window_hours)
            smoothed = float(measure["smoothed"])
            suppressed = bool(measure["suppressed"])
        target = self.target_tier(smoothed, suppressed)
        tier = self._apply_hysteresis(target)
        self.last_evaluation = {
            "smoothed": smoothed, "suppressed": suppressed,
            "target_tier": target, "tier": tier,
            "multiplier": self.TIER_MULTIPLIERS[tier],
        }
        return dict(self.last_evaluation)

    @property
    def current(self) -> dict:
        """当前档位快照（插件 gates 用；未评估过 → 中性 1.0）。"""
        if self.last_evaluation is None:
            return {"smoothed": 0.5, "suppressed": False,
                    "target_tier": "neutral", "tier": "neutral",
                    "multiplier": 1.0}
        return dict(self.last_evaluation)

    # ── 乘数消费（唯一行为面） ────────────────────────────────────

    def effective_cap(self, base_cap: int, *, source: str,
                      now: float | None = None) -> int:
        """日上限有效值：active=ceil(base×multiplier)（乘数有界
        [PACE_MIN,PACE_MAX] 故结果有界）；shadow（或缺 affect）=base
        原值（不改任何行为——影子模式行为逐位零变化）。"""
        base = max(0, int(base_cap))
        self.evaluate(now=now)
        if self._shadow or not self._affect_enabled:
            return base
        return int(math.ceil(base * self.current["multiplier"]))

    # ── 统一决策日志 ─────────────────────────────────────────────

    def log_decision(self, *, source: str, gates: dict, outcome: str,
                     now: float | None = None) -> None:
        """落一行决策日志 {ts, source, gates, outcome}（affect_enabled
        即记，shadow 同权重）；写失败 fail-open 跳过不炸评估。"""
        if not self._affect_enabled:
            return
        now = float(now) if now is not None else float(self._clock())
        row = {"ts": _iso(now), "source": str(source),
               "gates": dict(gates or {}), "outcome": str(outcome)}
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning("[affect] 决策日志写失败（fail-open 跳过）: %s",
                           e)
