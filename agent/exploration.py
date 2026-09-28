"""探索状态层（night28-exploration-kernel，纯 stdlib sqlite）。

主体性探索闭环的数据本体（PLAN-subjective-exploration §1/§5/§6）：
关切→问题→搜索→证据→复盘→分享决策→长期观察后才影响人格——本模块
只**记录事实与候选，零人格写入**（SELF.md 零自动写入第一原则）：
探索的全部产出是可溯源、可撤销的候选行，晋升器不存在（night28 第
三道闸；纪律行=night27 整理 prompt、候选区=本库）。

- 独立 sqlite（默认 data/exploration.db，路径可注入）——不与
  eventmail.db 混用（探索「为什么/如何复盘」归本库，外部内容信箱
  职责归 eventmail，PLAN Assumptions）。
- 意图状态机 proposed→approved→searching→reviewing→completed/
  deferred/abandoned，非法迁移 ValueError fail-loud（契约错误不留
  到运行期静默吞，eventmail 先例）。
- 意图幂等：同 origin + 归一化 question 在活跃窗口内（默认 72h）
  且既有意图仍活跃（未 completed/abandoned）→ 返回原意图不重复建
  （宁缺毋滥：重复提案/重复搜索不产生重复意图）。
- 失败恢复：全部状态落盘——重启后 searching/reviewing 原样保留可
  继续（恢复=状态不丢，**不是**自动重置）。
- 时钟经参数注入（now → ISO 串落盘），测试不真 sleep；损坏库文件
  首个 execute 即抛 sqlite3.DatabaseError（fail-loud，eventmail 同
  款）。
"""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

# ── 枚举契约（后续所有步骤的契约，一次定准） ─────────────────────

TRACKS = ("relationship", "independent")
ORIGINS = ("user_context", "conversation", "self_reflection", "serendipity")
INTENT_STATUSES = ("proposed", "approved", "searching", "reviewing",
                   "completed", "deferred", "abandoned")

# 意图状态机（非法迁移 fail-loud）：
#   proposed  → approved/deferred/abandoned（四行动决策：搜索/暂缓/放弃；
#               继续观察=保持 proposed 不迁移）
#   approved  → searching/deferred/abandoned（入搜索队列后可再暂缓/放弃）
#   searching → reviewing/approved/abandoned（搜完进复盘；失败回 approved
#               可再试——night28-exploration-plugin 搜索失败语义）
#   reviewing → completed/deferred/abandoned（复盘 next_action 迁移）
#   deferred  → approved/abandoned（暂缓后可重新入队或放弃）
#   completed/abandoned → 终态（零出边）
_VALID_TRANSITIONS = {
    "proposed": frozenset({"approved", "deferred", "abandoned"}),
    "approved": frozenset({"searching", "deferred", "abandoned"}),
    "searching": frozenset({"reviewing", "approved", "abandoned"}),
    "reviewing": frozenset({"completed", "deferred", "abandoned"}),
    "deferred": frozenset({"approved", "abandoned"}),
    "completed": frozenset(),
    "abandoned": frozenset(),
}

# 幂等活跃窗口：同 origin+归一化 question 在窗口内且既有意图活跃
# （proposed/approved/searching/reviewing/deferred）→ 不重复建；
# completed/abandoned 后允许重新提出（新问题语境）。
ACTIVE_WINDOW_HOURS = 72.0
_ACTIVE_STATUSES = frozenset({"proposed", "approved", "searching",
                              "reviewing", "deferred"})

# 复盘 next_action 枚举（六问的「下一步」）→ 意图状态迁移映射：
# 继续搜索或继续观察=暂缓（deferred，可重新入队再搜）/记住事实=完成/
# 等待用户反馈=暂缓/放弃=abandoned。
NEXT_ACTIONS = ("continue_or_observe", "remember_fact",
                "wait_user_feedback", "abandon")
NEXT_ACTION_TO_STATUS = {
    "continue_or_observe": "deferred",
    "remember_fact": "completed",
    "wait_user_feedback": "deferred",
    "abandon": "abandoned",
}

# 分享决策枚举（§4；低置信/纯随机兴趣/未完成探索强制后台记录的判定
# 归插件分享决策面，本库只记录事实）
AUDIENCES = ("user", "session", "internal")
CONFIDENCE_LEVELS = ("high", "medium", "low")
TIMELINESS = ("now", "later")

# 外部材料只能作为证据：source_kind=external（PLAN §1 红线）；用户
# 本人在对话中的明确表达可作为 user 理解类证据（复盘分类校验归
# night28-reflection）。
SOURCE_KINDS = ("external", "conversation")

# persona_candidates 状态机（§5；接线归 night28-persona-candidates，
# schema 本步一次定准）：
#   proposed→supported（后续验证再现）/conflicted（反例或用户负反馈）/
#   retired（撤销或探索 abandoned——不再参与任何人格更新）
CANDIDATE_STATUSES = ("proposed", "supported", "conflicted", "retired")

_SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS exploration_intents (
        intent_id TEXT PRIMARY KEY,
        track TEXT NOT NULL CHECK (track IN ('relationship','independent')),
        origin TEXT NOT NULL CHECK (origin IN (
            'user_context','conversation','self_reflection','serendipity')),
        question TEXT NOT NULL,
        question_key TEXT NOT NULL,
        why_now TEXT NOT NULL,
        related_memory_ids TEXT NOT NULL DEFAULT '[]',
        importance REAL,
        uncertainty REAL,
        status TEXT NOT NULL CHECK (status IN (
            'proposed','approved','searching','reviewing',
            'completed','deferred','abandoned')),
        created_at TEXT NOT NULL,
        last_reviewed_at TEXT,
        share_decision TEXT,
        proposal_json TEXT,
        UNIQUE (origin, question_key, created_at)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS exploration_evidence (
        evidence_id INTEGER PRIMARY KEY AUTOINCREMENT,
        intent_id TEXT NOT NULL REFERENCES exploration_intents(intent_id),
        source_id TEXT NOT NULL,
        url TEXT NOT NULL DEFAULT '',
        title TEXT NOT NULL,
        excerpt TEXT NOT NULL DEFAULT '',
        source_kind TEXT NOT NULL DEFAULT 'external',
        reliability REAL,
        observed_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS exploration_reflections (
        reflection_id INTEGER PRIMARY KEY AUTOINCREMENT,
        intent_id TEXT NOT NULL REFERENCES exploration_intents(intent_id),
        initial_belief TEXT NOT NULL,
        new_evidence TEXT NOT NULL DEFAULT '',
        belief_change TEXT NOT NULL DEFAULT '',
        remaining_uncertainty TEXT NOT NULL DEFAULT '',
        next_action TEXT NOT NULL CHECK (next_action IN (
            'continue_or_observe','remember_fact',
            'wait_user_feedback','abandon')),
        memory_candidate TEXT,
        persona_candidate TEXT,
        share_suggestion TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS share_decisions (
        decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
        intent_id TEXT NOT NULL REFERENCES exploration_intents(intent_id),
        share INTEGER NOT NULL CHECK (share IN (0, 1)),
        audience TEXT NOT NULL CHECK (audience IN (
            'user','session','internal')),
        timeliness TEXT NOT NULL CHECK (timeliness IN ('now','later')),
        reason TEXT NOT NULL DEFAULT '',
        opening TEXT NOT NULL DEFAULT '',
        confidence TEXT NOT NULL CHECK (confidence IN (
            'high','medium','low')),
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS persona_candidates (
        candidate_id TEXT PRIMARY KEY,
        content TEXT NOT NULL,
        intent_id TEXT,
        conversation_id TEXT,
        conflicts TEXT NOT NULL DEFAULT '',
        first_seen_at TEXT NOT NULL,
        last_verified_at TEXT,
        status TEXT NOT NULL CHECK (status IN (
            'proposed','supported','conflicted','retired')),
        created_at TEXT NOT NULL
    )
    """,
]

_INDEX_SCHEMA = """
CREATE INDEX IF NOT EXISTS idx_intents_question
    ON exploration_intents (origin, question_key, created_at)
"""


def _iso(now: float | None) -> str:
    if now is None:
        now = datetime.now().timestamp()
    return datetime.fromtimestamp(now).isoformat(timespec="seconds")


def _parse_iso(text: str):
    """ISO 串 → naive local datetime；解析失败返回 None（幂等窗口
    判定按超窗处理——宁可不幂等不可误判重复）。"""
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


def normalize_question(question: str) -> str:
    """幂等键归一化：首尾与内部空白折叠 + casefold（对中文无影响，
    对西文大小写不敏感——同一问题不同排版视为同问）。"""
    return " ".join(str(question or "").split()).casefold()


class ExplorationStore:
    """探索状态库：五表（意图/证据/复盘/分享决策/人格候选）。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else Path(
            "data/exploration.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # 损坏文件首个 execute 即抛 sqlite3.DatabaseError——fail-loud
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        for schema in _SCHEMA:
            self._conn.execute(schema)
        self._conn.execute(_INDEX_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ── 内部 ─────────────────────────────────────────────────────

    @staticmethod
    def _intent_row(row) -> dict:
        intent = dict(row)
        intent["related_memory_ids"] = json.loads(
            intent.get("related_memory_ids") or "[]")
        intent["proposal"] = (json.loads(intent["proposal_json"])
                              if intent.get("proposal_json") else None)
        return intent

    def _get_intent_row(self, intent_id: str):
        return self._conn.execute(
            "SELECT * FROM exploration_intents WHERE intent_id = ?",
            (intent_id,)).fetchone()

    def get_intent(self, intent_id: str) -> dict | None:
        row = self._get_intent_row(intent_id)
        return self._intent_row(row) if row is not None else None

    def list_intents(self, *, status: str | None = None,
                     active_only: bool = False) -> list[dict]:
        """意图清单（created_at 升序）；status 精确过滤或 active_only
        取活跃态（未完成未放弃——读端「未完成探索」用）。"""
        sql = "SELECT * FROM exploration_intents"
        conds, params = [], []
        if status is not None:
            if status not in INTENT_STATUSES:
                raise ValueError(
                    f"未知意图状态: {status!r}（合法: {INTENT_STATUSES}）")
            conds.append("status = ?")
            params.append(status)
        if active_only:
            conds.append(
                f"status IN ({','.join('?' * len(_ACTIVE_STATUSES))})")
            params.extend(sorted(_ACTIVE_STATUSES))
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        sql += " ORDER BY created_at, intent_id"
        return [self._intent_row(r) for r in
                self._conn.execute(sql, params).fetchall()]

    # ── 意图（创建/状态机/认领） ─────────────────────────────────

    def create_intent(self, *, track: str, origin: str, question: str,
                      why_now: str, related_memory_ids=None,
                      importance: float | None = None,
                      uncertainty: float | None = None,
                      proposal: dict | None = None,
                      now: float | None = None) -> dict:
        """创建探索意图（proposed）。字段校验 fail-loud；幂等：同
        origin+归一化 question 在活跃窗口内且既有意图活跃 → 返回原
        意图（dedup=True，零插入）。proposal 为提案产物
        （parse_intent_proposal 输出——initial_belief/stop_condition/
        worth_telling/priority 溯源落库，可追溯链路的「为什么想了解」
        一环）。"""
        if track not in TRACKS:
            raise ValueError(f"track 非法: {track!r}（合法: {TRACKS}）")
        if origin not in ORIGINS:
            raise ValueError(f"origin 非法: {origin!r}（合法: {ORIGINS}）")
        question = str(question or "").strip()
        if not question:
            raise ValueError("question 不能为空（无明确问题不创建意图）")
        why_now = str(why_now or "").strip()
        if not why_now:
            raise ValueError("why_now 不能为空（为什么现在值得探索）")
        now_iso = _iso(now)
        qkey = normalize_question(question)
        # 幂等检查（活跃窗口内同 origin+同问题且仍活跃 → 原意图）
        for row in self._conn.execute(
                "SELECT * FROM exploration_intents"
                " WHERE origin = ? AND question_key = ?"
                " ORDER BY created_at DESC", (origin, qkey)).fetchall():
            if row["status"] not in _ACTIVE_STATUSES:
                continue  # completed/abandoned 后允许重新提出
            created = _parse_iso(row["created_at"])
            now_dt = _parse_iso(now_iso)
            if created is None or now_dt is None:
                continue
            hours = (now_dt - created).total_seconds() / 3600.0
            if 0 <= hours < ACTIVE_WINDOW_HOURS:
                return dict(self._intent_row(row), dedup=True)
        intent_id = f"intent_{uuid.uuid4().hex[:12]}"
        self._conn.execute(
            "INSERT INTO exploration_intents (intent_id, track, origin,"
            " question, question_key, why_now, related_memory_ids,"
            " importance, uncertainty, status, created_at, proposal_json)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'proposed', ?, ?)",
            (intent_id, track, origin, question, qkey, why_now,
             json.dumps([str(m) for m in (related_memory_ids or [])],
                        ensure_ascii=False),
             importance, uncertainty, now_iso,
             json.dumps(proposal, ensure_ascii=False)
             if proposal is not None else None))
        self._conn.commit()
        return {"intent_id": intent_id, "status": "proposed",
                "dedup": False}

    def set_intent_status(self, intent_id: str, new_status: str,
                          *, now: float | None = None) -> dict:
        """状态迁移（状态机白名单外 ValueError fail-loud）；迁移即
        复盘触点，同步 last_reviewed_at。"""
        if new_status not in INTENT_STATUSES:
            raise ValueError(
                f"未知意图状态: {new_status!r}（合法: {INTENT_STATUSES}）")
        row = self._get_intent_row(intent_id)
        if row is None:
            raise ValueError(f"意图不存在: {intent_id}")
        current = row["status"]
        if new_status == current:
            return self._intent_row(row)  # 幂等：同态迁移零变化
        if new_status not in _VALID_TRANSITIONS[current]:
            raise ValueError(
                f"非法状态迁移: {current} → {new_status}"
                f"（intent={intent_id}；{current} 可迁往 "
                f"{sorted(_VALID_TRANSITIONS[current]) or '无（终态）'}）")
        self._conn.execute(
            "UPDATE exploration_intents SET status = ?,"
            " last_reviewed_at = ? WHERE intent_id = ?",
            (new_status, _iso(now), intent_id))
        self._conn.commit()
        return self.get_intent(intent_id)

    def claim_next_intent(self, *, now: float | None = None) -> dict | None:
        """认领下一条 approved 意图进入 searching（唤醒循环专用——
        只唤醒探索代理，查询词由意图经 LLM 生成，不在此指定）。
        无 approved 意图 → None。取最早创建者（先来先搜）。"""
        row = self._conn.execute(
            "SELECT * FROM exploration_intents WHERE status = 'approved'"
            " ORDER BY created_at, intent_id LIMIT 1").fetchone()
        if row is None:
            return None
        return self.set_intent_status(row["intent_id"], "searching",
                                      now=now)

    # ── 证据 ─────────────────────────────────────────────────────

    def record_evidence(self, intent_id: str, *, source_id: str,
                        title: str, url: str = "", excerpt: str = "",
                        source_kind: str = "external",
                        reliability: float | None = None,
                        now: float | None = None) -> dict:
        """证据落库（只进探索证据表——永不直接进 MEMORY/SELF）。
        要求意图处于 searching（先认领后取证，契约外状态 fail-loud）；
        外部材料 source_kind=external（红线）。"""
        row = self._get_intent_row(intent_id)
        if row is None:
            raise ValueError(f"意图不存在: {intent_id}")
        if row["status"] != "searching":
            raise ValueError(
                f"意图 {intent_id} 状态为 {row['status']}，"
                "证据只能在 searching 态落库")
        if source_kind not in SOURCE_KINDS:
            raise ValueError(
                f"source_kind 非法: {source_kind!r}（合法: {SOURCE_KINDS}）")
        title = str(title or "").strip()
        if not title:
            raise ValueError("证据 title 不能为空")
        source_id = str(source_id or "").strip()
        if not source_id:
            raise ValueError("证据 source_id 不能为空")
        self._conn.execute(
            "INSERT INTO exploration_evidence (intent_id, source_id, url,"
            " title, excerpt, source_kind, reliability, observed_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (intent_id, source_id, str(url or ""), title,
             str(excerpt or ""), source_kind, reliability, _iso(now)))
        self._conn.commit()
        return {"ok": True, "intent_id": intent_id, "title": title,
                "source_kind": source_kind}

    def list_evidence(self, intent_id: str) -> list[dict]:
        """某意图的全部证据（复盘输入与溯源审计用）。"""
        return [dict(r) for r in self._conn.execute(
            "SELECT * FROM exploration_evidence WHERE intent_id = ?"
            " ORDER BY evidence_id", (intent_id,)).fetchall()]

    # ── 复盘 ─────────────────────────────────────────────────────

    def complete_reflection(self, intent_id: str, *,
                            initial_belief: str, next_action: str,
                            new_evidence: str = "",
                            belief_change: str = "",
                            remaining_uncertainty: str = "",
                            memory_candidate=None,
                            persona_candidate=None,
                            share_suggestion=None,
                            now: float | None = None) -> dict:
        """复盘落库 + 按 next_action 迁移意图（reviewing 态契约）。
        memory_candidate/persona_candidate 为候选 JSON（只记录——
        世界知识候选必带外部来源标注、人格候选只进候选区不写 SELF，
        校验语义归 night28-reflection）。"""
        row = self._get_intent_row(intent_id)
        if row is None:
            raise ValueError(f"意图不存在: {intent_id}")
        if row["status"] != "reviewing":
            raise ValueError(
                f"意图 {intent_id} 状态为 {row['status']}，"
                "复盘只能在 reviewing 态完成")
        if next_action not in NEXT_ACTIONS:
            raise ValueError(
                f"next_action 非法: {next_action!r}（合法: {NEXT_ACTIONS}）")
        initial_belief = str(initial_belief or "").strip()
        if not initial_belief:
            raise ValueError("initial_belief 不能为空（判断变化无从留痕）")
        now_iso = _iso(now)
        self._conn.execute(
            "INSERT INTO exploration_reflections (intent_id,"
            " initial_belief, new_evidence, belief_change,"
            " remaining_uncertainty, next_action, memory_candidate,"
            " persona_candidate, share_suggestion, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (intent_id, initial_belief, str(new_evidence or ""),
             str(belief_change or ""), str(remaining_uncertainty or ""),
             next_action,
             json.dumps(memory_candidate, ensure_ascii=False)
             if memory_candidate is not None else None,
             json.dumps(persona_candidate, ensure_ascii=False)
             if persona_candidate is not None else None,
             json.dumps(share_suggestion, ensure_ascii=False)
             if share_suggestion is not None else None,
             now_iso))
        self.set_intent_status(intent_id,
                               NEXT_ACTION_TO_STATUS[next_action],
                               now=now)
        reflection_id = self._conn.execute(
            "SELECT last_insert_rowid()").fetchone()[0]
        return {"reflection_id": reflection_id, "intent_id": intent_id,
                "next_action": next_action,
                "intent_status": NEXT_ACTION_TO_STATUS[next_action]}

    def get_reflection(self, intent_id: str) -> dict | None:
        """某意图最近一次复盘（读端「上次反思」；无 → None）。"""
        row = self._conn.execute(
            "SELECT * FROM exploration_reflections WHERE intent_id = ?"
            " ORDER BY reflection_id DESC LIMIT 1", (intent_id,)
        ).fetchone()
        if row is None:
            return None
        reflection = dict(row)
        for key in ("memory_candidate", "persona_candidate",
                    "share_suggestion"):
            reflection[key] = (json.loads(reflection[key])
                               if reflection.get(key) else None)
        return reflection

    def latest_reflection(self) -> dict | None:
        """全局最近一次复盘（跨意图；提案 prompt「上次反思」读端）。"""
        row = self._conn.execute(
            "SELECT intent_id FROM exploration_reflections"
            " ORDER BY reflection_id DESC LIMIT 1").fetchone()
        if row is None:
            return None
        return self.get_reflection(row["intent_id"])

    # ── 分享决策 ─────────────────────────────────────────────────

    def record_share_decision(self, intent_id: str, *, share: bool,
                              audience: str, timeliness: str,
                              reason: str = "", opening: str = "",
                              confidence: str,
                              now: float | None = None) -> dict:
        """分享决策落库（决策照记——share=False 的后台记录同样入表，
        可追溯链路「为什么分享或不分享」）。同时回写意图的
        share_decision 事实引用。"""
        row = self._get_intent_row(intent_id)
        if row is None:
            raise ValueError(f"意图不存在: {intent_id}")
        if not isinstance(share, bool):
            raise ValueError(
                f"share 期望 bool，实际 {type(share).__name__}")
        if audience not in AUDIENCES:
            raise ValueError(
                f"audience 非法: {audience!r}（合法: {AUDIENCES}）")
        if timeliness not in TIMELINESS:
            raise ValueError(
                f"timeliness 非法: {timeliness!r}（合法: {TIMELINESS}）")
        if confidence not in CONFIDENCE_LEVELS:
            raise ValueError(
                f"confidence 非法: {confidence!r}"
                f"（合法: {CONFIDENCE_LEVELS}）")
        now_iso = _iso(now)
        self._conn.execute(
            "INSERT INTO share_decisions (intent_id, share, audience,"
            " timeliness, reason, opening, confidence, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (intent_id, int(share), audience, timeliness,
             str(reason or ""), str(opening or ""), confidence, now_iso))
        self._conn.execute(
            "UPDATE exploration_intents SET share_decision = ?,"
            " last_reviewed_at = ? WHERE intent_id = ?",
            (json.dumps({"share": share, "audience": audience,
                         "confidence": confidence}, ensure_ascii=False),
             now_iso, intent_id))
        self._conn.commit()
        decision_id = self._conn.execute(
            "SELECT last_insert_rowid()").fetchone()[0]
        return {"decision_id": decision_id, "intent_id": intent_id,
                "share": share}

    def list_share_decisions(self, intent_id: str | None = None
                             ) -> list[dict]:
        """分享决策清单（审计面；intent_id 给定时只取该意图）。"""
        sql = "SELECT * FROM share_decisions"
        params: list = []
        if intent_id is not None:
            sql += " WHERE intent_id = ?"
            params.append(intent_id)
        sql += " ORDER BY decision_id"
        return [dict(r) for r in
                self._conn.execute(sql, params).fetchall()]

    # ── 人格候选（只记录不晋升——晋升器不存在） ───────────────────

    def list_persona_candidates(self, *, status: str | None = None
                                ) -> list[dict]:
        """人格候选清单（创建/状态接线归 night28-persona-candidates；
        本步先供空表走查与读端）。"""
        if status is not None and status not in CANDIDATE_STATUSES:
            raise ValueError(
                f"未知候选状态: {status!r}（合法: {CANDIDATE_STATUSES}）")
        sql = "SELECT * FROM persona_candidates"
        params: list = []
        if status is not None:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY created_at, candidate_id"
        return [dict(r) for r in
                self._conn.execute(sql, params).fetchall()]


# ── 意图提案面（night28-intent-proposal）────────────────────────
# 独立 system 提示词（night26 drift canary 先例：插件内结构化任务不
# 入戏、不带 VEDA 人格）。LLM 只出结构化块；解析+字段校验 fail-closed
# ——解析失败/字段缺/枚举非法=无意图（None），绝不静默采信、绝不强
# 行创建（宁缺毋滥）。

INTENT_PROPOSAL_SYSTEM = (
    "你是探索决策器，负责判断当前是否产生了值得探索的问题。"
    "只依据给出的材料判断：没有明确问题时必须如实输出无意图标记，"
    "绝不强行编造问题、绝不为了探索而探索。"
    "只输出一个 <exploration_proposal> 结构化块，不输出任何其他内容。"
    "块内每行一个字段（键后跟冒号），字段值写在同一行。"
)

_PROPOSAL_BLOCK_RE = re.compile(
    r"<exploration_proposal>(.*?)</exploration_proposal>", re.DOTALL)

def build_intent_proposal_prompt(
        *, conversation_summary: str, related_memory: str = "",
        unfinished_explorations: str = "",
        self_interests: str = "",
        last_reflection: str = "") -> str:
    """提案 prompt：输入=当前对话摘要+相关记忆+未完成探索+SELF 长期
    关注+上次反思（读端全部装配闭包注入，缺段标注留空）。要求输出：
    question/why_now/track/initial_belief/stop_condition/worth_telling
    ——无明确问题时显式输出 has_intent: no。"""
    sections = [
        ("当前对话摘要", conversation_summary),
        ("相关长期记忆", related_memory),
        ("未完成的探索", unfinished_explorations),
        ("SELF 中的长期关注", self_interests),
        ("上一次探索的反思", last_reflection),
    ]
    material = "\n".join(
        f"【{name}】\n{(text or '').strip() or '（无）'}"
        for name, text in sections)
    return (
        f"{material}\n\n"
        "判断当前是否产生了值得探索的问题。如果有，只提出一个问题，"
        "并按以下格式输出：\n"
        "<exploration_proposal>\n"
        "has_intent: yes\n"
        "question: 要探索的问题（一句话）\n"
        "why_now: 为什么现在值得探索\n"
        "track: relationship 或 independent（relationship=与用户/共同"
        "经历/用户项目/长期对话主题相关；independent=自有关注）\n"
        "initial_belief: 搜索前的初始判断（你目前倾向怎么认为）\n"
        "stop_condition: 需要什么证据才能停止探索\n"
        "worth_telling: yes 或 no（是否值得之后告诉用户）\n"
        "</exploration_proposal>\n"
        "没有明确问题时输出同样的块但第一行为 has_intent: no，"
        "其余字段留空。优先级参考（无需输出）：用户当前明确关切 > "
        "用户长期项目未解决问题 > 过往对话矛盾/未知/反复主题 > "
        "你自己的长期兴趣 > 低兴趣随机探索。"
    )


def _parse_key_values(block: str) -> dict:
    """键值行解析：键后跟半角冒号或全角冒号，值取该行剩余部分。"""
    fields: dict = {}
    for line in block.splitlines():
        line = line.strip()
        if not line:
            continue
        for sep in (":", "："):
            if sep in line:
                key, _, value = line.partition(sep)
                key = key.strip()
                if key and " " not in key:
                    fields[key] = value.strip()
                break
    return fields


def parse_intent_proposal(text: str) -> dict | None:
    """提案结构化解析（fail-closed）：块缺失/has_intent 非 yes/
    question/why_now/stop_condition 空/track 非法 → None（=无意图，
    绝不强行创建）。initial_belief/worth_telling 宽容（缺省空串/no
    ——校验清单只锁定前四项硬字段）。"""
    raw = str(text or "")
    m = _PROPOSAL_BLOCK_RE.search(raw)
    if m is None:
        return None
    fields = _parse_key_values(m.group(1))
    if fields.get("has_intent", "").strip().lower() != "yes":
        return None  # 显式无意图标记（或其他值一律按无意图处理）
    question = fields.get("question", "").strip()
    why_now = fields.get("why_now", "").strip()
    stop_condition = fields.get("stop_condition", "").strip()
    track = fields.get("track", "").strip()
    if not question or not why_now or not stop_condition:
        return None
    if track not in TRACKS:
        return None
    return {
        "question": question,
        "why_now": why_now,
        "track": track,
        "initial_belief": fields.get("initial_belief", "").strip(),
        "stop_condition": stop_condition,
        "worth_telling": (
            "yes" if fields.get("worth_telling", "").strip().lower()
            == "yes" else "no"),
    }


# ── 探索选择面（五档优先级 + 四行动决策）────────────────────────

# 五档选择优先级（PLAN-subjective-exploration §2；档位由调用方依
# origin/上下文给定——排序纯函数不感知来源细节）：
PRIORITY_TIERS = (
    "user_current_concern",        # 1 用户当前明确关切
    "user_project_unresolved",     # 2 用户长期项目未解决问题
    "past_contradiction_recurring",  # 3 过往矛盾/未知/反复主题
    "isla_long_term_interest",     # 4 Isla 长期兴趣
    "low_interest_random",         # 5 低兴趣随机探索
)


def select_proposal(candidates: list) -> dict | None:
    """每轮最多批准一个：按五档优先级取最高档候选（同档取先到者，
    稳定排序）。candidates 元素={"proposal": 提案 dict, "priority":
    档位}；空表 → None；非法档位 ValueError fail-loud。"""
    best = None
    best_rank = len(PRIORITY_TIERS)
    for candidate in candidates or []:
        priority = candidate.get("priority")
        if priority not in PRIORITY_TIERS:
            raise ValueError(
                f"探索优先级非法: {priority!r}（合法: {PRIORITY_TIERS}）")
        rank = PRIORITY_TIERS.index(priority)
        if best is None or rank < best_rank:
            best = candidate
            best_rank = rank
    return best


# 四行动决策（§2 探索代理必须能选）：映射意图状态迁移——搜索=approved
# 进队列/暂缓=deferred/继续观察=proposed 保持（零迁移）/放弃=abandoned。
INTENT_ACTIONS = ("search", "defer", "observe", "abandon")
ACTION_TO_STATUS = {
    "search": "approved",
    "defer": "deferred",
    "observe": None,        # 保持 proposed（不迁移）
    "abandon": "abandoned",
}


def apply_intent_action(store: ExplorationStore, intent_id: str,
                        action: str, *, now: float | None = None) -> dict:
    """四行动决策落地：search/defer/abandon 经状态机迁移（非法路径
    由状态机 fail-loud），observe 保持 proposed 原样返回。"""
    if action not in INTENT_ACTIONS:
        raise ValueError(
            f"探索行动非法: {action!r}（合法: {INTENT_ACTIONS}）")
    target = ACTION_TO_STATUS[action]
    if target is None:
        intent = store.get_intent(intent_id)
        if intent is None:
            raise ValueError(f"意图不存在: {intent_id}")
        return intent
    return store.set_intent_status(intent_id, target, now=now)
