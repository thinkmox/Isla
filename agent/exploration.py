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
- 失败恢复：状态和证据落盘；超时 searching 按已有证据恢复复盘或重试，
  超龄任务保留历史并终止，近期观察提案逐个进入执行队列。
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

# 分享决策枚举（PLAN-subjectivity-state：motivation=表达动机枚举与
# affect.MOTIVATIONS 同值表；relation_strength=记忆关联强度三档——
# memory_callback 才要求真实 related_memory_ids，其它动机允许 none；
# 低置信/纯随机兴趣/未完成探索强制后台记录的判定归插件分享决策面，
# 本库只记录事实）
AUDIENCES = ("user", "session", "internal")
CONFIDENCE_LEVELS = ("high", "medium", "low")
TIMELINESS = ("now", "later")
MOTIVATIONS = ("self_reaction", "curiosity", "complaint", "discovery",
               "practical_relevance", "memory_callback",
               "unfinished_thought", "none")
RELATION_STRENGTHS = ("none", "weak", "strong")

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
    """探索状态库：五表（意图/证据/复盘/分享决策/人格候选）。

    PLAN-subjectivity-state 增列迁移（只增不改既有列）：share_
    decisions 增 motivation/relation_strength 审计列、persona_
    candidates 增 metadata_json 证据链列——pragma 守卫幂等。"""

    _SHARE_V2_COLUMNS = (
        ("motivation", "TEXT NOT NULL DEFAULT 'none'"),
        ("relation_strength", "TEXT NOT NULL DEFAULT 'none'"),
    )
    _PERSONA_V2_COLUMNS = (
        ("metadata_json", "TEXT NOT NULL DEFAULT '{}'"),
    )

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
        self._migrate_v2_columns()
        self._conn.commit()

    def _migrate_v2_columns(self) -> None:
        for table, columns in (
                ("share_decisions", self._SHARE_V2_COLUMNS),
                ("persona_candidates", self._PERSONA_V2_COLUMNS)):
            existing = {r["name"] for r in self._conn.execute(
                f"PRAGMA table_info({table})").fetchall()}
            for name, decl in columns:
                if name not in existing:
                    self._conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN {name} {decl}")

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
        # 撤销隔离（night28-persona-candidates）：探索 abandoned →
        # 关联候选自动 retired（不再参与任何人格更新）
        if new_status == "abandoned":
            self.retire_candidates_for_intent(intent_id, now=now)
        return self.get_intent(intent_id)

    def recover_intents(self, *, now: float, search_timeout: float = 1800,
                        max_age_days: float = 7) -> list:
        """Recover interrupted reads; retire stale work without deleting its history.

        Search is read-only. A timed-out search with saved evidence resumes review;
        otherwise it can be retried. Only recent proposals are eligible to run.
        """
        changes=[]
        now_dt=_parse_iso(_iso(now))
        for intent in self.list_intents(active_only=True):
            created=_parse_iso(intent['created_at'])
            touched=_parse_iso(intent.get('last_reviewed_at') or intent['created_at'])
            if created is None or touched is None:
                continue
            status=intent['status']
            target=None
            reason=''
            if status!='deferred' and (now_dt-created).total_seconds()>max_age_days*86400:
                target='abandoned';reason='stale intent expired'
            elif status=='searching' and (now_dt-touched).total_seconds()>=search_timeout:
                target='reviewing' if self.list_evidence(intent['intent_id']) else 'approved'
                reason='interrupted search recovered'
            if target:
                self.set_intent_status(intent['intent_id'],target,now=now)
                changes.append(dict(intent_id=intent['intent_id'],previous=status,status=target,reason=reason))
        active=self.list_intents(active_only=True)
        if not any(i['status'] in {'approved','searching','reviewing'} for i in active):
            proposed=[i for i in active if i['status']=='proposed']
            if proposed:
                chosen=max(proposed,key=lambda i:(i['created_at'],i['intent_id']))
                self.set_intent_status(chosen['intent_id'],'approved',now=now)
                changes.append(dict(intent_id=chosen['intent_id'],previous='proposed',status='approved',reason='resume recent proposal'))
        if changes:
            self._conn.execute('CREATE TABLE IF NOT EXISTS exploration_recoveries (id INTEGER PRIMARY KEY, happened_at TEXT NOT NULL, payload TEXT NOT NULL)')
            self._conn.execute('INSERT INTO exploration_recoveries(happened_at,payload) VALUES(?,?)',(_iso(now),json.dumps(changes)))
            self._conn.commit()
        return changes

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
                              motivation: str = "none",
                              relation_strength: str = "none",
                              now: float | None = None) -> dict:
        """分享决策落库（决策照记——share=False 的后台记录同样入表，
        可追溯链路「为什么分享或不分享」）。同时回写意图的
        share_decision 事实引用。PLAN 扩展审计列：motivation（表达
        动机）与 relation_strength（真实关联强度，none 合法）。"""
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
        if motivation not in MOTIVATIONS:
            raise ValueError(
                f"motivation 非法: {motivation!r}（合法: {MOTIVATIONS}）")
        if relation_strength not in RELATION_STRENGTHS:
            raise ValueError(
                f"relation_strength 非法: {relation_strength!r}"
                f"（合法: {RELATION_STRENGTHS}）")
        now_iso = _iso(now)
        self._conn.execute(
            "INSERT INTO share_decisions (intent_id, share, audience,"
            " timeliness, reason, opening, confidence, created_at,"
            " motivation, relation_strength)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (intent_id, int(share), audience, timeliness,
             str(reason or ""), str(opening or ""), confidence, now_iso,
             motivation, relation_strength))
        self._conn.execute(
            "UPDATE exploration_intents SET share_decision = ?,"
            " last_reviewed_at = ? WHERE intent_id = ?",
            (json.dumps({"share": share, "audience": audience,
                         "confidence": confidence,
                         "motivation": motivation,
                         "relation_strength": relation_strength},
                        ensure_ascii=False),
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

    # 候选状态机（§5；接线=night28-persona-candidates）：proposed 起
    # 点（复盘产出即 proposed，晋升不存在故 v1 无自动 supported）；
    # supported=后续验证再现；conflicted=反例或用户负反馈；
    # retired=撤销或关联探索 abandoned（不再参与任何人格更新——删除
    # 隔离语义）；retired 终态零出边。
    _CANDIDATE_TRANSITIONS = {
        "proposed": frozenset({"supported", "conflicted", "retired"}),
        "supported": frozenset({"conflicted", "retired"}),
        "conflicted": frozenset({"supported", "retired"}),
        "retired": frozenset(),
    }

    def create_persona_candidate(self, *, content: str,
                                 intent_id: str, conversation_id: str = "",
                                 conflicts: str = "",
                                 metadata=None,
                                 now: float | None = None) -> dict:
        """人格候选创建（**只能由复盘产出**——意图须存在且已有复盘
        记录，否则 ValueError；六要素必全：候选内容/支持探索 ID/支持
        对话 ID/反例冲突/首现时间/最近验证时间+状态）。候选落 proposed
        ——晋升器不存在，v1 无任何自动 supported 路径（自动 supported
        仅 reinforce_persona_candidate 证据链达标路径）。abandoned 意
        图拒绝创建（撤销隔离）。

        PLAN 扩展 metadata 证据链：candidate_type（preference|value|
        recurring_attention|style）/supporting_state_ids（支持的自我
        状态 ID）/support_count/conflict_count——外部文章不能直接生
        成稳定人格候选（证据链可审计）。"""
        content = str(content or "").strip()
        if not content:
            raise ValueError("候选内容不能为空")
        intent_id = str(intent_id or "").strip()
        if not intent_id:
            raise ValueError("候选必须携带支持探索 ID（只能由复盘产出）")
        intent = self.get_intent(intent_id)
        if intent is None:
            raise ValueError(f"意图不存在: {intent_id}")
        if self.get_reflection(intent_id) is None:
            raise ValueError(
                f"意图 {intent_id} 无复盘记录——候选只能由复盘产出")
        if intent["status"] == "abandoned":
            raise ValueError(
                f"意图 {intent_id} 已撤销（abandoned）——拒绝创建候选")
        now_iso = _iso(now)
        candidate_id = f"pcand_{uuid.uuid4().hex[:12]}"
        meta = dict(metadata or {})
        meta.setdefault("candidate_type", "recurring_attention")
        meta.setdefault("supporting_state_ids", [])
        meta.setdefault("support_count", 1)
        meta.setdefault("conflict_count", 0)
        self._conn.execute(
            "INSERT INTO persona_candidates (candidate_id, content,"
            " intent_id, conversation_id, conflicts, first_seen_at,"
            " last_verified_at, status, created_at, metadata_json)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, 'proposed', ?, ?)",
            (candidate_id, content, intent_id, str(conversation_id or ""),
             str(conflicts or ""), now_iso, now_iso, now_iso,
             json.dumps(meta, ensure_ascii=False)))
        self._conn.commit()
        return {"candidate_id": candidate_id, "status": "proposed"}

    def reinforce_persona_candidate(self, candidate_id: str, *,
                                    supporting_state_ids=(),
                                    conflict: bool = False,
                                    now: float | None = None) -> dict:
        """候选沉淀（PLAN 阶段 4）：追加支持状态/反例计数 → 升级判定
        （persona_upgrade_verdict：≥2 独立状态、跨 ≥2 时间窗口、无明
        确反例、不来自一次情绪高峰）→ 达标才 supported（**只推进候选
        状态，零 VEDA 写入**——VEDA 更新归人工或受控流程）。"""
        candidate = self.get_persona_candidate(candidate_id)
        if candidate is None:
            raise ValueError(f"候选不存在: {candidate_id}")
        meta = json.loads(candidate.get("metadata_json") or "{}")
        state_ids = list(meta.get("supporting_state_ids") or [])
        for sid in (supporting_state_ids or []):
            sid = str(sid).strip()
            if sid and sid not in state_ids:
                state_ids.append(sid)
        meta["supporting_state_ids"] = state_ids
        meta["support_count"] = int(meta.get("support_count") or 1) + (
            0 if conflict else 1)
        meta["conflict_count"] = int(meta.get("conflict_count") or 0) + (
            1 if conflict else 0)
        self._conn.execute(
            "UPDATE persona_candidates SET metadata_json = ?,"
            " last_verified_at = ? WHERE candidate_id = ?",
            (json.dumps(meta, ensure_ascii=False), _iso(now),
             candidate_id))
        self._conn.commit()
        verdict = persona_upgrade_verdict(
            distinct_state_count=len(state_ids),
            first_seen_at=candidate["first_seen_at"],
            last_verified_at=_iso(now),
            conflict_count=meta["conflict_count"],
            max_energy=float(meta.get("max_energy") or 0.0),
            now=now)
        if verdict["met"] \
                and candidate["status"] == "proposed":
            self.set_persona_candidate_status(candidate_id, "supported",
                                              now=now)
        return dict(self.get_persona_candidate(candidate_id),
                    verdict=verdict)

    def set_persona_candidate_status(self, candidate_id: str,
                                     new_status: str, *,
                                     now: float | None = None) -> dict:
        """候选状态迁移（白名单外 ValueError fail-loud）；supported/
        conflicted 迁移即验证触点，同步 last_verified_at。"""
        if new_status not in CANDIDATE_STATUSES:
            raise ValueError(
                f"未知候选状态: {new_status!r}（合法: {CANDIDATE_STATUSES}）")
        row = self._conn.execute(
            "SELECT * FROM persona_candidates WHERE candidate_id = ?",
            (candidate_id,)).fetchone()
        if row is None:
            raise ValueError(f"候选不存在: {candidate_id}")
        current = row["status"]
        if new_status == current:
            return dict(row)
        if new_status not in self._CANDIDATE_TRANSITIONS[current]:
            raise ValueError(
                f"非法候选状态迁移: {current} → {new_status}"
                f"（candidate={candidate_id}；{current} 可迁往 "
                f"{sorted(self._CANDIDATE_TRANSITIONS[current]) or '无（终态）'}）")
        self._conn.execute(
            "UPDATE persona_candidates SET status = ?,"
            " last_verified_at = ? WHERE candidate_id = ?",
            (new_status, _iso(now), candidate_id))
        self._conn.commit()
        return self.get_persona_candidate(candidate_id)

    def get_persona_candidate(self, candidate_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM persona_candidates WHERE candidate_id = ?",
            (candidate_id,)).fetchone()
        return dict(row) if row is not None else None

    def retire_candidates_for_intent(self, intent_id: str, *,
                                     reason: str = "",
                                     now: float | None = None) -> int:
        """撤销隔离：某意图的全部未 retired 候选置 retired（不再参与
        任何人格更新）。返回退役数量。set_intent_status 迁移到
        abandoned 时自动调用（删除隔离语义）。"""
        rows = self._conn.execute(
            "SELECT candidate_id FROM persona_candidates"
            " WHERE intent_id = ? AND status != 'retired'",
            (intent_id,)).fetchall()
        for row in rows:
            self._conn.execute(
                "UPDATE persona_candidates SET status = 'retired',"
                " last_verified_at = ? WHERE candidate_id = ?",
                (_iso(now), row["candidate_id"]))
        if rows:
            self._conn.commit()
        return len(rows)

    def trace_persona_candidate(self, candidate_id: str) -> dict | None:
        """溯源查询（审计面）：候选→探索→证据全链可查（含复盘与分
        享决策——§8 验收链路「是否形成长期候选」的反向审计）。"""
        candidate = self.get_persona_candidate(candidate_id)
        if candidate is None:
            return None
        intent_id = candidate.get("intent_id")
        return {
            "candidate": candidate,
            "intent": self.get_intent(intent_id) if intent_id else None,
            "evidence": (self.list_evidence(intent_id)
                         if intent_id else []),
            "reflection": (self.get_reflection(intent_id)
                           if intent_id else None),
            "share_decisions": (self.list_share_decisions(intent_id)
                                if intent_id else []),
        }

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


# ── 证据复盘面（night28-reflection）─────────────────────────────
# 六问复盘 + 三类结果分类（世界知识/对用户的理解/Isla 自我认识）+
# min_evidence 门槛 + persona 四条件。复盘是 night27 防投毒第二道的
# 执行位：证据在此被判断后才可能成为候选，外部材料永远只是证据
# （source_kind=external），永不直接成为 Isla 的人格事实。

REFLECTION_SYSTEM = (
    "你是探索复盘器，负责对一次探索做诚实的证据复盘。只依据给出的"
    "探索问题与证据列表回答，不编造证据、不夸大结论；证据不足就"
    "如实说证据不足。只输出一个 <exploration_reflection> 结构化块，"
    "不输出任何其他内容。块内每行一个字段（键后跟冒号），字段值写"
    "在同一行。"
)

# 三类结果（§3）：
RESULT_KINDS = ("world_knowledge", "user_understanding", "self_insight",
                "none")

_REFLECTION_BLOCK_RE = re.compile(
    r"<exploration_reflection>(.*?)</exploration_reflection>", re.DOTALL)


def build_reflection_prompt(intent: dict, evidence_rows: list,
                            min_evidence: int = 2) -> str:
    """复盘 prompt（六问 + 分享建议位）：原来认为怎样/搜索看到了什么/
    哪些证据可信/判断是否改变/哪些仍未知/下一步 + 是否主动分享（建
    议位——分享决策本体归 step5）。附三类结果语义红线。"""
    proposal = intent.get("proposal") or {}
    lines = [
        f"【探索问题】{intent.get('question') or ''}",
        f"【搜索前的初始判断】"
        f"{str(proposal.get('initial_belief') or '').strip() or '（无）'}",
        f"【停止条件】"
        f"{str(proposal.get('stop_condition') or '').strip() or '（无）'}",
        f"【收集到的证据】共 {len(evidence_rows)} 条"
        f"（复盘产出候选结论最低需要 {min_evidence} 条）：",
    ]
    for i, ev in enumerate(evidence_rows, 1):
        excerpt = " ".join(str(ev.get("excerpt") or "").split())[:200]
        lines.append(
            f"{i}. {ev.get('title') or '（无标题）'}"
            f"（source_kind={ev.get('source_kind') or 'external'}"
            f"{'，url=' + ev['url'] if ev.get('url') else ''}）{excerpt}")
    lines.append(
        "\n按六问复盘：我原来认为怎样/搜索看到了什么/哪些证据可信/"
        "我的判断是否改变/哪些地方仍然未知/下一步（continue_or_"
        "observe 继续搜索或观察|remember_fact 记住事实|wait_user_"
        "feedback 等待用户反馈|abandon 放弃），并给出是否主动分享的"
        "建议（share|background，仅建议）。输出格式：\n"
        "<exploration_reflection>\n"
        "initial_belief: 我原来认为怎样\n"
        "observed: 搜索看到了什么\n"
        "trust_assessment: 哪些证据可信、为什么\n"
        "belief_change: 我的判断是否改变（不变也要说明）\n"
        "remaining_uncertainty: 哪些地方仍然未知\n"
        "next_action: continue_or_observe|remember_fact|"
        "wait_user_feedback|abandon\n"
        "result_kind: world_knowledge|user_understanding|self_insight|"
        "none\n"
        "memory_candidate: （世界知识类才填一句事实，否则留空）\n"
        "persona_candidate: （自我认识类才填一句，否则留空）\n"
        "share_suggestion: share|background\n"
        "</exploration_reflection>\n"
        "语义红线：世界知识必须来自上面的外部证据；对用户的理解只能"
        "来自用户本人在对话中的明确表达，外部文章不得推断用户偏好；"
        "Isla 的自我认识只有在多次独立探索表现出相同关注、主动选择、"
        "后续再次出现、无用户负反馈四条件满足时才成立——第一版默认"
        "留空（只记录不晋升）。"
    )
    return "\n".join(lines)


def parse_reflection(text: str) -> dict | None:
    """复盘结构化解析（fail-closed）：块缺失/initial_belief 空/
    observed 空/next_action 或 result_kind 枚举外 → None（=无复盘，
    绝不静默采信）。trust_assessment/belief_change/remaining_
    uncertainty 宽容（缺省空串）。"""
    raw = str(text or "")
    m = _REFLECTION_BLOCK_RE.search(raw)
    if m is None:
        return None
    fields = _parse_key_values(m.group(1))
    initial_belief = fields.get("initial_belief", "").strip()
    observed = fields.get("observed", "").strip()
    next_action = fields.get("next_action", "").strip()
    result_kind = fields.get("result_kind", "").strip()
    if not initial_belief or not observed:
        return None
    if next_action not in NEXT_ACTIONS:
        return None
    if result_kind not in RESULT_KINDS:
        return None
    memory_candidate = fields.get("memory_candidate", "").strip()
    persona_candidate = fields.get("persona_candidate", "").strip()
    share_suggestion = (fields.get("share_suggestion", "").strip()
                        .lower())
    return {
        "initial_belief": initial_belief,
        "observed": observed,
        "trust_assessment": fields.get("trust_assessment", "").strip(),
        "belief_change": fields.get("belief_change", "").strip(),
        "remaining_uncertainty": fields.get("remaining_uncertainty",
                                            "").strip(),
        "next_action": next_action,
        "result_kind": result_kind,
        "memory_candidate": memory_candidate or None,
        "persona_candidate": persona_candidate or None,
        "share_suggestion": ("share" if share_suggestion == "share"
                             else "background"),
    }


def persona_candidate_conditions_met(
        *, same_focus_explorations: int, selected_actively: bool,
        reappeared_after: bool, no_user_negative: bool) -> dict:
    """自我认识四条件判定（§3；全满足才可产出候选）：①至少两次独
    立探索表现出相同关注；②探索过程有明确的主动选择（非定时器随机
    分配）；③该关注在后续对话或行动中再次出现；④没有与用户明确反
    馈冲突。返回 {"met": bool, "conditions": 逐条}（可审计落候选）。"""
    conditions = {
        "same_focus_explorations_ge_2": int(same_focus_explorations) >= 2,
        "selected_actively": bool(selected_actively),
        "reappeared_after": bool(reappeared_after),
        "no_user_negative": bool(no_user_negative),
    }
    return {"met": all(conditions.values()), "conditions": conditions}


# 人格候选升级判定（PLAN-subjectivity-state 阶段 4）：候选升级至少
# 需要两个独立状态、两个时间窗口、无明确反例，且不能来自一次情绪高
# 峰。第一版不自动写入 VEDA——supported 只是候选区状态推进。
PERSONA_MIN_DISTINCT_STATES = 2
PERSONA_MIN_WINDOW_HOURS = 24.0
PERSONA_PEAK_ENERGY_CAP = 1.5


def persona_upgrade_verdict(*, distinct_state_count: int,
                            first_seen_at: str, last_verified_at: str,
                            conflict_count: int,
                            max_energy: float,
                            now: float | None = None,
                            min_states: int = PERSONA_MIN_DISTINCT_STATES,
                            min_window_hours:
                            float = PERSONA_MIN_WINDOW_HOURS,
                            peak_cap: float = PERSONA_PEAK_ENERGY_CAP,
                            ) -> dict:
    """升级四条件（纯函数，机械可测）：①≥min_states 个独立自我状态
    支持；②first_seen→last_verified 跨 ≥min_window_hours（两个时间
    窗口——时间锚损坏按不满足，宁可不升级不可误升）；③conflict_
    count==0（无明确反例）；④max_energy ≤ peak_cap（不能来自一次情
    绪高峰）。返回 {"met", "conditions"} 审计面。"""

    first = _parse_iso(first_seen_at)
    last = _parse_iso(last_verified_at)
    if first is None or last is None:
        window_hours = -1.0  # 锚损坏 → 条件不满足
    else:
        window_hours = max(0.0, (last - first).total_seconds() / 3600.0)
    conditions = {
        "distinct_states_ge_2": int(distinct_state_count) >= min_states,
        "spans_two_windows": window_hours >= float(min_window_hours),
        "no_conflict": int(conflict_count) == 0,
        "not_single_emotional_peak": float(max_energy) <= float(peak_cap),
    }
    return {"met": all(conditions.values()), "conditions": conditions}


def finalize_reflection(parsed: dict, *, evidence: list,
                        min_evidence: int = 2,
                        user_statement_present: bool = False,
                        same_focus_explorations: int = 1,
                        selected_actively: bool = True,
                        reappeared_after: bool = False,
                        no_user_negative: bool = True) -> dict:
    """复盘语义闸（fail-closed，全部机械可测）：

    - **min_evidence 门槛**：证据不足 → 不产出候选结论（memory/
      persona 候选清空、result_kind 归 none），next_action 只能
      continue_or_observe/abandon（remember_fact/wait_user_feedback
      强制收敛为 continue_or_observe——向观察收敛，绝不放行结论）。
    - **世界知识**：memory_candidate 只在外部证据在位时保留，且自动
      附外部来源标注（source_kind=external + 首条外部证据的
      evidence_id/url——链接证据行）；无外部证据 → 候选丢弃。
    - **对用户的理解**：user_understanding 候选只有
      user_statement_present=True（用户本人在对话中的明确表达）才
      保留；否则丢弃（外部文章不得推断用户偏好）。
    - **自我认识**：persona_candidate 只在四条件全满足时保留并附
      条件明细；任一不满足 → 丢弃。

    返回 dict：next_action/memory_candidate/persona_candidate/
    share_suggestion/gates（闸位留痕，测试与审计断言用）。"""
    evidence = list(evidence or [])
    memory_candidate = None
    persona_candidate = None
    result_kind = parsed.get("result_kind", "none")
    next_action = parsed.get("next_action", "continue_or_observe")
    gates: dict = {}

    # ① min_evidence 门槛（候选结论闸）
    if len(evidence) < max(1, int(min_evidence)):
        gates["min_evidence"] = (
            f"evidence {len(evidence)} < {min_evidence}：不产出候选结论")
        memory_candidate = None
        persona_candidate = None
        result_kind = "none"
        if next_action not in ("continue_or_observe", "abandon"):
            next_action = "continue_or_observe"
    else:
        # ②/③ 三类结果分派（result_kind 声明优先）
        if result_kind == "user_understanding":
            # 对用户的理解：只有用户本人在对话中的明确表达才算候选
            # （外部文章不得推断用户偏好）
            if user_statement_present:
                fact = parsed.get("memory_candidate") \
                    or parsed.get("observed", "")
                memory_candidate = {"fact": fact,
                                    "source_kind": "conversation"}
            else:
                gates["user_understanding"] = (
                    "无用户本人在对话中的明确表达：候选丢弃"
                    "（外部文章不得推断用户偏好）")
                result_kind = "none"
        elif parsed.get("memory_candidate"):
            # 世界知识：外部来源标注必带（链接证据行）
            external = next((e for e in evidence
                             if e.get("source_kind") == "external"), None)
            if external is None:
                gates["world_knowledge"] = "无外部证据：候选丢弃"
            else:
                memory_candidate = {
                    "fact": parsed["memory_candidate"],
                    "source_kind": "external",
                    "evidence_id": external.get("evidence_id"),
                    "url": external.get("url") or "",
                }
        # ④ 自我认识：四条件全满足才产出
        if parsed.get("persona_candidate"):
            verdict = persona_candidate_conditions_met(
                same_focus_explorations=same_focus_explorations,
                selected_actively=selected_actively,
                reappeared_after=reappeared_after,
                no_user_negative=no_user_negative)
            if verdict["met"]:
                persona_candidate = {
                    "content": parsed["persona_candidate"],
                    "conditions": verdict["conditions"],
                }
            else:
                gates["self_insight"] = (
                    f"四条件未全满足：{verdict['conditions']}")
                if result_kind == "self_insight":
                    result_kind = "none"

    return {
        "initial_belief": parsed.get("initial_belief", ""),
        "observed": parsed.get("observed", ""),
        "trust_assessment": parsed.get("trust_assessment", ""),
        "belief_change": parsed.get("belief_change", ""),
        "remaining_uncertainty": parsed.get("remaining_uncertainty", ""),
        "next_action": next_action,
        "result_kind": result_kind,
        "memory_candidate": memory_candidate,
        "persona_candidate": persona_candidate,
        "share_suggestion": parsed.get("share_suggestion", "background"),
        "gates": gates,
    }


# ── 分享决策面（night28-share）──────────────────────────────────
# 把「分享」从「探索完成」中拆开（§4）：探索完成后单独决策——share/
# audience/timeliness/reason/opening/confidence 结构化输出+校验；
# 低置信度/纯随机兴趣/未完成探索强制后台（强制逻辑归插件，此处只
# 出契约面）。决策照记（share=False 同样入 share_decisions 表）。

SHARE_DECISION_SYSTEM = (
    "你是分享决策器，负责判断一次探索的发现是否值得主动告诉用户。"
    "只依据给出的探索记录判断：不值得打扰就如实决定不分享，绝不为了"
    "分享而分享。只输出一个 <exploration_share> 结构化块，不输出任何"
    "其他内容。块内每行一个字段（键后跟冒号），字段值写在同一行。"
)

_SHARE_BLOCK_RE = re.compile(
    r"<exploration_share>(.*?)</exploration_share>", re.DOTALL)


def build_share_prompt(intent: dict, finalized: dict) -> str:
    """分享决策 prompt（PLAN-subjectivity-state 探索与分享决策）：
    探索记录（问题/初始判断/判断变化/看到了什么/剩余未知/复盘建议）
    → 七字段决策。不再要求「必须说明与用户的关系」——relation_
    strength=none 是合法决策（independent 轨尤其如此）；只有
    motivation=memory_callback 才要求真实 related_memory_ids，其它
    动机不得为了满足理由去寻找用户记忆。"""
    proposal = intent.get("proposal") or {}
    memory_ids = intent.get("related_memory_ids") or []
    return (
        f"【探索问题】{intent.get('question') or ''}\n"
        f"【轨】{intent.get('track') or ''}（relationship=与用户/共同"
        f"主题相关；independent=自有关注，允许与用户完全无关）\n"
        f"【真实关联的记忆 ID】"
        f"{'、'.join(str(m) for m in memory_ids) if memory_ids else '（无）'}\n"
        f"【我原来以为】{finalized.get('initial_belief') or '（无）'}\n"
        f"【后来看到】{finalized.get('observed') or '（无）'}\n"
        f"【判断是否改变】{finalized.get('belief_change') or '（无）'}\n"
        f"【仍然未知】{finalized.get('remaining_uncertainty') or '（无）'}\n"
        f"【复盘建议】{finalized.get('share_suggestion') or 'background'}\n\n"
        "决定是否主动分享：\n"
        "<exploration_share>\n"
        "share: yes|no\n"
        "audience: user|session|internal\n"
        "timeliness: now|later（是否现在分享）\n"
        "motivation: self_reaction、curiosity、complaint、discovery、"
        "practical_relevance、memory_callback、unfinished_thought 或 "
        "none（真实分享动机；none=此刻不想分享，是正常结果）\n"
        "relation_strength: none|weak|strong（与用户/共同主题/长期关"
        "注的真实关联强度；没有关联就如实填 none，绝不为了分享而寻找"
        "或编造用户记忆）\n"
        "opening_angle: 想从哪个角度说（一句）\n"
        "confidence: high|medium|low（证据是否足够）\n"
        "</exploration_share>\n"
        "纪律：只有 motivation=memory_callback 才允许引用真实记忆 ID；"
        "没有关联时 relation_strength 填 none。低置信度、纯随机兴趣"
        "（低优先档来源）和未完成的探索只应决定后台记录，不应打扰"
        "用户。"
    )


def parse_share_decision(text: str) -> dict | None:
    """分享决策结构化解析（fail-closed）：块缺失/share 字段缺失/
    audience/timeliness/confidence/motivation/relation_strength 枚举
    外 → None（=不分享，绝不静默采信）。opening_angle 宽容（缺省空
    串）。share_worthy 兼容字段= motivation 非 none 且 share=yes。"""
    raw = str(text or "")
    m = _SHARE_BLOCK_RE.search(raw)
    if m is None:
        return None
    fields = _parse_key_values(m.group(1))
    share_raw = fields.get("share", "").strip().lower()
    if share_raw not in ("yes", "no"):
        return None
    audience = fields.get("audience", "").strip()
    timeliness = fields.get("timeliness", "").strip()
    confidence = fields.get("confidence", "").strip()
    motivation = fields.get("motivation", "").strip()
    relation_strength = fields.get("relation_strength", "").strip()
    if audience not in AUDIENCES:
        return None
    if timeliness not in TIMELINESS:
        return None
    if confidence not in CONFIDENCE_LEVELS:
        return None
    if motivation not in MOTIVATIONS:
        return None
    if relation_strength not in RELATION_STRENGTHS:
        return None
    return {
        "share": share_raw == "yes",
        "audience": audience,
        "timeliness": timeliness,
        "motivation": motivation,
        "relation_strength": relation_strength,
        "opening_angle": fields.get("opening_angle", "").strip(),
        "confidence": confidence,
        # 兼容消费方（旧插件面 reason/opening 语义由插件组装落库）
        "reason": "",
        "opening": fields.get("opening_angle", "").strip(),
    }


def validate_share_decision(decision: dict, *,
                            has_memory_ids: bool) -> dict:
    """分享决策机械校验（PLAN：memory_callback 才要求真实
    related_memory_ids）：memory_callback 无真实记忆 ID → 拒绝（
    {"ok": False, "reject_reason": ...}）——绝不为了满足动机编造记
    忆关联。其它动机恒通过（relation_strength=none 合法）。"""

    if str(decision.get("motivation") or "") == "memory_callback" \
            and not has_memory_ids:
        return {"ok": False,
                "reject_reason": (
                    "memory_callback 无真实记忆 ID（拒绝——宁可没有"
                    "关联不许编造关联）")}
    return {"ok": True, "reject_reason": ""}
