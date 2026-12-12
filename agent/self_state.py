"""主体性状态层（PLAN-subjectivity-state 数据层，纯 stdlib sqlite）。

自我状态的持久本体：一条外部刺激在 Isla 内部留下的「念头」——
被注意到（noticed）→ 持续发酵（simmering）→ 活跃在心（active）→
表达过（expressed）→ 淡出（fading）→ 终止（dropped）。设计红线：

- **沉默是成功结果**：状态存在不等于要表达；表达决策归反应阶段的
  expression_motive 与分享决策面，本模块只记录状态事实。
- **外部证据先影响短期/中期状态**：外部内容只创建/更新本表行，绝
  不直接改 VEDA/SELF（人格候选沉淀走 persona_candidates 多次验证
  规则，归 exploration 库）。
- **同一状态更新而非无限重复**：create_state 按归一化内容/相似度
  幂等去重——重复出现的念头加能量、推进状态，不建新行。
- **状态迁移白名单 fail-loud**（exploration 意图状态机同款）：

    noticed   → simmering | dropped
    simmering → active | fading | dropped
    active    → expressed | fading | dropped
    expressed → active | fading | dropped
    fading    → active | dropped
    dropped   → 终态（零出边）

- 独立表但默认与探索同库（data/exploration.db，路径可注入——计划
  指定「在现有 data/exploration.db 中增加 self_states 表」）。
- 时钟经参数注入（now → ISO 串落盘），测试不真 sleep；损坏库文件
  首个 execute 即抛 sqlite3.DatabaseError（fail-loud，affect 同款）。
"""
from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# ── 枚举契约（一次定准） ─────────────────────────────────────────

ORIGINS = ("exploration", "conversation", "feed", "reflection",
           "serendipity")
RELATION_STRENGTHS = ("none", "weak", "strong")
STATUSES = ("noticed", "simmering", "active", "expressed", "fading",
            "dropped")

_VALID_TRANSITIONS = {
    "noticed": frozenset({"simmering", "dropped"}),
    "simmering": frozenset({"active", "fading", "dropped"}),
    "active": frozenset({"expressed", "fading", "dropped"}),
    "expressed": frozenset({"active", "fading", "dropped"}),
    "fading": frozenset({"active", "dropped"}),
    "dropped": frozenset(),  # 终态
}

# 非终态（create_state 去重/相似检索的匹配域；dropped 不复活——
# 同一念头被明确终止后再次出现算新念头新语境）
_NON_TERMINAL_STATUSES = ("noticed", "simmering", "active", "expressed",
                          "fading")

# list_active 读域：active 优先于 simmering（ConcernStack 优先级
# 1/2 的落地面）；fading/expressed 不进注意源（淡出的念头不再驱动
# 注意，重新激活须先经 update/record_response 迁回 active）。
_ACTIVE_READ_STATUSES = ("active", "simmering")

# ── 能量常数（显式假设非真理，NOTES 登记可按 shadow 观察调） ─────
ADMIT_ENERGY_DELTA = 0.3      # 反应 admission（念头被认真想过一次）
CONTINUE_ENERGY_DELTA = 0.2   # continue_thinking=yes 加成
RESPONSE_ENERGY_BOOST = 0.2   # 用户真实回应（state reinforcement）
DECAY_FACTOR = 0.5            # 未回应/衰减衰减系数（能量减半）
ENERGY_CAP = 2.0              # 能量上限（防单点无限累积）
SIMILARITY_THRESHOLD = 0.35   # 内容相似去重阈值（字符二元组 Jaccard）
PEAK_ENERGY_CAP = 1.5         # 人格候选「不能来自一次情绪高峰」上限

# ── 去重优先级（PLAN-subjectivity-audit-fix P2）──────────────────
# 去重只允许沿真锚进行：source_ref（同来源/同意图）> unresolved_
# question（同未决问题）> 内容相似度（仅双方都无锚时的兜底）。不同
# origin 默认不跨源合并；泛化短句不得单独作为跨事件去重依据——
# 有锚（source_ref）的行绝不与不同锚的行做相似归并。
GENERIC_SHORT_CONTENT_CHARS = 12  # 短于此的文本不做相似归并（精确同文除外）

# ── 主动重访（PLAN-subjectivity-audit-fix P2，shadow 起步）────────
REVISIT_COOLDOWN_HOURS = 24.0  # 表达冷却：表达后 N 小时内不重访
REVISIT_MIN_ENERGY = 0.5       # would_express 判定的能量门槛（shadow 记录用）

# 表结构（PLAN 原文一次定准）
_SCHEMA = """
CREATE TABLE IF NOT EXISTS self_states (
    state_id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    origin TEXT NOT NULL CHECK (origin IN
      ('exploration','conversation','feed','reflection','serendipity')),
    source_ref TEXT NOT NULL DEFAULT '',
    stance TEXT NOT NULL DEFAULT '',
    unresolved_question TEXT NOT NULL DEFAULT '',
    relation_strength TEXT NOT NULL CHECK
      (relation_strength IN ('none','weak','strong')),
    related_memory_ids TEXT NOT NULL DEFAULT '[]',
    energy REAL NOT NULL DEFAULT 0.0,
    confidence REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL CHECK (status IN
      ('noticed','simmering','active','expressed','fading','dropped')),
    first_seen_at TEXT NOT NULL,
    last_updated_at TEXT NOT NULL,
    last_expressed_at TEXT,
    expires_at TEXT,
    metadata_json TEXT
)
"""

_INDEX_SCHEMA = """
CREATE INDEX IF NOT EXISTS idx_self_states_status
    ON self_states (status, energy DESC, last_updated_at DESC)
"""


def _iso(now: float | None) -> str:
    if now is None:
        now = datetime.now().timestamp()
    return datetime.fromtimestamp(now).isoformat(timespec="seconds")


def _parse_iso(text: str):
    """ISO 串 → naive local datetime；解析失败返回 None（TTL/衰减判
    定按无时间锚处理——宁可跳过不可误算）。"""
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


def normalize_content(text: str) -> str:
    """内容幂等键：首尾与内部空白折叠 + casefold（exploration 同款
    归一化语义）。"""
    return " ".join(str(text or "").split()).casefold()


def _bigrams(text: str) -> set:
    chars = [c for c in str(text or "") if c.isalnum()]
    return {chars[i] + chars[i + 1] for i in range(len(chars) - 1)}


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def content_similarity(a: str, b: str) -> float:
    """两个念头的内容相似度（字符二元组 Jaccard；concern 匹配同款
    数学——确定性机械函数，LLM 判断力不在此层）。"""
    return _jaccard(_bigrams(normalize_content(a)),
                    _bigrams(normalize_content(b)))


class SelfStateStore:
    """自我状态库：self_states 单表（与探索同库默认路径）。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else Path(
            "data/exploration.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # 损坏文件首个 execute 即抛 sqlite3.DatabaseError——fail-loud
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_SCHEMA)
        self._conn.execute(_INDEX_SCHEMA)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS state_expression_applications (
                expression_id TEXT PRIMARY KEY,
                state_id TEXT NOT NULL,
                delivered_epoch REAL NOT NULL,
                outcome TEXT NOT NULL
            )
        """)
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_state_expression_state_time"
            " ON state_expression_applications(state_id, delivered_epoch)")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ── 内部 ─────────────────────────────────────────────────────

    @staticmethod
    def _row_to_state(row) -> dict:
        state = dict(row)
        state["related_memory_ids"] = json.loads(
            state.get("related_memory_ids") or "[]")
        state["metadata"] = (json.loads(state["metadata_json"])
                             if state.get("metadata_json") else {})
        state.pop("metadata_json", None)
        return state

    def _get_row(self, state_id: str):
        return self._conn.execute(
            "SELECT * FROM self_states WHERE state_id = ?",
            (state_id,)).fetchone()

    def _write(self, sql, params):
        try:
            return self._conn.execute(sql, params)
        except sqlite3.Error:
            # RAISE(ABORT) leaves a write transaction open. Release it before
            # callers handle a bounded-admission failure and continue on another connection.
            self._conn.rollback()
            raise

    @staticmethod
    def _validate_content(content: str) -> str:
        content = str(content or "").strip()
        if not content:
            raise ValueError("content 不能为空（无念头不建状态）")
        return content

    @staticmethod
    def _check_enums(origin: str, relation_strength: str) -> None:
        if origin not in ORIGINS:
            raise ValueError(f"origin 非法: {origin!r}（合法: {ORIGINS}）")
        if relation_strength not in RELATION_STRENGTHS:
            raise ValueError(
                f"relation_strength 非法: {relation_strength!r}"
                f"（合法: {RELATION_STRENGTHS}）")

    # ── 创建（幂等去重：同一念头更新而非无限重复） ───────────────

    def create_state(self, *, content: str, origin: str,
                     relation_strength: str = "none",
                     source_ref: str = "", stance: str = "",
                     unresolved_question: str = "",
                     related_memory_ids=None, energy: float = 0.0,
                     confidence: float = 0.0,
                     expires_at: str | None = None, metadata=None,
                     now: float | None = None,
                     dedup: bool = True,
                     similarity_threshold: float = SIMILARITY_THRESHOLD,
                     ) -> dict:
        """创建自我状态（noticed 起点）。幂等：非终态状态中存在归一
        化内容相同（或 Jaccard ≥ similarity_threshold）的行 → 不建新
        行，改为**更新**——能量累加、stance/unresolved_question 新值
        合并、状态推进（noticed→simmering 重复即发酵；fading→active
        重新激活），返回 dict(state, dedup=True)。

        related_memory_ids 只收真实 recall 的 ID（无关联=空列表是正
        常结果——宁可没有关联不许编造关联，纪律由上游 reaction 面
        执行，本层只忠实落盘）。"""
        content = self._validate_content(content)
        self._check_enums(origin, relation_strength)
        now_iso = _iso(now)
        memory_ids = [str(m) for m in (related_memory_ids or []) if
                      str(m).strip()]
        if dedup:
            existing = self._find_similar_row(
                content, similarity_threshold=similarity_threshold,
                origin=origin, source_ref=source_ref,
                unresolved_question=unresolved_question)
            if existing is not None:
                return self._merge_into_existing(
                    existing, content=content, stance=stance,
                    unresolved_question=unresolved_question,
                    memory_ids=memory_ids, energy=energy, now=now,
                    now_iso=now_iso)
        state_id = f"state_{uuid.uuid4().hex[:12]}"
        meta = dict(metadata or {})
        self._write(
            "INSERT INTO self_states (state_id, content, origin,"
            " source_ref, stance, unresolved_question, relation_strength,"
            " related_memory_ids, energy, confidence, status,"
            " first_seen_at, last_updated_at, last_expressed_at,"
            " expires_at, metadata_json)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'noticed', ?, ?,"
            " NULL, ?, ?)",
            (state_id, content, origin, str(source_ref or ""),
             str(stance or ""), str(unresolved_question or ""),
             relation_strength,
             json.dumps(memory_ids, ensure_ascii=False),
             float(energy), float(confidence), now_iso, now_iso,
             str(expires_at) if expires_at else None,
             json.dumps(meta, ensure_ascii=False) if meta else None))
        self._conn.commit()
        return dict(self.get_state(state_id), dedup=False)

    def _find_similar_row(self, content: str, *,
                          similarity_threshold: float,
                          origin: str = "", source_ref: str = "",
                          unresolved_question: str = ""):
        """去重匹配（P2 优先级链，audit 修复核心）：

        1. 相同 origin + 相同 source_ref（同来源条目/同探索意图=同一
           念头）→ 合并——真锚优先；
        2. 相同 origin + 相同 unresolved_question（同未决问题）→ 合并；
        3. 双方锚都缺失（source_ref 与 unresolved_question 皆空）→ 才
           允许内容相似度兜底，且只匹配同样无锚的行、相似文不得短于
           GENERIC_SHORT_CONTENT_CHARS（泛化短句不得单独作为跨事件去
           重依据——「这事很荒唐」不合并不同新闻）；
        4. 有锚但不匹配任何行 → 建新行（**不**落相似度兜底——不同来
           源的相似立场是不同事件）；不同 origin 一律不跨源合并。
        """

        placeholders = ",".join("?" * len(_NON_TERMINAL_STATUSES))
        rows = self._conn.execute(
            f"SELECT * FROM self_states WHERE status IN ({placeholders})"
            " ORDER BY energy DESC, last_updated_at DESC",
            tuple(_NON_TERMINAL_STATUSES)).fetchall()
        ref = str(source_ref or "").strip()
        question = normalize_content(unresolved_question)
        anchored = bool(ref or question)
        key = normalize_content(content)
        grams = _bigrams(key)
        short_similarity_blocked = \
            len(key) < GENERIC_SHORT_CONTENT_CHARS
        for row in rows:
            if origin and row["origin"] != origin:
                continue  # 不同 origin 默认不跨源合并
            row_ref = str(row["source_ref"] or "").strip()
            row_question = normalize_content(row["unresolved_question"]
                                             or "")
            if ref and row_ref == ref:
                return row  # 锚 1：同来源（同条目/同意图）= 同一念头
            if question and row_question and row_question == question:
                return row  # 锚 2：同未决问题
            if anchored:
                continue  # 有锚不匹配 → 不落相似度（跨事件不合并）
            # 锚 3 兜底：双方都无锚才允许相似归并，且只匹无锚行
            if row_ref or row_question:
                continue
            if normalize_content(row["content"]) == key:
                return row  # 精确同文恒为同一念头（长度不限）
            if short_similarity_blocked:
                continue  # 泛化短句：精确同文之外不相似归并
            if _jaccard(grams, _bigrams(row["content"])) \
                    >= similarity_threshold:
                return row
        return None

    def _merge_into_existing(self, row, *, content: str, stance: str,
                             unresolved_question: str, memory_ids: list,
                             energy: float, now, now_iso: str) -> dict:
        state_id = row["state_id"]
        updates = {
            "last_updated_at": now_iso,
            "energy": min(ENERGY_CAP,
                          float(row["energy"] or 0.0)
                          + max(float(energy or 0.0), ADMIT_ENERGY_DELTA)),
        }
        current = self._row_to_state(row)
        # 新值合并（非空才覆盖——旧立场不丢）
        if str(stance or "").strip():
            updates["stance"] = str(stance).strip()
        if str(unresolved_question or "").strip():
            updates["unresolved_question"] = \
                str(unresolved_question).strip()
        if memory_ids:
            merged = list(dict.fromkeys(
                current.get("related_memory_ids") + memory_ids))
            updates["related_memory_ids"] = json.dumps(
                merged, ensure_ascii=False)
        # 状态推进：noticed→simmering（重复出现=发酵）；fading→active
        # （重新激活）；expressed 保持（再表达须先迁回 active，由
        # admit_reaction/record_response 迁移）；其余不变。
        target = None
        if row["status"] == "noticed":
            target = "simmering"
        elif row["status"] == "fading":
            target = "active"
        if target is not None:
            updates["status"] = target
            meta = dict(current.get("metadata") or {})
            if target == "active":
                meta["reactivated_at"] = now_iso  # 重激活留痕（指标面）
            updates["metadata_json"] = json.dumps(
                meta, ensure_ascii=False) if meta else None
        sets = ", ".join(f"{k} = ?" for k in updates)
        self._write(
            f"UPDATE self_states SET {sets} WHERE state_id = ?",
            tuple(updates.values()) + (state_id,))
        self._conn.commit()
        return dict(self.get_state(state_id), dedup=True)

    # ── 读取 ─────────────────────────────────────────────────────

    def get_state(self, state_id: str) -> dict | None:
        row = self._get_row(state_id)
        return self._row_to_state(row) if row is not None else None

    def list_active(self, limit: int = 3) -> list:
        """注意源读端（ConcernStack self_state_readend 消费）：active
        优先于 simmering，同档按能量降序、最近更新降序——计划优先级
        「1. active；2. simmering」的读面。"""
        rows = self._conn.execute(
            "SELECT * FROM self_states WHERE status IN (?, ?)"
            " ORDER BY CASE status WHEN 'active' THEN 0 ELSE 1 END,"
            " energy DESC, last_updated_at DESC LIMIT ?",
            (*_ACTIVE_READ_STATUSES, max(0, int(limit)))).fetchall()
        return [self._row_to_state(r) for r in rows]

    def list_revisit_candidates(self, *, now: float,
                                cooldown_hours: float =
                                REVISIT_COOLDOWN_HOURS,
                                limit: int = 5) -> list:
        """主动重访候选读端（P2 shadow）：active/simmering/expressed
        中能量最高且超过表达冷却的状态。优先级分层——从未表达过的念
        头最优先，表达且获回应的次之，表达未回应的最低（未回应状态
        降低表达优先级；expressed 未判定行保守按未回应档）；同档能量
        降序。时间锚损坏按未表达处理（宁可多给一次机会不可漏算）。"""

        rows = self._conn.execute(
            "SELECT * FROM self_states WHERE status IN (?, ?, ?)"
            " ORDER BY energy DESC, last_updated_at DESC",
            (*_ACTIVE_READ_STATUSES, "expressed")).fetchall()
        now_dt = datetime.fromtimestamp(now)
        tiered = []
        for row in rows:
            state = self._row_to_state(row)
            meta = state.get("metadata") or {}
            expressed_at = _parse_iso(state.get("last_expressed_at") or "")
            if expressed_at is not None:
                age_hours = max(
                    0.0, (now_dt - expressed_at).total_seconds() / 3600.0)
                if age_hours < float(cooldown_hours):
                    continue  # 表达冷却期内不重访
                # 表达过：获回应 > 未回应（未回应降低表达优先级；
                # expressed 未判定行保守按未回应档）
                tier = 1 if (state["status"] == "active"
                             and meta.get("response_recorded_at")) else 2
            else:
                tier = 0  # 从未表达：最优先
            tiered.append((tier, state))
        tiered.sort(key=lambda pair: (pair[0], -pair[1]["energy"]))
        return [state for _, state in tiered[:max(0, int(limit))]]

    def list_states(self, *, status: str | None = None) -> list:
        """全量清单（审计面）；status 可选精确过滤。"""
        if status is not None and status not in STATUSES:
            raise ValueError(f"未知状态: {status!r}（合法: {STATUSES}）")
        sql = "SELECT * FROM self_states"
        params: list = []
        if status is not None:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY last_updated_at DESC, state_id"
        return [self._row_to_state(r) for r in
                self._conn.execute(sql, params).fetchall()]

    def list_expressed_unresponded(self) -> list:
        """表达后待回应判定的状态（status=expressed 且无回应判定锚
        response_recorded_at——回应记录钩子消费，幂等锚）。回应窗口
        语义（PLAN-subjectivity-final-loop P1）不在此过滤：窗口内暂
        无回复的行保持 pending 也返回，窗口结束与否由
        record_pending_responses 按 last_expressed_at + window_hours
        判定——提前写未回应会吞掉窗口内迟到的真实回复。"""
        rows = self._conn.execute(
            "SELECT * FROM self_states WHERE status = 'expressed'"
            " ORDER BY last_expressed_at").fetchall()
        out = []
        for row in rows:
            meta = self._row_to_state(row).get("metadata") or {}
            if meta.get("response_recorded_at"):
                continue
            if _parse_iso(row["last_expressed_at"] or "") is None:
                continue
            out.append(self._row_to_state(row))
        return out

    # ── 状态迁移与更新 ───────────────────────────────────────────

    def update_state(self, state_id: str, *, status: str | None = None,
                     content: str | None = None,
                     stance: str | None = None,
                     unresolved_question: str | None = None,
                     energy: float | None = None,
                     confidence: float | None = None,
                     expires_at: str | None = None,
                     metadata_merge=None,
                     now: float | None = None) -> dict:
        """通用更新（白名单外迁移 ValueError fail-loud；同态迁移=零
        变化幂等）。energy 为绝对值置定（增量语义走 admit_reaction/
        record_response）；metadata_merge 键级合并。"""
        row = self._get_row(state_id)
        if row is None:
            raise ValueError(f"状态不存在: {state_id}")
        updates: dict = {}
        if content is not None:
            updates["content"] = self._validate_content(content)
        if status is not None:
            if status not in STATUSES:
                raise ValueError(
                    f"未知状态: {status!r}（合法: {STATUSES}）")
            if status != row["status"]:
                if status not in _VALID_TRANSITIONS[row["status"]]:
                    raise ValueError(
                        f"非法状态迁移: {row['status']} → {status}"
                        f"（state={state_id}；{row['status']} 可迁往 "
                        f"{sorted(_VALID_TRANSITIONS[row['status']])}"
                        f" 或 '无（终态）'）")
                updates["status"] = status
        if stance is not None:
            updates["stance"] = str(stance)
        if unresolved_question is not None:
            updates["unresolved_question"] = str(unresolved_question)
        if energy is not None:
            updates["energy"] = max(0.0, min(ENERGY_CAP, float(energy)))
        if confidence is not None:
            updates["confidence"] = max(0.0, min(1.0, float(confidence)))
        if expires_at is not None:
            updates["expires_at"] = str(expires_at)
        if metadata_merge:
            meta = dict(self._row_to_state(row).get("metadata") or {})
            meta.update(dict(metadata_merge))
            updates["metadata_json"] = json.dumps(
                meta, ensure_ascii=False)
        if not updates:
            return self.get_state(state_id)  # 零字段幂等
        updates["last_updated_at"] = _iso(now)
        sets = ", ".join(f"{k} = ?" for k in updates)
        self._write(
            f"UPDATE self_states SET {sets} WHERE state_id = ?",
            tuple(updates.values()) + (state_id,))
        self._conn.commit()
        return self.get_state(state_id)

    def admit_reaction(self, state_id: str, *, stance: str = "",
                       unresolved_question: str = "",
                       energy_delta: float = ADMIT_ENERGY_DELTA,
                       continue_thinking: bool = False,
                       related_memory_ids=None,
                       now: float | None = None) -> dict:
        """反应 admission（先形成内部反应再入状态）：字段合并 + 能量
        增量 + 迁移 noticed→simmering（念头被认真想过一次即发酵）；
        expressed→active（新反应重新激活已表达过的念头）；其余状态
        仅合并字段不迁移；dropped ValueError（终态不复活）。
        continue_thinking=yes 追加能量（ unfinished_thought 语义）。"""
        row = self._get_row(state_id)
        if row is None:
            raise ValueError(f"状态不存在: {state_id}")
        if row["status"] == "dropped":
            raise ValueError(
                f"状态 {state_id} 已终止（dropped）——不复活")
        delta = float(energy_delta) + (
            CONTINUE_ENERGY_DELTA if continue_thinking else 0.0)
        target = None
        if row["status"] == "noticed":
            target = "simmering"
        elif row["status"] == "expressed":
            target = "active"
        if target is not None:
            self.update_state(state_id, status=target, now=now)
        updates: dict = {}
        if str(stance or "").strip():
            updates["stance"] = str(stance).strip()
        if str(unresolved_question or "").strip():
            updates["unresolved_question"] = \
                str(unresolved_question).strip()
        memory_ids = [str(m).strip() for m in
                      (related_memory_ids or []) if str(m).strip()]
        if memory_ids:
            merged = list(dict.fromkeys(
                self._row_to_state(row).get("related_memory_ids")
                + memory_ids))
            updates["related_memory_ids"] = json.dumps(
                merged, ensure_ascii=False)
        self._conn.execute(
            "UPDATE self_states SET energy = MIN(?, energy + ?),"
            " last_updated_at = ?{extra}"
            " WHERE state_id = ?".format(
                extra="".join(f", {k} = ?" for k in updates)),
            (ENERGY_CAP, delta, _iso(now),
             *updates.values(), state_id))
        self._conn.commit()
        return self.get_state(state_id)

    def mark_expressed(self, state_id: str, *,
                       now: float | None = None) -> dict:
        """标记已表达（**只有真实发送成功后才调用**——发送失败绝不
        标记）。要求 status=active（active→expressed；simmering 须
        先 update 迁 active——「share now 即活跃在心」语义）。重表达
        清除上一轮回应判定锚（新一轮表达开启新的回应窗）。"""
        row = self._get_row(state_id)
        if row is None:
            raise ValueError(f"状态不存在: {state_id}")
        if row["status"] != "active":
            raise ValueError(
                f"非法 mark_expressed: {row['status']} → expressed"
                f"（state={state_id}；仅 active 可表达——simmering 先"
                f"迁 active）")
        now_iso = _iso(now)
        meta = dict(self._row_to_state(row).get("metadata") or {})
        # 重表达清除上一轮回应判定锚（新一轮表达开启新的回应窗；
        # response_status/observed 同清——PLAN-subjectivity-final-loop
        # 三字段 metadata 语义）
        meta.pop("response_recorded_at", None)
        meta.pop("response_status", None)
        meta.pop("response_observed_at", None)
        self._conn.execute(
            "UPDATE self_states SET status = 'expressed',"
            " last_expressed_at = ?, last_updated_at = ?,"
            " metadata_json = ?"
            " WHERE state_id = ?",
            (now_iso, now_iso,
             json.dumps(meta, ensure_ascii=False) if meta else None,
             state_id))
        self._conn.commit()
        return self.get_state(state_id)

    def apply_expression(self, state_id: str, *, expression_id: str,
                         delivered_epoch: float) -> str:
        """原子应用权威表达：身份幂等，故障上抛，旧结果不覆盖新回应窗。"""
        if not expression_id:
            raise ValueError("权威状态应用缺少 expression_id")
        stamp = _iso(delivered_epoch)
        with self._conn:
            previous = self._conn.execute(
                "SELECT state_id FROM state_expression_applications"
                " WHERE expression_id = ?", (expression_id,)).fetchone()
            if previous is not None:
                if previous[0] != state_id:
                    raise ValueError("表达身份已应用到其他状态")
                return "duplicate"
            row = self._get_row(state_id)
            if row is None:
                raise ValueError(f"状态不存在: {state_id}")
            latest = self._conn.execute(
                "SELECT MAX(delivered_epoch) FROM state_expression_applications"
                " WHERE state_id = ? AND outcome = 'applied'",
                (state_id,)).fetchone()[0]
            old_time = _parse_iso(row["last_expressed_at"] or "")
            if old_time is not None:
                latest = max(latest if latest is not None else float("-inf"),
                             old_time.timestamp())
            superseded = (latest is not None and latest >= delivered_epoch)
            if row["status"] in ("dropped", "fading"):
                superseded = True  # 不因延迟恢复复活已终止/淡出的状态
            outcome = "superseded" if superseded else "applied"
            if not superseded:
                if row["status"] not in ("active", "simmering", "expressed"):
                    raise ValueError(f"状态不可应用表达: {row['status']}")
                meta = dict(self._row_to_state(row).get("metadata") or {})
                for key in ("response_recorded_at", "response_status",
                            "response_observed_at"):
                    meta.pop(key, None)
                meta["last_expression_id"] = expression_id
                self._conn.execute(
                    "UPDATE self_states SET status = 'expressed',"
                    " last_expressed_at = ?, last_updated_at = ?,"
                    " metadata_json = ? WHERE state_id = ?",
                    (stamp, max(str(row["last_updated_at"] or ""), stamp),
                     json.dumps(meta, ensure_ascii=False), state_id))
            self._conn.execute(
                "INSERT INTO state_expression_applications"
                " (expression_id, state_id, delivered_epoch, outcome)"
                " VALUES (?, ?, ?, ?)",
                (expression_id, state_id, delivered_epoch, outcome))
        return outcome

    def record_response(self, state_id: str, *, responded: bool,
                        negative: bool = False,
                        adjust_attention: bool = True,
                        observed_at: float | None = None,
                        now: float | None = None) -> dict:
        """用户回应记录（state reinforcement / 衰减 / 硬抑制）：
        negative=True → dropped（明确拒绝=状态终止；48h 全局硬压制
        归 affect.suppression，两层独立）；responded=True → 能量加成
        + expressed→active 重新激活；responded=False → 能量减半（表
        达冷却的落地面；未回应≠拒绝，不减状态——删失数据语义）。
        回应判定三字段 metadata（PLAN-subjectivity-final-loop P1）：
        response_observed_at=用户回复事件时刻（判定依据的锚）、
        response_recorded_at=判定写入时刻（幂等锚）、response_status
        =responded|unresponded|negative——pending 态三者皆无（窗口内
        暂无回复不写任何判定）。"""
        row = self._get_row(state_id)
        if row is None:
            raise ValueError(f"状态不存在: {state_id}")
        now_iso = _iso(now)
        meta = dict(self._row_to_state(row).get("metadata") or {})
        meta["response_recorded_at"] = now_iso
        if observed_at is not None:
            meta["response_observed_at"] = _iso(observed_at)
        if not adjust_attention:
            # Relationship outcomes are observations, not interest rewards.
            # Do not refresh last_updated_at either: a reply is not new topic evidence.
            meta['response_status'] = 'negative' if negative else ('responded' if responded else 'unresponded')
            self._conn.execute('UPDATE self_states SET metadata_json=? WHERE state_id=?',
                               (json.dumps(meta,ensure_ascii=False),state_id))
            self._conn.commit()
            return self.get_state(state_id)
        if negative:
            meta["response_status"] = "negative"
            meta["rejected_at"] = now_iso
            if row["status"] != "dropped":
                self.update_state(state_id, status="dropped", now=now)
            return self.update_state(state_id,
                                     metadata_merge=meta, now=now)
        meta["response_status"] = "responded" if responded \
            else "unresponded"
        if responded:
            if row["status"] == "expressed":
                self.update_state(state_id, status="active", now=now)
            self._conn.execute(
                "UPDATE self_states SET energy = MIN(?, energy + ?),"
                " last_updated_at = ?, metadata_json = ?"
                " WHERE state_id = ?",
                (ENERGY_CAP, RESPONSE_ENERGY_BOOST, now_iso,
                 json.dumps(meta, ensure_ascii=False), state_id))
        else:
            self._conn.execute(
                "UPDATE self_states SET energy = energy * ?,"
                " last_updated_at = ?, metadata_json = ?"
                " WHERE state_id = ?",
                (DECAY_FACTOR, now_iso,
                 json.dumps(meta, ensure_ascii=False), state_id))
        self._conn.commit()
        return self.get_state(state_id)

    # ── 衰减与终止（读时无定期任务；fade_expired 由调用方节拍驱动） ──

    def fade_expired(self, *, now: float, stale_hours: float = 72.0,
                     drop_hours: float = 168.0) -> list:
        """状态衰减：expires_at 已过或久未更新 → fading（能量减半）
        ；fading 久置或过期 → dropped。返回迁移清单（审计/测试断言
        用）；时间锚损坏的行跳过（宁可暂不衰减不可误终止）。"""
        transitions: list = []
        rows = self._conn.execute(
            "SELECT * FROM self_states WHERE status != 'dropped'"
        ).fetchall()
        now_dt = datetime.fromtimestamp(now)
        for row in rows:
            sid = row["state_id"]
            status = row["status"]
            expires = _parse_iso(row["expires_at"] or "")
            updated = _parse_iso(row["last_updated_at"] or "")
            expired = expires is not None and expires < now_dt
            if expired:
                self.update_state(sid, status="dropped", now=now)
                transitions.append({"state_id": sid, "from": status,
                                    "to": "dropped",
                                    "why": "expires_at"})
                continue
            if updated is None:
                continue
            age_hours = max(
                0.0, (now_dt - updated).total_seconds() / 3600.0)
            if status in ("noticed", "simmering", "active", "expressed") \
                    and age_hours >= float(stale_hours):
                self._conn.execute(
                    "UPDATE self_states SET status = 'fading',"
                    " energy = energy * ?, last_updated_at = ?"
                    " WHERE state_id = ?",
                    (DECAY_FACTOR, _iso(now), sid))
                self._conn.commit()
                transitions.append({"state_id": sid, "from": status,
                                    "to": "fading", "why": "stale"})
            elif status == "fading" and age_hours >= float(drop_hours):
                self.update_state(sid, status="dropped", now=now)
                transitions.append({"state_id": sid, "from": "fading",
                                    "to": "dropped", "why": "stale"})
        return transitions


# ── 回应归因（表达后用户回应的纯函数判定） ───────────────────────

def attribute_state_response(user_events: list, expressed_epoch: float,
                             *, push_epochs: list = (),
                             window_hours: float = 24.0,
                             epsilon: float = 60.0) -> dict:
    """单个状态表达后的回应归因（纯函数）：(expressed_at+ε,
    expressed_at+window] 内的真实用户消息=一次回应；恰在任何推送时
    刻 ±ε 内的用户事件排除（programmatic 注入本身，affect 同款）。
    返回 {"responded": bool, "reply_text": str, "reply_ts": float|None,
    "negative": False}（negative 恒 False 占位——负信号判定归调用方经
    affect.hits_negative_signal 消费 reply_text，本模块不复制词表；
    reply_ts=回应用户事件时刻，response_observed_at 的数据源）。
    时间锚非法 → 未回应（保守向下）。"""

    try:
        anchor = float(expressed_epoch)
    except (TypeError, ValueError):
        return {"responded": False, "reply_text": "", "reply_ts": None,
                "negative": False}
    window_end = anchor + float(window_hours) * 3600.0
    pushes = [p for p in (push_epochs or [])
              if isinstance(p, (int, float))]
    for event in sorted(user_events or [],
                        key=lambda e: float(e.get("ts") or 0)):
        try:
            ts = float(event["ts"])
        except (TypeError, ValueError, KeyError):
            continue
        if ts <= anchor + epsilon:
            continue
        if ts > window_end:
            break
        if any(abs(ts - p) <= epsilon for p in pushes):
            continue
        return {"responded": True,
                "reply_text": str(event.get("text") or ""),
                "reply_ts": ts,
                "negative": False}
    return {"responded": False, "reply_text": "", "reply_ts": None,
            "negative": False}


def record_pending_responses(store: SelfStateStore,
                             user_events_readend, *,
                             now: float, window_hours: float = 24.0,
                             epsilon: float = 60.0,
                             affect_store=None, adjust_attention=True) -> int:
    """表达后回应记录编排（wake/exploration 周期起点消费，幂等）：
    取 expressed 未判定状态 → 读端拉用户事件（闭包注入，会话库只读）
    → 逐状态归因 → record_response（responded/negative 经负信号词表
    判定，词表归 affect.hits_negative_signal——本模块不复制词表）→
    metadata 幂等锚。读端异常 fail-open 返回 0（不炸周期）。

    回应窗口语义（PLAN-subjectivity-final-loop P1）：窗口=
    (expressed_at+ε, expressed_at+window]。
    - 窗口内找到用户回复（含明确负信号）→ 立即归因结算（负信号不等
      完整窗口）；
    - 窗口内暂无回复 → 保持 pending，不写 responded=false、不写
      response_recorded_at（提前写未回应会吞掉窗口内迟到的真实回复）；
    - 当前时间越过窗口结束仍无回复 → 才写入 responded=false。
    """
    pending = store.list_expressed_unresponded()
    if not pending:
        return 0
    events = []
    if user_events_readend is not None:
        anchors = []
        for state in pending:
            parsed = _parse_iso(state.get("last_expressed_at") or "")
            if parsed is not None:
                anchors.append(parsed.timestamp())
        if anchors:
            try:
                raw = user_events_readend(
                    min(anchors) - epsilon, float(now)) or []
            except Exception as e:
                logger.warning(
                    "[self_state] 回应读端失败（本轮跳过）: %s", e)
                return 0
            for item in raw:
                try:
                    events.append({"ts": float(item["ts"]),
                                   "text": str(item.get("text") or "")})
                except (TypeError, ValueError, KeyError):
                    continue
    push_epochs = []
    if affect_store is not None:
        try:
            for push in affect_store.list_pushes():
                parsed = _parse_iso(push["pushed_at"])
                if parsed is not None:
                    push_epochs.append(parsed.timestamp())
        except Exception as e:
            logger.warning("[self_state] 推送账本读取失败（跳过）: %s", e)
    from agent.affect import hits_negative_signal  # 局部导入避环
    count = 0
    for state in pending:
        parsed = _parse_iso(state.get("last_expressed_at") or "")
        if parsed is None:
            continue
        anchor_ts = parsed.timestamp()
        verdict = attribute_state_response(
            events, anchor_ts, push_epochs=push_epochs,
            window_hours=window_hours, epsilon=epsilon)
        if verdict["responded"]:
            # 窗口内真实回复（明确负信号立即抑制，不等完整窗口）
            store.record_response(
                state["state_id"], responded=True,
                negative=hits_negative_signal(verdict["reply_text"]),
                adjust_attention=adjust_attention,
                observed_at=verdict.get("reply_ts"), now=now)
            count += 1
        elif float(now) >= anchor_ts + float(window_hours) * 3600.0:
            # 窗口结束仍无回复才结算 unresponded；窗口内沉默=pending
            # 零写入（迟到回复仍可被后续周期归因）
            store.record_response(state["state_id"], responded=False,
                                  adjust_attention=adjust_attention,
                                  now=now)
            count += 1
    return count


# ── 主体性指标（观测面：不把「记忆关联率越高」当目标） ───────────

def compute_subjectivity_metrics(*, reactions=(), expressions=(),
                                 rejected=(), states_created: int = 0,
                                 reactivations: int = 0) -> dict:
    """六项指标（PLAN 评估指标节，纯函数）：

    - forced_relation_rate：无真实关联却提到用户的比例（reaction
      memory_link!=none 但 related_memory_ids 为空 / 已注意反应数）；
    - memory_use_rate：表达携带真实记忆 ID 的比例；
    - none_relation_share_rate：relation_strength=none 的表达比例；
    - silent_decision_rate：expression_motive=none 的沉默决策比例；
    - template_violation_rate：质量检查拒绝占表达尝试的比例；
    - state_reactivation_rate：fading→active 重激活 / 建状态数。

    分母为零 → 0.0（无数据不虚构比率）。"""

    reactions = [r for r in (reactions or []) if r.get("noticed")]
    noticed_n = len(reactions)
    forced = sum(
        1 for r in reactions
        if r.get("memory_link", "none") != "none"
        and not (r.get("related_memory_ids") or []))
    expressions = list(expressions or [])
    expr_n = len(expressions)
    with_memory = sum(1 for e in expressions
                      if e.get("used_memory_ids"))
    none_relation = sum(1 for e in expressions
                        if e.get("relation_strength", "none") == "none")
    attempts = expr_n + len(list(rejected or []))
    return {
        "forced_relation_rate": (forced / noticed_n) if noticed_n else 0.0,
        "memory_use_rate": (with_memory / expr_n) if expr_n else 0.0,
        "none_relation_share_rate": (
            (none_relation / expr_n) if expr_n else 0.0),
        "silent_decision_rate": (
            (sum(1 for r in reactions
                 if r.get("expression_motive") == "none") / noticed_n)
            if noticed_n else 0.0),
        "template_violation_rate": (
            (len(list(rejected or [])) / attempts) if attempts else 0.0),
        "state_reactivation_rate": (
            (reactivations / states_created) if states_created else 0.0),
    }


def compute_subjectivity_delivery_metrics(*, reactions_total: int = 0,
                                          reactions_without_concern: int = 0,
                                          deliveries_queued: int = 0,
                                          deliveries_delivered: int = 0,
                                          deliveries_failed: int = 0,
                                          states_created: int = 0,
                                          state_fades: int = 0,
                                          state_duplicate_merges: int = 0,
                                          expressions: int = 0,
                                          template_fallbacks: int = 0) -> dict:
    """六项新增指标（PLAN-subjectivity-audit-fix 观测指标节，纯函数）：

    - reaction_without_concern_rate：无 ConcernStack 命中仍进入
      reaction 的比例（P0 去硬闸后的核心观测——心事命中不再是前提）；
    - queued_to_delivered_rate：入队到真实投递的转化率（入队≠投递
      的差值观测）；
    - expression_delivery_failure_rate：表达投递失败率
      （generation_failed + delivery_failed / 入队数）；
    - state_fade_rate：状态衰减迁移 / 建状态数（念头自然淡出观测）；
    - state_duplicate_merge_rate：去重合并 / 建状态数（P2 收紧后的
      过合并观测）；
    - template_fallback_rate：模板回退占表达的比例（守门观测；
      PLAN-subjectivity-final-loop P2 起 fallback 只统计
      expression_path=template_fallback——自然表达器异常后的显式回
      退；compat_template 兼容模式流量与 quality_rejected 拒绝均不计
      入，计数源用 tally_expression_paths 分型口径）。

    分母为零 → 0.0（无数据不虚构比率）。"""

    queued = max(0, int(deliveries_queued))
    return {
        "reaction_without_concern_rate": (
            (reactions_without_concern / reactions_total)
            if reactions_total else 0.0),
        "queued_to_delivered_rate": (
            (deliveries_delivered / queued) if queued else 0.0),
        "expression_delivery_failure_rate": (
            (deliveries_failed / queued) if queued else 0.0),
        "state_fade_rate": (
            (state_fades / states_created) if states_created else 0.0),
        "state_duplicate_merge_rate": (
            (state_duplicate_merges / states_created)
            if states_created else 0.0),
        "template_fallback_rate": (
            (template_fallbacks / expressions) if expressions else 0.0),
    }


# ── 主动重访 shadow 决策（P2：第一轮只记录不发送） ───────────────

def revisit_shadow_decision(candidate: dict | None, *,
                            min_energy: float = REVISIT_MIN_ENERGY) -> dict:
    """重访 shadow 决策（纯函数）：候选存在且能量达门槛 →
    would_express=True（第一轮只记 shadow decision，不启用后台发送；
    真实表达仍须走 expression decision 全链路）。active 不等于必然
    发送——能量不足的候选也记录（观测「有念头但还不想说」）。"""

    if not candidate:
        return {"would_express": False, "state_id": "", "energy": 0.0,
                "why": "no_candidate"}
    energy = float(candidate.get("energy") or 0.0)
    enough = energy >= float(min_energy)
    return {"would_express": enough,
            "state_id": str(candidate.get("state_id") or ""),
            "energy": energy,
            "why": ("energy_below_threshold" if not enough
                    else "candidate_ready")}
