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
import re
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

# 反应 LLM 面（独立 system 提示词——结构化任务不入戏不带 VEDA 人格，
# drift canary 先例）：不编造、没有真实想法就如实 no。
REACTION_SYSTEM = (
    "你在帮自己整理对一条内容的真实反应。只依据给出的材料，"
    "不编造记忆、不夸大；没有真实的想法就如实回答 no。"
    "只输出要求的结构化块，不要多余的话。"
)

_REACTION_BLOCK_RE = re.compile(
    r"<entry_reaction>(.*?)</entry_reaction>", re.S)
_REACTION_FIELD_RE = re.compile(
    r"^(noticed_why|stance|doubt|share_worthy)\s*[:：]\s*(.*)$",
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


def build_reaction_prompt(*, title: str, summary: str, concern: str,
                          recall: str = "") -> str:
    """反应记录 prompt（纯函数）：条目+命中心事+真实 recall 钩子（可
    为空——空时显式声明「不要编造」），要求输出 <entry_reaction> 四
    字段结构化块。"""

    recall_text = str(recall or "").strip()
    if recall_text:
        recall_line = (f"此刻你真实想起的相关记忆（只可参考，不可夸"
                       f"大）：{recall_text}\n")
    else:
        recall_line = ("此刻没有真实想起的相关记忆——不要编造任何过"
                       "去的事。\n")
    return (
        f"你最近一直在想：{concern}\n"
        f"刚刷到一条相关的内容：《{title}》。\n"
        f"内容要点：{str(summary or '').strip() or '（无摘要）'}\n"
        f"{recall_line}"
        "请形成你对它的反应记录，输出如下结构化块：\n"
        "<entry_reaction>\n"
        "noticed_why: 为什么停下来看（它撞上了心事的哪一点）\n"
        "stance: 你对它的立场，一句\n"
        "doubt: 你对它的存疑，一句\n"
        "share_worthy: yes 或 no（值不值得跟朋友说起）\n"
        "</entry_reaction>\n"
    )


def parse_entry_reaction(text: str) -> dict | None:
    """解析反应块（fail-closed）：块缺失/三叙述字段任一空/share_
    worthy 非 yes|no → None（=无反应=本轮不开口，绝不静默采信）。
    宽容面：键值行半角/全角冒号皆可（真实模型混用先例）、块外噪声
    忽略。share_worthy 解析为 bool。"""

    if not text:
        return None
    m = _REACTION_BLOCK_RE.search(str(text))
    if m is None:
        return None
    fields = dict(_REACTION_FIELD_RE.findall(m.group(1)))
    noticed_why = (fields.get("noticed_why") or "").strip()
    stance = (fields.get("stance") or "").strip()
    doubt = (fields.get("doubt") or "").strip()
    share_worthy = (fields.get("share_worthy") or "").strip().casefold()
    if not noticed_why or not stance or not doubt:
        return None
    if share_worthy not in ("yes", "no"):
        return None
    return {
        "noticed_why": noticed_why,
        "stance": stance,
        "doubt": doubt,
        "share_worthy": share_worthy == "yes",
    }


class AffectStore:
    """情感状态库：reactions（反应记录）+ push_log（推送账本）。"""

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
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ── 反应记录（先遇见后分享） ─────────────────────────────────

    @staticmethod
    def _reaction_row(row) -> dict:
        reaction = dict(row)
        reaction["memory_hooks"] = json.loads(
            reaction.get("memory_hooks") or "[]")
        reaction["share_worthy"] = bool(reaction["share_worthy"])
        return reaction

    def save_reaction(self, *, mail_id: str, concern_ref: str = "",
                      noticed_why: str = "", stance: str = "",
                      doubt: str = "", memory_hooks=None,
                      share_worthy: bool = True,
                      now: float | None = None) -> dict:
        """落一条反应记录（mail_id 非空强制——溯源锚）；memory_hooks
        为注入的真实 recall 钩子列表（json 落盘，允许为空列表——宁可
        没有关联不许编造关联）。"""

        mail_id = str(mail_id or "").strip()
        if not mail_id:
            raise ValueError("save_reaction 需要 mail_id（溯源锚）")
        reaction_id = f"reaction_{uuid.uuid4().hex[:12]}"
        created_at = _iso(now)
        self._conn.execute(
            "INSERT INTO reactions (reaction_id, mail_id, concern_ref,"
            " noticed_why, stance, doubt, memory_hooks, share_worthy,"
            " created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (reaction_id, mail_id, str(concern_ref or ""),
             str(noticed_why or ""), str(stance or ""), str(doubt or ""),
             json.dumps([str(h) for h in (memory_hooks or [])],
                        ensure_ascii=False),
             1 if share_worthy else 0, created_at))
        self._conn.commit()
        return {
            "reaction_id": reaction_id, "mail_id": mail_id,
            "concern_ref": str(concern_ref or ""),
            "noticed_why": str(noticed_why or ""), "stance": str(stance or ""),
            "doubt": str(doubt or ""),
            "memory_hooks": [str(h) for h in (memory_hooks or [])],
            "share_worthy": bool(share_worthy), "created_at": created_at,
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
                    now: float | None = None) -> dict:
        """落一次 programmatic 推送（source∈{wake,exploration}，CHECK
        库级 fail-loud）；push_id 确定性无语义（uuid），审计锚=
        (source, pushed_at)。"""

        if source not in ("wake", "exploration"):
            raise ValueError(
                f"push source 非法（合法: wake, exploration）: {source!r}")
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
