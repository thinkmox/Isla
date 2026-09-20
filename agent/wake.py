"""wake 兴趣池内核（night14 wake14-kernel，纯 stdlib）。

参考实现 plugins/wake/pool.py + state.py 的池语义裁剪版
（裁剪边界见 PLAN-night14.md 第 0 节；常规设计 pydantic /
plugin_composition / yoyo 一律不进依赖树）。三段灵魂：

- **分数预筛**：admission_mass = initial_score × 36h 半衰期指数
  衰减（freshness）；低于地板 0.02 的条目贡献记零；池总质量
  pool_mass > 阈值 1.0 **且**有新增条目才尝试开口（measure_pool）——
  不是有新内容就说；
- **打分转换**：build_initial_score 把 0..1 兴趣概率映射到 legacy
  admission-mass 刻度（-log1p(-p) × 置信度；有发表时间置信 1.0，
  缺失 0.03，不合格 ×0.01）；
- **持久状态**：WakeState（sqlite 四表）——seen_content 已说过去
  重 + content_scores 打分持久化（semantic_interest 列预留，默认
  0）+ wake_state 单行（评估节拍/水位）+ attempt_state 单行
  （崩溃恢复；常规设计 wake_attempts 多行审计表挂账，Isla 简化为
  单行——偏离记 NOTES/proactive-assumptions.md）。

时钟经参数注入（内核函数收 datetime now；WakeState 方法收 epoch
float，落盘 ISO 串——与 eventmail/scheduler 同款离线测试手法）；
损坏库文件 fail-loud。
"""
from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

# 常量逐字参考 plugins/wake/pool.py（PLAN-night14 第 0.1 条：
# 常量逐字，语义不漂移）
WAKE_ADMISSION_FLOOR = 0.02
WAKE_POOL_THRESHOLD = 1.0
FRESHNESS_HALF_LIFE_HOURS = 36.0
MISSING_PUBLICATION_CONFIDENCE = 0.03
INELIGIBLE_CONFIDENCE_MULTIPLIER = 0.01
# 滞留下限与评估节拍（参考 plugin.py _CONTENT_MIN_RESIDENCE /
# _WAKE_MAINTENANCE_INTERVAL 的数值；常量归内核，插件消费）
CONTENT_MIN_RESIDENCE_HOURS = 24.0
EVALUATE_INTERVAL_MINUTES = 5

_SCHEMA_VERSION = 1

_SEEN_TABLE_SQL = "CREATE TABLE seen_content(item_identity TEXT PRIMARY KEY)"
_SCORE_TABLE_SQL = """
    CREATE TABLE content_scores(
        source_id TEXT NOT NULL,
        item_id TEXT NOT NULL,
        revision TEXT NOT NULL,
        initial_score REAL NOT NULL CHECK(initial_score >= 0 AND initial_score <= 7.0),
        semantic_interest REAL NOT NULL CHECK(semantic_interest >= 0 AND semantic_interest <= 0.999),
        scored_at TEXT NOT NULL,
        PRIMARY KEY(source_id, item_id, revision)
    )
"""
_WAKE_STATE_TABLE_SQL = """
    CREATE TABLE wake_state(
        singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
        last_evaluate_at TEXT,
        content_high_watermark INTEGER NOT NULL
    )
"""
_ATTEMPT_TABLE_SQL = """
    CREATE TABLE attempt_state(
        singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
        attempt_id TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('checking', 'finished')),
        outcome TEXT NOT NULL CHECK(outcome IN (
            'checking', 'no_due', 'pool_insufficient', 'shared',
            'model_skip', 'deferred', 'failed')),
        started_at TEXT NOT NULL,
        finished_at TEXT
    )
"""


@dataclass(frozen=True)
class PoolResult:
    """一次池测量的结论（字段参考 PoolResult）。"""

    should_wake: bool
    new_mass: float
    pool_mass: float
    threshold: float
    below_floor: int
    driver_item_id: str


def measure_pool(
    events: List[Dict[str, Any]],
    now: datetime,
    new_item_ids: Optional[Set[str]] = None,
) -> PoolResult:
    """对固定分数池做一次时间衰减 + 地板过滤后的测量。

    should_wake = 有新增条目 且 pool_mass > 阈值——"池攒够了且有新
    货才开口"，不是有新内容就说（PLAN-night14 第 0.1 条语义锚点）。
    """

    ranked = rank_events(events, now=now)
    new_identities = new_item_ids or set()
    contributions = []  # (item_id, identity, contribution)
    below_floor = 0
    for event in ranked:
        item_id = str(event.get("id") or "")
        identity = str(event.get("_wake_admission_identity") or item_id)
        features = event["_wake_rank_features"]
        mass = float(features["admission_mass"])
        contribution = mass if mass >= WAKE_ADMISSION_FLOOR else 0.0
        below_floor += contribution == 0.0
        contributions.append((item_id, identity, contribution))
    pool_mass = sum(value for _, _, value in contributions)
    new_mass = sum(
        value for _, identity, value in contributions
        if identity in new_identities
    )
    driver = (max(contributions, key=lambda item: item[2])[0]
              if contributions else "")
    return PoolResult(
        should_wake=bool(new_identities) and pool_mass > WAKE_POOL_THRESHOLD,
        new_mass=new_mass,
        pool_mass=pool_mass,
        threshold=WAKE_POOL_THRESHOLD,
        below_floor=below_floor,
        driver_item_id=driver,
    )


def rank_events(
    events: List[Dict[str, Any]], *, now: datetime
) -> List[Dict[str, Any]]:
    """衰减固定分数后按 admission_mass 排序；来源多样性只作用页序。

    admission_mass = initial(0..7 clamp) × exp(-ln2 × age_hours / 36h)；
    时间回退链 published_at → first_seen_at → now。排序后同 source
    第 n 条乘 0.5^n——只改 _wake_rank_score（页序），不动
    admission_mass 特征本身（池质量不被多样性稀释，参考）。
    """

    scored: List[Dict[str, Any]] = []
    for event in events:
        raw_initial = event.get("_wake_initial_score")
        if raw_initial is None:
            raw_interest = event.get("_wake_interest_score")
            if raw_interest is None:
                raw_interest = event.get("preprocess_score")
            initial = build_initial_score(
                _as_float(raw_interest),
                has_published_at=bool(event.get("published_at")),
                wake_eligible=event.get("wake_eligible") is not False,
            )
        else:
            initial = min(7.0, max(0.0, _as_float(raw_initial)))
        semantic = min(0.999, max(0.0, _as_float(
            event.get("_wake_semantic_interest"))))
        reference = _parse_time(
            event.get("published_at") or event.get("first_seen_at") or now,
            now,
        )
        age_hours = max(0.0, (now - reference).total_seconds() / 3600)
        freshness = math.exp(
            -math.log(2.0) * age_hours / FRESHNESS_HALF_LIFE_HOURS
        )
        copied = dict(event)
        admission_mass = initial * freshness
        copied["_wake_rank_score"] = admission_mass
        copied["_wake_rank_features"] = {
            "initial_score": initial,
            "semantic_interest": semantic,
            "freshness": freshness,
            "age_hours": age_hours,
            "admission_mass": admission_mass,
            "source_diversity": 1.0,
        }
        scored.append(copied)
    scored.sort(key=_rank_key, reverse=True)
    source_counts: Dict[str, int] = {}
    for event in scored:
        source = str(event.get("source_id") or event.get("source") or "unknown")
        position = source_counts.get(source, 0)
        multiplier = 0.5 ** position
        source_counts[source] = position + 1
        event["_wake_rank_score"] = float(event["_wake_rank_score"]) * multiplier
        event["_wake_rank_features"]["source_diversity"] = multiplier
    return sorted(scored, key=_rank_key, reverse=True)


def build_initial_score(
    interest: float, *, has_published_at: bool, wake_eligible: bool
) -> float:
    """把 0..1 兴趣概率映射到 legacy admission-mass 刻度。

    -log1p(-p) × 置信度：有发表时间置信 1.0；缺失发表时间
    × MISSING_PUBLICATION_CONFIDENCE（来源没说时间 = 低置信）；
    wake_eligible=False 再 × INELIGIBLE_CONFIDENCE_MULTIPLIER
    （不合格条目几乎不贡献质量，但保留可排序性）。
    """

    probability = min(0.999, max(0.0, interest))
    confidence = 1.0 if has_published_at else MISSING_PUBLICATION_CONFIDENCE
    if not wake_eligible:
        confidence *= INELIGIBLE_CONFIDENCE_MULTIPLIER
    return -math.log1p(-probability) * confidence


def _rank_key(event: Dict[str, Any]) -> tuple:
    return (
        float(event["_wake_rank_score"]),
        str(event.get("published_at") or event.get("first_seen_at") or ""),
    )


def _parse_time(value: object, fallback: datetime) -> datetime:
    text = str(value) if value is not None else ""
    if text.endswith("Z"):  # 3.9 fromisoformat 不认 Z 后缀
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return fallback
    if parsed.tzinfo is None:
        # naive 补 fallback 的 tzinfo（参考——两 naive 相减可算）
        return parsed.replace(tzinfo=fallback.tzinfo)
    if fallback.tzinfo is None:
        # aware 撞上 naive fallback 则剥 tzinfo——减法恒可算（防御扩展）
        return parsed.replace(tzinfo=None)
    return parsed
    if fallback.tzinfo is None:
        return parsed.replace(tzinfo=None)
    return parsed


def _as_float(value: object) -> float:
    if isinstance(value, (int, float, str)):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def _iso(now: float) -> str:
    return datetime.fromtimestamp(now).isoformat(timespec="seconds")


@dataclass(frozen=True)
class ContentScore:
    """一条一次性打分（参考 ContentScore；semantic_interest
    为挂账列，Isla 全写 0——PLAN-night14 第 0.7 条）。"""

    source_id: str
    item_id: str
    revision: str
    initial_score: float
    semantic_interest: float = 0.0
    scored_at: str = ""


class WakeState:
    """wake 持久状态（sqlite 四表，路径注入；schema 见模块头）。

    损坏库文件在首个 execute 即抛 sqlite3.DatabaseError——fail-loud
    不带病运行（eventmail 同款纪律）。seen/dedup、attempt 崩溃恢复
    （遗留 checking 置 failed）由本类承载，池决策留在内核纯函数。
    """

    def __init__(self, path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        self._initialize()

    def _initialize(self) -> None:
        version = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
        if version == 0:
            self._conn.execute(_SEEN_TABLE_SQL)
            self._conn.execute(_SCORE_TABLE_SQL)
            self._conn.execute(_WAKE_STATE_TABLE_SQL)
            self._conn.execute(_ATTEMPT_TABLE_SQL)
            self._conn.execute(
                "INSERT INTO wake_state(singleton, last_evaluate_at,"
                " content_high_watermark) VALUES (1, NULL, 0)")
            self._conn.execute(
                f"PRAGMA user_version = {_SCHEMA_VERSION}")
            self._conn.commit()
        elif version != _SCHEMA_VERSION:
            raise RuntimeError(
                f"Wake state schema version {version} 不兼容"
                f"（期望 {_SCHEMA_VERSION}；旧库须人工迁移）")
        self._validate_tables()
        if self._conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError("Wake state SQLite integrity_check 未通过")

    def _validate_tables(self) -> None:
        names = {
            str(r[0]) for r in self._conn.execute(
                "SELECT name FROM sqlite_master"
                " WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")
        }
        expected = {"seen_content", "content_scores", "wake_state",
                    "attempt_state"}
        if names != expected:
            raise RuntimeError(
                f"Wake state 表集合不匹配：{sorted(names)} != {sorted(expected)}")

    # ── seen 去重（wake 自带；只说不消费，digest 照旧 settle） ────

    def mark_seen(self, identity: str) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO seen_content(item_identity) VALUES (?)",
            (str(identity),))
        self._conn.commit()

    def is_seen(self, identity: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM seen_content WHERE item_identity = ?",
            (str(identity),)).fetchone()
        return row is not None

    # ── 打分持久化（content_scores；PK 三列，重打分幂等覆盖） ────

    def record_scores(self, scores: Sequence[ContentScore]) -> None:
        for s in scores:
            self._conn.execute(
                "INSERT OR REPLACE INTO content_scores(source_id, item_id,"
                " revision, initial_score, semantic_interest, scored_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (s.source_id, s.item_id, s.revision,
                 min(7.0, max(0.0, float(s.initial_score))),
                 min(0.999, max(0.0, float(s.semantic_interest))),
                 s.scored_at or _iso(datetime.now().timestamp())))
        self._conn.commit()

    # ── 评估节拍/水位（wake_state 单行） ─────────────────────────

    def note_evaluation(self, now: float,
                        content_high_watermark: Optional[int] = None) -> None:
        if content_high_watermark is None:
            self._conn.execute(
                "UPDATE wake_state SET last_evaluate_at = ?"
                " WHERE singleton = 1", (_iso(now),))
        else:
            self._conn.execute(
                "UPDATE wake_state SET last_evaluate_at = ?,"
                " content_high_watermark = ? WHERE singleton = 1",
                (_iso(now), int(content_high_watermark)))
        self._conn.commit()

    def evaluation(self) -> Dict[str, Any]:
        row = self._conn.execute(
            "SELECT last_evaluate_at, content_high_watermark"
            " FROM wake_state WHERE singleton = 1").fetchone()
        return {"last_evaluate_at": row["last_evaluate_at"],
                "content_high_watermark": int(row["content_high_watermark"])}

    # ── attempt 单行状态机（崩溃恢复：遗留 checking 置 failed） ──

    def begin_attempt(self, attempt_id: str, now: float) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO attempt_state(singleton, attempt_id,"
            " status, outcome, started_at, finished_at)"
            " VALUES (1, ?, 'checking', 'checking', ?, NULL)",
            (str(attempt_id), _iso(now)))
        self._conn.commit()

    def finish_attempt(self, outcome: str, now: float) -> None:
        cur = self._conn.execute(
            "UPDATE attempt_state SET status = 'finished', outcome = ?,"
            " finished_at = ? WHERE singleton = 1 AND status = 'checking'",
            (str(outcome), _iso(now)))
        self._conn.commit()
        if cur.rowcount == 0:
            raise RuntimeError(
                "finish_attempt 无进行中 attempt（begin/finish 不配对）")

    def close_interrupted(self, now: float) -> bool:
        """崩溃恢复：把遗留的 checking attempt 置 failed；无遗留返回
        False（幂等，tick 开始时无条件调用）。"""

        cur = self._conn.execute(
            "UPDATE attempt_state SET status = 'finished', outcome = 'failed',"
            " finished_at = ? WHERE singleton = 1 AND status = 'checking'",
            (_iso(now),))
        self._conn.commit()
        return cur.rowcount > 0

    def last_attempt(self) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT attempt_id, status, outcome, started_at, finished_at"
            " FROM attempt_state WHERE singleton = 1").fetchone()
        return dict(row) if row is not None else None

    def close(self) -> None:
        """连接收停（插件 terminate 调用；幂等）。"""
        self._conn.close()
