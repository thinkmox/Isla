"""简化 compaction 内核：水位估算 + 摘要 + checkpoint 落盘。

参照 isla-core@baseline 的 plugins/compaction/engine.py 移植
（照搬常量 SOFT_LIMIT_RATIO=0.74、KEEP_RECENT_TOKENS=20_000、
SUMMARY_MAX_TOKENS=8192 与 checkpoint 载荷字段 generation/summary/
source_from_seq/threshold_tokens）。

偏离原实现之处（详见 NOTES/long-context-assumptions.md，E3 收尾落盘）：
- estimate_tokens 为字符启发式，原实现委托 provider 精确估算与 usage 回填；
- checkpoint 只保留每渠道最新一代，原实现为 generation 链 + receipts 逐代确认。
"""
from __future__ import annotations

import json
import sqlite3
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Callable

# 以下三个常量参考 plugins/compaction/engine.py
SOFT_LIMIT_RATIO = 0.74
KEEP_RECENT_TOKENS = 20_000
SUMMARY_MAX_TOKENS = 8192

# 摘要固定标题（对话版四节）。常规设计为任务版九节（SUMMARY_HEADINGS），
# 照搬其摘要纪律：只记录已出现的事实、不补充猜测、保留数值/名称/承诺、
# 省略寒暄。标题不得增删。
SUMMARY_HEADINGS = (
    "## 用户画像",
    "## 关键事实",
    "## 进行中的话题",
    "## 待办与未决",
)

_SUMMARY_PROMPT = """压缩长对话历史为上下文摘要。

摘要将替代被压缩的旧对话历史。只记录输入中已经出现的事实，不补充猜测；保留数值、名称、承诺，省略寒暄。
保留事件的时间信息（绝对日期或 [今天]/[距上条消息] 标记原样保留）。
- 严格区分用户本人事实与用户对助手的角色/语气设定（例如用户要求助手扮演某身份，属于交互设定，不得写入用户画像作为用户本人属性）。

必须严格使用以下标题，不得增加或删减：
## 用户画像
## 关键事实
## 进行中的话题
## 待办与未决

只输出摘要正文。"""


@dataclass
class CompactionConfig:
    """compaction 水位参数（字段与默认值参考）。"""

    context_window_tokens: int = 32768
    soft_limit_ratio: float = SOFT_LIMIT_RATIO
    keep_recent_tokens: int = KEEP_RECENT_TOKENS
    summary_max_tokens: int = SUMMARY_MAX_TOKENS
    min_saving_tokens: int = 0
    reject_truncated: bool = True
    backoff_seconds: tuple[int, ...] = (120, 300, 900)


@dataclass
class CompactionCheckpoint:
    """一次压缩的落盘凭证（字段对应原 checkpoint 载荷的核心五元组）。

    session_key（PLAN-proactive-complete-remediation §3.2）：checkpoint
    绑定目标会话（channel:chat_id）；旧渠道级行（session_key 为 NULL/
    空串）不应用到任何具体会话——channel 级旧摘要不复制给新会话。
    covered_seqs（§3.3）：历代摘要**实际包含**的事件 seq 精确集合
    （随代际继承累积）——「seq ≤ cutoff」不能区分「已摘要覆盖」与
    「压缩时 pending、之后才 delivered 的空洞」，精确集合可以。

    covered_expression_ids / coverage_version（PLAN-proactive-identity
    -receipt-closure 设计二）：主动分享的覆盖身份以稳定表达 ID 精确集
    合记录（covered_seqs 保留用于普通事件恢复与兼容，不再作为分享回
    执准入依据）。coverage_version：覆盖集合 schema 版本——1 = 含表
    达身份精确集合；0 = 旧代行（只有 seq 集合，身份歧义：同号当前事
    件不得直接当作已覆盖内容，读端按事件创建时刻与 checkpoint 生成时
    刻的先后作保守判定）。
    """

    channel: str
    generation: int = 0
    summary: str = ""
    source_from_seq: int = 0
    created_at: str = ""
    threshold_tokens: int = 0
    session_key: str = ""
    covered_seqs: tuple = ()
    covered_expression_ids: tuple = ()
    coverage_version: int = 0


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF      # CJK 统一表意文字
        or 0x3400 <= code <= 0x4DBF   # CJK 扩展 A
        or 0x3040 <= code <= 0x30FF   # 平假名/片假名
        or 0xAC00 <= code <= 0xD7AF   # 谚文
    )


def estimate_tokens(text: str) -> int:
    """字符启发式：CJK 字符计 1 token/字，其余计 1 token/4 字符。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if _is_cjk(ch))
    other = len(text) - cjk
    return cjk + (other + 3) // 4


def estimate_messages_tokens(messages: list[dict]) -> int:
    """对 messages 的 role+content 逐条估算求和。"""
    total = 0
    for message in messages:
        total += estimate_tokens(str(message.get("role", "")))
        total += estimate_tokens(str(message.get("content") or ""))
    return total


def should_compact(messages: list[dict], config: CompactionConfig, *,
                   estimate: Callable[[list[dict]], int] = estimate_messages_tokens) -> bool:
    """估算水位 >= soft_limit_ratio × context_window_tokens 时触发。"""
    threshold = config.soft_limit_ratio * config.context_window_tokens
    return estimate(messages) >= threshold


_SCHEMA = """
CREATE TABLE IF NOT EXISTS checkpoints (
    channel TEXT,
    generation INTEGER,
    summary TEXT,
    source_from_seq INTEGER,
    created_at TEXT,
    threshold_tokens INTEGER,
    session_key TEXT,
    covered_seqs TEXT,
    UNIQUE(channel, generation)
)
"""

# 幂等加列（旧库零破坏）
_MIGRATION_COLUMNS = (
    ("session_key", "TEXT"),
    ("covered_seqs", "TEXT"),
    ("covered_expression_ids", "TEXT"),
    ("coverage_version", "INTEGER"),
)


class CompactionStore:
    """checkpoint 落盘（sqlite3）。

    默认 data/compaction.db，路径可注入（.db 已被 gitignore，测试一律 tmp 注入）。
    只保留每渠道的最新一代即可恢复；generation 仍单调自增以保留代次语义。
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else Path("./data/compaction.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute(_SCHEMA)
        cols = {r[1] for r in self._conn.execute(
            "PRAGMA table_info(checkpoints)").fetchall()}
        for name, decl in _MIGRATION_COLUMNS:
            if name not in cols:
                self._conn.execute(
                    f"ALTER TABLE checkpoints ADD COLUMN {name} {decl}")
        self._conn.commit()

    def save(self, checkpoint: CompactionCheckpoint) -> CompactionCheckpoint:
        """写入一代 checkpoint；generation 自增（该渠道当前最大 + 1，
        含旧渠道级行——代次在渠道内全局单调，避开旧 UNIQUE(channel,
        generation) 与旧行的编号冲突，无需重建表）。

        覆盖集合（seq + 表达身份）与 checkpoint 同一条 INSERT 落盘
        （§3.3 / 设计二：覆盖信息与 checkpoint 原子持久，不存在「摘
        要已换出历史而覆盖集合未落」的窗口）。返回补齐 generation /
        created_at 后的 checkpoint。
        """
        row = self._conn.execute(
            "SELECT COALESCE(MAX(generation), 0) FROM checkpoints WHERE channel = ?",
            (checkpoint.channel,),
        ).fetchone()
        generation = int(row[0]) + 1
        created_at = checkpoint.created_at or datetime.now().isoformat(
            timespec="milliseconds"
        )
        self._conn.execute(
            "INSERT INTO checkpoints (channel, generation, summary, source_from_seq,"
            " created_at, threshold_tokens, session_key, covered_seqs,"
            " covered_expression_ids, coverage_version)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                checkpoint.channel,
                generation,
                checkpoint.summary,
                checkpoint.source_from_seq,
                created_at,
                checkpoint.threshold_tokens,
                str(checkpoint.session_key or ""),
                json.dumps(sorted(int(s) for s in checkpoint.covered_seqs)),
                json.dumps(sorted(str(e) for e in
                                  checkpoint.covered_expression_ids)),
                int(checkpoint.coverage_version),
            ),
        )
        self._conn.commit()
        return replace(checkpoint, generation=generation, created_at=created_at)

    def latest(self, channel: str,
               session_key: str | None = None
               ) -> CompactionCheckpoint | None:
        """返回该渠道最新一代 checkpoint；无则 None。

        session_key 非 None 时精确匹配目标会话（旧行 session_key 为
        NULL/空串——渠道级旧摘要不应用到任何具体会话，恢复读端不得
        把它复制给新会话）；None 保持渠道级语义（/undo 等管理面兼容）。
        """
        query = ("SELECT channel, generation, summary, source_from_seq,"
                 " created_at, threshold_tokens, session_key, covered_seqs,"
                 " covered_expression_ids, coverage_version"
                 " FROM checkpoints WHERE channel = ?")
        params: list[object] = [channel]
        if session_key is not None:
            query += " AND session_key = ?"
            params.append(str(session_key or ""))
        query += " ORDER BY generation DESC LIMIT 1"
        row = self._conn.execute(query, params).fetchone()
        if row is None:
            return None

        def _json_ids(raw) -> tuple:
            try:
                return tuple(str(e) for e in json.loads(raw or "[]"))
            except (TypeError, ValueError):
                return ()

        try:
            covered = tuple(
                int(s) for s in json.loads(row[7] or "[]"))
        except (TypeError, ValueError):
            covered = ()
        try:
            version = int(row[9] or 0)
        except (TypeError, ValueError):
            version = 0
        return CompactionCheckpoint(
            channel=row[0],
            generation=row[1],
            summary=row[2],
            source_from_seq=row[3],
            created_at=row[4],
            threshold_tokens=row[5],
            session_key=str(row[6] or ""),
            covered_seqs=covered,
            covered_expression_ids=_json_ids(row[8]),
            coverage_version=version,
        )

    def close(self) -> None:
        self._conn.close()


def serialize_messages(messages: list[dict]) -> str:
    """旧 messages → 文本（role: content 逐行）。"""
    return "\n".join(
        f"{m.get('role', '')}: {m.get('content') or ''}" for m in messages
    )


def build_summary_prompt(messages: list[dict]) -> str:
    """摘要请求全文：固定标题纪律 + 序列化后的旧对话。"""
    return (
        _SUMMARY_PROMPT
        + "\n\n[待压缩的对话历史]\n"
        + serialize_messages(messages)
    )


def summarize_messages(summarize: Callable[[str], str], messages: list[dict]) -> str:
    """把旧 messages 序列化为文本，经注入的 summarize(prompt_text) 取得摘要。

    summarize 由 loop 用 provider 实现（离线测试注入 Fake）。返回摘要文本。
    """
    return summarize(build_summary_prompt(messages))


class CompactionManager:
    """压缩触发器：水位估算 → 摘要旧前缀 → 替换 history → checkpoint 落盘。

    summarize 为 async 可调对象（prompt_text → 摘要文本），由 loop 用
    provider 实现；离线测试注入 Fake。
    """

    def __init__(self, store: CompactionStore, config: CompactionConfig | None = None,
                 *, clock: Callable[[], float] = time.monotonic) -> None:
        self.store = store
        self.config = config if config is not None else CompactionConfig()
        self._clock = clock
        self._failures: dict[tuple[str, str], OrderedDict[bytes, tuple[int, float]]] = {}
        self._in_flight: set[tuple[tuple[str, str], bytes]] = set()

    def on_evict(self, session_key: str) -> None:
        for scope in list(self._failures):
            if scope[1] == session_key:
                self._failures.pop(scope)

    def latest(self, channel: str,
               session_key: str | None = None) -> CompactionCheckpoint | None:
        """该渠道最新 checkpoint（恢复语义见 CompactionStore.latest；
        session_key 非 None 时按目标会话精确匹配——渠道级旧摘要不复制
        给具体会话）。"""
        return self.store.latest(channel, session_key=session_key)

    @staticmethod
    def summary_prefix_message(summary: str) -> dict:
        """摘要前置消息（该消息不落事件存储，仅存在于内存 history）。"""
        return {"role": "user", "content": "[对话摘要]\n" + summary}

    def _keep_count(self, history: list[dict],
                    estimate: Callable[[list[dict]], int] = estimate_messages_tokens) -> int:
        """从尾向前累计估算 token，得出保留在 keep_recent_tokens 预算内的条数。"""
        kept_tokens = 0
        keep_count = 0
        for message in reversed(history):
            kept_tokens += estimate([message])
            keep_count += 1
            if kept_tokens >= self.config.keep_recent_tokens:
                break
        # tool 配对保护（2026-09-29 400 热修）：切点不得落在 role=tool
        # 消息上——否则保留尾部以孤儿 tool 开头（其 assistant
        # tool_calls 已被摘要），provider 直接 400（「tool must follow
        # tool_calls」）。切点向更旧方向回退到该组 tool 所属的
        # assistant(tool_calls)，随保留尾部一并带上（代价：本次压缩
        # 少摘一段；正确性优先）。
        first_kept = len(history) - keep_count
        while first_kept > 0 and history[first_kept].get("role") == "tool":
            first_kept -= 1
        return len(history) - first_kept

    async def compact_if_needed(
        self,
        channel: str,
        history: list[dict],
        summarize: Callable[[str], "object"],
        source_from_seq: int = 0,
        seqs: "list[int | None] | None" = None,
        session_key: str = "",
        share_identity_of: "Callable[[str, int], str | None] | None" = None,
        *,
        projected_history: list[dict] | None = None,
        estimate: Callable[[list[dict]], int] = estimate_messages_tokens,
        active_start: int | None = None,
    ) -> list[dict]:
        """水位超限时压缩 history 并落盘 checkpoint；未触发则原样返回。

        source_from_seq：被摘要部分对应的会话事件 seq 上界。loop 可传入与
        history 平行的 seqs 列表（None=非事件条目，如摘要前置消息/工具消息），
        据此取被摘要前缀中最后一条事件的精确 seq；否则使用传入的整数值。

        session_key（§3.2）：目标会话键，随 checkpoint 落盘——摘要与
        覆盖集合都绑定会话，不与同渠道其他目标共享。

        share_identity_of（设计二）：(channel, seq) → 分享表达 ID 的可
        信映射（受控内部读端，来自事件库）——被摘要前缀中 share 事件
        的表达身份进入 covered_expression_ids 精确集合。None 时该代
        coverage_version=0（仅 seq 集合，身份歧义按旧代语义保守处理）。

        竞争守卫（§3.3 / PLAN step4）：摘要经 await summarize 调用
        provider，期间回执（_on_share_receipt）可能向 history 注入分
        享。实现取调用前快照，摘要返回后校验 history/seqs 未变（长度
        +对象同一性），已变则本回合放弃压缩（不落盘、不切片、覆盖集
        合不推进，下回合以新状态重试）——绝不按调用前的 n 对调用后变
        化的列表盲目切片。
        """
        effective = history if projected_history is None else projected_history
        if not should_compact(effective, self.config, estimate=estimate):
            return history
        n = len(history) - self._keep_count(effective, estimate)
        if active_start is not None:
            n = min(n, active_start)
        if n <= 0:
            return history

        prev = self.store.latest(channel, session_key=session_key or "")
        bounds = [int(s) for s in (seqs or [])[:n] if s is not None]
        if prev is not None and not any(seq > prev.source_from_seq for seq in bounds):
            return history
        max_bound_seq = max(bounds, default=source_from_seq)
        source_from_seq = max(prev.source_from_seq if prev else 0, max_bound_seq)

        to_summarize = []
        for message in history[:n]:
            content = message.get("content")
            if projected_history is not None and isinstance(content, list):
                text = "\n".join(
                    str(part.get("text") or "") for part in content
                    if isinstance(part, dict) and part.get("type") == "text")
                message = dict(message, content=text)
            to_summarize.append(message)
        prompt = build_summary_prompt(to_summarize)
        digest = sha256()
        digest.update(prompt.encode("utf-8", errors="surrogatepass"))
        digest.update(repr((seqs or [])[:n]).encode("ascii"))
        fingerprint = digest.digest()
        scope = (channel, session_key or "")
        pending = (scope, fingerprint)
        failures = self._failures.get(scope)
        attempts, ready_at = failures.get(fingerprint, (0, 0.0)) if failures else (0, 0.0)
        if pending in self._in_flight or (attempts and self._clock() < ready_at):
            return history
        if (self.config.min_saving_tokens > 0
                and estimate(effective[:n]) < self.config.min_saving_tokens):
            return history

        snapshot = list(history)
        snapshot_seqs = list(seqs) if seqs is not None else None
        self._in_flight.add(pending)

        def back_off() -> None:
            schedule = self.config.backoff_seconds
            if schedule:
                failures = self._failures.setdefault(scope, OrderedDict())
                delay = schedule[min(attempts, len(schedule) - 1)]
                failures[fingerprint] = (attempts + 1, self._clock() + delay)
                failures.move_to_end(fingerprint)
                if len(failures) > 32:
                    failures.popitem(last=False)

        try:
            summary = str(await summarize(prompt) or "").strip()
        except Exception:
            back_off()
            raise
        finally:
            self._in_flight.discard(pending)
        if not summary:
            back_off()
            return history
        if (len(history) != len(snapshot)
                or seqs != snapshot_seqs
                or any(a is not b for a, b in zip(history, snapshot))
                or self.store.latest(channel, session_key=session_key or "") != prev):
            # 摘要期间历史被并发修改（回执注入等）：本回合放弃压缩，
            # 原样返回完整历史（下回合重试）——摘要输入、覆盖集合与
            # 实际移除前缀的一致性优先于压缩及时性
            return history
        # 覆盖集合 = 历代已摘要（继承）∪ 本代实际进入摘要前缀的事件。
        # seq 集合（精确成员，非 cutoff 边界——压缩时不在史中的
        # pending 分享不在此列，之后 delivered 仍可由对账补入）；
        # share 表达身份走精确集合（covered_expression_ids，设计二：
        # seq 集合不再作为分享回执准入的唯一依据）。
        prefix = self.summary_prefix_message(summary)
        saving = estimate(effective[:n]) - estimate([prefix])
        if saving <= 0 or saving < self.config.min_saving_tokens:
            back_off()
            return history
        covered = set(prev.covered_seqs) if prev is not None else set()
        covered_exprs = (set(prev.covered_expression_ids)
                         if prev is not None else set())
        covered.update(bounds)
        if share_identity_of is not None:
            for seq in bounds:
                try:
                    expr = share_identity_of(channel, seq)
                except Exception:
                    expr = None
                if expr:
                    covered_exprs.add(str(expr))
        checkpoint = CompactionCheckpoint(
            channel=channel,
            summary=summary,
            source_from_seq=source_from_seq,
            threshold_tokens=int(
                self.config.soft_limit_ratio * self.config.context_window_tokens
            ),
            session_key=str(session_key or ""),
            covered_seqs=tuple(sorted(covered)),
            covered_expression_ids=tuple(sorted(covered_exprs)),
            coverage_version=1 if share_identity_of is not None else (
                prev.coverage_version if prev is not None else 0),
        )
        try:
            self.store.save(checkpoint)
        except Exception:
            back_off()
            raise
        if failures is not None:
            failures.pop(fingerprint, None)
        return [prefix] + history[n:]
