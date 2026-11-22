"""feeds 服务（night27-feed-kernel 骨架；night27-zhihu-search 调度循环）。

职责：读 feeds/config.json（缺省回退 example 值——真实 config.json
载 cookie/账号凭据，gitignore（根 config.json 规则命中子目录同名）+
零触碰零打印，同主 config.json 纪律）→ 按模式调适配器 → FeedStore
进料 → 结构化日志（每轮每源条数/失败/熔断状态，单行 JSON 落 journal，
坏了一眼可 grep）。

调度循环（run_forever）：三模式各自间隔（默认热榜 12h/随机刷 4h/
搜索 12h，远低于人类活跃度——风控压力最小化的频率依据）+ 随机抖
动 ±20%（避免固定节拍指纹）+ 夜间静默窗（本地时段配置，缺失=不静
默；只约束抓取，wake 静音窗语义不受影响）+ 每轮总量配额 + 单源熔
断 + SIGTERM/SIGINT 优雅退出。

腐坏预期（PLAN-night27 第 0.1）：平台反爬持续演化，适配器抛异常是
常态路径——单源失败不拖全局；连续失败达阈值或风控信号 → 该源熔
断（journal 结构化告警），其余源照常，到期自恢复。
"""
from __future__ import annotations

import json
import logging
import random
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import feeds.zhihu  # noqa: E402
from agent.eventmail import EventMailStore  # noqa: E402
from feeds.store import FeedStore  # noqa: E402

logger = logging.getLogger(__name__)

CONFIG_PATH = REPO / "feeds" / "config.json"
EXAMPLE_PATH = REPO / "feeds" / "config.example.json"

# 双文件均缺失时的内置兜底（与 example 值保持一致）
DEFAULT_CONFIG: dict = {
    "enabled": True,
    "user_agent": "isla-feeds/1.0",
    "hotlist": {"enabled": True, "limit": 10, "interval_hours": 12},
    "search": {"enabled": False, "interval_hours": 12,
               "max_queries_per_run": 2,
               "zhihu": {"enabled": True}, "xhs": {"enabled": False}},
    "feed": {"enabled": False, "interval_hours": 4, "limit": 15},
    "fixed_queries": [],
    "quiet_hours": "23:00-08:00",
    "round_quota": 20,
    "history_path": "data/feeds-query-history.json",
    "circuit_hours": 24,
}

# ── 熔断语义 ─────────────────────────────────────────────────────
# 连续失败达阈值开闸；风控信号（验证码/登录失效/频控，适配器抛
# RiskControlSignal）立即开闸。停 circuit_hours（默认 24h）后到期
# 自恢复（再失败重新计数开闸）。状态进程内存：重启清零=重启后首轮
# 即试探（一次请求的风险面，可接受；跨重启熔断挂账）。
CONSECUTIVE_FAIL_THRESHOLD = 3


class RiskControlSignal(RuntimeError):
    """风控信号（验证码/登录失效/频控文案）——适配器检测到即抛，
    service 立即熔断该源且绝不重试硬闯（PLAN 第 0.3 纪律）。"""


class CircuitBreaker:
    """单源熔断：连续失败计数 + 风控立即开闸 + 到期自恢复。"""

    def __init__(self, hours: float = 24,
                 threshold: int = CONSECUTIVE_FAIL_THRESHOLD) -> None:
        self._hours = float(hours)
        self._threshold = max(1, int(threshold))
        self._fails: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}
        self._reasons: dict[str, str] = {}

    def is_open(self, mode: str, now: float) -> bool:
        opened_at = self._opened_at.get(mode)
        if opened_at is None:
            return False
        if now - opened_at >= self._hours * 3600:
            # 到期自恢复：清态重新计数（恢复后首跑即试探）
            self._opened_at.pop(mode, None)
            self._fails[mode] = 0
            return False
        return True

    def record_success(self, mode: str) -> None:
        self._fails[mode] = 0
        self._opened_at.pop(mode, None)

    def record_failure(self, mode: str, now: float, reason: str,
                       risk: bool = False) -> bool:
        """记录失败；返回是否因此开闸（连续失败达阈值或风控信号）。"""
        if risk:
            self._open(mode, now, reason)
            return True
        fails = self._fails.get(mode, 0) + 1
        self._fails[mode] = fails
        if fails >= self._threshold:
            self._open(mode, now, reason)
            return True
        return False

    def _open(self, mode: str, now: float, reason: str) -> None:
        self._opened_at[mode] = now
        self._reasons[mode] = reason

    def reason(self, mode: str) -> str:
        return self._reasons.get(mode, "")


_QUIET_RE = re.compile(r"^(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})$")


def _parse_quiet_hours(spec: str) -> Optional[Tuple[int, int]]:
    """"HH:MM-HH:MM" → (start_min, end_min)；空 = 不静默；非法
    fail-loud（配置错误不留到运行期静默吞，wake 同款语义）。"""
    text = (spec or "").strip()
    if not text:
        return None
    m = _QUIET_RE.match(text)
    if not m:
        raise ValueError(
            f"feeds quiet_hours 格式非法（须 \"HH:MM-HH:MM\"）: {spec!r}")
    h1, m1, h2, m2 = (int(g) for g in m.groups())
    if not (h1 <= 23 and h2 <= 23 and m1 <= 59 and m2 <= 59):
        raise ValueError(f"feeds quiet_hours 时刻越界: {spec!r}")
    return h1 * 60 + m1, h2 * 60 + m2


def load_config(path: str | Path | None = None,
                example_path: str | Path | None = None,
                repo_root: Path | None = None) -> tuple[dict, str]:
    """加载 feeds 配置：config.json（真实凭据面）优先，缺失回退
    example，再缺失回退内置 DEFAULT_CONFIG。

    返回 (config, loaded_from)——loaded_from ∈ {"config", "example",
    "default"}，供日志与测试断言回退路径。显式给 path 时 fail-loud
    （缺失即 FileNotFoundError，不留静默）。"""
    root = repo_root if repo_root is not None else REPO
    real = Path(path) if path is not None else root / "feeds" / "config.json"
    example = Path(example_path) if example_path is not None \
        else root / "feeds" / "config.example.json"
    if path is not None:
        return (json.loads(real.read_text(encoding="utf-8")), "config")
    if real.exists():
        return (json.loads(real.read_text(encoding="utf-8")), "config")
    if example.exists():
        return (json.loads(example.read_text(encoding="utf-8")), "example")
    return (dict(DEFAULT_CONFIG), "default")


class FeedsService:
    """按模式调度适配器的服务：run_once 单轮 + run_forever 常驻循环。"""

    def __init__(self, config: dict, store: FeedStore,
                 clock: Callable[[], float] | None = None,
                 logger_: logging.Logger | None = None,
                 rng: random.Random | None = None,
                 circuit: CircuitBreaker | None = None) -> None:
        self._config = config
        self._store = store
        self._clock = clock or time.time
        self._log = logger_ or logger
        self._rng = rng or random.Random()
        self._circuit = circuit or CircuitBreaker(
            hours=float(config.get("circuit_hours", 24) or 24))
        self._quiet = _parse_quiet_hours(str(config.get("quiet_hours")
                                             or ""))

    # ── 静默窗（只约束抓取；wake 静音窗语义无关） ────────────────

    def _in_quiet_window(self, now: float) -> bool:
        if self._quiet is None:
            return False
        start, end = self._quiet
        if start == end:
            return False  # 零长窗不静默
        local = datetime.fromtimestamp(now)
        tod = local.hour * 60 + local.minute
        if start < end:
            return start <= tod < end
        return tod >= start or tod < end  # 跨夜（如 23:00-08:00）

    # ── 单轮 ─────────────────────────────────────────────────────

    def run_once(self, modes: list[str] | None = None) -> list[dict]:
        """跑一轮：逐模式（熔断检查→抓取→配额→进料→结构化日志）。
        单模式异常不拖全局（结果 status=error 如实记录）。modes=None
        跑全部已接线且启用的模式。"""
        want = [m for m in (modes if modes is not None
                            else list(self._adapters()))
                if m in self._adapters()]
        results: list[dict] = []
        budget = self._round_quota()
        exhausted = False
        for index, mode in enumerate(want):
            if exhausted:
                # 配额耗尽：本轮剩余模式跳过（如实记录，不静默丢）
                results.append({"mode": mode, "status": "quota_exhausted",
                                "fetched": 0, "submitted": 0, "skipped": 0,
                                "circuit": False})
                continue
            adapter = self._adapters().get(mode)
            now = float(self._clock())
            if self._circuit.is_open(mode, now):
                result = {"mode": mode, "status": "circuit_open",
                          "reason": self._circuit.reason(mode),
                          "fetched": 0, "submitted": 0, "skipped": 0,
                          "circuit": True}
            else:
                result = self._run_mode(mode, adapter, budget)
                budget = max(0, budget - result.get("fetched", 0))
                exhausted = (budget <= 0
                             and result.get("status") == "ok")
            self._log.info("feeds %s",
                           json.dumps(result, ensure_ascii=False))
            results.append(result)
        return results

    def _run_mode(self, mode: str, adapter, budget: int) -> dict:
        now = float(self._clock())
        try:
            entries = adapter(now=now, budget=budget)
        except RiskControlSignal as e:  # 风控信号：立即熔断不硬闯
            opened = self._circuit.record_failure(
                mode, now, str(e)[:200], risk=True)
            return {"mode": mode, "status": "error",
                    "error": f"RiskControlSignal: {e}"[:200],
                    "fetched": 0, "submitted": 0, "skipped": 0,
                    "circuit": opened}
        except Exception as e:  # 爬取面腐坏：记失败，连续失败达阈值熔断
            opened = self._circuit.record_failure(
                mode, now, f"{type(e).__name__}: {e}"[:200])
            return {"mode": mode, "status": "error",
                    "error": f"{type(e).__name__}: {e}"[:200],
                    "fetched": 0, "submitted": 0, "skipped": 0,
                    "circuit": opened}
        entries = entries[:max(0, int(budget))]  # 每轮总量配额
        receipts = self._store.submit(entries, now=now)
        self._circuit.record_success(mode)
        return {
            "mode": mode, "status": "ok", "fetched": len(entries),
            "submitted": sum(r.get("submitted", 0) for r in receipts),
            "skipped": sum(r.get("skipped", 0) for r in receipts),
            "dedup": any(r.get("dedup") for r in receipts),
            "circuit": False,
        }

    # ── 适配器接线（search 归 step2 查询词源；feed 归 step3） ────

    def _adapters(self) -> dict:
        """已接线模式表（enabled 配置过滤）。四个内部适配器键对应三
        个访问模式（热榜/主动搜/随机刷——主动搜在知乎与小红书两平台
        各自独立熔断键，单源熔断语义更准）：hotlist（知乎热榜）/
        search（知乎搜索）/xhs_search（小红书搜索，查询词源同知乎）/
        feed（小红书随机刷）。"""
        adapters: dict = {}
        if not self._config.get("enabled", True):
            return adapters
        hotlist_cfg = dict(self._config.get("hotlist") or {})
        if hotlist_cfg.get("enabled", True):
            adapters["hotlist"] = self._run_hotlist
        search_cfg = dict(self._config.get("search") or {})
        if search_cfg.get("enabled", False):
            if dict(search_cfg.get("zhihu") or {}).get("enabled", True):
                adapters["search"] = self._run_search
            if dict(search_cfg.get("xhs") or {}).get("enabled", False):
                adapters["xhs_search"] = self._run_xhs_search
        feed_cfg = dict(self._config.get("feed") or {})
        if feed_cfg.get("enabled", False):
            adapters["feed"] = self._run_feed
        return adapters

    def _profile_dir(self, platform: str) -> Path:
        """平台持久化 profile 目录（cookie 跨重启复用；gitignore 面）。"""
        import feeds.xhs
        root = self._config.get("profile_root")
        return feeds.xhs.profile_dir(
            platform, root=root if root else None)

    def _run_hotlist(self, now: float, budget: int) -> list:
        limit = int((self._config.get("hotlist") or {}).get("limit",
                                                            10) or 10)
        return feeds.zhihu.hotlist_entries(now=now, limit=limit)

    def _run_search(self, now: float, budget: int) -> list:
        """知乎搜索一路：查询词生成（兴趣节+固定词，去近期已搜）→
        逐词搜索 → 合并条目（各自携带 query 字段）。词表空 → 本轮
        跳过（fetched=0 非失败，不触发熔断计数）。"""
        return self._search_round(feeds.zhihu.search_entries, now,
                                  zhihu_platform=True)

    def _run_xhs_search(self, now: float, budget: int) -> list:
        """小红书搜索一路：查询词源同知乎 feeds/queries.py。"""
        import feeds.xhs
        profile = self._profile_dir("xhs")
        return self._search_round(
            lambda query, now: feeds.xhs.search_entries(query, profile),
            now, zhihu_platform=False)

    def _search_round(self, search_fn, now: float,
                      zhihu_platform: bool) -> list:
        """查询词生成 + 逐词搜索共用骨架（两平台同词源同去重账本）。"""
        from feeds.queries import QueryHistory, queries_for_search
        search_cfg = dict(self._config.get("search") or {})
        max_queries = int(search_cfg.get("max_queries_per_run", 2) or 2)
        history_path = self._config.get("history_path") \
            or DEFAULT_CONFIG["history_path"]
        history = QueryHistory(REPO / history_path
                               if not Path(history_path).is_absolute()
                               else Path(history_path))
        queries = queries_for_search(
            list(self._config.get("fixed_queries") or []), history,
            self._rng, max_count=max_queries)
        entries: list[dict] = []
        for query in queries:
            if zhihu_platform:
                entries.extend(search_fn(query, now=now))
            else:
                entries.extend(search_fn(query, now))
        return entries

    def _run_feed(self, now: float, budget: int) -> list:
        """小红书随机刷一路：探索 feed 取卡 + 前几条详情+高赞评论
        enrich（limit 承载 10~20 条语义；风控信号经 RiskControlSignal
        立即熔断该源）。"""
        import feeds.xhs
        feed_cfg = dict(self._config.get("feed") or {})
        limit = min(20, max(10, int(feed_cfg.get("limit", 15) or 15)))
        # 10~20 条语义在 service 面夹紧（配置越界只靠向区间端点）
        return feeds.xhs.browse_feed(self._profile_dir("xhs"), limit=limit)

    # ── 按意图搜索入口（night28-exploration-plugin）──────────────

    def execute_intent_search(self, query: str, limit: int = 5, *, autonomy_store=None) -> dict:
        """按已批准意图执行搜索：查询词由探索代理经 LLM 从意图生成
        （intent_id/query/reason 萺探索面），本入口只执行——zhihu+xhs
        按 enabled 配置，熔断语义复用（search/xhs_search 同键，与定时
        抓取共账）。结果只返回给探索面落 exploration_evidence，**不进
        eventmail 候选池**（兼容模式定时抓取的供池语义零改）。

        返回 {"ok": bool, "entries": [...], "errors": [...]}——单平台
        失败不拖另一平台（run_once 单源失败语义）；ok=是否拿到条目
        （探索面空手而归也走复盘证据不足路径，不算异常）。"""
        text = " ".join(str(query or "").split())
        if not text:
            return {"ok": False, "entries": [], "errors": ["空查询词"]}
        limit = max(1, int(limit))
        now = float(self._clock())
        entries: list = []
        errors: list = []

        def _run(mode: str, fn) -> None:
            if self._circuit.is_open(mode, now):
                errors.append(
                    f"{mode}: circuit_open {self._circuit.reason(mode)}")
                return
            if autonomy_store is not None:
                from datetime import datetime, timezone
                if not autonomy_store.reserve_lookup(datetime.fromtimestamp(now, timezone.utc)):
                    errors.append(f"{mode}: autonomy_daily_search_budget")
                    return
            try:
                got = list(fn())[:limit]
                self._circuit.record_success(mode)
                entries.extend(got)
            except RiskControlSignal as e:  # 风控：立即熔断不硬闯
                self._circuit.record_failure(mode, now, str(e)[:200],
                                             risk=True)
                errors.append(f"{mode}: RiskControlSignal: {e}"[:200])
            except Exception as e:  # 爬取面腐坏：连续失败达阈值熔断
                self._circuit.record_failure(
                    mode, now, f"{type(e).__name__}: {e}"[:200])
                errors.append(f"{mode}: {type(e).__name__}: {e}"[:200])

        search_cfg = dict(self._config.get("search") or {})
        enabled_any = False
        if self._config.get("enabled", True) and search_cfg.get(
                "enabled", False):
            if dict(search_cfg.get("zhihu") or {}).get("enabled", True):
                enabled_any = True
                _run("search", lambda: feeds.zhihu.search_entries(
                    text, now=now, **({"limit": 2} if autonomy_store is not None else {})))
            if dict(search_cfg.get("xhs") or {}).get("enabled", False):
                enabled_any = True

                def _xhs():
                    import feeds.xhs
                    return feeds.xhs.search_entries(
                        text, self._profile_dir("xhs"),
                        **({"limit": 2} if autonomy_store is not None else {}))

                _run("xhs_search", _xhs)
        if not enabled_any:
            return {"ok": False, "entries": [],
                    "errors": ["search 未启用（feeds 配置）"]}
        if autonomy_store is not None:
            from datetime import datetime, timezone
            for entry in entries:
                from feeds.normalize import experience_body
                material = str(entry.get("url") or entry.get("id") or "")
                if material:
                    autonomy_store.record(
                        source="lookup", trace=f"lookup:{text}:{material}",
                        material=material, body=experience_body(entry),
                        happened=datetime.fromtimestamp(now, timezone.utc),eligible=False)
        return {"ok": bool(entries), "entries": entries, "errors": errors}

    # ── 常驻调度循环 ─────────────────────────────────────────────

    def _round_quota(self) -> int:
        """每轮总量配额；0/负 = 不限（wake_daily_cap 零值先例）。"""
        quota = int(self._config.get("round_quota", 20) or 0)
        return quota if quota > 0 else 10 ** 9

    def _interval_seconds(self, mode: str) -> float:
        key = "search" if mode == "xhs_search" else mode  # 随主动搜节奏
        cfg = dict(self._config.get(key) or {}) \
            or dict(DEFAULT_CONFIG.get(key) or {})
        hours = float(cfg.get("interval_hours") or 12)
        base = hours * 3600
        jitter = self._rng.uniform(-0.2, 0.2)  # ±20% 抖动防固定节拍
        return base * (1.0 + jitter)

    def run_forever(self, stop_event: threading.Event,
                    tick_s: float = 30.0) -> None:
        """常驻循环：静默窗/熔断/到期检查 → 到期模式跑一轮 → 分片睡
        眠（stop_event 即醒）。SIGTERM/SIGINT 置 stop_event 优雅退出
        （__main__ 入口接线）。"""
        self._log.info("feeds 调度循环启动（modes=%s quiet=%s quota=%d）",
                       sorted(self._adapters()), bool(self._quiet),
                       self._round_quota())
        next_due: dict[str, float] = {}
        while not stop_event.is_set():
            now = float(self._clock())
            if self._in_quiet_window(now):
                self._log.info("feeds 静默窗内，跳过本轮调度")
                stop_event.wait(tick_s)
                continue
            for mode, adapter in self._adapters().items():
                if stop_event.is_set():
                    break
                if self._circuit.is_open(mode, now):
                    continue  # 熔断中：结构化状态由 run_once 记录面输出
                if now < next_due.get(mode, now):
                    continue  # 未到期（首轮 next_due 缺省=立即可跑）
                for result in self.run_once(modes=[mode]):
                    pass  # run_once 已结构化落日志
                next_due[mode] = float(self._clock()) \
                    + self._interval_seconds(mode)
            stop_event.wait(tick_s)
        self._log.info("feeds 调度循环退出（优雅）")


def main(argv: list[str] | None = None) -> int:
    """服务入口（systemd 常驻）：SIGTERM/SIGINT → stop_event 优雅退
    出；日志直落 journal（stdout/stderr）。"""
    import signal

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    config, loaded_from = load_config()
    logger.info("feeds 配置加载自 %s", loaded_from)
    service = FeedsService(config, FeedStore(EventMailStore(),revisions_enabled=bool(config.get('material_revisions_enabled',False))))
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    service.run_forever(stop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
