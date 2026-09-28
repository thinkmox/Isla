"""feeds 服务骨架（night27-feed-kernel；调度循环归 night27-zhihu-search）。

职责：读 feeds/config.json（缺省回退 example 值——真实 config.json
载 cookie/账号凭据，gitignore（根 config.json 规则命中子目录同名）+
零触碰零打印，同主 config.json 纪律）→ 按模式调适配器 → FeedStore
进料 → 结构化日志（每轮每源条数/失败/熔断状态，单行 JSON 落 journal，
坏了一眼可 grep）。

腐坏预期（PLAN-night27 第 0.1）：平台反爬持续演化，适配器抛异常是
常态路径——单源失败不拖全局，熔断状态在结果里如实暴露（本步为状
态字段；进入/解除语义归 step2 调度循环）。
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import feeds.zhihu
from feeds.store import FeedStore

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO / "feeds" / "config.json"
EXAMPLE_PATH = REPO / "feeds" / "config.example.json"

# 双文件均缺失时的内置兜底（与 example 值保持一致）
DEFAULT_CONFIG: dict = {
    "enabled": True,
    "user_agent": "isla-feeds/1.0",
    "hotlist": {"enabled": True, "limit": 10, "interval_hours": 12},
    "search": {"enabled": False, "interval_hours": 12,
               "max_queries_per_run": 2},
    "feed": {"enabled": False, "interval_hours": 4, "limit": 15},
    "fixed_queries": [],
    "quiet_hours": "23:00-08:00",
    "round_quota": 20,
    "history_path": "data/feeds-query-history.json",
    "circuit_hours": 24,
}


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
    """按模式调度适配器的服务骨架（本步：热榜一路；search/feed 模式
    归 step2/step3 接线）。"""

    def __init__(self, config: dict, store: FeedStore,
                 clock=time.time, logger_: logging.Logger | None = None) -> None:
        self._config = config
        self._store = store
        self._clock = clock
        self._log = logger_ or logger

    def run_once(self, modes: list[str] | None = None) -> list[dict]:
        """跑一轮：逐模式抓取→进料→结构化日志。单模式异常不拖全局
        （结果里 status=error 如实记录）。modes=None 跑全部已接线且
        启用的模式。"""
        want = modes if modes is not None else list(self._adapters())
        results: list[dict] = []
        for mode in want:
            adapter = self._adapters().get(mode)
            if adapter is None:
                continue
            result = self._run_mode(mode, adapter)
            self._log.info("feeds %s", json.dumps(result, ensure_ascii=False))
            results.append(result)
        return results

    def _adapters(self) -> dict:
        """已接线模式表（enabled 配置过滤）。"""
        adapters: dict = {}
        hotlist_cfg = dict(self._config.get("hotlist") or {})
        if hotlist_cfg.get("enabled", True) \
                and self._config.get("enabled", True):
            adapters["hotlist"] = self._run_hotlist
        return adapters

    def _run_mode(self, mode: str, adapter) -> dict:
        now = float(self._clock())
        try:
            entries = adapter(now=now)
        except Exception as e:  # 爬取面腐坏是常态路径：记失败不拖全局
            result = {"mode": mode, "status": "error",
                      "error": f"{type(e).__name__}: {e}"[:200],
                      "fetched": 0, "submitted": 0, "skipped": 0,
                      "circuit": False}
        else:
            receipts = self._store.submit(entries, now=now)
            result = {
                "mode": mode, "status": "ok", "fetched": len(entries),
                "submitted": sum(r.get("submitted", 0) for r in receipts),
                "skipped": sum(r.get("skipped", 0) for r in receipts),
                "dedup": any(r.get("dedup") for r in receipts),
                "circuit": False,
            }
        return result

    def _run_hotlist(self, now: float) -> list:
        limit = int((self._config.get("hotlist") or {}).get("limit",
                                                            10) or 10)
        return feeds.zhihu.hotlist_entries(now=now, limit=limit)
