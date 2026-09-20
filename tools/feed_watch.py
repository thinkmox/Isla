"""内容源 feed watcher（night13 sched13-rsshub，纯 stdlib）。

读 automation/rsshub/sources.json（name/url/kind: rss|html/keyword
可选/enabled）→ 逐源拉取 → 解析条目（RSS2 item / Atom entry / HTML
锚点）→ 与 data/feed_watermark.db 水位比对 → 新条目经
agent/eventmail.submit_content 入箱（source=源名）→ 推进水位。
keyword 非空只保留标题/摘要命中条目。

失败退避：单源失败记 last_error 与 fail_count（source_state 表），
不抛不刷屏——连续失败同源只更新状态，其余源照常。batch_id 由新条
目 id 集合指纹派生：拉取后入箱前崩溃重跑 → 同批回执幂等去重。

systemd feed-watch.timer 每小时触发（见 systemd/feed-watch.service）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from agent.eventmail import EventMailStore  # noqa: E402

DEFAULT_SOURCES = REPO / "automation" / "rsshub" / "sources.json"
DEFAULT_WATERMARK = REPO / "data" / "feed_watermark.db"
DEFAULT_EVENTMAIL = REPO / "data" / "eventmail.db"


def _iso(now: float | None) -> str:
    if now is None:
        now = datetime.now().timestamp()
    return datetime.fromtimestamp(now).isoformat(timespec="seconds")


def fetch(url: str, timeout: float = 30.0) -> bytes:
    """拉取 URL（模块级函数：测试 monkeypatch 注入本地 fixture）。"""
    request = urllib.request.Request(
        url, headers={"User-Agent": "isla-feed-watch/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        return resp.read()


# ── 解析（RSS2 / Atom / 最小 HTML） ──────────────────────────────

def _text_of(element) -> str:
    return (element.text or "").strip() if element is not None else ""


def _entry_id(entry, link: str) -> str:
    for tag in ("id", "guid"):
        node = entry.find(f".//{{*}}{tag}")
        if node is not None and _text_of(node):
            return _text_of(node)
    return link


def parse_feed(data: bytes) -> list[dict]:
    """RSS2 item / Atom entry → [{id,title,link,summary}]（{*} 通配
    命名空间，两类源同一处理）。"""
    root = ET.fromstring(data)
    entries: list[dict] = []
    nodes = root.findall(".//{*}item") + root.findall(".//{*}entry")
    for entry in nodes:
        title = _text_of(entry.find("{*}title"))
        link = ""
        link_node = entry.find("{*}link")
        if link_node is not None:
            link = (link_node.get("href") or _text_of(link_node)).strip()
        if not link:
            guid = entry.find("{*}guid")
            if guid is not None:
                link = _text_of(guid)
        summary = ""
        for tag in ("summary", "description", "content"):
            node = entry.find(f"{{*}}{tag}")
            if node is not None and (node.text or "").strip():
                summary = " ".join((node.text or "").split())[:300]
                break
        if not title and not link:
            continue
        entries.append({
            "id": _entry_id(entry, link or title),
            "title": title or link,
            "link": link,
            "summary": summary,
        })
    return entries


class _AnchorCollector(HTMLParser):
    """最小 HTML 提取：<a href="...">文本</a> → 条目（html kind 用）。"""

    def __init__(self) -> None:
        super().__init__()
        self.entries: list[dict] = []
        self._href = None
        self._text: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href", "")
            if href.startswith(("http://", "https://")):
                self._href = href
                self._text = []

    def handle_data(self, data):
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._href is not None:
            title = " ".join("".join(self._text).split())
            if title:
                self.entries.append({
                    "id": self._href, "title": title,
                    "link": self._href, "summary": "",
                })
            self._href = None
            self._text = []


def parse_html(data: bytes) -> list[dict]:
    parser = _AnchorCollector()
    parser.feed(data.decode("utf-8", errors="replace"))
    return parser.entries


# ── 水位（sqlite：seen 条目 + source_state 错误退避状态） ─────────

class WatermarkStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS seen ("
            " source TEXT NOT NULL, entry_id TEXT NOT NULL,"
            " seen_at TEXT NOT NULL, PRIMARY KEY (source, entry_id))")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS source_state ("
            " source TEXT PRIMARY KEY, last_ok TEXT, last_error TEXT,"
            " fail_count INTEGER NOT NULL DEFAULT 0)")
        self._conn.commit()

    def seen(self, source: str, entry_id: str) -> bool:
        return self._conn.execute(
            "SELECT 1 FROM seen WHERE source = ? AND entry_id = ?",
            (source, entry_id)).fetchone() is not None

    def mark_seen(self, source: str, entry_id: str, now_iso: str) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO seen (source, entry_id, seen_at)"
            " VALUES (?, ?, ?)", (source, entry_id, now_iso))

    def mark_ok(self, source: str, now_iso: str) -> None:
        self._conn.execute(
            "INSERT INTO source_state (source, last_ok, fail_count)"
            " VALUES (?, ?, 0) ON CONFLICT(source) DO UPDATE SET"
            " last_ok = excluded.last_ok, last_error = NULL,"
            " fail_count = 0", (source, now_iso))
        self._conn.commit()

    def mark_error(self, source: str, error: str, now_iso: str) -> None:
        # 失败退避：只更新状态不外发——连续失败同源不刷屏
        self._conn.execute(
            "INSERT INTO source_state (source, last_error, fail_count)"
            " VALUES (?, ?, 1) ON CONFLICT(source) DO UPDATE SET"
            " last_error = excluded.last_error, fail_count = fail_count + 1",
            (source, error[:300]))
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


# ── 单源处理 ─────────────────────────────────────────────────────

def process_source(source: dict, em: EventMailStore, wm: WatermarkStore,
                   now: float | None = None, fetcher=fetch) -> dict:
    """拉取→解析→keyword 过滤→diff 水位→新条目入箱→推进水位。"""
    name = str(source.get("name") or "")
    url = str(source.get("url") or "")
    kind = str(source.get("kind") or "rss")
    keyword = str(source.get("keyword") or "").strip()
    now_iso = _iso(now)
    if not url:
        return {"source": name, "status": "skipped", "reason": "url 为空"}

    try:
        data = fetcher(url)
        entries = parse_html(data) if kind == "html" else parse_feed(data)
    except Exception as e:  # 网络/解析失败：记状态，下轮再试
        wm.mark_error(name, f"{type(e).__name__}: {e}", now_iso)
        return {"source": name, "status": "error",
                "error": f"{type(e).__name__}: {e}"[:200]}

    if keyword:
        entries = [e for e in entries
                   if keyword in e["title"] or keyword in e["summary"]]
    fresh = [e for e in entries if not wm.seen(name, e["id"])]

    result = {"source": name, "status": "ok", "fetched": len(entries),
              "new": len(fresh), "submitted": 0, "dedup": False}
    if fresh:
        # batch_id 由内容指纹派生：入箱后、水位推进前崩溃 → 重跑同批
        # 幂等回执（dedup），不产生重复信封
        fingerprint = hashlib.sha256(",".join(
            sorted(e["id"] for e in fresh)).encode("utf-8")).hexdigest()[:12]
        receipt = em.submit_content(
            name, f"{name}-{fingerprint}",
            [{"title": e["title"], "url": e["link"],
              "summary": e["summary"]} for e in fresh], now=now)
        result["submitted"] = receipt["count"]
        result["dedup"] = receipt.get("dedup", False)
    for entry in entries:  # 全量推进水位（含 keyword 未命中的条目）
        wm.mark_seen(name, entry["id"], now_iso)
    wm._conn.commit()
    wm.mark_ok(name, now_iso)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="内容源 feed watch：拉取→水位 diff→eventmail 入箱")
    parser.add_argument("--sources", default=str(DEFAULT_SOURCES),
                        help="sources.json 路径")
    parser.add_argument("--watermark", default=str(DEFAULT_WATERMARK),
                        help="水位 sqlite 路径")
    parser.add_argument("--eventmail", default=str(DEFAULT_EVENTMAIL),
                        help="eventmail sqlite 路径")
    parser.add_argument("--timeout", type=float, default=30.0,
                        help="单源拉取超时秒数")
    args = parser.parse_args(argv)

    sources = json.loads(Path(args.sources).read_text(encoding="utf-8"))
    em = EventMailStore(args.eventmail)
    wm = WatermarkStore(args.watermark)
    totals = {"sources": 0, "ok": 0, "error": 0, "submitted": 0}
    try:
        for source in sources:
            if not source.get("enabled", True):
                print(json.dumps({"source": source.get("name"),
                                  "status": "disabled"}, ensure_ascii=False))
                continue
            totals["sources"] += 1
            result = process_source(
                source, em, wm, fetcher=lambda u, _t=args.timeout: fetch(u, _t))
            if result["status"] == "ok":
                totals["ok"] += 1
                totals["submitted"] += result["submitted"]
            elif result["status"] == "error":
                totals["error"] += 1
            print(json.dumps(result, ensure_ascii=False))
    finally:
        wm.close()
        em.close()
    print(json.dumps({"totals": totals}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
