"""night13 sched13-rsshub：feed watcher + 部署资产。

全离线：本地 XML/HTML fixture + monkeypatch fetch（不真连 RSSHub）、
tmp sqlite（水位 + eventmail）。覆盖：Atom/RSS/HTML 解析、水位 diff
与推进、keyword 过滤、Content 入箱、重复拉取零新增、崩溃重跑同批
幂等（指纹 batch）、部署资产存在 + bash -n。
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from agent.eventmail import EventMailStore
from tools import feed_watch
from tools.feed_watch import WatermarkStore, parse_feed, process_source

BASE = 1_700_000_000.0
REPO = Path(__file__).resolve().parents[1]

ATOM = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>ruanyifeng blog</title>
  <entry>
    <id>tag:blog,2026:38</id>
    <title>科技爱好者周刊：第 38 期</title>
    <link href="https://www.ruanyifeng.com/blog/2026/09/weekly-38.html"/>
    <summary>本周话题：工具改变习惯</summary>
  </entry>
  <entry>
    <id>tag:blog,2026:37</id>
    <title>科技爱好者周刊：第 37 期</title>
    <link href="https://www.ruanyifeng.com/blog/2026/09/weekly-37.html"/>
    <summary>本周话题：复盘</summary>
  </entry>
</feed>
""".encode("utf-8")

RSS2 = """<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0"><channel>
  <title>example</title>
  <item>
    <guid>https://e.example/a</guid>
    <title>公告：服务维护</title>
    <link>https://e.example/a</link>
    <description>维护窗口说明</description>
  </item>
  <item>
    <guid>https://e.example/b</guid>
    <title>新品发布</title>
    <link>https://e.example/b</link>
    <description>新品介绍</description>
  </item>
</channel></rss>
""".encode("utf-8")

HTML = """<html><body>
<a href="https://h.example/1">第一条通知</a>
<a href="/relative">相对链接跳过</a>
<a href="https://h.example/2">第二条通知</a>
</body></html>
""".encode("utf-8")


@pytest.fixture()
def boxes(tmp_path):
    em = EventMailStore(tmp_path / "eventmail.db")
    wm = WatermarkStore(tmp_path / "watermark.db")
    yield em, wm, tmp_path
    em.close()
    wm.close()


def _src(name="test", kind="rss", keyword=""):
    return {"name": name, "url": "http://fixture/local", "kind": kind,
            "keyword": keyword, "enabled": True}


# ── 解析 ──────────────────────────────────────────────────────────

def test_parse_atom_and_rss():
    atom = parse_feed(ATOM)
    assert [e["id"] for e in atom] == ["tag:blog,2026:38", "tag:blog,2026:37"]
    assert atom[0]["title"].endswith("第 38 期")
    assert atom[0]["link"].endswith("weekly-38.html")

    rss = parse_feed(RSS2)
    assert [e["id"] for e in rss] == ["https://e.example/a",
                                      "https://e.example/b"]
    assert rss[0]["summary"] == "维护窗口说明"


# ── 拉取→入箱→水位 ────────────────────────────────────────────────

def test_first_pull_submits_and_advances_watermark(boxes):
    em, wm, tmp_path = boxes
    monkeyed = lambda url, timeout=30.0: ATOM
    result = process_source(_src(), em, wm, now=BASE, fetcher=monkeyed)
    assert result["status"] == "ok"
    assert result["fetched"] == 2 and result["new"] == 2
    assert result["submitted"] == 2
    rows = em.unsettled_content()
    assert len(rows) == 2
    assert rows[0]["source_id"] == "test"
    assert {r["title"] for r in rows} == {
        "科技爱好者周刊：第 38 期", "科技爱好者周刊：第 37 期"}

    # 水位推进：重复拉取零新增
    result2 = process_source(_src(), em, wm, now=BASE + 3600,
                             fetcher=monkeyed)
    assert result2["new"] == 0 and result2["submitted"] == 0
    assert em.unsettled_content().__len__() == 2  # 信封零新增


def test_watermark_only_new_entries_on_second_pull(boxes):
    """增量 diff：首拉只有 37 期，次拉出现 37+38 → 仅 38 入箱。"""
    em, wm, _ = boxes
    entry38 = """  <entry>
    <id>tag:blog,2026:38</id>
    <title>科技爱好者周刊：第 38 期</title>
    <link href="https://www.ruanyifeng.com/blog/2026/09/weekly-38.html"/>
    <summary>本周话题：工具改变习惯</summary>
  </entry>
"""
    feed_37 = ATOM.decode("utf-8").replace(entry38, "").encode("utf-8")
    process_source(_src(), em, wm, now=BASE,
                   fetcher=lambda url, timeout=30.0: feed_37)
    assert len(em.unsettled_content()) == 1
    combined = ATOM  # 37（旧水位）+ 38（新出现）
    result = process_source(_src(), em, wm, now=BASE + 60,
                            fetcher=lambda url, timeout=30.0: combined)
    assert result["new"] == 1
    assert result["submitted"] == 1
    titles = {r["title"] for r in em.unsettled_content()}
    assert titles == {"科技爱好者周刊：第 37 期", "科技爱好者周刊：第 38 期"}


def test_keyword_filter(boxes):
    em, wm, _ = boxes
    result = process_source(_src(keyword="复盘"), em, wm, now=BASE,
                            fetcher=lambda url, timeout=30.0: ATOM)
    assert result["fetched"] == 1  # 只有 37 期摘要命中「复盘」
    assert result["submitted"] == 1
    assert em.unsettled_content()[0]["title"].endswith("第 37 期")


def test_html_kind(boxes):
    em, wm, _ = boxes
    result = process_source(_src(kind="html"), em, wm, now=BASE,
                            fetcher=lambda url, timeout=30.0: HTML)
    assert result["fetched"] == 2  # 相对链接跳过
    assert result["submitted"] == 2


def test_fetch_error_records_state_not_raise(boxes):
    em, wm, _ = boxes

    def boom(url, timeout=30.0):
        raise TimeoutError("connect timeout")

    result = process_source(_src(), em, wm, now=BASE, fetcher=boom)
    assert result["status"] == "error"
    assert "TimeoutError" in result["error"]
    state = wm._conn.execute(
        "SELECT fail_count, last_error FROM source_state").fetchone()
    assert state[0] == 1 and "TimeoutError" in state[1]
    assert em.unsettled_content() == []  # 零入箱


def test_crash_retry_same_batch_idempotent(boxes):
    """入箱后、水位推进前崩溃：重跑同批 → 提交幂等回执，零重复信封。"""
    em, wm, _ = boxes
    result = process_source(_src(), em, wm, now=BASE,
                            fetcher=lambda url, timeout=30.0: ATOM)
    assert result["submitted"] == 2
    # 模拟水位丢失：全新 WatermarkStore 指向空库，eventmail 同库
    wm2 = WatermarkStore(wm.db_path.with_name("watermark2.db"))
    result2 = process_source(_src(), em, wm2, now=BASE + 5,
                             fetcher=lambda url, timeout=30.0: ATOM)
    assert result2["dedup"] is True  # 同内容指纹 → 同批次 → 原回执
    assert len(em.unsettled_content()) == 2  # 信封零重复
    wm2.close()


# ── 部署资产 ──────────────────────────────────────────────────────

def test_deploy_assets_exist_and_bash_ok():
    compose = REPO / "automation" / "rsshub" / "docker-compose.yml"
    deploy = REPO / "automation" / "rsshub" / "deploy.sh"
    sources = REPO / "automation" / "rsshub" / "sources.json"
    assert compose.exists() and deploy.exists() and sources.exists()
    import json
    data = json.loads(sources.read_text(encoding="utf-8"))
    assert data[0]["name"] == "ruanyifeng-weekly" and data[0]["enabled"]
    assert any(s.get("note") for s in data)  # 占位条目带填法说明
    text = compose.read_text(encoding="utf-8")
    assert "127.0.0.1:1200:1200" in text  # 只绑回环
    assert "mem_limit: 500m" in text      # 3.6G 内存硬约束
    bash = shutil.which("bash")
    assert bash, "bash 不可用（PATH）"
    r = subprocess.run([bash, "-n", str(deploy)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
