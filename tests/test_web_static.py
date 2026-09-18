"""e4-web-static：单页聊天 UI 托管离线测试。

GET / 返回 200 且 content-type 为 text/html，正文含 id=chat、/ws、input
等关键标记；页面文件存在且无外链；页面缺失时回退 JSON 健康响应。
"""
from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

import channels.web as web_module
from agent.loop import AgentLoop
from agent.session_store import SessionStore
from agent.tools.registry import ToolRegistry
from bus.queue import MessageBus
from channels.web import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def _build(tmp_path):
    loop = AgentLoop(
        bus=MessageBus(),
        provider=None,
        tools=ToolRegistry(),
        session_store=SessionStore(tmp_path / "isla.db"),
    )
    return loop


def _compact(body: str) -> str:
    """去掉引号便于断言关键标记（HTML 属性引号风格无关）。"""
    return body.replace('"', "").replace("'", "")


def test_page_file_exists():
    assert (REPO_ROOT / "static" / "index.html").exists()


def test_get_serves_html_page_with_key_markers(tmp_path):
    client = TestClient(create_app(_build(tmp_path)))
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")

    compact = _compact(resp.text)
    assert "id=chat" in compact
    assert "/ws" in compact
    assert "id=input" in compact


def test_page_is_selfcontained_no_external_links(tmp_path):
    """单文件、无构建、无任何 CDN/外链，完全离线可用。"""
    html = (REPO_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert not re.search(r'https?://', html)
    assert "<script src=" not in html
    assert "<link" not in html


def test_get_falls_back_to_health_when_page_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(web_module, "_index_html", lambda: None)
    client = TestClient(create_app(_build(tmp_path)))
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
