"""本地语料获取与初筛工作台（纯 stdlib Web UI，监听 127.0.0.1）。

用法：
    python tools/corpus_workbench.py [--port 8765] [--corpus data/expression_corpus.json]

功能：
- 查看 6 类表达样例的达标进度与 5 个平台账号登录态状态；
- 按 Topic 关键词极低频安全采集（硬上限 max_posts<=5，防风控）到待初筛池；
- 手动粘贴批量导入评论到待初筛池；
- 卡片式初筛工作台：一键通过入库 / 淘汰（记指纹防重抓）/ 改分类 / 微调原句与节奏注；
- 实时抽样预览：模拟主动表达 prompt 的防串味 few-shot 注入效果。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import re
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

WORKSPACE = Path(__file__).resolve().parent.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from tools import corpus_collector as cc  # noqa: E402

logger = logging.getLogger("corpus_workbench")

MAX_SAFE_POSTS = 5
MAX_SAFE_COMMENTS = 20


COOKIE_PLATFORMS = ("zhihu", "bilibili", "tieba", "hupu")
QR_PLATFORMS = ("zhihu", "xhs")


def sanitize_cookie_input(raw_cookie: str) -> str:
    """清洗粘贴的浏览器 Cookie 字符串：去掉首尾空白/引号、换行及开头的 Cookie: 前缀。"""
    s = str(raw_cookie or "").strip()
    s = re.sub(r"^\s*cookie\s*:\s*", "", s, flags=re.I)
    s = s.replace("\r", " ").replace("\n", " ").strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1].strip()
    return s


class WorkbenchState:
    """线程安全的语料库读写与采集/登录状态容器。"""

    def __init__(
        self,
        corpus_path: Path = cc.DEFAULT_OUT_PATH,
        profile_root: Path = cc.PROFILE_ROOT,
    ) -> None:
        self.corpus_path = corpus_path
        self.profile_root = profile_root
        self._lock = threading.Lock()
        self._collect_lock = threading.Lock()
        self._qr_lock = threading.Lock()
        self._qr_jobs: dict[str, dict[str, Any]] = {}

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            corpus = cc.load_corpus_file(self.corpus_path)
        return {
            "corpus_path": str(self.corpus_path),
            "corpus": corpus,
            "categories_meta": cc.EXPRESSION_CATEGORIES,
            "category_order": list(cc.CATEGORY_ORDER),
            "recommended_topics": cc.RECOMMENDED_TOPICS,
            "auth_status": cc.get_platform_auth_status(self.profile_root),
            "playwright_available": importlib.util.find_spec("playwright") is not None,
            "platforms": list(cc.SUPPORTED_PLATFORMS),
        }

    # ── 账号登录态管理（凭据零日志零回显） ─────────────────────────

    def _cookie_file(self, platform: str) -> Path:
        return self.profile_root / f"{platform}-cookies.json"

    def save_cookie(self, *, platform: str, raw_cookie: str) -> dict[str, Any]:
        if platform not in COOKIE_PLATFORMS:
            return {"ok": False, "error": f"不支持 Cookie 文件配置的平台: {platform}"}
        cleaned = sanitize_cookie_input(raw_cookie)
        if not cleaned or "=" not in cleaned:
            return {"ok": False, "error": "Cookie 格式看起来不正确，请确认复制了包含 key=value 的完整请求头。"}
        target = self._cookie_file(platform)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"raw": cleaned}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {
            "ok": True,
            "platform": platform,
            "message": f"{platform} 登录 Cookie 已安全保存到本地（gitignored 目录）。",
            "auth_status": cc.get_platform_auth_status(self.profile_root),
        }

    def clear_cookie(self, *, platform: str) -> dict[str, Any]:
        if platform not in COOKIE_PLATFORMS:
            return {"ok": False, "error": f"不支持清除 Cookie 的平台: {platform}"}
        target = self._cookie_file(platform)
        if target.exists():
            target.unlink()
        return {
            "ok": True,
            "platform": platform,
            "message": f"已清除 {platform} 本地 Cookie。",
            "auth_status": cc.get_platform_auth_status(self.profile_root),
        }

    def test_auth(self, *, platform: str, fetcher=cc.default_http_get) -> dict[str, Any]:
        """单次轻量只读连通性/登录态验证（不拉取帖子，不回显隐私）。"""
        if platform not in cc.SUPPORTED_PLATFORMS:
            return {"ok": False, "error": f"不支持的平台: {platform}"}
        try:
            if platform == "xhs":
                xhs_dir = self.profile_root / "xhs"
                has_profile = xhs_dir.exists() and any(xhs_dir.iterdir())
                has_pw = importlib.util.find_spec("playwright") is not None
                if has_profile and has_pw:
                    return {"ok": True, "logged_in": True, "message": "已检测到小红书持久化登录态且 Playwright 可用。"}
                if has_profile and not has_pw:
                    return {
                        "ok": False,
                        "logged_in": True,
                        "message": "已检测到小红书登录目录，但当前 Python 环境未安装 playwright（需先 pip install playwright && playwright install chromium）。",
                    }
                return {"ok": False, "logged_in": False, "message": "未检测到小红书持久化登录态，请先扫码登录。"}

            cookie = cc.load_platform_cookie(platform, self.profile_root)
            headers: dict[str, str] = {}
            if cookie:
                headers["Cookie"] = cookie

            if platform == "bilibili":
                headers["Referer"] = "https://www.bilibili.com/"
                raw = fetcher("https://api.bilibili.com/x/web-interface/nav", headers=headers)
                data = json.loads(raw.decode("utf-8", errors="replace"))
                is_login = bool((data.get("data") or {}).get("isLogin"))
                if is_login:
                    return {"ok": True, "logged_in": True, "message": "B站登录态有效，支持按 Topic 搜索与热评拉取。"}
                return {
                    "ok": True,
                    "logged_in": False,
                    "message": "当前为匿名状态（热门视频可用；如需稳定按 Topic 搜索，建议粘贴已登录 Cookie）。",
                }

            if platform == "zhihu":
                if not cookie:
                    return {"ok": False, "logged_in": False, "message": "尚未配置知乎 Cookie（匿名搜索与回答评论会 403）。"}
                headers["Referer"] = "https://www.zhihu.com/"
                raw = fetcher("https://www.zhihu.com/api/v4/me", headers=headers)
                data = json.loads(raw.decode("utf-8", errors="replace"))
                if isinstance(data, dict) and data.get("id"):
                    return {"ok": True, "logged_in": True, "message": "知乎登录态验证通过，支持按 Topic 搜索与回答评论。"}
                return {"ok": False, "logged_in": False, "message": "知乎 Cookie 可能已失效，请重新复制或扫码登录。"}

            if platform == "tieba":
                headers["Referer"] = "https://tieba.baidu.com/"
                raw = fetcher("https://tieba.baidu.com/f?kw=%E6%95%B0%E7%A0%81&ie=utf-8", headers=headers)
                page_html = raw.decode("utf-8", errors="replace")
                cc._check_tieba_risk(page_html)
                return {"ok": True, "logged_in": bool(cookie), "message": "贴吧页面可正常只读访问。"}

            if platform == "hupu":
                headers["Referer"] = "https://bbs.hupu.com/"
                fetcher("https://bbs.hupu.com/bxj-hot", headers=headers)
                return {"ok": True, "logged_in": bool(cookie), "message": "虎扑步行街热帖可正常只读访问（免登可用）。"}
        except Exception as exc:
            return {"ok": False, "logged_in": False, "message": f"验证未通过：{exc}"}
        return {"ok": False, "logged_in": False, "message": "未知平台"}

    def start_qr_login(self, *, platform: str) -> dict[str, Any]:
        """启动 feeds.login 扫码登录子进程（仅知乎/小红书，需本机已装 Playwright）。"""
        if platform not in QR_PLATFORMS:
            return {"ok": False, "error": f"{platform} 暂不支持二维码扫码登录，请使用粘贴 Cookie 方式。"}
        if importlib.util.find_spec("playwright") is None:
            return {
                "ok": False,
                "error": "当前 Python 环境未安装 playwright。请先在终端运行 `pip install playwright && playwright install chromium`，或直接使用左侧「粘贴 Cookie」免依赖登录。",
            }
        profile_dir = self.profile_root / platform
        profile_dir.mkdir(parents=True, exist_ok=True)
        qr_path = self.profile_root / f"night27-{platform}-login-qr.png"
        if qr_path.exists():
            try:
                qr_path.unlink()
            except OSError:
                pass

        with self._qr_lock:
            existing = self._qr_jobs.get(platform)
            if existing and existing.get("status") == "running":
                return {"ok": True, "platform": platform, "status": "running", "message": "扫码登录进程已在运行中，请扫描二维码。"}

            job: dict[str, Any] = {
                "platform": platform,
                "status": "running",
                "qr_path": str(qr_path),
                "message": "正在打开登录页并截取二维码，请稍候 3–5 秒...",
                "started_at": time.time(),
            }
            self._qr_jobs[platform] = job

        def _runner() -> None:
            cmd = [
                sys.executable, "-m", "feeds.login",
                "--platform", platform,
                "--profile-dir", str(profile_dir),
                "--timeout", "180",
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(WORKSPACE),
                    capture_output=True,
                    text=True,
                    timeout=195,
                )
                with self._qr_lock:
                    if proc.returncode == 0:
                        job["status"] = "success"
                        job["message"] = f"{platform} 扫码登录成功！登录态已持久化。"
                    else:
                        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
                        job["status"] = "failed"
                        job["message"] = "扫码登录未完成：" + (" / ".join(err_tail) or f"exit={proc.returncode}")
            except Exception as exc:
                with self._qr_lock:
                    job["status"] = "failed"
                    job["message"] = f"扫码登录异常：{exc}"

        threading.Thread(target=_runner, daemon=True).start()
        return {"ok": True, "platform": platform, "status": "running", "message": job["message"]}

    def get_qr_status(self, *, platform: str) -> dict[str, Any]:
        with self._qr_lock:
            job = dict(self._qr_jobs.get(platform) or {})
        if not job:
            return {"ok": True, "status": "idle", "qr_ready": False, "message": "尚未启动扫码登录。"}
        qr_path = Path(job.get("qr_path") or "")
        qr_ready = qr_path.exists() and qr_path.stat().st_size > 100
        return {
            "ok": True,
            "platform": platform,
            "status": job.get("status", "idle"),
            "qr_ready": qr_ready,
            "message": job.get("message", ""),
            "auth_status": cc.get_platform_auth_status(self.profile_root),
        }

    def get_qr_image_bytes(self, *, platform: str) -> bytes | None:
        with self._qr_lock:
            job = self._qr_jobs.get(platform) or {}
            qr_path = Path(job.get("qr_path") or "") if job.get("qr_path") else None
        if qr_path and qr_path.exists():
            return qr_path.read_bytes()
        return None

    def collect(
        self,
        *,
        platforms: list[str],
        topic: str = "",
        max_posts: int = 2,
        comments_per_post: int = 12,
    ) -> dict[str, Any]:
        if not self._collect_lock.acquire(blocking=False):
            return {"ok": False, "error": "当前已有采集任务正在执行，请稍候完成再试。"}
        try:
            safe_posts = max(1, min(int(max_posts or 2), MAX_SAFE_POSTS))
            safe_comments = max(1, min(int(comments_per_post or 12), MAX_SAFE_COMMENTS))
            valid_platforms = [p for p in platforms if p in cc.SUPPORTED_PLATFORMS]
            if not valid_platforms:
                return {"ok": False, "error": "请至少选择一个平台。"}

            raw_all: list[cc.RawComment] = []
            details: dict[str, dict[str, Any]] = {}
            for plat in valid_platforms:
                try:
                    got = cc.collect_from_platform(
                        plat,
                        topic=topic.strip(),
                        max_posts=safe_posts,
                        comments_per_post=safe_comments,
                    )
                    raw_all.extend(got)
                    details[plat] = {"status": "ok", "raw_count": len(got), "message": f"拉取 {len(got)} 条原始评论"}
                except cc.RiskControlAbort as exc:
                    details[plat] = {"status": "stopped", "raw_count": 0, "message": str(exc)}
                except Exception as exc:
                    details[plat] = {"status": "error", "raw_count": 0, "message": str(exc)}

            with self._lock:
                corpus = cc.load_corpus_file(self.corpus_path)
                corpus, added = cc.add_to_staging(corpus, raw_all)
                corpus = cc.save_corpus_file(corpus, self.corpus_path)

            return {
                "ok": True,
                "added": added,
                "raw_total": len(raw_all),
                "details": details,
                "staging_count": len(corpus["staging"]),
            }
        finally:
            self._collect_lock.release()

    def import_text(self, *, raw_text: str, platform: str = "manual", topic: str = "") -> dict[str, Any]:
        raw_comments = cc.parse_pasted_comments(raw_text, platform=platform or "manual", topic=topic)
        with self._lock:
            corpus = cc.load_corpus_file(self.corpus_path)
            corpus, added = cc.add_to_staging(corpus, raw_comments)
            corpus = cc.save_corpus_file(corpus, self.corpus_path)
        return {"ok": True, "raw_total": len(raw_comments), "added": added, "staging_count": len(corpus["staging"])}

    def review(self, payload: dict[str, Any]) -> dict[str, Any]:
        item_id = str(payload.get("id") or "")
        decision = str(payload.get("decision") or "")
        with self._lock:
            corpus = cc.load_corpus_file(self.corpus_path)
            corpus, changed = cc.review_staging_item(
                corpus,
                item_id,
                decision=decision,
                category=payload.get("category"),
                text=payload.get("text"),
                rhythm_note=payload.get("rhythm_note"),
            )
            if changed:
                corpus = cc.save_corpus_file(corpus, self.corpus_path)
        return {"ok": changed, "total_examples": corpus["total_examples"], "staging_count": len(corpus["staging"])}

    def update_approved(self, payload: dict[str, Any]) -> dict[str, Any]:
        item_id = str(payload.get("id") or "")
        with self._lock:
            corpus = cc.load_corpus_file(self.corpus_path)
            corpus, changed = cc.update_approved_item(
                corpus,
                item_id,
                category=payload.get("category"),
                text=payload.get("text"),
                rhythm_note=payload.get("rhythm_note"),
                delete=bool(payload.get("delete", False)),
            )
            if changed:
                corpus = cc.save_corpus_file(corpus, self.corpus_path)
        return {"ok": changed, "total_examples": corpus["total_examples"]}

    def clear_staging(self) -> dict[str, Any]:
        with self._lock:
            corpus = cc.load_corpus_file(self.corpus_path)
            removed = len(corpus["staging"])
            corpus["staging"] = []
            cc.save_corpus_file(corpus, self.corpus_path)
        return {"ok": True, "removed": removed}

    def sample_preview(self, k: int = 2) -> dict[str, Any]:
        with self._lock:
            corpus = cc.load_corpus_file(self.corpus_path)
        picked = cc.sample_style_examples(corpus, k=max(1, min(int(k or 2), 6)))
        return {"ok": True, "examples": picked, "rendered": cc.format_fewshot_block(picked)}


def make_handler(state: WorkbenchState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            logger.debug("%s - %s", self.address_string(), fmt % args)

        def _send_json(self, data: Any, status: int = 200) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_doc: str) -> None:
            body = html_doc.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            if path in ("/", "/index.html"):
                self._send_html(WORKBENCH_HTML)
                return
            if path == "/api/state":
                self._send_json(state.get_snapshot())
                return
            if path == "/api/sample":
                self._send_json(state.sample_preview(k=2))
                return
            if path == "/api/auth/qr/status":
                plat = (qs.get("platform") or [""])[0]
                self._send_json(state.get_qr_status(platform=plat))
                return
            if path == "/api/auth/qr/image":
                plat = (qs.get("platform") or [""])[0]
                img = state.get_qr_image_bytes(platform=plat)
                if not img:
                    self._send_json({"ok": False, "error": "QR not ready"}, status=HTTPStatus.NOT_FOUND)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(img)))
                self.end_headers()
                self.wfile.write(img)
                return
            self._send_json({"ok": False, "error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                payload = self._read_json()
            except ValueError as exc:
                self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, status=400)
                return

            if path == "/api/collect":
                res = state.collect(
                    platforms=list(payload.get("platforms") or []),
                    topic=str(payload.get("topic") or ""),
                    max_posts=int(payload.get("max_posts") or 2),
                    comments_per_post=int(payload.get("comments_per_post") or 12),
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            if path == "/api/import":
                res = state.import_text(
                    raw_text=str(payload.get("raw_text") or ""),
                    platform=str(payload.get("platform") or "manual"),
                    topic=str(payload.get("topic") or ""),
                )
                self._send_json(res)
                return
            if path == "/api/review":
                self._send_json(state.review(payload))
                return
            if path == "/api/approved/update":
                self._send_json(state.update_approved(payload))
                return
            if path == "/api/staging/clear":
                self._send_json(state.clear_staging())
                return
            if path == "/api/sample":
                self._send_json(state.sample_preview(k=int(payload.get("k") or 2)))
                return
            if path == "/api/auth/cookie":
                res = state.save_cookie(
                    platform=str(payload.get("platform") or ""),
                    raw_cookie=str(payload.get("raw_cookie") or ""),
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            if path == "/api/auth/clear":
                res = state.clear_cookie(platform=str(payload.get("platform") or ""))
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            if path == "/api/auth/test":
                res = state.test_auth(platform=str(payload.get("platform") or ""))
                self._send_json(res)
                return
            if path == "/api/auth/qr/start":
                res = state.start_qr_login(platform=str(payload.get("platform") or ""))
                self._send_json(res, status=200 if res.get("ok") else 400)
                return
            self._send_json({"ok": False, "error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return Handler


WORKBENCH_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Isla 主动表达 · 真实语料获取与初筛工作台</title>
<style>
  :root {
    --bg: #0f1117;
    --panel: #171a23;
    --panel-2: #1e2230;
    --border: #2b3145;
    --text: #e6e9f2;
    --muted: #939bb5;
    --accent: #6c8cff;
    --accent-soft: rgba(108, 140, 255, 0.14);
    --green: #38c98a;
    --green-soft: rgba(56, 201, 138, 0.14);
    --red: #f26c6c;
    --red-soft: rgba(242, 108, 108, 0.14);
    --amber: #f5b942;
    --amber-soft: rgba(245, 185, 66, 0.14);
    --radius: 12px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  header {
    padding: 16px 24px;
    border-bottom: 1px solid var(--border);
    background: var(--panel);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  header h1 { font-size: 18px; margin: 0; letter-spacing: 0.3px; }
  header .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .header-actions { display: flex; gap: 10px; align-items: center; }

  .container {
    max-width: 1440px;
    margin: 0 auto;
    padding: 18px 24px 48px;
  }

  /* 6 类进度卡片 */
  .cat-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }
  .cat-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 12px 14px;
    cursor: pointer;
    transition: border-color 0.15s, transform 0.12s;
  }
  .cat-card:hover { border-color: var(--accent); transform: translateY(-1px); }
  .cat-card.active { border-color: var(--accent); background: var(--accent-soft); }
  .cat-card .cat-head { display: flex; justify-content: space-between; align-items: center; font-size: 13px; font-weight: 600; }
  .cat-card .cat-counts { font-size: 12px; color: var(--muted); margin-top: 4px; display: flex; justify-content: space-between; }
  .bar-bg { height: 5px; background: var(--panel-2); border-radius: 99px; margin-top: 8px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--green); border-radius: 99px; transition: width 0.25s; }
  .bar-fill.low { background: var(--amber); }

  /* 平台账号状态条 */
  .auth-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 18px;
    padding: 10px 14px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    align-items: center;
  }
  .auth-bar-label { font-size: 12px; color: var(--muted); margin-right: 4px; }
  .auth-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 99px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    cursor: pointer;
    transition: border-color 0.15s;
  }
  .auth-pill:hover { border-color: var(--accent); }
  .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }
  .dot.ok { background: var(--green); }
  .dot.anon { background: var(--accent); }
  .dot.warn { background: var(--amber); }

  /* 主布局 */
  .layout {
    display: grid;
    grid-template-columns: 360px 1fr;
    gap: 20px;
    align-items: start;
  }
  @media (max-width: 980px) {
    .layout { grid-template-columns: 1fr; }
  }

  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px;
  }
  .panel h2 { font-size: 14px; margin: 0 0 12px; display: flex; align-items: center; justify-content: space-between; }

  .tabs { display: flex; gap: 6px; margin-bottom: 14px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }
  .tab-btn {
    background: transparent;
    color: var(--muted);
    border: 1px solid transparent;
    padding: 6px 12px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 500;
  }
  .tab-btn.active { background: var(--accent-soft); color: var(--text); border-color: var(--accent); }

  label.field-label { display: block; font-size: 12px; color: var(--muted); margin: 10px 0 6px; }
  input[type="text"], input[type="number"], select, textarea {
    width: 100%;
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 13px;
    font-family: inherit;
  }
  textarea { resize: vertical; }
  input:focus, select:focus, textarea:focus { outline: none; border-color: var(--accent); }

  .plat-checks { display: flex; flex-wrap: wrap; gap: 6px; }
  .plat-chip {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 5px 10px; border-radius: 8px; font-size: 12px;
    background: var(--panel-2); border: 1px solid var(--border); cursor: pointer;
    user-select: none;
  }
  .plat-chip input { margin: 0; }

  .topic-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
  .topic-chip {
    font-size: 11px; padding: 3px 8px; border-radius: 99px;
    background: var(--panel-2); border: 1px solid var(--border); color: var(--muted);
    cursor: pointer;
  }
  .topic-chip:hover { color: var(--text); border-color: var(--accent); }

  .row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }

  .btn {
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
    padding: 8px 14px;
    border-radius: 8px;
    font-size: 13px;
    cursor: pointer;
    font-weight: 500;
    transition: opacity 0.15s, background 0.15s;
  }
  .btn:hover { opacity: 0.9; }
  .btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  .btn-green { background: var(--green-soft); border-color: var(--green); color: var(--green); }
  .btn-green:hover { background: var(--green); color: #0b1410; }
  .btn-red { background: var(--red-soft); border-color: var(--red); color: var(--red); }
  .btn-red:hover { background: var(--red); color: #1b0b0b; }
  .btn-sm { padding: 5px 10px; font-size: 12px; }

  .log-box {
    margin-top: 12px;
    padding: 10px;
    border-radius: 8px;
    background: #0b0d12;
    border: 1px solid var(--border);
    font-size: 12px;
    color: var(--muted);
    white-space: pre-wrap;
    max-height: 180px;
    overflow-y: auto;
  }

  /* 工作台筛选与卡片 */
  .toolbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 14px;
  }
  .filters { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .filters select { width: auto; min-width: 120px; padding: 6px 10px; }

  .card-list { display: flex; flex-direction: column; gap: 12px; }
  .item-card {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px;
  }
  .item-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 8px;
  }
  .badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 600;
    background: var(--accent-soft);
    color: var(--accent);
  }
  .item-topic { color: var(--muted); text-decoration: none; max-width: 480px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .item-topic:hover { color: var(--text); text-decoration: underline; }

  .cat-pills { display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0 8px; }
  .cat-pill {
    font-size: 11px;
    padding: 4px 9px;
    border-radius: 99px;
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--muted);
    cursor: pointer;
  }
  .cat-pill.selected { background: var(--accent-soft); border-color: var(--accent); color: var(--text); font-weight: 600; }

  .item-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-top: 10px;
    flex-wrap: wrap;
  }
  .rhythm-input { flex: 1; min-width: 240px; font-size: 12px !important; padding: 6px 10px !important; }
  .item-actions { display: flex; gap: 8px; }

  .empty-state {
    text-align: center;
    padding: 48px 16px;
    color: var(--muted);
    font-size: 13px;
    border: 1px dashed var(--border);
    border-radius: var(--radius);
  }

  /* 抽样预览弹窗 */
  .modal-backdrop {
    position: fixed; inset: 0; background: rgba(0,0,0,0.65);
    display: none; align-items: center; justify-content: center; z-index: 50;
  }
  .modal-backdrop.open { display: flex; }
  .modal {
    width: min(680px, 92vw);
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 20px;
  }
  .modal pre {
    background: #0b0d12;
    border: 1px solid var(--border);
    padding: 12px;
    border-radius: 8px;
    white-space: pre-wrap;
    font-size: 13px;
    line-height: 1.65;
    max-height: 55vh;
    overflow-y: auto;
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>Isla 真实语料获取与初筛工作台</h1>
    <div class="sub">低频按 Topic 采集 → 人工初筛入库 → 每次主动表达随机抽 1–2 条破定型文</div>
  </div>
  <div class="header-actions">
    <button class="btn btn-primary" onclick="openAuthModal('zhihu')">🔑 账号登录管理</button>
    <button class="btn" onclick="openSampleModal()">🎲 抽样预览 Few-Shot</button>
    <button class="btn" onclick="refreshState()">↻ 刷新</button>
  </div>
</header>

<div class="container">
  <div id="catGrid" class="cat-grid"></div>
  <div id="authBar" class="auth-bar"></div>

  <div class="layout">
    <!-- 左侧：采集与导入 -->
    <div class="panel">
      <div class="tabs">
        <button id="tabCollect" class="tab-btn active" onclick="switchLeftTab('collect')">🔍 按 Topic 安全采集</button>
        <button id="tabImport" class="tab-btn" onclick="switchLeftTab('import')">📋 粘贴导入</button>
      </div>

      <div id="paneCollect">
        <label class="field-label">选择平台（严格只读，遇风控立即停止）</label>
        <div id="platformChecks" class="plat-checks"></div>

        <label class="field-label">目标缺口分类 → 点选推荐搜索词</label>
        <select id="recCatSelect" onchange="renderRecTopics()"></select>
        <div id="recTopicChips" class="topic-chips"></div>

        <label class="field-label">搜索 Topic 关键词（留空则走热门/探索流）</label>
        <input id="topicInput" type="text" placeholder="例如：产品设计 细节 / 降噪耳机 怎么选" />

        <div class="row-2">
          <div>
            <label class="field-label">每平台最多帖子数 (≤5)</label>
            <input id="maxPostsInput" type="number" min="1" max="5" value="2" />
          </div>
          <div>
            <label class="field-label">每帖最多评论数 (≤20)</label>
            <input id="maxCommentsInput" type="number" min="3" max="20" value="12" />
          </div>
        </div>

        <button id="btnCollect" class="btn btn-primary" style="width:100%; margin-top:14px;" onclick="runCollect()">
          安全采集到待初筛池
        </button>
        <div id="collectLog" class="log-box" style="display:none;"></div>
      </div>

      <div id="paneImport" style="display:none;">
        <label class="field-label">来源平台标记</label>
        <select id="importPlatform">
          <option value="xhs">小红书 (xhs)</option>
          <option value="zhihu">知乎 (zhihu)</option>
          <option value="bilibili">B站 (bilibili)</option>
          <option value="hupu">虎扑 (hupu)</option>
          <option value="tieba">贴吧 (tieba)</option>
          <option value="manual">手动整理 (manual)</option>
        </select>

        <label class="field-label">评论内容（每行一条，自动清洗、去重并初分型）</label>
        <textarea id="importTextarea" rows="8" placeholder="把刷到的自然口语评论直接粘贴进来，每行一条..."></textarea>

        <button class="btn btn-primary" style="width:100%; margin-top:12px;" onclick="runImport()">
          导入待初筛池
        </button>
        <div id="importLog" class="log-box" style="display:none;"></div>
      </div>
    </div>

    <!-- 右侧：初筛工作台 -->
    <div class="panel">
      <div class="toolbar">
        <div class="tabs" style="margin:0; border:none; padding:0;">
          <button id="viewStaging" class="tab-btn active" onclick="switchView('staging')">待初筛 (<span id="stagingCount">0</span>)</button>
          <button id="viewApproved" class="tab-btn" onclick="switchView('approved')">已正式入库 (<span id="approvedCount">0</span>)</button>
        </div>
        <div class="filters">
          <select id="filterCat" onchange="renderList()"></select>
          <select id="filterPlat" onchange="renderList()"></select>
          <button id="btnClearStaging" class="btn btn-sm" onclick="clearStaging()">清空待筛</button>
        </div>
      </div>
      <div id="cardList" class="card-list"></div>
    </div>
  </div>
</div>

<!-- 账号登录管理弹窗 -->
<div id="authModal" class="modal-backdrop" onclick="if(event.target===this) closeAuthModal()">
  <div class="modal" style="width:min(740px, 94vw);">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
      <strong>🔑 平台账号登录管理（仅存本地 gitignored 目录，零回显零上传）</strong>
      <button class="btn btn-sm" onclick="closeAuthModal()">关闭</button>
    </div>

    <div id="authPlatTabs" class="tabs" style="margin-bottom:12px;"></div>
    <div id="authPlatDesc" style="font-size:12px; color:var(--muted); margin-bottom:12px;"></div>

    <div class="tabs" style="margin-bottom:12px;">
      <button id="authTabCookie" class="tab-btn active" onclick="switchAuthMode('cookie')">📋 粘贴浏览器 Cookie（免依赖，最快）</button>
      <button id="authTabQr" class="tab-btn" onclick="switchAuthMode('qr')">📱 二维码扫码登录（知乎 / 小红书）</button>
    </div>

    <div id="authPaneCookie">
      <div id="cookieGuide" style="font-size:12px; color:var(--muted); background:var(--panel-2); padding:10px 12px; border-radius:8px; margin-bottom:10px;"></div>
      <label class="field-label">粘贴整串 Cookie（可直接粘贴 Request Headers 中的 cookie: ...，保存后输入框自动清空）</label>
      <textarea id="cookieInput" rows="4" placeholder="例如：z_c0=...; d_c0=... 或 SESSDATA=...; buvid3=..."></textarea>
      <div style="display:flex; gap:8px; margin-top:10px; flex-wrap:wrap;">
        <button class="btn btn-primary" onclick="savePlatformCookie()">保存 Cookie</button>
        <button class="btn btn-green" onclick="testPlatformAuth()">⚡ 测试登录态连通性</button>
        <button class="btn btn-red" onclick="clearPlatformCookie()">清除本地登录态</button>
      </div>
    </div>

    <div id="authPaneQr" style="display:none;">
      <div id="qrNote" style="font-size:12px; color:var(--muted); margin-bottom:10px;"></div>
      <div style="display:flex; gap:8px; margin-bottom:12px;">
        <button id="btnStartQr" class="btn btn-primary" onclick="startQrLogin()">生成登录二维码</button>
        <button class="btn btn-green" onclick="testPlatformAuth()">⚡ 测试登录态连通性</button>
      </div>
      <div id="qrImgWrap" style="display:none; text-align:center; background:#0b0d12; padding:12px; border-radius:8px; border:1px solid var(--border);">
        <img id="qrImg" alt="登录二维码" style="max-width:100%; max-height:360px; border-radius:6px;" />
      </div>
    </div>

    <div id="authResultBox" class="log-box" style="display:none;"></div>
  </div>
</div>

<!-- 抽样预览弹窗 -->
<div id="sampleModal" class="modal-backdrop" onclick="if(event.target===this) closeSampleModal()">
  <div class="modal">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
      <strong>🎲 随机抽样 Few-Shot 注入预览（k=2，强制跨分类）</strong>
      <div style="display:flex; gap:8px;">
        <button class="btn btn-sm" onclick="loadSample()">换一批</button>
        <button class="btn btn-sm" onclick="closeSampleModal()">关闭</button>
      </div>
    </div>
    <pre id="samplePre">加载中...</pre>
  </div>
</div>

<script>
let STATE = null;
let CURRENT_VIEW = 'staging';
const TARGET_PER_CAT = 5;

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...opts,
  });
  return res.json();
}

async function refreshState() {
  STATE = await api('/api/state');
  renderAll();
}

function renderAll() {
  if (!STATE) return;
  renderCatGrid();
  renderAuthBar();
  renderControlsOnce();
  renderRecTopics();
  renderList();
}

function renderCatGrid() {
  const grid = document.getElementById('catGrid');
  const activeCat = document.getElementById('filterCat')?.value || 'all';
  const stagingByCat = {};
  for (const it of STATE.corpus.staging || []) {
    stagingByCat[it.category] = (stagingByCat[it.category] || 0) + 1;
  }
  grid.innerHTML = STATE.category_order.map(cat => {
    const info = STATE.corpus.categories[cat];
    const approved = (info.examples || []).length;
    const pending = stagingByCat[cat] || 0;
    const pct = Math.min(100, Math.round((approved / TARGET_PER_CAT) * 100));
    const cls = activeCat === cat ? 'cat-card active' : 'cat-card';
    return `
      <div class="${cls}" onclick="toggleCatFilter('${cat}')">
        <div class="cat-head">
          <span>${info.label}</span>
          <span>${approved} / ${TARGET_PER_CAT}</span>
        </div>
        <div class="cat-counts">
          <span>${cat}</span>
          <span>待筛 ${pending}</span>
        </div>
        <div class="bar-bg"><div class="bar-fill ${approved < TARGET_PER_CAT ? 'low' : ''}" style="width:${pct}%"></div></div>
      </div>
    `;
  }).join('');

  document.getElementById('stagingCount').textContent = (STATE.corpus.staging || []).length;
  document.getElementById('approvedCount').textContent = STATE.corpus.total_examples || 0;
}

function renderAuthBar() {
  const bar = document.getElementById('authBar');
  const pills = STATE.platforms.map(p => {
    const st = STATE.auth_status[p] || {};
    const dotCls = st.logged_in ? 'ok' : (st.anonymous_ok ? 'anon' : 'warn');
    const tag = st.logged_in ? '已登录' : (st.anonymous_ok ? '匿名可用' : '点击登录');
    return `<span class="auth-pill" onclick="openAuthModal('${p}')" title="${escapeHtml(st.note || '')}"><span class="dot ${dotCls}"></span><strong>${p}</strong> · ${tag}</span>`;
  }).join('');
  bar.innerHTML = `<span class="auth-bar-label">账号登录态（点击配置）：</span>${pills}`;
}

let controlsInit = false;
function renderControlsOnce() {
  if (controlsInit) return;
  controlsInit = true;

  const pc = document.getElementById('platformChecks');
  pc.innerHTML = STATE.platforms.map(p => {
    const st = STATE.auth_status[p] || {};
    const checked = (st.logged_in || st.anonymous_ok) && p !== 'tieba' ? 'checked' : '';
    return `<label class="plat-chip"><input type="checkbox" name="plat" value="${p}" ${checked} /> ${p}</label>`;
  }).join('');

  const recSel = document.getElementById('recCatSelect');
  recSel.innerHTML = STATE.category_order.map(c =>
    `<option value="${c}">${STATE.categories_meta[c].label} (${c})</option>`
  ).join('');

  const fCat = document.getElementById('filterCat');
  fCat.innerHTML = `<option value="all">全部分类</option>` + STATE.category_order.map(c =>
    `<option value="${c}">${STATE.categories_meta[c].label}</option>`
  ).join('');

  const fPlat = document.getElementById('filterPlat');
  fPlat.innerHTML = `<option value="all">全部平台</option>` + STATE.platforms.concat(['manual']).map(p =>
    `<option value="${p}">${p}</option>`
  ).join('');
}

function renderRecTopics() {
  const cat = document.getElementById('recCatSelect').value;
  const topics = STATE.recommended_topics[cat] || [];
  document.getElementById('recTopicChips').innerHTML = topics.map(t =>
    `<span class="topic-chip" onclick="document.getElementById('topicInput').value='${escapeJs(t)}'">${escapeHtml(t)}</span>`
  ).join('');
}

function toggleCatFilter(cat) {
  const sel = document.getElementById('filterCat');
  sel.value = (sel.value === cat) ? 'all' : cat;
  renderCatGrid();
  renderList();
}

function switchLeftTab(tab) {
  document.getElementById('tabCollect').classList.toggle('active', tab === 'collect');
  document.getElementById('tabImport').classList.toggle('active', tab === 'import');
  document.getElementById('paneCollect').style.display = tab === 'collect' ? '' : 'none';
  document.getElementById('paneImport').style.display = tab === 'import' ? '' : 'none';
}

function switchView(view) {
  CURRENT_VIEW = view;
  document.getElementById('viewStaging').classList.toggle('active', view === 'staging');
  document.getElementById('viewApproved').classList.toggle('active', view === 'approved');
  document.getElementById('btnClearStaging').style.display = view === 'staging' ? '' : 'none';
  renderList();
}

function renderList() {
  const listEl = document.getElementById('cardList');
  const fCat = document.getElementById('filterCat').value;
  const fPlat = document.getElementById('filterPlat').value;

  let items = [];
  if (CURRENT_VIEW === 'staging') {
    items = STATE.corpus.staging || [];
  } else {
    for (const c of STATE.category_order) {
      for (const ex of (STATE.corpus.categories[c].examples || [])) {
        items.push(ex);
      }
    }
  }
  items = items.filter(it =>
    (fCat === 'all' || it.category === fCat) &&
    (fPlat === 'all' || it.platform === fPlat)
  );

  if (!items.length) {
    listEl.innerHTML = `<div class="empty-state">${CURRENT_VIEW === 'staging'
      ? '待初筛池为空。请在左侧选择平台与 Topic 安全采集，或粘贴导入评论。'
      : '当前筛选条件下暂无已入库样例。'}</div>`;
    return;
  }

  listEl.innerHTML = items.map(it => {
    const safeId = escapeAttr(it.id);
    const pills = STATE.category_order.map(c => {
      const sel = c === it.category ? 'selected' : '';
      return `<span class="cat-pill ${sel}" data-cat="${c}" onclick="selectCardCat(this, '${safeId}', '${c}')">${STATE.categories_meta[c].label}</span>`;
    }).join('');

    const topicLink = it.source_url
      ? `<a class="item-topic" href="${escapeAttr(it.source_url)}" target="_blank" rel="noopener">${escapeHtml(it.topic_hint || it.source_url)}</a>`
      : `<span class="item-topic">${escapeHtml(it.topic_hint || '')}</span>`;

    const actions = CURRENT_VIEW === 'staging'
      ? `<button class="btn btn-green btn-sm" onclick="reviewItem('${safeId}', 'approve')">✓ 通过入库</button>
         <button class="btn btn-red btn-sm" onclick="reviewItem('${safeId}', 'reject')">✕ 淘汰</button>`
      : `<button class="btn btn-primary btn-sm" onclick="saveApproved('${safeId}', false)">保存修改</button>
         <button class="btn btn-red btn-sm" onclick="saveApproved('${safeId}', true)">移出</button>`;

    return `
      <div class="item-card" id="card-${safeId}" data-cat="${escapeAttr(it.category)}">
        <div class="item-meta">
          <div style="display:flex; gap:8px; align-items:center;">
            <span class="badge">${escapeHtml(it.platform)}</span>
            <span>👍 ${it.likes || 0}</span>
            ${it.search_topic ? `<span>#${escapeHtml(it.search_topic)}</span>` : ''}
            <span id="len-${safeId}">${(it.text || '').length} 字</span>
          </div>
          ${topicLink}
        </div>
        <textarea id="txt-${safeId}" rows="2" oninput="document.getElementById('len-${safeId}').textContent=this.value.length+' 字'">${escapeHtml(it.text || '')}</textarea>
        <div class="cat-pills">${pills}</div>
        <div class="item-footer">
          <input id="rhy-${safeId}" class="rhythm-input" type="text" value="${escapeAttr(it.rhythm_note || '')}" placeholder="一句极简节奏标注..." />
          <div class="item-actions">${actions}</div>
        </div>
      </div>
    `;
  }).join('');
}

function selectCardCat(el, id, cat) {
  const card = document.getElementById('card-' + id);
  card.dataset.cat = cat;
  card.querySelectorAll('.cat-pill').forEach(p => p.classList.toggle('selected', p.dataset.cat === cat));
  const rhyInput = document.getElementById('rhy-' + id);
  const meta = STATE.categories_meta[cat];
  if (meta && rhyInput) {
    rhyInput.value = meta.rhythm_note;
  }
}

async function reviewItem(id, decision) {
  const card = document.getElementById('card-' + id);
  const payload = {
    id,
    decision,
    category: card.dataset.cat,
    text: document.getElementById('txt-' + id).value,
    rhythm_note: document.getElementById('rhy-' + id).value,
  };
  await api('/api/review', { method: 'POST', body: JSON.stringify(payload) });
  await refreshState();
}

async function saveApproved(id, del) {
  const card = document.getElementById('card-' + id);
  const payload = {
    id,
    delete: del,
    category: card.dataset.cat,
    text: document.getElementById('txt-' + id).value,
    rhythm_note: document.getElementById('rhy-' + id).value,
  };
  await api('/api/approved/update', { method: 'POST', body: JSON.stringify(payload) });
  await refreshState();
}

async function runCollect() {
  const platforms = Array.from(document.querySelectorAll('input[name="plat"]:checked')).map(i => i.value);
  const topic = document.getElementById('topicInput').value.trim();
  const max_posts = parseInt(document.getElementById('maxPostsInput').value || '2', 10);
  const comments_per_post = parseInt(document.getElementById('maxCommentsInput').value || '12', 10);

  const btn = document.getElementById('btnCollect');
  const log = document.getElementById('collectLog');
  btn.disabled = true;
  btn.textContent = '低频安全采集中，请稍候...';
  log.style.display = 'block';
  log.textContent = `正在只读采集 [${platforms.join(', ')}]${topic ? ' · Topic: ' + topic : ''} ...`;

  try {
    const res = await api('/api/collect', {
      method: 'POST',
      body: JSON.stringify({ platforms, topic, max_posts, comments_per_post }),
    });
    if (!res.ok) {
      log.textContent = '失败：' + (res.error || '未知错误');
    } else {
      const lines = Object.entries(res.details || {}).map(([p, d]) => `[${p}] ${d.status}: ${d.message}`);
      lines.push(`\n汇总：抓到 ${res.raw_total} 条原始评论 → 清洗去重后新增 ${res.added} 条进入待初筛池。`);
      log.textContent = lines.join('\n');
      switchView('staging');
      await refreshState();
    }
  } finally {
    btn.disabled = false;
    btn.textContent = '安全采集到待初筛池';
  }
}

async function runImport() {
  const raw_text = document.getElementById('importTextarea').value;
  const platform = document.getElementById('importPlatform').value;
  const log = document.getElementById('importLog');
  log.style.display = 'block';
  const res = await api('/api/import', {
    method: 'POST',
    body: JSON.stringify({ raw_text, platform }),
  });
  log.textContent = `解析 ${res.raw_total} 行 → 新增 ${res.added} 条进入待初筛池。`;
  document.getElementById('importTextarea').value = '';
  switchView('staging');
  await refreshState();
}

async function clearStaging() {
  if (!confirm('确认清空待初筛池？（已入库的正式语料不受影响）')) return;
  await api('/api/staging/clear', { method: 'POST', body: '{}' });
  await refreshState();
}

async function openSampleModal() {
  document.getElementById('sampleModal').classList.add('open');
  loadSample();
}
function closeSampleModal() {
  document.getElementById('sampleModal').classList.remove('open');
}
async function loadSample() {
  const pre = document.getElementById('samplePre');
  pre.textContent = '抽样中...';
  const res = await api('/api/sample');
  pre.textContent = res.rendered || '正式语料库目前为空，请先通过至少 1 条样例。';
}

// ── 账号登录管理弹窗逻辑 ──────────────────────────────────────────
let AUTH_PLAT = 'zhihu';
let AUTH_MODE = 'cookie';
let QR_TIMER = null;
const PLAT_HOME = {
  zhihu: 'https://www.zhihu.com',
  bilibili: 'https://www.bilibili.com',
  xhs: 'https://www.xiaohongshu.com',
  tieba: 'https://tieba.baidu.com',
  hupu: 'https://bbs.hupu.com/bxj-hot',
};

function openAuthModal(plat) {
  AUTH_PLAT = plat || 'zhihu';
  document.getElementById('authModal').classList.add('open');
  document.getElementById('authResultBox').style.display = 'none';
  document.getElementById('cookieInput').value = '';
  renderAuthModal();
}

function closeAuthModal() {
  document.getElementById('authModal').classList.remove('open');
  stopQrPoll();
}

function stopQrPoll() {
  if (QR_TIMER) {
    clearInterval(QR_TIMER);
    QR_TIMER = null;
  }
}

function selectAuthPlat(plat) {
  AUTH_PLAT = plat;
  stopQrPoll();
  document.getElementById('authResultBox').style.display = 'none';
  document.getElementById('cookieInput').value = '';
  document.getElementById('qrImgWrap').style.display = 'none';
  // 小红书默认切到二维码模式
  AUTH_MODE = (plat === 'xhs') ? 'qr' : 'cookie';
  renderAuthModal();
}

function switchAuthMode(mode) {
  AUTH_MODE = mode;
  stopQrPoll();
  renderAuthModal();
}

function renderAuthModal() {
  if (!STATE) return;
  const tabs = document.getElementById('authPlatTabs');
  tabs.innerHTML = STATE.platforms.map(p => {
    const st = STATE.auth_status[p] || {};
    const dotCls = st.logged_in ? 'ok' : (st.anonymous_ok ? 'anon' : 'warn');
    const active = p === AUTH_PLAT ? 'active' : '';
    return `<button class="tab-btn ${active}" onclick="selectAuthPlat('${p}')"><span class="dot ${dotCls}" style="margin-right:5px;"></span>${p}</button>`;
  }).join('');

  const st = STATE.auth_status[AUTH_PLAT] || {};
  document.getElementById('authPlatDesc').textContent = `当前状态：${st.note || ''}`;

  document.getElementById('authTabCookie').classList.toggle('active', AUTH_MODE === 'cookie');
  document.getElementById('authTabQr').classList.toggle('active', AUTH_MODE === 'qr');
  document.getElementById('authPaneCookie').style.display = AUTH_MODE === 'cookie' ? '' : 'none';
  document.getElementById('authPaneQr').style.display = AUTH_MODE === 'qr' ? '' : 'none';

  const homeUrl = PLAT_HOME[AUTH_PLAT] || '#';
  if (AUTH_PLAT === 'xhs') {
    document.getElementById('cookieGuide').innerHTML =
      `小红书使用浏览器持久化 Profile（<code>data/feeds-profile/xhs</code>），请切换到右侧「📱 二维码扫码登录」Tab 管理登录态。`;
  } else {
    document.getElementById('cookieGuide').innerHTML =
      `1. 打开 <a href="${homeUrl}" target="_blank" rel="noopener" style="color:var(--accent);">${homeUrl}</a> 并确认已登录；<br>` +
      `2. 按 <code>F12</code> → 切到 <b>Network（网络）</b> → 按 <code>F5</code> 刷新；<br>` +
      `3. 点最上面的主域名请求 → 右侧 <b>Request Headers</b> 中找到 <code>cookie:</code> → 复制整串粘到下方保存。`;
  }

  const qrNote = document.getElementById('qrNote');
  const btnQr = document.getElementById('btnStartQr');
  if (AUTH_PLAT !== 'zhihu' && AUTH_PLAT !== 'xhs') {
    qrNote.innerHTML = `<code>${AUTH_PLAT}</code> 暂不支持二维码扫码登录，请使用左侧「📋 粘贴浏览器 Cookie」。`;
    btnQr.disabled = true;
  } else if (!STATE.playwright_available) {
    qrNote.innerHTML =
      `当前 Python 环境未检测到 <code>playwright</code>，无法启动内置扫码登录。<br>` +
      `你可以在终端执行 <code>pip install playwright &amp;&amp; playwright install chromium</code> 后重启工作台；` +
      (AUTH_PLAT === 'zhihu' ? `或者直接切到左侧「📋 粘贴浏览器 Cookie」免依赖登录。` : ``);
    btnQr.disabled = true;
  } else {
    qrNote.innerHTML = `点击下方按钮后，后台只读打开 <code>${AUTH_PLAT}</code> 登录页并截取二维码，用手机 App 扫码即可自动保存登录态。`;
    btnQr.disabled = false;
  }
}

function showAuthResult(msg) {
  const box = document.getElementById('authResultBox');
  box.style.display = 'block';
  box.textContent = msg;
}

async function savePlatformCookie() {
  if (AUTH_PLAT === 'xhs') {
    showAuthResult('小红书请使用「二维码扫码登录」Tab（持久化浏览器 Profile）。');
    return;
  }
  const raw_cookie = document.getElementById('cookieInput').value;
  if (!raw_cookie.trim()) {
    showAuthResult('请先粘贴浏览器 Cookie 内容。');
    return;
  }
  const res = await api('/api/auth/cookie', {
    method: 'POST',
    body: JSON.stringify({ platform: AUTH_PLAT, raw_cookie }),
  });
  document.getElementById('cookieInput').value = '';
  showAuthResult(res.ok ? res.message : ('保存失败：' + (res.error || '未知错误')));
  await refreshState();
  renderAuthModal();
}

async function clearPlatformCookie() {
  if (AUTH_PLAT === 'xhs') {
    showAuthResult('小红书持久化目录请手动清理 data/feeds-profile/xhs。');
    return;
  }
  const res = await api('/api/auth/clear', {
    method: 'POST',
    body: JSON.stringify({ platform: AUTH_PLAT }),
  });
  showAuthResult(res.ok ? res.message : ('清除失败：' + (res.error || '未知错误')));
  await refreshState();
  renderAuthModal();
}

async function testPlatformAuth() {
  showAuthResult(`正在发送单次只读请求测试 ${AUTH_PLAT} 登录态...`);
  const res = await api('/api/auth/test', {
    method: 'POST',
    body: JSON.stringify({ platform: AUTH_PLAT }),
  });
  showAuthResult((res.ok ? '✅ ' : '⚠️ ') + (res.message || res.error || '未知结果'));
}

async function startQrLogin() {
  stopQrPoll();
  document.getElementById('qrImgWrap').style.display = 'none';
  showAuthResult(`正在启动 ${AUTH_PLAT} 扫码登录...`);
  const res = await api('/api/auth/qr/start', {
    method: 'POST',
    body: JSON.stringify({ platform: AUTH_PLAT }),
  });
  if (!res.ok) {
    showAuthResult('无法启动：' + (res.error || '未知错误'));
    return;
  }
  showAuthResult(res.message);
  QR_TIMER = setInterval(async () => {
    const st = await api(`/api/auth/qr/status?platform=${encodeURIComponent(AUTH_PLAT)}`);
    showAuthResult(`[${st.status}] ${st.message}`);
    if (st.qr_ready) {
      const wrap = document.getElementById('qrImgWrap');
      wrap.style.display = 'block';
      document.getElementById('qrImg').src = `/api/auth/qr/image?platform=${encodeURIComponent(AUTH_PLAT)}&t=${Date.now()}`;
    }
    if (st.status === 'success' || st.status === 'failed') {
      stopQrPoll();
      await refreshState();
      renderAuthModal();
    }
  }, 2500);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function escapeAttr(s) { return escapeHtml(s); }
function escapeJs(s) { return String(s).replace(/['\\]/g, '\\$&'); }

refreshState();
</script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="启动本地语料获取与初筛 Web 工作台")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    parser.add_argument("--corpus", type=Path, default=cc.DEFAULT_OUT_PATH, help="语料库 JSON 路径")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    state = WorkbenchState(corpus_path=args.corpus)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    url = f"http://{args.host}:{args.port}"
    print(f"Isla 语料获取与初筛工作台已启动: {url}")
    print(f"语料库文件: {args.corpus}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止工作台。")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
