"""首例自建 MCP server：QQ音乐热歌榜（night23-mcp-qqmusic）。

stdlib-only（urllib POST JSON + Referer 必带，无第三方依赖，Python 3.9
可跑），stdio MCP server：换行分隔 JSON-RPC（initialize / tools/list /
tools/call 最小实现），与 agent/mcp/client.py 对拍，亦可供任何标准
MCP stdio 客户端使用。

工具 hot_songs：{top_n?: int 默认 10} → QQ音乐巅峰榜·流行指数榜前 N 的
「排名. 歌名 - 歌手」文本列表（u.y.qq.com/cgi-bin/musicu.fcg 的
musicToplist.ToplistInfoServer/GetToplist 调用形态，社区公开接口）。

ISLA_QQMUSIC_FIXTURE=path 指向 JSON 文件时走 fixture（原始 API 响应
形态），离线测试用，不发真实请求。
--selftest [top_n]：不经 MCP 帧直接抓一次榜单打印（受控实跑/服务器
冒烟入口，自带计时）。
"""
from __future__ import annotations

import json
import os
import sys
import time
from urllib import request as _urlrequest
from urllib.error import URLError

API_URL = "https://u.y.qq.com/cgi-bin/musicu.fcg"
REFERER = "https://y.qq.com/"
TOP_ID = 4          # 巅峰榜·流行指数
HTTP_TIMEOUT = 10   # 单次 HTTP 超时（秒）
MAX_N = 100

TOOLS = [
    {
        "name": "hot_songs",
        "description": (
            "获取 QQ 音乐巅峰榜（流行指数榜）当前前 N 首热歌，"
            "返回「排名. 歌名 - 歌手」文本列表"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "top_n": {
                    "type": "integer",
                    "description": "返回条数（1-100），默认 10",
                    "minimum": 1,
                    "maximum": 100,
                },
            },
        },
    },
]


def _toplist_request_body(top_n: int) -> dict:
    # 实测（2026-09-24）：GetToplist 已返回 500005 参数错误，现役形态为
    # 同模块 GetDetail（topId=4 巅峰榜·流行指数，period 空=当前期）
    return {
        "comm": {"ct": 24, "cv": 0},
        "req_1": {
            "module": "musicToplist.ToplistInfoServer",
            "method": "GetDetail",
            "param": {"topId": TOP_ID, "offset": 0, "num": top_n,
                      "period": ""},
        },
    }


def fetch_raw_response(top_n: int) -> dict:
    """真实请求：POST JSON，Referer 必带（缺 Referer 会被拒绝）。"""
    data = json.dumps(_toplist_request_body(top_n)).encode("utf-8")
    req = _urlrequest.Request(
        API_URL, data=data, method="POST",
        headers={
            "Content-Type": "application/json",
            "Referer": REFERER,
            "User-Agent": "Mozilla/5.0 (compatible; isla-mcp-qqmusic/1.0)",
        },
    )
    with _urlrequest.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _load_source(top_n: int):
    fixture = os.environ.get("ISLA_QQMUSIC_FIXTURE", "")
    if fixture:
        with open(fixture, encoding="utf-8") as f:
            return json.load(f)
    return fetch_raw_response(top_n)


def parse_toplist(raw, top_n: int) -> str:
    """容错解析榜单响应 → 「排名. 歌名 - 歌手」文本（fixture=原始响应，
    亦接受裸歌曲列表）。解析不出结构/空榜抛 RuntimeError。"""
    if not isinstance(raw, (dict, list)):
        raise RuntimeError(f"不支持的响应形态: {type(raw).__name__}")
    if isinstance(raw, list):
        songs = raw
    else:
        data = (raw.get("req_1") or {})
        if not isinstance(data, dict):
            raise RuntimeError("req_1.data 结构异常")
        data = data.get("data") or {}
        songs = data.get("songInfoList")
        if songs is None and isinstance(data.get("data"), dict):
            songs = data["data"].get("songInfoList")
        if songs is None:
            raise RuntimeError(
                f"响应中找不到 songInfoList（顶层键: {sorted(raw)[:8]}）")
    if not isinstance(songs, list) or not songs:
        raise RuntimeError("榜单为空或结构异常")
    lines = []
    for i, song in enumerate(songs[: max(1, min(int(top_n), MAX_N))], 1):
        if not isinstance(song, dict):
            lines.append(f"{i}. {song}")
            continue
        title = song.get("title") or song.get("name") or "（未知歌名）"
        singer = song.get("singer") or []
        if isinstance(singer, str):
            names = singer
        elif isinstance(singer, list):
            names = "、".join(
                s.get("name", "") for s in singer
                if isinstance(s, dict) and s.get("name"))
        else:
            names = ""
        line = f"{i}. {title}" + (f" - {names}" if names else "")
        lines.append(line)
    return "\n".join(lines)


def clamp_top_n(value) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = 10
    return max(1, min(n, MAX_N))


def tool_hot_songs(arguments: dict) -> str:
    """工具实现：fixture 或真实接口 → 文本榜单。异常向上抛由调用方
    包装为 isError 结果。"""
    top_n = clamp_top_n(arguments.get("top_n"))
    return parse_toplist(_load_source(top_n), top_n)


# ── MCP stdio 帧处理 ─────────────────────────────────────────────

def handle_message(msg: dict) -> dict | None:
    """处理一条 JSON-RPC 请求；通知返回 None。"""
    method = msg.get("method")
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg.get("id"),
            "result": {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "isla-qqmusic", "version": "1.0"},
            },
        }
    if method in ("notifications/initialized", None):
        return None
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg.get("id"),
                "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if name != "hot_songs":
            return {"jsonrpc": "2.0", "id": msg.get("id"),
                    "error": {"code": -32601,
                              "message": f"未知工具: {name}"}}
        try:
            text = tool_hot_songs(arguments)
            is_error = False
        except Exception as exc:  # 接口失效/超时/解析失败 → isError 结果
            text = f"获取榜单失败: {exc}"
            is_error = True
        return {"jsonrpc": "2.0", "id": msg.get("id"), "result": {
            "content": [{"type": "text", "text": text}],
            "isError": is_error,
        }}
    if "id" in msg:
        return {"jsonrpc": "2.0", "id": msg.get("id"),
                "error": {"code": -32601, "message": f"未知方法: {method}"}}
    return None


def serve() -> int:
    """stdio 主循环：逐行读 JSON-RPC，逐行写响应（flush 必须跟手）。"""
    for raw in sys.stdin.buffer:
        line = raw.decode("utf-8").strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(msg, dict):
            continue
        out = handle_message(msg)
        if out is not None:
            sys.stdout.buffer.write(
                (json.dumps(out, ensure_ascii=False) + "\n").encode("utf-8"))
            sys.stdout.buffer.flush()
    return 0


def selftest(top_n: int) -> int:
    """受控实跑入口：不经 MCP 帧，直接抓榜单打印 + 计时（timeout 护栏
    由外部调用方挂）。"""
    start = time.monotonic()
    try:
        text = tool_hot_songs({"top_n": top_n})
    except Exception as exc:
        print(f"SELFTEST_FAIL: {exc}", file=sys.stderr)
        return 1
    elapsed = time.monotonic() - start
    print(f"SELFTEST_OK top_n={top_n} elapsed={elapsed:.2f}s")
    print(text)
    return 0


def main(argv: list[str]) -> int:
    if argv and argv[0] == "--selftest":
        n = clamp_top_n(argv[1]) if len(argv) > 1 else 10
        return selftest(n)
    return serve()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
