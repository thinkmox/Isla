"""扫码登录工具（night27-xhs-browser）：QR 截图 → owner 手机扫 →
cookie 落持久化 profile。

用法（服务器本地跑，headful/headless 均可）：
    python -m feeds.login --platform xhs [--profile-dir 自定义]
    python -m feeds.login --platform zhihu

流程：打开登录页 → 全页截图落 QR 截图文件（owner 从服务器取图手
机扫码）→ 轮询登录 cookie（xhs=web_session / zhihu=z_c0）出现或
超时 → 成功即 cookie 已在持久化 profile（launch_persistent_context
同一目录后续抓取直接复用，无需重复登录）。

纪律：本工具只做登录与读 cookie，**绝不**实现任何平台互动；登录
动作是 owner 本人的账号行为（扫码在 owner 手机上完成），工具自身
不碰验证码——出现验证码即提示人工介入，绝不自动解。

Playwright 延迟 import（依赖只在 feeds 独立 venv）；轮询判定与路
径解析为纯函数可离线测。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from feeds.xhs import PLATFORMS, profile_dir  # noqa: E402

# 登录页与登录成功 cookie 标记（以实际可用为准，适配器内隔离）
LOGIN_URLS = {
    "xhs": "https://www.xiaohongshu.com",
    "zhihu": "https://www.zhihu.com/signin",
}
LOGIN_COOKIE_MARKERS = {
    "xhs": "web_session",
    "zhihu": "z_c0",
}
QR_SUFFIX = "login-qr.png"

# 轮询参数（扫码是人的动作，给足窗口；绝不代扫）
POLL_INTERVAL_S = 3.0
DEFAULT_TIMEOUT_S = 180.0


def logged_in(cookies: list[dict], platform: str,
              baseline_value: str = "") -> bool:
    """cookie 列表 → 是否已登录（含登录标记 cookie 且非空值）。

    baseline_value：登录前采集的标记 cookie 值（run 启动页加载后采
    集）。小红书对匿名访客也发 web_session（38 字符追踪会话）——只
    判「存在且非空」会把匿名态误报为已登录（night27 上线当晚实测踩
    坑），真实登录的判据是**值相对基线发生变化**。知乎 z_c0 匿名态
    不存在（基线为空串），基线判据天然兼容两平台。
    """
    marker = LOGIN_COOKIE_MARKERS.get(platform)
    if not marker:
        raise ValueError(f"未知平台: {platform!r}（须为 {PLATFORMS}）")
    for cookie in cookies or []:
        if str(cookie.get("name") or "") != marker:
            continue
        value = str(cookie.get("value") or "").strip()
        if value and value != str(baseline_value or "").strip():
            return True
    return False


def qr_path(platform: str, profile: str | Path) -> Path:
    """QR 截图落点：<profile 目录旁>/night27-login-<platform>.png。"""
    path = profile_dir(platform) if profile is None \
        else Path(profile)
    return Path(path).parent / f"night27-{platform}-{QR_SUFFIX}"


def run(platform: str, profile: str | Path | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        poll_s: float = POLL_INTERVAL_S, headless: bool = True) -> bool:
    """打开登录页 → QR 截图 → 轮询登录成功 → 报告（不打印任何
    cookie 内容）。返回是否登录成功。"""
    from playwright.sync_api import sync_playwright

    profile_path = Path(profile) if profile is not None \
        else profile_dir(platform)
    profile_path.mkdir(parents=True, exist_ok=True)
    screenshot = qr_path(platform, profile_path)
    deadline = time.monotonic() + float(timeout_s)

    from feeds.xhs import _UA
    with sync_playwright() as p:
        browser = p.chromium.launch_persistent_context(
            user_data_dir=str(profile_path), headless=headless,
            user_agent=_UA, viewport={"width": 1280, "height": 800})
        page = browser.pages[0] if browser.pages else browser.new_page()
        page.goto(LOGIN_URLS[platform], timeout=30000,
                  wait_until="domcontentloaded")
        page.wait_for_timeout(2500)
        # 基线在出码前采集：登录判据=标记 cookie 值相对基线变化
        # （小红书匿名访客也发 web_session，只判存在会误报——night27
        # 上线当晚实测踩坑后修复）
        baseline = next(
            (str(c.get("value") or "")
             for c in page.context.cookies()
             if str(c.get("name") or "")
             == LOGIN_COOKIE_MARKERS[platform]), "")
        page.screenshot(path=str(screenshot), full_page=True)
        print(f"[login] QR 截图已落盘：{screenshot}")
        print(f"[login] 请用 owner 手机扫码完成登录"
              f"（平台={platform}，轮询窗口 {timeout_s:.0f}s）")
        try:
            while time.monotonic() < deadline:
                if logged_in(page.context.cookies(), platform,
                             baseline_value=baseline):
                    print(f"[login] 登录成功：cookie 已落 profile "
                          f"{profile_path}")
                    return True
                time.sleep(poll_s)
        finally:
            browser.close()
    print("[login] 超时未登录（cookie 未落 profile；重跑本工具重试，"
          "绝不自动重试硬闯）")
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="feeds 扫码登录工具：QR 截图→owner 扫码→cookie 落"
                    " profile（只登录，零平台互动）")
    parser.add_argument("--platform", required=True, choices=PLATFORMS,
                        help="平台：xhs | zhihu")
    parser.add_argument("--profile-dir", default=None,
                        help="持久化 profile 目录（缺省 "
                             "data/feeds-profile/<platform>）")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S,
                        help="扫码轮询窗口秒数（默认 180）")
    parser.add_argument("--headful", action="store_true",
                        help="有头模式（本机调试用；服务器默认 headless）")
    args = parser.parse_args(argv)
    ok = run(args.platform, profile=args.profile_dir,
             timeout_s=args.timeout, headless=not args.headful)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
