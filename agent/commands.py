"""night25-commands：/undo /status /chatid 命令面（toy 切片）。

常规设计 plugins/plugin_undo（会话回滚）、plugins/setup_helper（/chatid）、
plugins/status_commands（运行态汇总）的语义等价重建：
- /undo：删会话事件末轮（末尾 assistant + 其前最近 user）+ 驱逐内存
  会话（下次消息从事件库重建，后续消息不重放被删轮）。**toy 降级**：
  记忆不回滚（原版 undo_by_message_sources 等价物挂账 night26+），
  回执如实声明；压缩 checkpoint 越过删除区间时拒绝（fail-loud）。
- /status：运行态汇总 fail-open——version/uptime/model/跟踪会话数/
  调度任务数/信箱未读/wake 候选池，读不到一律 n/a 不抛。
- /chatid：返回 channel:chat_id（owner 配置 schedule_targets 白名单
  用，setup_helper 语义的 Isla 键名版）。

命令在 loop._process 早期拦截：不进 history、不触发记忆/压缩/整合/
wake，直返回执 OutboundMessage；回执以 assistant 事件落库保持渠道
回放一致（声明）。
"""
from __future__ import annotations

import time
from pathlib import Path

# 命令面（toy 切片：仅三命令；dashboard/SQLite 面板半壁不移植）
COMMANDS = ("/undo", "/status", "/chatid")

# /undo 回执文案
UNDO_STORE_MISSING = "撤销失败：会话存储不可用。"
UNDO_EMPTY = "没有可撤销的上一轮对话。"


def normalize_command(content: str) -> str:
    """首词规范化（原版 _normalize_command 逐字）：strip → 首词小写 →
    @后缀剥离（telegram 群 @bot 场景）。"""
    parts = (content or "").strip().split(maxsplit=1)
    if not parts:
        return ""
    head = parts[0].lower()
    if "@" in head:
        head = head.split("@", 1)[0]
    return head


def match_command(content: str) -> "str | None":
    """命中命令返回规范名；非命令返回 None（调用方透传原消息）。"""
    head = normalize_command(content)
    return head if head in COMMANDS else None


def undo_checkpoint_rejected(source_from_seq: int) -> str:
    """checkpoint 越过删除区间的 fail-loud 回执。"""
    return (
        "无法撤销：该轮对话已进入压缩摘要"
        f"（checkpoint 已覆盖 seq≤{source_from_seq} 的历史，摘要与事件"
        "不再一一对应）。"
    )


def undo_ok_text() -> str:
    """成功回执（toy 降级如实声明：记忆不回滚）。"""
    return (
        "已撤销上一轮对话。\n"
        "删除消息：2 条\n"
        "注意：记忆未回滚（记忆面撤销挂账后续版本）。"
    )


def chatid_reply(channel: str, chat_id: "str | None") -> str:
    """setup_helper 语义的 Isla 版：channel:chat_id（schedule_targets
    白名单元素格式）。"""
    cid = chat_id or "（未知）"
    return (
        f"你的 chat_id 是：{channel}:{cid}\n"
        "将它填入 config 的 schedule_targets 白名单即可开启主动推送：\n"
        f'["{channel}:{cid}"]'
    )


# ── /status：运行态汇总（fail-open：单源异常只降级 n/a） ──────────

def _read_version() -> str:
    # deploy.sh 写 <部署目录>/VERSION（服务 cwd = 部署目录）；本地 dev
    # 无此文件 → n/a
    text = Path("VERSION").read_text(encoding="utf-8").strip()
    return text or "n/a"


def _find_plugin(loop, cls):
    for plugin in loop._plugins.plugins:
        if isinstance(plugin, cls):
            return plugin
    return None


def _scheduler_pending(loop) -> str:
    from agent.plugins.builtin.scheduler_plugin import SchedulerPlugin
    plugin = _find_plugin(loop, SchedulerPlugin)
    if plugin is None:
        return "n/a"
    return str(len(plugin.list_jobs(enabled_only=True)))


def _eventmail_unread(loop) -> str:
    from agent.plugins.builtin.scheduler_plugin import SchedulerPlugin
    plugin = _find_plugin(loop, SchedulerPlugin)
    store = getattr(plugin, "_eventmail", None) if plugin is not None else None
    if store is None:
        return "n/a"
    return str(len(store.unsettled_content()))


def _wake_pool(loop) -> str:
    """wake 候选池规模：与 wake 评估输入同源（eventmail 未结算内容）。"""
    from agent.plugins.builtin.wake_plugin import WakePlugin
    plugin = _find_plugin(loop, WakePlugin)
    store = getattr(plugin, "_eventmail", None) if plugin is not None else None
    if store is None:
        return "n/a"
    return str(len(store.unsettled_content()))


def _fmt_uptime(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, s = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{s:02d}s"
    hours, m = divmod(minutes, 60)
    return f"{hours}h{m:02d}m"


def status_reply(loop) -> str:
    """运行态汇总：单源 fail-open（读不到/异常一律 n/a，绝不抛）。"""
    def uptime() -> str:
        return _fmt_uptime(time.monotonic() - loop.created_at_monotonic)

    sources = (
        ("版本", _read_version),
        ("运行时长", uptime),
        ("模型", lambda: str(loop.model)),
        ("跟踪会话数", lambda: str(len(loop._history))),
        ("调度任务（启用）", lambda: _scheduler_pending(loop)),
        ("信箱未读", lambda: _eventmail_unread(loop)),
        ("wake 候选池", lambda: _wake_pool(loop)),
    )
    lines = ["当前运行状态："]
    for label, source in sources:
        try:
            value = str(source())
        except Exception:
            value = "n/a"
        lines.append(f"{label}：{value or 'n/a'}")
    return "\n".join(lines)
