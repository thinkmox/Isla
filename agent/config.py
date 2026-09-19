"""
配置加载模块
从 config.json 读取配置，支持 ${ENV_VAR} 格式的环境变量插值。
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
# 内置 OpenAI 兼容服务的 base_url 预设
_PRESETS: dict[str, str] = {
    "qwen":    "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "openai":   "https://api.openai.com/v1",
}

@dataclass
class Config:
    provider: str           # "qwen" | "deepseek" | "openai" | 自定义名
    model: str
    api_key: str
    system_prompt: str
    max_tokens: int = 8192
    max_iterations: int = 10
    base_url: str | None = None     # 内置预设或显式指定
    # fallback 模型（night11 r11-empty-retry-fallback）：主模型调用失败
    # （provider 瞬态重试耗尽后）时改用 fallback 模型再试一轮，与主模型
    # 共用 api_key；fallback_base_url 空则沿用主 base_url。空串=不启用
    # （默认关，默认配置下行为零回归）
    fallback_model: str = ""
    fallback_base_url: str = ""
    db_path: str = "./data/isla.db"  # 会话事件存储（sqlite）路径
    # embedding（图记忆）：均有默认，api_key 留空则真正调用时才报错
    embedding_model: str = "text-embedding-v4"
    embedding_dimensions: int = 1024
    embedding_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    embedding_api_key: str = ""
    # 图记忆小节（opt9-memory-config）：json 原样存取，缺省 = 全默认
    memory: dict = field(default_factory=dict)
    # shell 工具开关（night10 安全轮 sec10-shell-gate）：默认关——演练
    # 证明模型可被聊天内容诱导执行任意命令（NOTES/
    # security-exercise-20260919.md 第一幕），shell 仅在显式开启时注册；
    # 升级用户依赖 shell 需在 config 显式置 true
    enable_shell_tool: bool = False
    # 主动推送（opt9-push-tool）：默认关——防模型滥发，目标合法性靠
    # 渠道 allow_from 与显式开启
    enable_push_tool: bool = False
    # compaction（长对话压缩）：均有默认，数值参考
    context_window_tokens: int = 32768
    compaction_soft_limit_ratio: float = 0.74
    compaction_keep_recent_tokens: int = 20000
    compaction_summary_max_tokens: int = 8192
    # Markdown 整理：每 K 个完成回合触发一次（0 或负数 = 不触发）
    consolidation_every_turns: int = 10
    # Web 渠道（E4）：仅监听本机回环地址，本机单用户
    web_host: str = "127.0.0.1"
    web_port: int = 8000
    # 真 delta 渲染（opt9-web-delta）：唯一默认开的开关——delta 帧只在
    # provider 流式时产生，非流式路径天然无 delta 帧（零回归）
    web_stream_delta: bool = True
    # 渠道分发（E5）：分片渲染开关默认关——E4 直连行为与全部门禁零回归
    delivery_sharded: bool = False
    delivery_delta_bytes: int = 4096
    # Telegram 渠道（E6）：token 留空 = 拒绝启动（fail-closed，Bot API 无 token 无法工作）
    telegram_bot_token: str = ""
    telegram_allow_from: list = field(default_factory=list)  # 空 = 放行所有（原 _is_allowed 同语义）
    telegram_poll_timeout: int = 50
    telegram_send_interval_s: float = 2.0
    # live-edit 边生成边编辑（opt9-tg-live-edit）：默认关——开启后
    # 首 delta 发占位消息、节流编辑、final 替换为全文
    telegram_live_edit: bool = False
    # HTML 渲染（opt9-tg-markdown）：默认关——开启后出站走受控
    # Markdown→HTML 转换 + parse_mode=HTML，解析失败纯文本回退
    telegram_markdown: bool = False
    # 群聊（opt9-tg-groups）：群 chat id 白名单（空=群聊一律忽略=现状）；
    # bot username 用于群内 @ 判定（空=群消息一律忽略）
    telegram_allow_groups: list = field(default_factory=list)
    telegram_bot_username: str = ""
    # durable 出站账本（opt9-im-delivery）：默认关——data/inbox-telegram.db
    telegram_delivery: bool = False
    # QQ 渠道（E7）：ws_url/bot_uin 留空 = 拒绝启动（fail-closed——无 WS 地址
    # 无法工作；群聊 @ 判断与白名单根需要 bot QQ 号）
    qq_ws_url: str = ""             # NapCat OneBot v11 正向 WS 地址
    qq_access_token: str = ""       # 可选，NapCat access_token（走 URL query）
    qq_bot_uin: str = ""            # bot QQ 号
    qq_allow_from: list = field(default_factory=list)  # 空 = 放行所有（公开 bot 必须配置）
    qq_groups: list = field(default_factory=list)      # list[dict]：{group_id, allow_from, require_at}
    # 入站图片下载存档（opt9-qq-images）：默认关——关 = 只剥 CQ 码不下载（现状）
    qq_images: bool = False
    # durable 出站账本（opt9-im-delivery）：默认关——data/inbox-qq.db
    qq_delivery: bool = False
    # QQ 官方机器人渠道（E8）：app_id/secret 留空 = 拒绝启动（fail-closed——
    # 无凭据无法认证 q.qq.com 开放平台）
    qqbot_app_id: str = ""          # q.qq.com 开放平台 AppID
    qqbot_client_secret: str = ""   # q.qq.com 开放平台 AppSecret
    qqbot_allow_from: list = field(default_factory=list)  # user_openid 白名单，空 = 放行所有（公开 bot 必须配置）
    # 直播流式预览（opt9-qqbot-preview）：默认关——开启后 delta 节流
    # （1.5s/120 字符）逐帧 stream_messages，终帧 is_final 全文替换
    qqbot_stream_preview: bool = False
    # durable 出站账本（opt9-im-delivery）：默认关——data/inbox-qqbot.db
    qqbot_delivery: bool = False

    @classmethod
    def load(cls, path: str | Path = "config.json") -> Config:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        provider = data["provider"]
        api_key = _resolve(data.get("api_key", ""))

        # base_url 优先级：显式配置 > 内置预设 > None（Anthropic 不需要）
        base_url = data.get("base_url") or _PRESETS.get(provider)

        return cls(
            provider=provider,
            model=data["model"],
            api_key=api_key,
            system_prompt=data.get("system_prompt", "You are a helpful assistant."),
            max_tokens=data.get("max_tokens", 8192),
            max_iterations=data.get("max_iterations", 10),
            base_url=base_url,
            fallback_model=data.get("fallback_model", ""),
            fallback_base_url=data.get("fallback_base_url", ""),
            db_path=data.get("db_path", "./data/isla.db"),
            embedding_model=data.get("embedding_model", "text-embedding-v4"),
            embedding_dimensions=data.get("embedding_dimensions", 1024),
            embedding_base_url=data.get(
                "embedding_base_url",
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
            ),
            embedding_api_key=_resolve(data.get("embedding_api_key", "")),
            memory=dict(data.get("memory", {})),
            enable_shell_tool=data.get("enable_shell_tool", False),
            enable_push_tool=data.get("enable_push_tool", False),
            context_window_tokens=data.get("context_window_tokens", 32768),
            compaction_soft_limit_ratio=data.get("compaction_soft_limit_ratio", 0.74),
            compaction_keep_recent_tokens=data.get("compaction_keep_recent_tokens", 20000),
            compaction_summary_max_tokens=data.get("compaction_summary_max_tokens", 8192),
            consolidation_every_turns=data.get("consolidation_every_turns", 10),
            web_host=data.get("web_host", "127.0.0.1"),
            web_port=data.get("web_port", 8000),
            web_stream_delta=data.get("web_stream_delta", True),
            delivery_sharded=data.get("delivery_sharded", False),
            delivery_delta_bytes=data.get("delivery_delta_bytes", 4096),
            telegram_bot_token=data.get("telegram_bot_token", ""),
            telegram_allow_from=list(data.get("telegram_allow_from", [])),
            telegram_poll_timeout=data.get("telegram_poll_timeout", 50),
            telegram_send_interval_s=data.get("telegram_send_interval_s", 2.0),
            telegram_live_edit=data.get("telegram_live_edit", False),
            telegram_markdown=data.get("telegram_markdown", False),
            telegram_allow_groups=list(data.get("telegram_allow_groups", [])),
            telegram_bot_username=data.get("telegram_bot_username", ""),
            telegram_delivery=data.get("telegram_delivery", False),
            qq_ws_url=data.get("qq_ws_url", ""),
            qq_access_token=data.get("qq_access_token", ""),
            qq_bot_uin=data.get("qq_bot_uin", ""),
            qq_allow_from=list(data.get("qq_allow_from", [])),
            qq_groups=list(data.get("qq_groups", [])),
            qq_images=data.get("qq_images", False),
            qq_delivery=data.get("qq_delivery", False),
            qqbot_app_id=data.get("qqbot_app_id", ""),
            qqbot_client_secret=data.get("qqbot_client_secret", ""),
            qqbot_allow_from=list(data.get("qqbot_allow_from", [])),
            qqbot_stream_preview=data.get("qqbot_stream_preview", False),
            qqbot_delivery=data.get("qqbot_delivery", False),
        )


def _resolve(value: str) -> str:
    """将 ${VAR_NAME} 替换为对应环境变量值"""
    return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), m.group(0)), value)
