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
    # 技能目录小节（night23-skills-loader）：{enabled, builtin_dir,
    # workspace_dir}——enabled 默认 False 不装配（零回归，enable_shell_tool
    # 先例：显式开启才生效）；strict 校验见 agent.skills.skills_config_from_dict
    skills: dict = field(default_factory=dict)
    # MCP 服务器小节（night23-mcp-client）：{servers: [{name, command,
    # env?, timeout?, allowed_tools?}]}——空/缺省不装配（零回归同 skills）；
    # strict 校验见 agent.mcp.config.mcp_config_from_dict；config 声明的
    # 命令即信任边界（owner 显式启用），allowed_tools 可再收窄工具面
    mcp: dict = field(default_factory=dict)
    # shell 工具开关（night10 安全轮 sec10-shell-gate）：默认关——演练
    # 证明模型可被聊天内容诱导执行任意命令（NOTES/
    # security-exercise-20260919.md 第一幕），shell 仅在显式开启时注册；
    # 升级用户依赖 shell 需在 config 显式置 true
    enable_shell_tool: bool = False
    # 主动推送（opt9-push-tool）：默认关——防模型滥发，目标合法性靠
    # 渠道 allow_from 与显式开启
    enable_push_tool: bool = False
    # 连续失败自报警目标（night11 r11-self-alarm）：需为已启用渠道的
    # 合法 chat_id（如 qqbot + c2c:xxx，路由复用 OutboundMessage.chat_id
    # 机制）且在渠道白名单内；连续失败达阈值告警、冷却 30 分钟。
    # 空=不启用（默认关）
    alarm_channel: str = ""
    alarm_chat_id: str = ""
    # 外部插件目录（night12 plug12-contract）：非空时经 importlib 加载
    # 目录内单文件插件（目录不存在=静默零加载，外部插件恒注册在内置
    # 之后）；内置功能不受此键控制。空=不加载（默认配置零回归）
    plugins_dir: str = ""
    # 主动推送调度（night13 sched13-instant）：三键默认=保守关——
    # schedule_targets 为目标白名单（元素 "channel:chat_id"）：build_agent
    # 仅在非空时装配 scheduler 插件（schedule/list/cancel 工具面上架、
    # timer 循环启动、Alert 副通道接线），空 = 不装配（调度工具面不
    # 可见，零回归）；白名单外目标的创建与触发一律拒绝。
    # schedule_cooldown_seconds 为两次主动消息的最小全局间隔（Alert 类
    # 豁免，见 sched13-alert）；0 = 关闭全局冷却（owner 指示 2026-09-23，
    # 原 3600——"17:20 之谜"即冷却 defer 所致，改由每日上限兜底）；
    # schedule_daily_cap 为全局每日主动发送上限（不含 Alert 豁免通道，
    # scheduler 与 wake 共享记账；达限任务 defer 到次日零点不丢；
    # 0=不设上限，校验特例同 wake_daily_cap）；schedule_db_path 为
    # durable 调度任务库（sqlite，重启必恢复）
    schedule_targets: list = field(default_factory=list)
    schedule_cooldown_seconds: int = 0
    schedule_daily_cap: int = 30
    schedule_db_path: str = "data/schedules.db"
    # wake 兴趣池（night14）：默认关——不装配、零投递（装配前提
    # wake_enabled 且 schedule_targets 非空，targets 复用 scheduler
    # 白名单）。wake_daily_cap 为每日主动分享上限（0=不设上限，校验
    # 特例如 consolidation_every_turns）；wake_quiet_hours 静音窗
    # "HH:MM-HH:MM"（支持跨夜如 23:00-08:00，空=不启用；**只约束
    # wake，不约束 scheduler**——instant/digest 是用户主动要求的行
    # 为）；wake_interest_keywords 为标题/摘要命中加成关键词（命中
    # 兴趣 0.8/未命中 0.3，表空=全部中性 0.5）
    wake_enabled: bool = False
    wake_daily_cap: int = 1
    wake_min_interval_seconds: int = 0  # 0/负 = 不限制分享间隔
    wake_quiet_hours: str = ""
    wake_interest_keywords: list = field(default_factory=list)
    # 反回音配额（night27-wake-anti-echo）：每 N 次分享强制 1 条随机
    # 刷低兴趣匹配"意外发现"（回音壁防御，Pariser 2011/Sunstein）。
    # 0/负 = 不启用（校验特例同 wake_daily_cap）；反回音只改分享选
    # 品（选哪个），兴趣三档打分/池阈值/24h 滞留/每日上限/冷却全不动
    wake_serendipity_every: int = 3
    # 滞留门槛（owner 轮后调整 2026-09-29 键化）：内容入箱后须滞留
    # 满 N 小时才可被 wake 分享（冲动抑制——内容至少滞留一段时间才
    # 可能被分享）；0/负 = 不滞留（校验特例同 wake_daily_cap）；默认
    # 24 与原常数 CONTENT_MIN_RESIDENCE_HOURS 一致（零回归）
    wake_residence_hours: int = 24
    # 长对话请求投影、脱水和程序回合隔离
    context_projection_enabled: bool = True
    memory_gate_enabled: bool = True
    context_dehydration_enabled: bool = True
    conversation_isolation_enabled: bool = True
    sidecar_async_enabled: bool = True
    dehydration_high_watermark_tokens: int = 14_000
    dehydration_low_target_tokens: int = 6_000
    dehydration_hot_turns: int = 4
    dehydration_hot_max_tokens: int = 6_500
    dehydration_single_msg_cap_tokens: int = 4_000
    tool_inline_max_tokens: int = 3_500
    # 长对话压缩。配置文件关闭脱水时，未指定的参数回退到旧默认值。
    context_window_tokens: int = 32768
    compaction_soft_limit_ratio: float = 0.74
    compaction_keep_recent_tokens: int = 10_000
    compaction_summary_max_tokens: int = 2048
    compaction_min_saving_tokens: int = 4000
    # Markdown 整理：每 K 个完成回合触发一次（0 或负数 = 不触发）
    consolidation_every_turns: int = 10
    consolidation_max_tokens: int = 8192
    # Web 渠道（E4）：仅监听本机回环地址，本机单用户
    web_host: str = "127.0.0.1"
    web_port: int = 8000
    # web_fetch 可选域名白名单（night11 r11-webfetch-hardening）：空=
    # 不限制（语义照旧）；条目为精确域名，或以点开头（如 .example.com）
    # 时命中其子域。非白名单域名直接错误串不触网
    web_fetch_allow_domains: list = field(default_factory=list)
    # DeepSeek Search API（night34-web-search）：联网搜索工具开关，默认
    # 关（enable_shell_tool 先例：显式开启才装配）。web_search_api_key
    # 留空 = 复用主 api_key（Search 与 chat 同账号同 key 语义）
    web_search_enabled: bool = False
    web_search_api_key: str = ""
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
    # 出站纯文本（night30-markdown-plain）：默认开——LLM 回复的标准
    # Markdown 在官方 QQBot 真机渲染不稳（** 原样漏出、部分客户端不
    # 渲染），发送前受控转纯文本（channels/qqbot_utils.py）；关 =
    # markdown 原文直发（E8 旧行为）
    qqbot_plain_text: bool = True
    # QQ（NapCat OneBot）出站结构化纯文本排版（night32-md-formatter）：
    # 默认开——OneBot 文本消息不渲染 md，与 qqbot 渠道共享同一排版器
    # （channels/qq_text_format.py）；关 = 原文直发（旧行为）
    qq_plain_text: bool = True
    # 思考两键（night15-cot）：默认关——零回归。thinking_enabled 为请求
    # 侧开关（True 时 provider 请求附加 enable_thinking=True 透传，qwen3
    # 类需要、deepseek-reasoner 恒思考无需）；show_thinking 为出站展示
    # 开关（开时思考分片经 bus delta 通道 kind="thinking" 分发，web 前端
    # 可区分、qqbot preview 跳过；关时只 debug 日志）。思考只观测不沉淀
    # （不进 SessionStore/记忆/consolidation），需思考型模型才有产出
    thinking_enabled: bool = False
    show_thinking: bool = False
    # 视觉开关（night15-vision-kernel）：默认关——media 不填或开关关
    # 时消息通路逐字节零回归。开时带 media 的消息经多模态内核下载
    # （urllib：超时 10s/上限 10MB/Content-Type 须 image/*，失败文本
    # 降级绝不抛）转 base64 进 provider 视觉消息；模型须支持视觉输入
    vision_enabled: bool = False
    # shell 两段净化（night25-shell-safety，常规设计 shell_safety/
    # shell_restore 插件保真移植）：默认开——交互命令拦截与 rm→mv 软删
    # 是执行安全面，关态 ShellTool 行为逐位零变化（有测试钉住）；且
    # enable_shell_tool=False（默认）时 ShellTool 不注册，两键天然无效。
    shell_safety_enabled: bool = True
    shell_restore_enabled: bool = True
    # rm 软删目标目录：空 = {config 所在目录}/restore（load 时解析；
    # 原版 env AKASIC_RESTORE_DIR / ~/restore 惯例改 config 键——
    # Windows 无 ~/restore 惯例，目录跟部署走）
    shell_restore_dir: str = ""
    # 命令面开关（night25-commands）：默认开——/undo /status /chatid
    # 在 loop._process 早期拦截（不进 history、不触发记忆/压缩/整合/
    # wake）；关态零拦截零变化（有测试钉住）
    commands_enabled: bool = True
    # subagent 子代理（night25-subagent-kernel）：默认关——模型自我派生
    # turn 属高权能力，owner 生产显式开（enable_shell_tool 先例：关态
    # 零工具零 prompt 面）。subagent_max_active 为 sync+background 合计
    # 并发上限（超限拒绝文案同原版）
    subagent_enabled: bool = False
    subagent_max_active: int = 2
    # 上下文压力收尾门（night25-context-pressure）：默认开——步循环内
    # 上下文估算超阈值即不再发起新工具调用、追加一次收尾请求（原版
    # 1M 窗口 80% 硬编码，Isla 改键化）。context_pressure_window_tokens
    # 不绑定具体模型：owner 按线上模型上下文窗口设置（默认 65536 是
    # 保守值）；context_pressure_ratio 域 (0,1]（=1 即全窗口）。
    # 估算复用 compaction 同一函数（同源，无独立估算器）
    context_pressure_enabled: bool = True
    context_pressure_window_tokens: int = 65536
    context_pressure_ratio: float = 0.8
    # meme 表情包（night25-meme-kernel）：默认关——素材由 owner 投放后
    # 显式开（关态零装饰零 media 零 prompt 块，enable_shell_tool 先例）。
    # memes_dir 指向 manifest.json 与 {tag}/ 图片目录的根，空 = 
    # {workspace}/memes（main 装配点解析）；素材约定见 memes/README.md
    meme_enabled: bool = False
    memes_dir: str = ""
    # 人格演化（night26-self-interest-kernel）：默认关——改自我档案属
    # 高权能力，owner 生产显式开（subagent/enable_shell_tool 先例）。
    # persona_evolution_enabled 开态：SELF 五节 schema（兴趣节）+ wake
    # 兴趣画像读端 + 写入治理；关态逐位零变化（有测试钉住）。
    # persona_drift_watch_enabled：BFI-10 风格五维漂移测量 canary（只测
    # 不改，独立于演化开关；本步先声明，接线归 night26-drift-canary）。
    # VEDA 红线：两键无论开关均不触碰 prompts/VEDA.md 与 memory/VEDA.md，
    # 演化只发生在 memory/SELF.md。
    autonomy_communication_enabled: bool = False
    autonomy_send_enabled: bool = False
    autonomy_attention_enabled: bool = False
    autonomy_update_enabled: bool = False
    user_context_mode: str = "off"
    autonomy_profile_enabled: bool = False
    autonomy_lookup_enabled: bool = False
    autonomy_review_enabled: bool = False
    persona_evolution_enabled: bool = False
    persona_drift_watch_enabled: bool = False
    # 探索闭环（night28-exploration-kernel）：默认关——探索属高权能力，
    # owner 生产显式开（persona_evolution_enabled/enable_shell_tool 先
    # 例）；关态零装配零回归（main 装配门）。exploration_db_path 为
    # 独立 sqlite（不与 eventmail.db 混用）；exploration_daily_cap 为
    # 探索分享独立每日上限（0/负=不设上限，校验特例同 wake_daily_cap；
    # 与 schedule_daily_cap 全局共账本并存，两层各自计数）；
    # exploration_share_mode ∈ {active, passive}——active=积极分享
    # （继承全部主动消息治理），passive=全部后台记录只进候选池（运行
    # 期值校验归插件 fail-loud）；exploration_independent_interest_
    # enabled=自有兴趣轨开关（默认开，低频单独记录不直接改人格）；
    # exploration_min_evidence=复盘产出候选结论的最低证据条数（默认
    # 2；须正整数——0/负=关证据门槛，违背「证据不足不产出候选结论」
    # 语义，校验拒绝 fail-loud）。
    exploration_enabled: bool = False
    exploration_db_path: str = "data/exploration.db"
    exploration_daily_cap: int = 2
    exploration_share_mode: str = "active"
    exploration_independent_interest_enabled: bool = True
    exploration_min_evidence: int = 2
    # 探索搜索节流（owner 2026-09-29 控频）：两次探索搜索（意图驱动
    # 经 execute_intent_search 的抓取）之间的最小间隔分钟数；0/负=
    # 不限（校验特例同 wake_daily_cap）。进程内存计时重启归零如实
    # 声明；与 feeds 定时搜索共查询历史账本与熔断器（search 键）。
    exploration_search_min_interval_minutes: int = 30
    # 心事栈（night29-concern-kernel，主动表达轮）：分享判据换轨的
    # 机械位参数——concern_half_life_hours 为心事优先级指数衰减半衰
    # 期（小时，须正整数，衰减数学要求）；concern_match_threshold 为
    # 字符二元组 Jaccard 相似度命中阈值，域 (0,1]（=0 恒命中/>1 恒
    # 不命中都违背「撞上心事才开口」语义，域校验同
    # compaction_soft_limit_ratio 先例）。本步只登记参数，闸位接线
    # 归 step2 wake 心事闸（expression_v2_enabled）。
    concern_half_life_hours: int = 72
    concern_match_threshold: float = 0.2
    # 主体性表达 v2（night29-wake-expression）：心事闸+主体性模板+
    # 禁总结体机械重试的总开关——默认关=wake 全语义逐位零回归（既有
    # 任务书模板/选品/打分零触）；开启后推送量预期大幅下降属设计
    # （沉默是默认态，owner 已知情）。
    expression_v2_enabled: bool = False
    # 反应记录复用窗口（night29-reaction-record）：同条目反应记录在
    # N 小时内未过期直接复用（先遇见后分享——同条目不重复生成反
    # 应）；过期重新生成（宁可重新生成不可误复用）。须正整数。
    reaction_ttl_hours: int = 72
    # affect 总闸（night29-emotion-state）：情绪埋点/回应度量/自适应
    # 控制器/统一决策日志的共同门——默认关=情绪零记录零装配（零回
    # 归）；开启即影子期（只记日志不改行为，active 归 owner 显式翻
    # 键 pace_shadow，step6）。
    affect_enabled: bool = False
    # 回应归因窗口（night29-responsiveness）：推送后 N 小时内的真实
    # 用户消息计为一次回应（推送注入本身与其它推送按 ε 窗 60s 排
    # 除）。须正整数。
    push_reply_window_hours: int = 24
    # 影子/主动两态（night29-pace-controller）：pace_shadow 默认
    # true=影子（全量计算+决策日志但不改任何行为）；false 且
    # affect_enabled=true 才 active（乘数生效 effective_cap=ceil(
    # base×m)）——active 是 owner 显式翻键，影子期至少一周。
    pace_shadow: bool = True
    # 主体性状态层总闸（PLAN-subjectivity-state）：反应 admission 落
    # self_states、ConcernStack 读取 active/simmering、复盘建状态、
    # 表达后 mark_expressed 与回应记录的共同门——默认关=状态层零装
    # 配零回归；自然表达器另受下一键独立控制。
    self_state_enabled: bool = False
    # 自然表达器总闸（PLAN-subjectivity-state 阶段 3）：wake/探索分
    # 享默认路径换 self_expression 自然生成 + 发送前机械质量检查
    # （拒绝=不发送不重写，生成异常回退旧模板）；默认关=既有模板路
    # 径逐位同旧（SHARE_TEMPLATE 降级为关态路径/开态回退）。
    natural_expression_enabled: bool = False
    expression_style_corpus_path: str = "data/expression_corpus.json"
    expression_style_sample_count: int = 2
    # 状态衰减窗口（PLAN-subjectivity-audit-fix P1）：self_state_
    # stale_hours 为 active/simmering 久置转 fading 的窗口（小时）；
    # self_state_drop_hours 为 fading 久置转 dropped 的窗口（小时）。
    # 均须正整数；wake tick 每周期恰一次 fade_expired 消费。
    self_state_stale_hours: int = 72
    self_state_drop_hours: int = 168
    # 历史时间锚（night32-time-anchor）：默认开——user 消息进史前按
    # 基准（本会话上一次 user append）注入 [今天 YYYY-MM-DD] 跨日锚
    # 或 [距上条消息 N 小时 M 分] 间隔标记，堵生产实证的叙事惯性虚构
    # 时钟；关 = 逐字节同旧。history_gap_marker_minutes 为间隔标记
    # 阈值（分钟），0 = 禁用间隔标记只留日期锚（负数校验拒绝）
    history_time_markers_enabled: bool = True
    history_gap_marker_minutes: int = 30
    # 采样护栏（night32b-md-fix）：可选键——缺省/null = 请求不携带该
    # 参数（服务端默认，语义零变化），显式配置才透传给 provider。生
    # 产实证的重复退化（逐字加粗循环冲满 8192 token 截断）需要频率
    # 惩罚类刹车；域校验 temperature ∈ [0,2]、frequency_penalty ∈
    # [-2,2]（OpenAI 兼容域）
    llm_temperature: float | None = None
    llm_frequency_penalty: float | None = None
    persona_v2_enabled: bool = False
    persona_v2_db_path: str = "data/persona.db"
    persona_v2_exploration_enabled: bool = False
    persona_v2_exploration_daily_cap: int = 2
    persona_v2_exploration_share_enabled: bool = False
    persona_v2_exploration_share_daily_cap: int = 1
    persona_v2_exploration_share_cooldown_seconds: int = 14400
    persona_v2_exploration_quiet_hours: str = ""

    @classmethod
    def load(cls, path: str | Path = "config.json") -> Config:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        # 全键校验（night11 r11-config-schema）：插值/构造前 fail-loud
        _validate(data)

        provider = data["provider"]
        api_key = _resolve(data.get("api_key", ""))

        # base_url 优先级：显式配置 > 内置预设 > None（Anthropic 不需要）
        base_url = data.get("base_url") or _PRESETS.get(provider)

        dehydration_enabled = data.get("context_dehydration_enabled", True)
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
            skills=dict(data.get("skills", {})),
            mcp=dict(data.get("mcp", {})),
            enable_shell_tool=data.get("enable_shell_tool", False),
            enable_push_tool=data.get("enable_push_tool", False),
            alarm_channel=data.get("alarm_channel", ""),
            alarm_chat_id=data.get("alarm_chat_id", ""),
            plugins_dir=data.get("plugins_dir", ""),
            schedule_targets=list(data.get("schedule_targets", [])),
            schedule_cooldown_seconds=data.get("schedule_cooldown_seconds", 0),
            schedule_daily_cap=data.get("schedule_daily_cap", 30),
            schedule_db_path=data.get("schedule_db_path", "data/schedules.db"),
            wake_enabled=data.get("wake_enabled", False),
            wake_daily_cap=data.get("wake_daily_cap", 1),
            wake_min_interval_seconds=data.get("wake_min_interval_seconds", 0),
            wake_quiet_hours=data.get("wake_quiet_hours", ""),
            wake_interest_keywords=list(data.get("wake_interest_keywords", [])),
            wake_serendipity_every=data.get("wake_serendipity_every", 3),
            wake_residence_hours=data.get("wake_residence_hours", 24),
            context_window_tokens=data.get("context_window_tokens", 32768),
            compaction_soft_limit_ratio=data.get("compaction_soft_limit_ratio", 0.74),
            context_projection_enabled=data.get("context_projection_enabled", True),
            memory_gate_enabled=data.get("memory_gate_enabled", True),
            context_dehydration_enabled=dehydration_enabled,
            conversation_isolation_enabled=data.get("conversation_isolation_enabled", True),
            sidecar_async_enabled=data.get("sidecar_async_enabled", True),
            dehydration_high_watermark_tokens=data.get(
                "dehydration_high_watermark_tokens", cls.dehydration_high_watermark_tokens),
            dehydration_low_target_tokens=data.get(
                "dehydration_low_target_tokens", cls.dehydration_low_target_tokens),
            dehydration_hot_turns=data.get("dehydration_hot_turns", cls.dehydration_hot_turns),
            dehydration_hot_max_tokens=data.get(
                "dehydration_hot_max_tokens", cls.dehydration_hot_max_tokens),
            dehydration_single_msg_cap_tokens=data.get(
                "dehydration_single_msg_cap_tokens", cls.dehydration_single_msg_cap_tokens),
            tool_inline_max_tokens=data.get("tool_inline_max_tokens", cls.tool_inline_max_tokens),
            compaction_keep_recent_tokens=data.get(
                "compaction_keep_recent_tokens", cls.compaction_keep_recent_tokens if dehydration_enabled else 20_000),
            compaction_summary_max_tokens=data.get(
                "compaction_summary_max_tokens", cls.compaction_summary_max_tokens if dehydration_enabled else 8192),
            compaction_min_saving_tokens=data.get(
                "compaction_min_saving_tokens", cls.compaction_min_saving_tokens if dehydration_enabled else 0),
            consolidation_every_turns=data.get("consolidation_every_turns", 10),
            consolidation_max_tokens=data.get("consolidation_max_tokens", 8192),
            web_host=data.get("web_host", "127.0.0.1"),
            web_port=data.get("web_port", 8000),
            web_fetch_allow_domains=list(data.get("web_fetch_allow_domains", [])),
            web_search_enabled=data.get("web_search_enabled", False),
            web_search_api_key=_resolve(data.get("web_search_api_key", "")),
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
            qqbot_plain_text=data.get("qqbot_plain_text", True),
            qq_plain_text=data.get("qq_plain_text", True),
            thinking_enabled=data.get("thinking_enabled", False),
            show_thinking=data.get("show_thinking", False),
            vision_enabled=data.get("vision_enabled", False),
            shell_safety_enabled=data.get("shell_safety_enabled", True),
            shell_restore_enabled=data.get("shell_restore_enabled", True),
            # 空键/缺省保持空串（与 config.example.json 对齐不变式）；
            # {config 所在目录}/restore 的解析在 main.build_agent 装配点
            shell_restore_dir=data.get("shell_restore_dir", ""),
            commands_enabled=data.get("commands_enabled", True),
            subagent_enabled=data.get("subagent_enabled", False),
            subagent_max_active=data.get("subagent_max_active", 2),
            context_pressure_enabled=data.get("context_pressure_enabled", True),
            context_pressure_window_tokens=data.get(
                "context_pressure_window_tokens", 65536),
            context_pressure_ratio=data.get("context_pressure_ratio", 0.8),
            meme_enabled=data.get("meme_enabled", False),
            memes_dir=data.get("memes_dir", ""),
            autonomy_communication_enabled=data.get("autonomy_communication_enabled", False),
            autonomy_send_enabled=data.get("autonomy_send_enabled", False),
            autonomy_attention_enabled=data.get("autonomy_attention_enabled", False),
            autonomy_update_enabled=data.get("autonomy_update_enabled", False),
            user_context_mode=data.get("user_context_mode", "off"),
            autonomy_profile_enabled=data.get("autonomy_profile_enabled", False),
            autonomy_lookup_enabled=data.get("autonomy_lookup_enabled", False),
            autonomy_review_enabled=data.get("autonomy_review_enabled", False),
            persona_evolution_enabled=data.get("persona_evolution_enabled", False),
            persona_drift_watch_enabled=data.get("persona_drift_watch_enabled", False),
            persona_v2_enabled=data.get("persona_v2_enabled", False),
            persona_v2_db_path=data.get("persona_v2_db_path", "data/persona.db"),
            persona_v2_exploration_enabled=data.get("persona_v2_exploration_enabled", False),
            persona_v2_exploration_daily_cap=data.get("persona_v2_exploration_daily_cap", 2),
            persona_v2_exploration_share_enabled=data.get("persona_v2_exploration_share_enabled", False),
            persona_v2_exploration_share_daily_cap=data.get("persona_v2_exploration_share_daily_cap", 1),
            persona_v2_exploration_share_cooldown_seconds=data.get("persona_v2_exploration_share_cooldown_seconds", 14400),
            persona_v2_exploration_quiet_hours=data.get("persona_v2_exploration_quiet_hours", ""),
            exploration_enabled=data.get("exploration_enabled", False),
            exploration_db_path=data.get("exploration_db_path", "data/exploration.db"),
            exploration_daily_cap=data.get("exploration_daily_cap", 2),
            exploration_share_mode=data.get("exploration_share_mode", "active"),
            exploration_independent_interest_enabled=data.get(
                "exploration_independent_interest_enabled", True),
            exploration_min_evidence=data.get("exploration_min_evidence", 2),
            exploration_search_min_interval_minutes=data.get(
                "exploration_search_min_interval_minutes", 30),
            concern_half_life_hours=data.get("concern_half_life_hours", 72),
            concern_match_threshold=data.get("concern_match_threshold", 0.2),
            expression_v2_enabled=data.get("expression_v2_enabled", False),
            reaction_ttl_hours=data.get("reaction_ttl_hours", 72),
            affect_enabled=data.get("affect_enabled", False),
            push_reply_window_hours=data.get(
                "push_reply_window_hours", 24),
            pace_shadow=data.get("pace_shadow", True),
            self_state_enabled=data.get("self_state_enabled", False),
            natural_expression_enabled=data.get(
                "natural_expression_enabled", False),
            expression_style_corpus_path=data.get(
                "expression_style_corpus_path", "data/expression_corpus.json"),
            expression_style_sample_count=data.get(
                "expression_style_sample_count", 2),
            self_state_stale_hours=data.get("self_state_stale_hours", 72),
            self_state_drop_hours=data.get("self_state_drop_hours", 168),
            history_time_markers_enabled=data.get(
                "history_time_markers_enabled", True),
            history_gap_marker_minutes=data.get(
                "history_gap_marker_minutes", 30),
            llm_temperature=data.get("llm_temperature"),
            llm_frequency_penalty=data.get("llm_frequency_penalty"),
        )


def _resolve(value: str) -> str:
    """将 ${VAR_NAME} 替换为对应环境变量值"""
    return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), m.group(0)), value)


# ── 全键类型/范围校验（night11 r11-config-schema）────────────────
# fail-loud：错值在加载期聚合报出，不再裸 .get 静默吞（对齐 night9
# memory 小节 memory_config_from_dict 先例）。未知键继续忽略（向前
# 兼容——外部配置可含本表之外的键）。仅校验原始 data dict 中**存在**
# 的键（缺省键走默认值，不校验）。

_BOOL_KEYS = (
    "enable_shell_tool", "enable_push_tool", "web_stream_delta",
    "web_search_enabled",
    "delivery_sharded", "telegram_live_edit", "telegram_markdown",
    "telegram_delivery", "qq_images", "qq_delivery",
    "qqbot_stream_preview", "qqbot_delivery", "qqbot_plain_text",
    "qq_plain_text",
    "wake_enabled",
    "thinking_enabled", "show_thinking", "vision_enabled",
    "shell_safety_enabled", "shell_restore_enabled", "commands_enabled",
    "subagent_enabled", "context_pressure_enabled", "meme_enabled",
    "autonomy_communication_enabled", "autonomy_send_enabled", "autonomy_attention_enabled", "autonomy_update_enabled", "autonomy_profile_enabled", "autonomy_lookup_enabled", "autonomy_review_enabled", "persona_evolution_enabled", "persona_drift_watch_enabled",
    "exploration_enabled", "exploration_independent_interest_enabled",
    "persona_v2_enabled", "persona_v2_exploration_enabled",
    "persona_v2_exploration_share_enabled",
    "expression_v2_enabled", "affect_enabled", "pace_shadow",
    "self_state_enabled", "natural_expression_enabled",
    "history_time_markers_enabled",
    "context_projection_enabled", "context_dehydration_enabled", "memory_gate_enabled",
    "conversation_isolation_enabled", "sidecar_async_enabled",
)
# 正整数键（consolidation_every_turns / wake_daily_cap /
# wake_min_interval_seconds / wake_serendipity_every / schedule_cooldown_seconds /
# schedule_daily_cap / exploration_daily_cap / wake_residence_hours /
# exploration_search_min_interval_minutes 除外：0/负数 = 不触发/不设
# 上限/关闭反回音/关闭冷却/探索分享不设上限/不滞留/探索搜索不限速，
# 见字段注释）
_INT_KEYS = (
    "max_tokens", "max_iterations", "embedding_dimensions",
    "telegram_poll_timeout", "web_port", "context_window_tokens",
    "compaction_keep_recent_tokens", "compaction_summary_max_tokens",
    "compaction_min_saving_tokens", "dehydration_high_watermark_tokens",
    "dehydration_low_target_tokens", "dehydration_hot_turns",
    "dehydration_hot_max_tokens", "dehydration_single_msg_cap_tokens", "tool_inline_max_tokens",
    "consolidation_every_turns", "consolidation_max_tokens", "delivery_delta_bytes",
    "schedule_cooldown_seconds", "schedule_daily_cap", "wake_daily_cap",
    "subagent_max_active", "context_pressure_window_tokens",
    "wake_min_interval_seconds", "wake_serendipity_every", "exploration_daily_cap",
    "exploration_min_evidence", "wake_residence_hours",
    "exploration_search_min_interval_minutes", "concern_half_life_hours",
    "reaction_ttl_hours", "push_reply_window_hours",
    "self_state_stale_hours", "self_state_drop_hours",
    "expression_style_sample_count",
    "persona_v2_exploration_daily_cap", "persona_v2_exploration_share_daily_cap",
    "persona_v2_exploration_share_cooldown_seconds",
)
_LIST_KEYS = (
    "telegram_allow_from", "telegram_allow_groups", "qq_allow_from",
    "qq_groups", "qqbot_allow_from", "web_fetch_allow_domains",
    "schedule_targets", "wake_interest_keywords",
)
_STR_KEYS = (
    "system_prompt", "base_url", "embedding_model", "embedding_base_url",
    "embedding_api_key", "web_search_api_key", "db_path", "web_host",
    "telegram_bot_token",
    "telegram_bot_username", "fallback_model", "fallback_base_url",
    "qq_ws_url", "qq_access_token", "qq_bot_uin", "alarm_channel",
    "alarm_chat_id", "plugins_dir", "schedule_db_path",
    "wake_quiet_hours", "shell_restore_dir", "memes_dir",
    "exploration_db_path", "exploration_share_mode",
    "expression_style_corpus_path",
    "persona_v2_db_path", "persona_v2_exploration_quiet_hours",
)
_FLOAT_KEYS = ("telegram_send_interval_s", "concern_match_threshold")


def _validate(data: dict) -> None:
    """原始 config dict 的全键类型/范围校验：违规聚合一次抛 ValueError，
    消息逐条含 config.<键名> 与期望类型与实际类型名。api_key 等凭据键
    不做类型校验之外的范围检查（本表未列）。"""
    errors: list[str] = []
    if data.get('user_context_mode', 'off') not in ('off','shadow','active'):
        errors.append('user_context_mode must be off, shadow or active')
    if data.get("persona_v2_enabled") and data.get("autonomy_profile_enabled"):
        errors.append("persona_v2_enabled cannot be combined with legacy autonomy_profile_enabled")
    if data.get("persona_v2_exploration_enabled") and not data.get("persona_v2_enabled"):
        errors.append("persona_v2_exploration_enabled requires persona_v2_enabled")
    if data.get('user_context_mode', 'off') != 'off' and not (
        data.get('autonomy_profile_enabled') or data.get('persona_v2_enabled')
    ):
        errors.append('user context requires autonomy_profile_enabled')
    if data.get('autonomy_update_enabled') and not (data.get('autonomy_profile_enabled') and data.get('autonomy_review_enabled')):
        errors.append('autonomy_update_enabled requires autonomy_profile_enabled and autonomy_review_enabled')
    if data.get('autonomy_attention_enabled') and not data.get('autonomy_profile_enabled'):
        errors.append('autonomy_attention_enabled requires autonomy_profile_enabled')
    if data.get('autonomy_send_enabled') and not data.get('autonomy_communication_enabled'):
        errors.append('autonomy_send_enabled requires autonomy_communication_enabled')
    if data.get('autonomy_communication_enabled') and not (data.get('expression_v2_enabled') and data.get('natural_expression_enabled') and data.get('schedule_targets')):
        errors.append('autonomy_communication_enabled requires expression_v2_enabled, natural_expression_enabled and schedule_targets')
    if data.get('autonomy_profile_enabled') and (data.get('wake_enabled') or data.get('exploration_enabled')) and not data.get('autonomy_communication_enabled'):
        errors.append('managed proactive sources require autonomy_communication_enabled; autonomy_send_enabled may remain false')

    for key in _BOOL_KEYS:
        if key in data and not isinstance(data[key], bool):
            errors.append(
                f"config.{key} 期望 bool，实际 {type(data[key]).__name__}")

    for key in _INT_KEYS:
        if key in data:
            v = data[key]
            # bool 是 int 子类，显式排除（True/False 不是合法的 int 配置值）
            if isinstance(v, bool) or not isinstance(v, int):
                errors.append(
                    f"config.{key} 期望 int，实际 {type(v).__name__}")
            elif key in ("compaction_min_saving_tokens", "persona_v2_exploration_daily_cap",
                         "persona_v2_exploration_share_daily_cap",
                         "persona_v2_exploration_share_cooldown_seconds"):
                if v < 0:
                    errors.append(f"config.{key} 期望非负整数，实际 {v!r}")
            elif (key not in ("consolidation_every_turns", "wake_daily_cap",
                              "wake_min_interval_seconds",
                              "wake_serendipity_every",
                              "schedule_cooldown_seconds",
                              "schedule_daily_cap",
                              "exploration_daily_cap",
                              "wake_residence_hours",
                              "exploration_search_min_interval_minutes",
                              "expression_style_sample_count")
                  and v <= 0):
                errors.append(f"config.{key} 期望正整数，实际 {v!r}")

    if "compaction_soft_limit_ratio" in data:
        v = data["compaction_soft_limit_ratio"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < 1:
            errors.append(
                "config.compaction_soft_limit_ratio 期望 0<r<1 的 int/float，"
                f"实际 {type(v).__name__}({v!r})")

    # 压力比率域 (0,1]（=1 即全窗口，合法——与 compaction 开区间不同）
    if "context_pressure_ratio" in data:
        v = data["context_pressure_ratio"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= 1:
            errors.append(
                "config.context_pressure_ratio 期望 0<r<=1 的 int/float，"
                f"实际 {type(v).__name__}({v!r})")

    # 心事匹配阈值域 (0,1]（night29-concern-kernel：=0 恒命中/>1 恒
    # 不命中，都违背「撞上心事才开口」语义——域校验与类型校验分离，
    # compaction_soft_limit_ratio 先例）
    if "concern_match_threshold" in data:
        v = data["concern_match_threshold"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= 1:
            errors.append(
                "config.concern_match_threshold 期望 0<t<=1 的 int/float，"
                f"实际 {type(v).__name__}({v!r})")

    # 历史间隔标记阈值（night32-time-anchor）：非负整数，0 = 禁用间
    # 隔标记只留日期锚（合法终态）；负数违背「分钟阈值」语义拒绝
    # fail-loud。不入 _INT_KEYS（那里正整数强制与本键 0 合法冲突）
    if "history_gap_marker_minutes" in data:
        v = data["history_gap_marker_minutes"]
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            errors.append(
                "config.history_gap_marker_minutes 期望非负 int"
                f"（0=禁用间隔标记），实际 {type(v).__name__}({v!r})")

    # 采样护栏（night32b-md-fix）：可选键——null/缺省 = 不发送；显式
    # 值域 temperature [0,2]、frequency_penalty [-2,2]（OpenAI 兼容
    # 域），bool 排除，非数值拒绝
    for _key, _low, _high in (
        ("llm_temperature", 0, 2),
        ("llm_frequency_penalty", -2, 2),
    ):
        if _key in data and data[_key] is not None:
            v = data[_key]
            if (isinstance(v, bool) or not isinstance(v, (int, float))
                    or not _low <= v <= _high):
                errors.append(
                    f"config.{_key} 期望 {_low}~{_high} 的 number 或 null"
                    f"，实际 {type(v).__name__}({v!r})")

    for key in _LIST_KEYS:
        if key in data and not isinstance(data[key], list):
            errors.append(
                f"config.{key} 期望 list，实际 {type(data[key]).__name__}")

    for key in _STR_KEYS:
        if key in data:
            v = data[key]
            if key == "base_url" and v is None:
                continue  # null = 未配置，沿用内置预设（既有语义）
            if not isinstance(v, str):
                errors.append(
                    f"config.{key} 期望 str，实际 {type(v).__name__}")

    for key in _FLOAT_KEYS:
        if key in data:
            v = data[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                errors.append(
                    f"config.{key} 期望 int/float，实际 {type(v).__name__}")

    if "memory" in data and not isinstance(data["memory"], dict):
        errors.append(
            f"config.memory 期望 dict，实际 {type(data['memory']).__name__}")

    if "skills" in data and not isinstance(data["skills"], dict):
        errors.append(
            f"config.skills 期望 dict，实际 {type(data['skills']).__name__}")

    if "mcp" in data and not isinstance(data["mcp"], dict):
        errors.append(
            f"config.mcp 期望 dict，实际 {type(data['mcp']).__name__}")

    if errors:
        raise ValueError(
            f"config 校验失败（{len(errors)} 处）：\n" + "\n".join(errors))
