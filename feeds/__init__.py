"""feeds 主动上网供池服务（night27-feed-kernel 起）。

独立服务面：知乎/小红书三模式抓取（热榜/搜索/随机刷）→ 条目正常化
（机械提取零 LLM）→ EventMailStore 进料 → wake 既有消费面分享。

设计锚（PLAN-night27 第 0 节）：供池是原料层不是人格层；抓取层纯机
械零 LLM，注入攻击须连过 wake 筛选与用户对话两道闸才及人格面；只
读不互动红线——绝不点赞/评论/关注/发布/私信。

依赖纪律：httpx/playwright 只进 feeds/requirements.txt（独立 venv），
主仓 requirements.txt 零变化；主 venv 跑离线 pytest 时对这类依赖一
律延迟 import（真实抓取归 deploy 后 owner 验收）。
"""
