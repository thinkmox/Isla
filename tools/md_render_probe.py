"""md 渲染探针（night32-md-formatter step4.1，owner 目测挂起点）。

向指定 qqbot C2C 直发 6 条样张（POST /v2/users/{openid}/messages，
msg_type=2 markdown），供 owner 在手机端目测裁决该 bot 的平台
markdown 渲染权限——代码侧无法判定，探针实证不走猜：

  ① 原始 markdown（主样张原貌）
  ② night30 纯文本输出（现生产行为对照）
  ③ night32 结构化排版输出（升级后行为，运行时经排版内核现算）
  ④ 标题/粗体/列表样张（原始 markdown）
  ⑤ 表格/代码样张（原始 markdown）
  ⑥ 混合长样张（原始 markdown）

样张内容与发送清单逐条落 jsonl（含 API 回执/错误原文）供对账。
**本工具只负责发送与留痕，不判断渲染结果**——运行后显式暂停，等
owner 回报六条样张各「渲染/不渲染」，再走 step5 分叉（分支 A=翻
qqbot_plain_text=false 直发；分支 B=排版器默认生效）。

用法：
  python tools/md_render_probe.py <c2c_openid> [--config config.json]
                                  [--log data/md-render-probe-<ts>.jsonl]

openid 须为 owner 自己的 C2C openid（allow_from 白名单内）。全部离线
可测：QQBotApi transport 注入假实现（tests/test_night32_md_probe.py）。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from channels.qq_text_format import markdown_to_plain  # noqa: E402
from channels.qqbot_api import QQBotApi, QQBotApiError  # noqa: E402

# 主样张：覆盖标题/粗体/列表/表格/代码/引用/链接/删除线的受控子集
MASTER_MD = """## 今日分享：强化学习的奖励错设

今天读到一篇讲 **reward hacking** 的文章，核心观点：

- 模型会找 *奖励函数* 的漏洞
- 参考 [这篇论文](https://example.com/rm)
- 结论：~~奖励即目标~~ 奖励只是代理

> 摘要：代理目标偏移是对齐的核心难题。

| 方法 | 效果 |
|---|---|
| RLHF | 中等 |
| RLAIF | 更好 |

```python
reward = compute_reward(trajectory)
```

以上就是今天的分享——有问题随时问！"""

# ② night30 纯文本（现生产行为的对照样张；以 HEAD 旧版转换器对主样
# 张的实际输出逐字节对齐，非手工转写）
NIGHT30_FLAT = """今日分享：强化学习的奖励错设

今天读到一篇讲 reward hacking 的文章，核心观点：

• 模型会找 奖励函数 的漏洞
• 参考 这篇论文（https://example.com/rm）
• 结论：奖励即目标 奖励只是代理

摘要：代理目标偏移是对齐的核心难题。

方法  效果

RLHF  中等
RLAIF  更好

reward = compute_reward(trajectory)

以上就是今天的分享——有问题随时问！"""

SAMPLE_HEADINGS = """# 一级标题样张
## 二级标题样张

**加粗一句话**，然后 *斜体一句*，以及 ~~删除线~~ 与 `行内码`。

- 第一项
- 第二项
  - 嵌套子项
1. 有序第一
2. 有序第二"""

SAMPLE_TABLE_CODE = """| 名称 | 数值 | 备注 |
|---|---|---|
| alpha | 1.5 | 基线 |
| beta | 2.0 | 改进版 |

```python
def greet(name):
    return f"你好, {name}"
```

`pip install isla` 或访问 [文档](https://example.com/docs)。"""

SAMPLE_MIXED_LONG = """**本周小结**（2026-10-12）

## 一、记忆系统

召回冻结已修复：311 节点图单次扩散 ~0.1s，heap 上限 20 万条。

| 指标 | 修复前 | 修复后 |
|---|---|---|
| 耗时 | 40-60s | ~1s |
| 内存 | 3-4GB | ~20MB |

## 二、表达链路

- 沉默是默认态（v2 设计如此）
- 质量检查拒绝 = 不发送
- [决策日志](https://example.com/log) 留痕可查

> 引用一句测试的话。

```json
{"enabled": true, "mode": "structured"}
```

——完——"""


def build_samples() -> "list[tuple[str, str]]":
    """六条样张（label, content）；③运行时经排版内核现算（发送字节
    以 jsonl 留痕为准，不靠手工对齐）。"""
    return [
        ("①原始markdown", MASTER_MD),
        ("②night30纯文本", NIGHT30_FLAT),
        ("③night32结构化", markdown_to_plain(MASTER_MD)),
        ("④标题粗体列表", SAMPLE_HEADINGS),
        ("⑤表格代码", SAMPLE_TABLE_CODE),
        ("⑥混合长样张", SAMPLE_MIXED_LONG),
    ]


async def run_probe(
    api: QQBotApi,
    openid: str,
    log_path: Path,
    *,
    interval_s: float = 1.2,
    clock=time.time,
) -> "list[dict]":
    """顺序直发六条样张并逐条落 jsonl；返回逐条结果摘要。

    API 失败只记录不中断（owner 目测以实际到达为准）；日志首行为
    manifest（目标/样张清单/起止时刻）。
    """
    samples = build_samples()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    started = datetime.now().isoformat(timespec="seconds")
    with log_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({
            "type": "manifest",
            "target": openid,
            "samples": [label for label, _ in samples],
            "started_at": started,
        }, ensure_ascii=False) + "\n")
        for i, (label, content) in enumerate(samples, 1):
            row: dict = {
                "no": i, "label": label, "msg_type": 2,
                "content": content, "sent_at": datetime.now().isoformat(
                    timespec="seconds"),
            }
            try:
                resp = await api.send_c2c_message(
                    openid, content, msg_seq=i)
                row["ok"] = True
                row["resp"] = resp
                print(f"[probe] {label} -> 发送成功")
            except QQBotApiError as e:
                row["ok"] = False
                row["error"] = str(e)
                print(f"[probe] {label} -> 发送失败: {e}")
            except Exception as e:  # 网络层异常同样只记录
                row["ok"] = False
                row["error"] = f"{type(e).__name__}: {e}"
                print(f"[probe] {label} -> 发送异常: {e}")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            results.append(row)
            if i < len(samples) and interval_s > 0:
                await asyncio.sleep(interval_s)
    print(f"[probe] 清单与回执已落 {log_path}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="qqbot C2C markdown 渲染探针（发送 6 条样张供目测）")
    parser.add_argument("openid", help="目标 C2C openid（owner 本人）")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--log", default="")
    parser.add_argument("--interval", type=float, default=1.2)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from agent.config import Config

    cfg = Config.load(args.config)
    if not cfg.qqbot_app_id or not cfg.qqbot_client_secret:
        print("[probe] config 缺 qqbot_app_id / qqbot_client_secret，无法发送")
        return 2
    if cfg.qqbot_allow_from and args.openid not in cfg.qqbot_allow_from:
        print("[probe] openid 不在 qqbot_allow_from 白名单内，拒绝发送")
        return 2

    log_path = (
        Path(args.log) if args.log else
        Path("data") / f"md-render-probe-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    api = QQBotApi(
        app_id=cfg.qqbot_app_id, client_secret=cfg.qqbot_client_secret)

    print(f"[probe] 目标 openid={args.openid}（六条样张，间隔 {args.interval}s）")
    print("[probe] 发送完成后请逐条目测：渲染 / 不渲染（step5 分叉依据）")
    results = asyncio.run(run_probe(api, args.openid, log_path,
                                    interval_s=args.interval))
    ok = sum(1 for r in results if r.get("ok"))
    print(f"[probe] 完成：{ok}/{len(results)} 条发送成功")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
