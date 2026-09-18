"""QQ 渠道工具层（E7，语义等价重建）。

语义来源：常规设计 infra/channels/group_filter.py 的
_CQ_AT_RE/_is_at_bot/strip_at_segments/DefaultGroupFilter +
qq_channel.py 的 _extract_cq_images/_GROUP_PREFIX。Isla 不下载图片
（纯文本化：只取文本，URL 列表不返回），群过滤同步等价。
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# chat_id 约定：私聊 = user_id 数字串；群聊 = "gqq:{group_id}"（会话按群共享）
GROUP_PREFIX = "gqq:"

# CQ 码 AT 格式：[CQ:at,qq=<qq_id>]（照原 _CQ_AT_RE）
CQ_AT_RE = re.compile(r"\[CQ:at,qq=(\d+)[^\]]*\]")
# CQ 码图片格式：[CQ:image,...]（照原 _extract_cq_images 剥离用正则语义）
CQ_IMAGE_RE = re.compile(r"\[CQ:image[^\]]*\]")


def is_at_bot(raw_message: str, bot_uin: str) -> bool:
    """检查消息中是否包含 @Bot 的 CQ 码（照原 _is_at_bot）。"""
    return any(qq == bot_uin for qq in CQ_AT_RE.findall(raw_message))


def strip_at_segments(raw_message: str) -> str:
    """去掉消息中所有 AT CQ 码，返回干净的文本内容（照原名）。"""
    return CQ_AT_RE.sub("", raw_message).strip()


def extract_text(raw_message: str) -> str:
    """纯文本化：先剥图片码再剥 AT 码后 strip。

    与原 _extract_cq_images 的差异：只取文本，URL 列表不返回
    （Isla 不下载图片进附件通道）。
    """
    text = CQ_IMAGE_RE.sub("", raw_message)
    text = CQ_AT_RE.sub("", text)
    return text.strip()


# 图片 CQ 码内的 url 参数（值到下一个逗号或右括号为止；不做 URL 解码）
_CQ_URL_RE = re.compile(r"[,\[]url=([^,\]]+)")


def extract_image_urls(raw_message: str) -> list[str]:
    """按出现顺序抽出图片 CQ 码的 url 参数（opt9-qq-images）。

    URL 原样返回（不解码）；无图片码或无 url 参数返回空列表。
    """
    urls: list[str] = []
    for match in CQ_IMAGE_RE.finditer(raw_message):
        m = _CQ_URL_RE.search(match.group(0))
        if m:
            urls.append(m.group(1))
    return urls


def group_chat_id(group_id: str) -> str:
    """群聊 chat_id：'gqq:{group_id}'。"""
    return f"{GROUP_PREFIX}{group_id}"


def parse_group_chat_id(chat_id: str) -> str | None:
    """gqq: 前缀则返回 group_id，否则 None（私聊 chat_id 不是群）。"""
    if chat_id.startswith(GROUP_PREFIX):
        return chat_id[len(GROUP_PREFIX):]
    return None


@dataclass
class QQGroupCfg:
    """群配置（默认值照原 QQGroupConfig）。"""

    group_id: str
    allow_from: list = field(default_factory=list)  # 空 = 群内放行所有
    require_at: bool = True                          # 默认须 @bot 才处理


def parse_groups(raw: list[dict] | None) -> dict[str, QQGroupCfg]:
    """config 的 list[dict]（键 group_id/allow_from/require_at）按
    group_id 索引；缺省字段用默认值。"""
    groups: dict[str, QQGroupCfg] = {}
    for item in raw or []:
        cfg = QQGroupCfg(
            group_id=str(item.get("group_id", "")),
            allow_from=[str(u) for u in item.get("allow_from", [])],
            require_at=bool(item.get("require_at", True)),
        )
        groups[cfg.group_id] = cfg
    return groups


def group_should_process(
    cfg: QQGroupCfg,
    user_id,
    raw_message: str,
    bot_uin: str,
) -> bool:
    """照原 DefaultGroupFilter.should_process 同步等价：

    1. 群内白名单非空且发送者不在其中 → False（空 = 放行所有）；
    2. require_at 且消息未 @bot → False。
    """
    user_id = str(user_id)
    if cfg.allow_from and user_id not in cfg.allow_from:
        logger.debug(
            "[group_filter] 拒绝非白名单用户  user_id=%s  group=%s",
            user_id, cfg.group_id,
        )
        return False
    if cfg.require_at and not is_at_bot(raw_message, str(bot_uin)):
        logger.debug(
            "[group_filter] 未被 @ 忽略消息  user_id=%s  group=%s",
            user_id, cfg.group_id,
        )
        return False
    return True
