"""多模态组消息内核（night15-vision-kernel，渠道无关纯函数）。

语义锚点=常规设计 agent/context.py _build_user_content（裁剪）：URL 经
download 注入取字节（缺省 urllib：超时 10s / 上限 10MB / Content-Type
须 image/*，任何失败返回 None 由调用方降级为文本引用，绝不抛）、本
地路径 mimetypes 判 image/* 后读 bytes、二者组 base64 data URI 的
image_url part；非图片/不可用 → file_refs 文本引用；images 在前、
text part 在尾。防御式：任何媒体失败都不影响正文文本通路。
"""
from __future__ import annotations

import base64
import logging
import mimetypes
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

# 下载防御参数（PLAN-night15 第 0.5 条：纯 stdlib，不引入第三方）
_DOWNLOAD_TIMEOUT_S = 10.0
_MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10MB

#: download 注入点：url → (bytes, mime) 或 None（失败）。缺省 urllib 实现。
Downloader = object  # 类型注解占位（Python 3.9 不引入 typing 复杂度）


def _download_with_urllib(url: str) -> "tuple[bytes, str] | None":
    """缺省下载：超时 10s、字节上限 10MB、Content-Type 须 image/*。

    任何失败（网络/超时/超限/非图片）返回 None，绝不抛——防御式降级。
    """
    try:
        request = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(request, timeout=_DOWNLOAD_TIMEOUT_S) as resp:
            content_type = (
                (resp.headers.get("Content-Type") or "").split(";")[0].strip()
            )
            if not content_type.startswith("image/"):
                logger.debug("非图片 Content-Type，拒绝: %s (%s)", url, content_type)
                return None
            data = resp.read(_MAX_IMAGE_BYTES + 1)
        if not data or len(data) > _MAX_IMAGE_BYTES:
            logger.debug("图片字节超限或为空，拒绝: %s", url)
            return None
        return data, content_type
    except Exception as e:
        logger.debug(f"图片下载失败（文本降级）: {url}: {e}")
        return None


def _image_part(data: bytes, mime: str) -> dict:
    """图片字节 → OpenAI 视觉格式 content part（base64 data URI）。"""
    b64 = base64.b64encode(data).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def _build_text_with_media_refs(text: str, media: list[str]) -> str:
    """非视觉降级：正文追加 [附加媒体] 文本清单（照常规设计精简版）。"""
    refs: list[str] = []
    for item in media:
        value = str(item)
        if value.startswith(("http://", "https://")):
            refs.append(f"- 图片URL: {value}")
            continue
        mime, _ = mimetypes.guess_type(value)
        if mime and mime.startswith("image/"):
            refs.append(f"- 图片路径: {value}")
        else:
            refs.append(f"- 文件路径: {value}")
    if not refs:
        return text
    return "\n".join([text, "", "[附加媒体]", *refs])


def build_user_content(
    text: str,
    media: list[str] | None,
    *,
    multimodal: bool,
    download=None,
    max_images: int = 4,
) -> "str | list[dict]":
    """组装本次 user content：media 空 → 原样 text；视觉关 → 文本引用
    降级；视觉开 → images 在前、text part 在尾的 list。

    download 缺省 _download_with_urllib（测试注入假实现）；图片 part
    超过 max_images 截断，超出者转文本引用。
    """
    if not media:
        return text
    if not multimodal:
        return _build_text_with_media_refs(text, media)
    if download is None:
        download = _download_with_urllib

    image_parts: list[dict] = []
    image_sources: list[str] = []
    file_refs: list[str] = []
    for item in media:
        value = str(item)
        if value.startswith(("http://", "https://")):
            fetched = download(value)
            if fetched is None:
                # 下载失败文本降级（绝不抛、绝不挂掉消息）
                file_refs.append(f"- 图片URL（下载失败）: {value}")
                continue
            data, mime = fetched
            image_parts.append(_image_part(data, mime))
            image_sources.append(value)
            continue
        path = Path(value)
        mime, _ = mimetypes.guess_type(value)
        if not path.is_file():
            file_refs.append(f"- 不可用媒体路径: {value}")
            continue
        if not mime or not mime.startswith("image/"):
            file_refs.append(f"- 文件路径: {value}")
            continue
        image_parts.append(_image_part(path.read_bytes(), mime))
        image_sources.append(value)

    if len(image_parts) > max_images:
        for source in image_sources[max_images:]:
            file_refs.append(f"- 图片URL（超出 {max_images} 张上限）: {source}")
        image_parts = image_parts[:max_images]

    if file_refs:
        text = "\n".join([text, "", "[附加媒体]", *file_refs])
    if not image_parts:
        return text
    return [*image_parts, {"type": "text", "text": text}]
