"""Telegram Bot API 薄客户端（E6，语义等价重建）。

语义来源：常规设计 infra/channels/telegram_channel.py 经 python-telegram-bot
库访问 Bot API 的交互语义 + telegram_utils.py 的 _send_with_retry_result。
Isla 不引入 python-telegram-bot，用 httpx 直连 Bot API；transport 可注入，
离线测试一律注入 fake transport，不发真实 API 调用。
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

# transport：async callable (method, payload) -> dict（解析后的 JSON 响应，必含 ok 键）
Transport = Callable[[str, dict], Awaitable[dict]]


class TelegramApiError(Exception):
    """Bot API 响应 ok=false 时抛出。"""

    def __init__(self, error_code: int | None = None, description: str = "") -> None:
        self.error_code = error_code
        self.description = description
        super().__init__(
            f"Telegram API 错误 error_code={error_code} description={description}"
        )


class RetryAfter(TelegramApiError):
    """限流：HTTP 429 或响应含 parameters.retry_after。"""

    def __init__(
        self,
        retry_after: float = 1.0,
        error_code: int | None = None,
        description: str = "",
    ) -> None:
        super().__init__(error_code, description)
        self.retry_after = retry_after  # 秒；响应未给时缺省 1.0


def build_url(base_url: str, token: str, method: str) -> str:
    """Bot API 方法 URL：{base_url}/bot{token}/{method}。"""
    return f"{base_url.rstrip('/')}/bot{token}/{method}"


class TelegramApi:
    """Bot API 客户端：transport 可注入（离线测试），缺省 httpx 直连。"""

    def __init__(
        self,
        token: str,
        base_url: str = "https://api.telegram.org",
        transport: Transport | None = None,
        request_timeout: float | None = None,
    ) -> None:
        self.token = token
        self.base_url = base_url
        self._transport = transport
        self._request_timeout = request_timeout  # None = httpx 默认（5s 读超时）

    async def call(self, method: str, **payload: Any) -> Any:
        """调用 Bot API 方法：ok=true 返回 result；ok=false 按错误分类抛出。"""
        data = await self._request(method, payload)
        return self._unwrap(data)

    def _unwrap(self, data: dict) -> Any:
        """ok 包络解包与错误分类（429/parameters.retry_after → RetryAfter，
        其余 ok=false → TelegramApiError）。call 与 send_photo 共用。"""
        if data.get("ok"):
            return data.get("result")

        parameters = data.get("parameters")
        retry_after = (
            parameters.get("retry_after")
            if isinstance(parameters, dict)
            else None
        )
        if data.get("error_code") == 429 or retry_after is not None:
            raise RetryAfter(
                retry_after=float(retry_after) if retry_after is not None else 1.0,
                error_code=data.get("error_code"),
                description=data.get("description") or "",
            )
        raise TelegramApiError(
            error_code=data.get("error_code"),
            description=data.get("description") or "",
        )

    async def _request(self, method: str, payload: dict) -> dict:
        if self._transport is not None:
            return await self._transport(method, payload)
        import httpx  # 分支内 import：非网络路径（veda-reset/--once 等）不加载

        # 长轮询（getUpdates timeout=50）会挂住连接等待，读超时必须放宽
        async with httpx.AsyncClient(timeout=self._request_timeout) as client:
            resp = await client.post(
                build_url(self.base_url, self.token, method),
                json=payload,
            )
            resp.raise_for_status()
            return resp.json()

    async def _request_multipart(self, method: str, payload: dict) -> dict:
        """multipart 变体（sendPhoto）：photo 为本地文件路径——transport
        注入时以路径字符串传递（离线测试钉调用形态），缺省 httpx
        multipart 直连上传。"""
        if self._transport is not None:
            return await self._transport(method, payload)
        import httpx  # 分支内 import：非网络路径不加载

        from pathlib import Path as _Path

        photo_path = payload.get("photo")
        fields = {k: str(v) for k, v in payload.items() if k != "photo"}
        photo_bytes = _Path(photo_path).read_bytes()
        async with httpx.AsyncClient(timeout=self._request_timeout) as client:
            resp = await client.post(
                build_url(self.base_url, self.token, method),
                data=fields,
                files={"photo": (_Path(photo_path).name, photo_bytes)},
            )
            resp.raise_for_status()
            return resp.json()

    async def get_updates(self, offset: int = 0, timeout: int = 50) -> list[dict]:
        """拉取 updates（offset 确认语义由调用方维护），返回 result 原样。"""
        return await self.call("getUpdates", offset=offset, timeout=timeout)

    async def send_message(self, chat_id, text: str, parse_mode: str | None = None) -> dict:
        """发送消息（parse_mode=None 不传该键=纯文本），返回消息 dict。"""
        payload: dict[str, Any] = {"chat_id": chat_id, "text": text}
        if parse_mode is not None:
            payload["parse_mode"] = parse_mode
        return await self.call("sendMessage", **payload)

    async def send_photo(self, chat_id, photo_path: str) -> dict:
        """sendPhoto multipart 上传本地图片（night25-meme-channels）。

        ok 包络/错误分类/429 RetryAfter 语义与 call() 完全同源（_unwrap
        共用），限流退避由调用方 limiter 承担（同 send_message）。
        """
        return await self.call_multipart("sendPhoto", {"chat_id": chat_id, "photo": photo_path})

    async def call_multipart(self, method: str, payload: dict) -> Any:
        """multipart 方法调用：ok 包络/错误分类与 call() 同源。"""
        data = await self._request_multipart(method, payload)
        return self._unwrap(data)

    async def edit_message_text(self, chat_id, message_id, text: str,
                                parse_mode: str | None = None) -> dict:
        """编辑文本消息（opt9-tg-live-edit），返回消息 dict。"""
        payload: dict[str, Any] = {
            "chat_id": chat_id, "message_id": message_id, "text": text,
        }
        if parse_mode is not None:
            payload["parse_mode"] = parse_mode
        return await self.call("editMessageText", **payload)
