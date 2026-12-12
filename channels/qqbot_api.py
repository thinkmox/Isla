"""官方 QQBot REST 客户端（E8，语义等价重建）。

语义来源：infra/channels/qqbot_channel.py（腾讯开放
平台 q.qq.com 官方机器人，AppID+ClientSecret 换 access_token 长连接
+ REST，约 570 行）的 _get_access_token / _api_request / send /
_send_input_notify。Isla 不引第三方依赖，transport 可注入——离线测试
全部注入 fake transport，不发真实请求。

token 缓存语义照原实现：复用至 now >= expires_at - 300（过期前
5 分钟）才重取；msg_type=2 markdown 发送 / msg_type=6「输入中」提示
的 body 形状照原 send / _send_input_notify。
"""
from __future__ import annotations

import base64
import logging
import time
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)

API_BASE = "https://api.sgroup.qq.com"
TOKEN_URL = "https://bots.qq.com/app/getAppAccessToken"
_TOKEN_REFRESH_MARGIN_S = 300  # 过期前 5 分钟刷新（照原实现）

# async (method, url, body|None, auth:bool) -> (status_code, data)
# data 为解析后 JSON 或 None；auth=True 表示须带 Authorization 头
Transport = Callable[[str, str, Any, bool], Awaitable[tuple[int, Any]]]


class QQBotApiError(Exception):
    """开放平台 REST 非 2xx 或响应缺关键字段时抛出。"""

    def __init__(self, status_code: int | None = None, description: str = "") -> None:
        self.status_code = status_code
        self.description = description
        super().__init__(
            f"QQBot API 错误 status={status_code} description={description}"
        )


def _build_headers(token: str | None, auth: bool) -> dict[str, str]:
    """默认 httpx transport 的请求头（纯函数，供离线测试）。"""
    headers = {"Content-Type": "application/json"}
    if auth and token is not None:
        headers["Authorization"] = f"QQBot {token}"
    return headers


class QQBotApi:
    """token 缓存 + 统一请求 + 网关地址 + C2C 发送（被动回复/输入中）。"""

    def __init__(
        self,
        app_id: str,
        client_secret: str,
        transport: Transport | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.app_id = app_id
        self.client_secret = client_secret
        self._transport = transport
        self._clock = clock
        self._token: str | None = None
        self._expires_at: float = 0.0

    async def _do(self, method: str, url: str, body: Any, auth: bool) -> tuple[int, Any]:
        """经注入 transport 或缺省 httpx 发请求，返回 (status, data)。"""
        if self._transport is not None:
            return await self._transport(method, url, body, auth)
        import httpx  # 分支内 import：非网络路径不加载

        headers = _build_headers(self._token, auth)
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.request(method, url, json=body, headers=headers)
        if not resp.content:
            return resp.status_code, None
        try:
            return resp.status_code, resp.json()
        except ValueError:
            return resp.status_code, None

    async def get_access_token(self) -> str:
        """AppID+ClientSecret 换 access_token；缓存复用至过期前 5 分钟。

        status!=200 或缺 access_token 抛 QQBotApiError（不缓存半成品）。
        """
        now = self._clock()
        if self._token is not None and now < self._expires_at - _TOKEN_REFRESH_MARGIN_S:
            return self._token
        status, data = await self._do(
            "POST", TOKEN_URL,
            {"appId": self.app_id, "clientSecret": self.client_secret},
            auth=False,
        )
        if status != 200 or not isinstance(data, dict) or not data.get("access_token"):
            raise QQBotApiError(
                status_code=status,
                description=f"获取 access_token 失败: {data!r}",
            )
        self._token = str(data["access_token"])
        expires_in = int(data.get("expires_in") or 7200)
        self._expires_at = now + expires_in
        return self._token

    async def request(self, method: str, path: str, body: dict | None = None) -> dict:
        """统一 API 请求：先取 token，API_BASE 拼 path，非 2xx 抛错。

        空响应体（或非 dict 响应）返回 {}（照原 _api_request 收尾）。
        """
        await self.get_access_token()
        status, data = await self._do(method, f"{API_BASE}{path}", body, auth=True)
        if not 200 <= status < 300:
            raise QQBotApiError(status_code=status, description=str(data))
        return data if isinstance(data, dict) else {}

    async def get_gateway(self) -> str:
        """GET /gateway 取网关 wss 地址；缺失抛 QQBotApiError。"""
        data = await self.request("GET", "/gateway")
        url = data.get("url")
        if not url:
            raise QQBotApiError(description=f"网关响应缺 url: {data!r}")
        return str(url)

    async def send_c2c_message(
        self, openid: str, content: str, msg_seq: int, msg_id: str | None = None,
    ) -> dict:
        """POST /v2/users/{openid}/messages：markdown 文本（msg_type=2）。

        msg_id 非空时加入 body——官方被动回复语义（须带最近收到的
        消息 id，超窗后平台拒绝）。
        """
        body: dict[str, Any] = {
            "msg_type": 2,
            "markdown": {"content": content},
            "msg_seq": msg_seq,
        }
        if msg_id:
            body["msg_id"] = msg_id
        return await self.request("POST", f"/v2/users/{openid}/messages", body)

    async def upload_c2c_image(self, openid: str, image_bytes: bytes) -> str:
        """POST /v2/users/{openid}/files：以 base64 上传本地图片（file_type=1），返回 file_info。"""
        b64 = base64.b64encode(image_bytes).decode("ascii")
        data = await self.request(
            "POST",
            f"/v2/users/{openid}/files",
            {"file_type": 1, "file_data": b64, "srv_send_msg": False},
        )
        file_info = data.get("file_info")
        if not file_info:
            raise QQBotApiError(description=f"富媒体上传响应缺 file_info: {data!r}")
        return str(file_info)

    async def send_c2c_media(
        self, openid: str, file_info: str, msg_seq: int, msg_id: str | None = None,
    ) -> dict:
        """POST /v2/users/{openid}/messages：发送已上传的富媒体图片（msg_type=7）。"""
        body: dict[str, Any] = {
            "msg_type": 7,
            "media": {"file_info": file_info},
            "msg_seq": msg_seq,
        }
        if msg_id:
            body["msg_id"] = msg_id
        return await self.request("POST", f"/v2/users/{openid}/messages", body)

    async def send_input_notify(self, openid: str, msg_id: str, msg_seq: int) -> dict:
        """「对方正在输入」提示（msg_type=6，照原 _send_input_notify）。"""
        body = {
            "msg_type": 6,
            "input_notify": {"input_type": 1, "input_second": 60},
            "msg_seq": msg_seq,
            "msg_id": msg_id,
        }
        return await self.request("POST", f"/v2/users/{openid}/messages", body)

    async def send_stream_message(
        self,
        openid: str,
        content: str,
        msg_seq: int,
        msg_id: str,
        index: int,
        is_final: bool,
        stream_msg_id: str | None = None,
    ) -> dict:
        """POST /v2/users/{openid}/stream_messages（直播流式预览，照原
        _send_stream_c2c 的 body 形状）：input_mode=replace、
        input_state=10(终帧)|1(中间帧)、content_type=markdown；
        stream_msg_id 非空时条件加入（串接同一条流式消息）。"""
        body: dict[str, Any] = {
            "input_mode": "replace",
            "input_state": 10 if is_final else 1,
            "content_type": "markdown",
            "content_raw": content,
            "event_id": msg_id,
            "msg_id": msg_id,
            "msg_seq": msg_seq,
            "index": index,
        }
        if stream_msg_id:
            body["stream_msg_id"] = stream_msg_id
        return await self.request("POST", f"/v2/users/{openid}/stream_messages", body)

    async def delete_message(self, openid: str, message_id: str) -> dict:
        """DELETE /v2/users/{openid}/messages/{message_id}（撤回，无 body）。"""
        return await self.request(
            "DELETE", f"/v2/users/{openid}/messages/{message_id}",
        )
