"""embedding 客户端（text-embedding-v4，OpenAI 兼容 /embeddings）+ 向量缓存。

语义照搬：
- memory2/embedder.py：文本超 2000 字符截断、每批最多 10 条、批间 sleep 0.3s；
- plugins/openai_compatible/driver.py 的 _BoundEmbedding：请求 body 只含
  model 与 input 文本数组，按返回 index 恢复输入顺序；
- engine._check_embedding_space：向量空间身份指纹落 metadata，失配即拒；
- session/embedding_store.py：content_hash 一致才命中缓存。

构造时不要求 api_key 已配置（留空则在真正调用时报错），保证 import 与
装配冒烟离线可用。Isla 单进程同步协议（无 asyncio），便于测试注入。
"""
from __future__ import annotations

import asyncio
import hashlib
import math
import time
from datetime import datetime, timezone
from typing import Protocol

from .store import MemoryStore

METADATA_EMBEDDING_SPACE = "embedding_space"


class MemorySpaceError(RuntimeError):
    """向量空间身份与库内指纹不一致。"""


def embedding_space_identity(model: str, dimensions: int) -> str:
    """向量空间指纹：同模型同维度才视为同一空间。"""

    return f"{model}:{dimensions}"


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def l2_normalize(values: tuple[float, ...] | list[float]) -> tuple[float, ...]:
    """统一 L2 归一化；零向量无方向，显式拒绝。"""

    norm = math.sqrt(math.fsum(v * v for v in values))
    if norm == 0.0:
        raise ValueError("零向量无法归一化")
    return tuple(float(v) / norm for v in values)


def bind_embedding_space(store: MemoryStore, identity: str) -> None:
    """绑定时校验/写入 memory.db 的空间指纹；不一致提示重建单库。"""

    existing = store.get_metadata(METADATA_EMBEDDING_SPACE)
    if existing is None:
        store.set_metadata(METADATA_EMBEDDING_SPACE, identity)
    elif existing != identity:
        raise MemorySpaceError(
            f"memory.db 的向量空间是 {existing}，与当前 {identity} 不一致；"
            "换 embedding 模型/维度须删除 data/memory.db 后重建。"
        )


class Embedder(Protocol):
    """可注入的 embedding 协议（测试用 FakeEmbedder 实现）。"""

    def embed(self, text: str) -> tuple[float, ...]: ...

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]: ...


class EmbeddingClient:
    """OpenAI 兼容 /embeddings 客户端，输出统一 L2 归一化。"""

    MAX_BATCH = 10   # DashScope 每批上限
    MAX_TEXT_LEN = 2000
    BATCH_INTERVAL_SECONDS = 0.3

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "text-embedding-v4",
        dimensions: int = 1024,
    ) -> None:
        self._base_url = base_url
        self._api_key = api_key
        self._model = model
        self._dimensions = int(dimensions)

    @property
    def model(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def identity(self) -> str:
        return embedding_space_identity(self._model, self._dimensions)

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        truncated = [t[: self.MAX_TEXT_LEN] for t in texts]
        results: list[tuple[float, ...]] = []
        for start in range(0, len(truncated), self.MAX_BATCH):
            batch = truncated[start : start + self.MAX_BATCH]
            raw = self._request_embeddings(batch)
            if len(raw) != len(batch):
                raise RuntimeError("embedding 返回数量与输入不一致")
            for vector in raw:
                if len(vector) != self._dimensions:
                    raise ValueError(
                        f"embedding 维度错误: expected={self._dimensions} "
                        f"actual={len(vector)}"
                    )
                results.append(l2_normalize(vector))
            if start + self.MAX_BATCH < len(truncated):
                time.sleep(self.BATCH_INTERVAL_SECONDS)
        return results

    def _request_embeddings(self, batch: list[str]) -> list[list[float]]:
        """真正调用（唯一触网点）：留空 key 到这里才报错。"""

        if not self._api_key:
            raise RuntimeError(
                "embedding_api_key 未配置，无法调用 embedding 服务；"
                "离线测试请注入 FakeEmbedder。"
            )
        from openai import OpenAI  # 延迟 import：装配冒烟不需要 SDK 就绪

        client = OpenAI(api_key=self._api_key, base_url=self._base_url)
        # body 只含 model 与 input（照搬 _BoundEmbedding）
        response = client.embeddings.create(model=self._model, input=list(batch))
        data = sorted(response.data, key=lambda item: item.index)
        return [list(item.embedding) for item in data]


class CachedEmbedder:
    """以 memory.db 为缓存的 Embedder 装饰层：命中须 content_hash 一致。"""

    def __init__(self, inner: Embedder, store: MemoryStore, model: str) -> None:
        self._inner = inner
        self._store = store
        self._model = model

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    async def embed_async(self, text: str) -> tuple[float, ...]:
        """Keep SQLite cache access on its owning thread."""
        key = content_hash(text)
        cached = self._store.get_cached_embedding(key, self._model)
        if cached is not None:
            return cached
        vectors = await asyncio.to_thread(self._inner.embed_batch, [text])
        if len(vectors) != 1:
            raise RuntimeError("embedding 返回数量与输入不一致")
        vector = vectors[0]
        self._store.put_cached_embedding(key, self._model, vector)
        return vector

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        results: list[tuple[float, ...] | None] = [None] * len(texts)
        missing: list[int] = []
        for position, text in enumerate(texts):
            cached = self._store.get_cached_embedding(
                content_hash(text), self._model
            )
            if cached is None:
                missing.append(position)
            else:
                results[position] = cached
        if missing:
            vectors = self._inner.embed_batch([texts[i] for i in missing])
            if len(vectors) != len(missing):
                raise RuntimeError("embedding 返回数量与输入不一致")
            for position, vector in zip(missing, vectors):
                self._store.put_cached_embedding(
                    content_hash(texts[position]), self._model, vector
                )
                results[position] = vector
        if any(vector is None for vector in results):
            raise RuntimeError("embedding 缓存装配不完整")
        return [vector for vector in results if vector is not None]
