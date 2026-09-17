"""e2-embedder：embedding 客户端/缓存/空间指纹的离线测试（无任何真实请求）。"""
from __future__ import annotations

import math

import pytest

from agent.memory.embedder import (
    CachedEmbedder,
    EmbeddingClient,
    MemorySpaceError,
    bind_embedding_space,
    content_hash,
    embedding_space_identity,
    l2_normalize,
)
from agent.memory.store import MemoryStore


class FakeEmbedder:
    """确定性假 embedding：向量与文本长度相关，便于排序断言。"""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        self.calls.append(list(texts))
        return [
            tuple(float(len(t) + offset + 1) for offset in range(self.dim))
            for t in texts
        ]


class FakeRequestClient(EmbeddingClient):
    """覆盖真正请求层的 EmbeddingClient：测批量/归一化/截断而不联网。"""

    def __init__(self, dimensions: int = 3, fail_on_empty_key: bool = True) -> None:
        super().__init__(
            base_url="https://example.invalid/v1",
            api_key="fake-key" if fail_on_empty_key else "",
            model="fake-model",
            dimensions=dimensions,
        )
        self.requests: list[list[str]] = []

    def _request_embeddings(self, batch: list[str]) -> list[list[float]]:
        self.requests.append(list(batch))
        # 非归一化向量：模长 != 1，用于验证出口统一归一化
        return [[float(len(t) + i + 1) for i in range(self.dimensions)]
                for t in batch]


def test_l2_normalize_unit_norm():
    vec = l2_normalize((3.0, 4.0))
    assert math.isclose(sum(v * v for v in vec), 1.0, rel_tol=1e-12)
    assert vec[0] == pytest.approx(0.6)
    assert vec[1] == pytest.approx(0.8)
    with pytest.raises(ValueError):
        l2_normalize((0.0, 0.0))


def test_client_normalizes_and_batches_in_order():
    client = FakeRequestClient(dimensions=3)
    texts = ["字" * (i + 1) for i in range(25)]  # 等长递增，向量两两不同
    vectors = client.embed_batch(texts)
    assert len(vectors) == 25
    for vec in vectors:
        assert math.isclose(sum(v * v for v in vec), 1.0, rel_tol=1e-9)
    assert [len(batch) for batch in client.requests] == [10, 10, 5]
    # 批内顺序与输入一致
    assert client.requests[0][0] == texts[0]
    assert client.requests[2][-1] == texts[24]
    assert vectors[0] != vectors[1]


def test_client_truncates_long_text(monkeypatch):
    client = FakeRequestClient(dimensions=2)
    monkeypatch.setattr(EmbeddingClient, "BATCH_INTERVAL_SECONDS", 0.0)
    long_text = "字" * 5000
    client.embed_batch([long_text])
    assert len(client.requests[0][0]) == EmbeddingClient.MAX_TEXT_LEN


def test_client_empty_key_fails_only_on_call():
    client = EmbeddingClient(base_url="https://example.invalid", api_key="")
    # 构造与属性访问不炸
    assert client.identity == embedding_space_identity("text-embedding-v4", 1024)
    with pytest.raises(RuntimeError, match="embedding_api_key"):
        client.embed("你好")


def test_cached_embedder_hits_and_misses(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    fake = FakeEmbedder()
    cached = CachedEmbedder(fake, store, model="fake-model")

    first = cached.embed_batch(["你好", "世界"])
    assert len(fake.calls) == 1
    second = cached.embed_batch(["你好", "世界"])
    assert second == first
    assert len(fake.calls) == 1  # 命中缓存，未再调用 inner

    # 内容变化 → content_hash 失配 → 重算
    cached.embed_batch(["你好", "新的内容"])
    assert len(fake.calls) == 2
    assert fake.calls[1] == ["新的内容"]

    # 单条 embed 也走缓存
    before = len(fake.calls)
    cached.embed("你好")
    assert len(fake.calls) == before

    # 缓存行按 (content_hash, model) 去重
    rows = store._conn.execute(
        "SELECT COUNT(*) FROM embeddings_cache"
    ).fetchone()[0]
    assert rows == 3  # 你好 / 世界 / 新的内容
    store.close()


def test_cached_embedder_mixed_hit_and_miss(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    fake = FakeEmbedder()
    cached = CachedEmbedder(fake, store, model="fake-model")
    cached.embed_batch(["旧文本"])
    fake.calls.clear()

    out = cached.embed_batch(["旧文本", "新文本"])
    assert len(out) == 2
    assert fake.calls == [["新文本"]]  # 只重算失配的那条
    store.close()


def test_bind_embedding_space_fingerprint(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    bind_embedding_space(store, "text-embedding-v4:1024")
    # 同空间重复绑定安静通过
    bind_embedding_space(store, "text-embedding-v4:1024")
    assert store.get_metadata("embedding_space") == "text-embedding-v4:1024"

    # 换模型/维度 → MemorySpaceError，提示删除重建
    with pytest.raises(MemorySpaceError, match="data/memory.db"):
        bind_embedding_space(store, "text-embedding-v3:1024")
    with pytest.raises(MemorySpaceError):
        bind_embedding_space(store, "text-embedding-v4:768")
    store.close()


def test_config_embedding_keys(tmp_path):
    """agent/config.py 新键均有默认，且 embedding_api_key 支持 ${ENV} 插值。"""

    import json
    import os

    from agent.config import Config

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({
            "provider": "qwen",
            "model": "qwen-max",
            "api_key": "k",
            "embedding_api_key": "${ISLA_TEST_EMB_KEY}",
            "embedding_model": "text-embedding-v3",
        }),
        encoding="utf-8",
    )
    monkey_old = os.environ.get("ISLA_TEST_EMB_KEY")
    os.environ["ISLA_TEST_EMB_KEY"] = "env-key-123"
    try:
        config = Config.load(config_path)
    finally:
        if monkey_old is None:
            os.environ.pop("ISLA_TEST_EMB_KEY", None)
        else:
            os.environ["ISLA_TEST_EMB_KEY"] = monkey_old
    assert config.embedding_api_key == "env-key-123"
    assert config.embedding_model == "text-embedding-v3"
    assert config.embedding_dimensions == 1024
    assert config.embedding_base_url == (
        "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
