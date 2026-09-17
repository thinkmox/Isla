"""从 Isla config.json 的 memory 小节构造 MemoryConfig。

缺省整节缺失时全默认；未知键显式拒绝（严格校验 strict TOML 加载）。
"""
from __future__ import annotations

from dataclasses import fields

from .model import MemoryConfig


def memory_config_from_dict(data: dict | None) -> MemoryConfig:
    """用 config.json 的 memory dict 构造并校验 MemoryConfig。"""

    data = dict(data or {})
    allowed = {f.name for f in fields(MemoryConfig)}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"memory 配置含未知字段: {unknown}")
    config = MemoryConfig(**data)
    config.validate()
    return config
