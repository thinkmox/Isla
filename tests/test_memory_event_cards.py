"""night22-event-cards：事件卡聚窗注入的离线测试。

事件卡 = context_block 注入层的聚合（命中 hit 的 own hub 全体成员
卡），recall 返回的 turn 级 hits 与排序语义不动；开关关渲染与
night20 逐位一致；引用协议行与逐节点 [mem:N] 锚零扩展。

全部离线：确定性正交 embedder + 显式 started_at。
"""
from __future__ import annotations

import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent.memory.engine import MemoryEngine
from agent.memory.model import (
    MEMBERSHIP,
    Edge,
    HubRecord,
    MemoryConfig,
    RecallHit,
)
from agent.memory.store import MemoryStore

T0 = "2026-09-01T10:00:00+08:00"
T1 = "2026-09-02T10:00:00+08:00"
T2 = "2026-09-05T10:00:00+08:00"
# night32-time-memory：渲染钉显式 now（三档相对格式确定性，不随真实
# 时钟漂移）。NOW=09-12 10:00 → node i（09-{i+1} 10:00）Δ=(11-i) 天，
# 全部落第二档（%m-%d（N天前））。
_NOW = datetime(2026, 9, 12, 10, 0, 0,
                tzinfo=timezone(timedelta(hours=8)))


class KeywordEmbedder:
    """关键词 → 单位基向量：苹果=e0、香蕉=e1、其他=e2（相互正交）。"""

    DIM = 4

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        def one(t: str) -> tuple[float, ...]:
            if "苹果" in t:
                return (1.0, 0.0, 0.0, 0.0)
            if "香蕉" in t:
                return (0.0, 1.0, 0.0, 0.0)
            return (0.0, 0.0, 1.0, 0.0)

        return [one(t) for t in texts]


def _make_engine(tmp_path, name: str = "memory.db", **config_kwargs):
    store = MemoryStore(tmp_path / name)
    engine = MemoryEngine(
        store, KeywordEmbedder(), MemoryConfig(**config_kwargs)
    )
    return store, engine


def _commit_corpus(engine: MemoryEngine, *, n: int = 10) -> None:
    """n 个 turn（node 0..n-1，node 5=苹果、node 9=苹果，其余香蕉/中性）。"""

    for i in range(n):
        if i == 5:
            text, reply = "苹果第五天", "苹果话题回复"
        elif i == 9:
            text, reply = "苹果第九天", "又是苹果"
        elif i % 2 == 0:
            text, reply = f"中性话题{i}", "好的"
        else:
            text, reply = f"香蕉话题{i}", "好的"
        engine.commit_turn(
            "cli", text, reply,
            started_at=f"2026-09-{i + 1:02d}T10:00:00+08:00",
        )


def _manual_hub(engine: MemoryEngine, created_event: int,
                members: tuple[int, ...]) -> int:
    """注入一个手工 hub（成员 membership 边 + HubRecord），返回 hub id。

    用于精确控制成员集（自然 hub 成员集随动力学浮动，不便做逐位断
    言）。调用方须先 _drop_natural_hubs 清掉同事件自然 hub。hub id 取
    max(现有)+1，沿用 HUB_NODE_BASE 单调续接规则。"""

    hub_id = max(max(engine.hubs, default=-1) + 1, 1_000_000)
    edge_ids = []
    for node in members:
        edge = Edge(
            source=node, target=hub_id, kind=MEMBERSHIP,
            weight=0.3, resource=0.7, plasticity_threshold=0.1,
        )
        edge.edge_id = engine.store.upsert_edge(edge)
        engine._edges[edge.edge_id] = edge
        edge_ids.append(edge.edge_id)
    engine.hubs[hub_id] = HubRecord(
        node_id=hub_id, created_event=created_event,
        threshold=0.1, innovation_mass=0.3 * len(members),
        member_edge_ids=tuple(edge_ids),
    )
    return hub_id


def _drop_natural_hubs(engine: MemoryEngine, events: tuple[int, ...]) -> None:
    """清掉指定事件的自然 hub（仅动内存 hub 表，store 边不动）——
    让同事件的手工 hub 成为唯一 own hub，断言面确定。"""

    for hub_id in [
        hub_id for hub_id, hub in engine.hubs.items()
        if hub.created_event in events
    ]:
        del engine.hubs[hub_id]


def _hit(node_id: int, text: str, *, direct: bool = True) -> RecallHit:
    return RecallHit(
        node_id=node_id, turn_id=f"turn-{node_id}",
        user_text=text, assistant_text="回复", started_at=T0,
        score=0.9, seed=0.9 if direct else 0.0, direct=direct,
    )


# ── 卡聚合 / 时间序 / 锚保留 ─────────────────────────────────────


def test_card_aggregation_member_order_and_anchors(tmp_path):
    """命中 hit 的 own hub → 卡头（事件标识+时间跨度）+ 成员行 node
    升序（时间序），逐行 [mem:N] 锚，协议行原样在块尾。"""

    store, engine = _make_engine(tmp_path)
    try:
        _commit_corpus(engine)
        _drop_natural_hubs(engine, (5,))
        hub_id = _manual_hub(engine, created_event=5, members=(3, 5, 9))
        hits = engine.recall("苹果", limit=8)
        hit_nodes = [h.node_id for h in hits]
        assert 5 in hit_nodes and 9 in hit_nodes  # 苹果两节点均直接命中
        block = engine.context_block(hits, now=_NOW)
        # 唯一卡：node 5 的 own hub；node 9 无 own hub 保持原行
        assert block.count("事件卡#") == 1
        # night32：span 行 min/max 各自三档格式化（node3=09-04 Δ8天、
        # node9=09-10 Δ2天）
        assert (
            f"- 事件卡#{hub_id}（3 条 · 09-04（8天前）~09-10（2天前））:"
            in block
        )
        card_start = block.index("事件卡#")
        card_end = block.index("\n\n（引用协议", card_start)
        card_body = block[card_start:card_end]
        member_lines = [
            line for line in card_body.splitlines()
            if line.startswith("  - user=")
        ]
        assert len(member_lines) == 3
        assert "user=\"香蕉话题3\"" in member_lines[0]
        assert "user=\"苹果第五天\"" in member_lines[1]
        assert "user=\"苹果第九天\"" in member_lines[2]
        assert member_lines[0].endswith("[mem:3]")
        assert member_lines[1].endswith("[mem:5]")
        assert member_lines[2].endswith("[mem:9]")
        # node 9 无 own hub → 原行（night32 三档：09-10 Δ2天）
        assert '- user="苹果第九天" assistant="又是苹果" ' \
            "t=09-10（2天前） [mem:9]" in block
        # 协议行原样收尾
        assert block.rstrip().endswith("未用到不要标注。）")
    finally:
        store.close()


def test_cap_truncation_keeps_hit_member(tmp_path):
    """cap 截断（确定性）：命中成员必含；其余按与主命中的节点距离
    升序（时间近邻优先）；成员行数 = cap。"""

    store, engine = _make_engine(
        tmp_path, "cap.db", event_card_max_members=2
    )
    try:
        _commit_corpus(engine)
        _drop_natural_hubs(engine, (5,))
        _manual_hub(engine, created_event=5, members=(3, 5, 9))
        hits = engine.recall("苹果", limit=8)
        block = engine.context_block(hits)
        card_start = block.index("事件卡#")
        card_end = block.index("\n\n（引用协议", card_start)
        card_body = block[card_start:card_end]
        member_lines = [
            line for line in card_body.splitlines()
            if line.startswith("  - user=")
        ]
        assert len(member_lines) == 2  # cap=2
        assert member_lines[0].endswith("[mem:3]")  # 距离最近者（d=2<4）
        assert member_lines[1].endswith("[mem:5]")  # 命中成员必含
        assert "（2 条" in block
    finally:
        store.close()


def test_cap_min_domain_validation():
    with pytest.raises(ValueError):
        MemoryConfig(event_card_max_members=0).validate()
    MemoryConfig(event_card_max_members=1).validate()


# ── 同事件多 hit 合一卡 / 无 own hub / 开关关 ────────────────────


def test_same_card_multi_hit_merges_into_one(tmp_path):
    """同 own hub 的多 hit（防御性：重复 hit）合一卡，不重复出卡。"""

    store, engine = _make_engine(tmp_path)
    try:
        _commit_corpus(engine)
        _drop_natural_hubs(engine, (5,))
        hub_id = _manual_hub(engine, created_event=5, members=(3, 5, 9))
        hits = engine.recall("苹果", limit=8)
        node5_hit = next(h for h in hits if h.node_id == 5)
        block = engine.context_block([node5_hit, node5_hit])
        assert block.count(f"事件卡#{hub_id}") == 1
        assert "（3 条" in block
    finally:
        store.close()


def test_no_own_hub_keeps_original_line(tmp_path):
    """无 own hub（无 hub 库）→ 逐 hit 原行（night20 格式逐位）。"""

    store, engine = _make_engine(tmp_path)  # 零 commit → 零 hub
    try:
        hits = [_hit(5, "苹果的问题"), _hit(7, "联想节点", direct=False)]
        block = engine.context_block(hits, now=_NOW)
        lines = block.splitlines()
        # night32 三档：T0=09-01 Δ11 天 → 第二档
        assert (
            '- user="苹果的问题" assistant="回复" t=09-01（11天前） [mem:5]'
            in lines
        )
        assert "- 事件卡#" not in block
    finally:
        store.close()


def test_switch_off_bitwise_night20(tmp_path):
    """开关关（event_card_enabled=False）：有 hub 库上渲染与 night20
    逐位一致（无卡头、无成员行、每 hit 一条原行）。"""

    store_on, engine_on = _make_engine(tmp_path, "on.db")
    store_off, engine_off = _make_engine(
        tmp_path, "off.db", event_card_enabled=False
    )
    try:
        for engine in (engine_on, engine_off):
            _commit_corpus(engine)
            _manual_hub(engine, created_event=0, members=(0, 5, 9))
        hits = engine_on.recall("苹果", limit=8)
        block_off = engine_off.context_block(hits, now=_NOW)
        block_on = engine_on.context_block(hits, now=_NOW)
        # OFF：无卡；每 hit 一条原行（逐字段格式断言；night32 三档——
        # corpus Δ≥2 天恒第二档，t={m-d}（N天前））
        assert "事件卡#" not in block_off
        off_lines = set(block_off.splitlines())
        for hit in hits:
            month, day = int(hit.started_at[5:7]), int(hit.started_at[8:10])
            delta_days = (_NOW.date()
                          - datetime(2026, month, day, 10, 0,
                                     tzinfo=_NOW.tzinfo).date()).days
            expected = (
                f'- user="{hit.user_text}" assistant="{hit.assistant_text}" '
                f"t={month:02d}-{day:02d}（{delta_days}天前） [mem:{hit.node_id}]"
            )
            assert expected in off_lines, expected
        # ON：同一 hits 出卡，两态渲染不同
        assert "事件卡#" in block_on
        assert block_off != block_on
    finally:
        store_on.close()
        store_off.close()


# ── 确定性 / 契约 ────────────────────────────────────────────────


def test_deterministic_rerender(tmp_path):
    store, engine = _make_engine(tmp_path)
    try:
        _commit_corpus(engine)
        _manual_hub(engine, created_event=0, members=(0, 5, 9))
        hits = engine.recall("苹果", limit=8)
        assert engine.context_block(hits) == engine.context_block(hits)
    finally:
        store.close()


def test_injection_layer_only_recall_untouched(tmp_path):
    """注入层与检索层分离：开关开/关下 recall 返回的 hits 逐位一致。"""

    store_on, engine_on = _make_engine(tmp_path, "on.db")
    store_off, engine_off = _make_engine(
        tmp_path, "off.db", event_card_enabled=False
    )
    try:
        for engine in (engine_on, engine_off):
            _commit_corpus(engine)
            _manual_hub(engine, created_event=0, members=(0, 5, 9))
        hits_on = engine_on.recall("苹果", limit=8)
        hits_off = engine_off.recall("苹果", limit=8)
        assert hits_on == hits_off
    finally:
        store_on.close()
        store_off.close()
