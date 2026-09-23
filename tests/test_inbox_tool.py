"""night21 inbox 工具（night21-inbox-tool）。

全离线：tmp eventmail（真实 EventMailStore 落 tmp sqlite）+
asyncio.run 直调工具——无网络、无真 provider。覆盖 PLAN 第 ②节①：
空箱 list 提示、有箱 list 字段/编号/截断/limit 夹紧、settle 成功
与未知 id 幂等、settle 后 list 不再出现、重复 settle 幂等、schema
的 action 枚举与必填结构、build_agent 装配门（targets 非空注册/
空不注册）。
"""
from __future__ import annotations

import asyncio
import json

from agent.eventmail import EventMailStore
from agent.tools.inbox import InboxTool

BASE = 1_700_000_000.0
SRC = "ruanyifeng-weekly"


def _store(tmp_path) -> EventMailStore:
    return EventMailStore(tmp_path / "eventmail.db")


def _seed_one(em: EventMailStore, idx: int, now: float,
              summary: str = "短摘要") -> str:
    """入箱一条（独立批次独立时刻，顺序确定），返回 mail_id。"""
    em.submit_content(SRC, f"b{idx}-{now}", [{
        "title": f"周刊第 {400 + idx} 期",
        "url": f"https://r.example/{idx}",
        "summary": summary,
    }], now=now)
    return em.unsettled_content()[-1]["mail_id"]


def _run(tool, **kwargs) -> str:
    return asyncio.run(tool.execute(**kwargs))


# ── list：空箱明确提示（缺省 action 同效） ────────────────────────

def test_list_empty_mailbox_explicit_hint(tmp_path):
    tool = InboxTool(_store(tmp_path))
    out = _run(tool, action="list")
    assert "信箱是空的" in out
    assert _run(tool) == out  # 缺省 action=list


# ── list：字段/编号/摘要/总数（顺序确定） ─────────────────────────

def test_list_fields_numbering_summary_and_total(tmp_path):
    em = _store(tmp_path)
    _seed_one(em, 0, BASE, summary="第一条摘要")
    _seed_one(em, 1, BASE + 1)
    tool = InboxTool(em)
    out = _run(tool, action="list")
    lines = out.splitlines()
    assert lines[0].startswith(
        "1. [ruanyifeng-weekly] 周刊第 400 期 | https://r.example/0"
        " | mail_id=mail_")
    assert "第一条摘要" in lines[0]
    assert lines[1].startswith(
        "2. [ruanyifeng-weekly] 周刊第 401 期 | https://r.example/1"
        " | mail_id=mail_")
    assert "共 2 条未读" in lines[-1]
    em.close()


# ── list：摘要截断 80 字 ──────────────────────────────────────────

def test_list_summary_truncated_at_80(tmp_path):
    em = _store(tmp_path)
    long_summary = "长" * 200
    _seed_one(em, 0, BASE, summary=long_summary)
    out = _run(InboxTool(em), action="list")
    assert ("长" * 80 + "…") in out
    assert ("长" * 81) not in out
    em.close()


# ── list：limit 默认 10、夹紧 1..50 ───────────────────────────────

def _numbered(out: str) -> list:
    return [l for l in out.splitlines() if l.split(".", 1)[0].isdigit()]


def test_list_limit_default_and_clamped(tmp_path):
    em = _store(tmp_path)
    for i in range(12):
        _seed_one(em, i, BASE + i)
    tool = InboxTool(em)
    out = _run(tool, action="list")
    assert len(_numbered(out)) == 10  # 默认 10
    assert "共 12 条未读" in out and "本次显示 10 条" in out
    out1 = _run(tool, action="list", limit=0)      # 下越界夹到 1
    assert len(_numbered(out1)) == 1
    out2 = _run(tool, action="list", limit=999)    # 上越界夹到 50
    assert len(_numbered(out2)) == 12 and "本次显示" not in out2
    out3 = _run(tool, action="list", limit="abc")  # 非法值回落默认
    assert len(_numbered(out3)) == 10
    em.close()


# ── settle：成功计数 + 未知 id 幂等跳过 ───────────────────────────

def test_settle_success_unknown_and_repeat_idempotent(tmp_path):
    em = _store(tmp_path)
    id0 = _seed_one(em, 0, BASE)
    id1 = _seed_one(em, 1, BASE + 1)
    tool = InboxTool(em)
    out = _run(tool, action="settle", mail_ids=[id0, "mail_nope123"])
    assert "已结算 1 条" in out and "跳过 1 个" in out
    assert em.unsettled_content()[0]["mail_id"] == id1  # 只剩未结算那条
    # 重复 settle 同一批：全部未知/已结算，幂等不报错
    out2 = _run(tool, action="settle", mail_ids=[id0, "mail_nope123"])
    assert "已结算 0 条" in out2 and "跳过 2 个" in out2
    # transitions 留痕：settlement_ref=inbox-tool
    actions = [t["action"] for t in em.transitions_for(id0)]
    assert actions.count("delivered") == 1
    detail = {t["action"]: t["detail"] for t in em.transitions_for(id0)}
    assert detail["delivered"]["settlement_ref"] == "inbox-tool"
    em.close()


def test_settle_missing_mail_ids_returns_hint(tmp_path):
    tool = InboxTool(_store(tmp_path))
    out = _run(tool, action="settle")
    assert "mail_ids" in out
    out2 = _run(tool, action="settle", mail_ids=[])
    assert "mail_ids" in out2
    out3 = _run(tool, action="bogus")
    assert "action" in out3


# ── settle 后 list 不再出现 ───────────────────────────────────────

def test_settled_item_disappears_from_list(tmp_path):
    em = _store(tmp_path)
    id0 = _seed_one(em, 0, BASE)
    _seed_one(em, 1, BASE + 1)
    tool = InboxTool(em)
    _run(tool, action="settle", mail_ids=[id0])
    out = _run(tool, action="list")
    assert "周刊第 400 期" not in out
    assert "周刊第 401 期" in out
    assert "共 1 条未读" in out
    em.close()


# ── schema：action 枚举与必填结构 ─────────────────────────────────

def test_schema_action_enum_and_required_structure(tmp_path):
    schema = InboxTool(_store(tmp_path)).parameters
    assert schema["type"] == "object"
    action = schema["properties"]["action"]
    assert action["type"] == "string"
    assert action["enum"] == ["list", "settle"]
    assert "action" not in schema.get("required", [])  # 缺省即 list
    mail_ids = schema["properties"]["mail_ids"]
    assert mail_ids["type"] == "array"
    assert mail_ids["items"]["type"] == "string"
    assert schema["properties"]["limit"]["type"] == "integer"
    assert InboxTool(_store(tmp_path)).name == "inbox"


# ── 装配门：schedule_targets 非空注册 inbox、空不注册 ─────────────

def _write_cfg(tmp_path, extra: dict):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(dict(
        {"provider": "qwen", "model": "qwen-max", "api_key": "k",
         "db_path": str(tmp_path / "isla.db"),
         "schedule_db_path": str(tmp_path / "schedules.db")}, **extra)),
        encoding="utf-8")
    return cfg


def test_build_agent_registers_inbox_with_targets(tmp_path, monkeypatch):
    import main as main_mod
    monkeypatch.setattr(main_mod, "WORKSPACE", tmp_path)
    cfg = _write_cfg(tmp_path, {"schedule_targets": ["qqbot:c2c:owner"]})
    loop, bus = main_mod.build_agent(str(cfg))
    try:
        assert "inbox" in loop.tools._tools
        names = {p.name for p in loop._plugins.plugins}
        assert "scheduler" in names  # 装配门同块生效
    finally:
        loop.stop()
        bus.stop()


def test_build_agent_no_targets_no_inbox(tmp_path, monkeypatch):
    import main as main_mod
    monkeypatch.setattr(main_mod, "WORKSPACE", tmp_path)
    cfg = _write_cfg(tmp_path, {})
    loop, bus = main_mod.build_agent(str(cfg))
    try:
        assert "inbox" not in loop.tools._tools
        assert all(p.name != "scheduler" for p in loop._plugins.plugins)
    finally:
        loop.stop()
        bus.stop()
