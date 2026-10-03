"""night29-reaction-record：反应库 + 两段式反应记录套件（全离线）。

覆盖：AffectStore 表操作（反应 roundtrip/hooks json/share_worthy 两
态/push_log CHECK 与清单/损坏库 fail-loud/mail_id 强制）、反应 LLM
面（prompt 契约/parse fail-closed 全矩阵/全角冒号宽容）、wake 接线
（反应生成落库→注入主材料换轨/同条目 TTL 复用零重生成/过期重生
成/fail-closed 沉默/share_worthy=no 沉默/push 落账/store 缺省兼容
形态零反应调用）、config reaction_ttl_hours 全矩阵。
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.affect import (
    REACTION_SYSTEM,
    AffectStore,
    build_reaction_prompt,
    parse_entry_reaction,
)
from agent.config import Config, _validate
from agent.concern import ConcernStack
from agent.eventmail import EventMailStore
from agent.plugins.base import PluginContext
from agent.plugins.builtin.wake_plugin import WakePlugin
from agent.proactive_governance import ProactiveGovernance
from agent.wake import WakeState

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET = "qqbot:c2c:owner"
BASE = time.mktime(time.strptime("2026-09-30 12:00:00", "%Y-%m-%d %H:%M:%S"))
OLD = BASE - 25 * 3600
HOUR = 3600.0

CLEAN_DRAFT = "我最近一直在想推荐算法。刚刷到一条相关的，跟我想的不太一样。"
GOOD_REACTION = ("<entry_reaction>\n"
                 "noticed_why: 它正面撞上了我在想的算法透明度问题\n"
                 "stance: 我觉得它的说法太乐观了\n"
                 "doubt: 它没给出任何数据来源\n"
                 "share_worthy: yes\n"
                 "</entry_reaction>")
NO_REACTION = GOOD_REACTION.replace("share_worthy: yes",
                                    "share_worthy: no")


class V2Provider:
    """反应调用（prompt 含 entry_reaction 契约）与生成稿调用分流。"""
    streams_deltas = False

    def __init__(self, reaction_blocks=(), drafts=()) -> None:
        self.reaction_blocks = list(reaction_blocks)
        self.drafts = list(drafts)
        self.calls = []

    async def chat(self, *, messages, tools, model, max_tokens, system,
                   **kwargs):
        prompt = messages[-1]["content"]
        self.calls.append({"prompt": prompt, "system": system})
        if "entry_reaction" in prompt:
            content = (self.reaction_blocks.pop(0)
                       if self.reaction_blocks else GOOD_REACTION)
        else:
            content = self.drafts.pop(0) if self.drafts else CLEAN_DRAFT
        return SimpleNamespace(tool_calls=None, content=content)


class FakeBus:
    def __init__(self) -> None:
        self.inbound: list = []

    async def publish_inbound(self, msg) -> None:
        self.inbound.append(msg)

    def stop(self) -> None:
        pass


def _item(title, summary="摘要"):
    return {"title": title, "url": f"https://example.com/{title}",
            "summary": summary}


def _wake(tmp_path, *, provider=None, affect=True, reaction_ttl=72,
          recall_readend=None):
    mail = EventMailStore(tmp_path / "eventmail.db")
    mail_ids: list[str] = []
    for i in range(3):
        receipt = mail.submit_content("weekly", f"b{i}",
                                      [_item(f"推荐算法的新文章{i}")],
                                      now=OLD)
        mail_ids.extend(receipt["mail_ids"])
    state = WakeState(tmp_path / "wake.db")
    gov = ProactiveGovernance(targets=[TARGET], cooldown_seconds=3600,
                              clock=lambda: BASE)
    store = AffectStore(tmp_path / "affect.db") if affect else None
    plugin = WakePlugin(
        targets=[TARGET], governance=gov, wake_state=state, eventmail=mail,
        clock=lambda: BASE, daily_cap=0,
        expression_v2_enabled=True,
        concern_readend=lambda: ConcernStack(
            interests_readend=lambda: ["推荐算法"], half_life_hours=72.0),
        affect_store=store, reaction_ttl_hours=reaction_ttl,
        recall_readend=recall_readend)
    plugin.initialize(PluginContext(
        bus=FakeBus(), provider=provider or V2Provider(),
        model="fake-model", max_tokens=512))
    plugin._fixture_mail_ids = mail_ids
    plugin._fixture_store = store
    return plugin, gov, mail, state, store


# ── AffectStore 表操作 ───────────────────────────────────────────

class TestAffectStore:
    def test_reaction_roundtrip(self, tmp_path):
        store = AffectStore(tmp_path / "affect.db")
        saved = store.save_reaction(
            mail_id="mail_x", concern_ref="interest_keyword:推荐算法",
            noticed_why="撞上心事", stance="太乐观", doubt="没有来源",
            memory_hooks=["相关回忆"], share_worthy=True, now=BASE)
        assert saved["reaction_id"].startswith("reaction_")
        got = store.get_reaction("mail_x")
        assert got["noticed_why"] == "撞上心事"
        assert got["memory_hooks"] == ["相关回忆"]  # json roundtrip
        assert got["share_worthy"] is True  # bool↔int
        assert got["concern_ref"] == "interest_keyword:推荐算法"

    def test_get_reaction_latest_and_missing(self, tmp_path):
        store = AffectStore(tmp_path / "affect.db")
        assert store.get_reaction("mail_none") is None
        store.save_reaction(mail_id="m", noticed_why="a", stance="b",
                            doubt="c", share_worthy=True, now=BASE)
        store.save_reaction(mail_id="m", noticed_why="a2", stance="b2",
                            doubt="c2", share_worthy=False,
                            now=BASE + HOUR)
        latest = store.get_reaction("m")
        assert latest["noticed_why"] == "a2"  # 最新一条
        assert latest["share_worthy"] is False

    def test_mail_id_required(self, tmp_path):
        store = AffectStore(tmp_path / "affect.db")
        with pytest.raises(ValueError, match="mail_id"):
            store.save_reaction(mail_id="  ", noticed_why="a", stance="b",
                                doubt="c", share_worthy=True, now=BASE)

    def test_ttl_validity_window(self, tmp_path):
        store = AffectStore(tmp_path / "affect.db")
        store.save_reaction(mail_id="m", noticed_why="a", stance="b",
                            doubt="c", share_worthy=True, now=BASE - 71 * HOUR)
        assert store.get_valid_reaction("m", now=BASE, ttl_hours=72) \
            is not None  # 71h < 72h 未过期
        assert store.get_valid_reaction("m", now=BASE + 2 * HOUR,
                                        ttl_hours=72) is None  # 73h 过期
        store.save_reaction(mail_id="m2", noticed_why="a", stance="b",
                            doubt="c", share_worthy=True,
                            now=BASE - 72 * HOUR)
        assert store.get_valid_reaction("m2", now=BASE,
                                        ttl_hours=72) is None  # 恰满过期

    def test_push_log_check_and_list(self, tmp_path):
        store = AffectStore(tmp_path / "affect.db")
        store.record_push(source="wake", now=BASE)
        store.record_push(source="exploration", now=BASE + 60)
        with pytest.raises(ValueError, match="source"):
            store.record_push(source="scheduler", now=BASE)
        with pytest.raises(ValueError, match="source"):
            store.list_pushes(source="bogus")
        rows = store.list_pushes()
        assert [r["source"] for r in rows] == ["wake", "exploration"]  # 时序
        assert [r["source"] for r in
                store.list_pushes(source="wake")] == ["wake"]

    def test_corrupt_db_fails_loud(self, tmp_path):
        bad = tmp_path / "affect.db"
        bad.write_bytes(b"this is not sqlite")
        with pytest.raises(sqlite3.DatabaseError):
            AffectStore(bad)


# ── 反应 LLM 面（结构化解析，不测服从率） ─────────────────────────

class TestReactionLLMFace:
    def test_prompt_contract(self):
        prompt = build_reaction_prompt(
            title="标题", summary="要点", concern="心事X",
            recall="真实回忆")
        assert "entry_reaction" in prompt
        assert "标题" in prompt and "要点" in prompt and "心事X" in prompt
        assert "真实回忆" in prompt  # 真实 recall 才入注入
        for field in ("noticed_why", "stance", "doubt", "share_worthy"):
            assert field in prompt

    def test_prompt_without_recall_forbids_fabrication(self):
        prompt = build_reaction_prompt(title="t", summary="s",
                                       concern="c", recall="")
        assert "不要编造" in prompt  # 宁可没有关联，不许编造关联
        assert REACTION_SYSTEM  # 独立 system 提示词非空

    def test_parse_valid(self):
        parsed = parse_entry_reaction("前置噪声\n" + GOOD_REACTION + "\n尾噪声")
        assert parsed == {"noticed_why": "它正面撞上了我在想的算法透明度问题",
                          "stance": "我觉得它的说法太乐观了",
                          "doubt": "它没给出任何数据来源",
                          "share_worthy": True}

    def test_parse_fail_closed_matrix(self):
        assert parse_entry_reaction("") is None  # 空
        assert parse_entry_reaction("没有块的普通回复") is None  # 块缺失
        no_stance = GOOD_REACTION.replace("stance: 我觉得它的说法太乐观了\n",
                                          "")
        assert parse_entry_reaction(no_stance) is None  # 叙述字段空
        bad_field = GOOD_REACTION.replace("share_worthy: yes",
                                          "share_worthy: 也许")
        assert parse_entry_reaction(bad_field) is None  # 枚举外

    def test_parse_full_width_colon_tolerated(self):
        block = ("<entry_reaction>\n"
                 "noticed_why：撞上心事\n"
                 "stance：有点怀疑\n"
                 "doubt：来源不明\n"
                 "share_worthy：no\n"
                 "</entry_reaction>")
        parsed = parse_entry_reaction(block)  # 全角冒号宽容兜底
        assert parsed == {"noticed_why": "撞上心事", "stance": "有点怀疑",
                          "doubt": "来源不明", "share_worthy": False}


# ── wake 接线 ────────────────────────────────────────────────────

class TestWakeReactionWiring:
    def test_reaction_generated_saved_and_becomes_main_material(
            self, tmp_path):
        provider = V2Provider(reaction_blocks=[GOOD_REACTION])
        plugin, _gov, _mail, state, store = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 1
        # 调用序：先反应后生成稿
        assert "entry_reaction" in provider.calls[0]["prompt"]
        draft_prompt = provider.calls[1]["prompt"]
        assert "撞上了我在想的算法透明度问题" in draft_prompt  # 主材料
        assert "太乐观" in draft_prompt and "数据来源" in draft_prompt
        assert "我最近一直在想" in draft_prompt  # 心事开场骨架保留
        # 反应落库（hooks 空——无 recall 读端，宁可没有关联）
        msg = plugin._ctx.bus.inbound[0]
        assert msg.metadata["reaction_ref"].startswith("reaction_")
        shared_mid = msg.metadata["job_id"][len("wake:"):]  # 实际选品
        reaction = store.get_reaction(shared_mid)
        assert reaction is not None and reaction["share_worthy"] is True
        assert reaction["memory_hooks"] == []
        assert state.last_attempt()["outcome"] == "shared"

    def test_valid_reaction_reused_without_regeneration(self, tmp_path):
        provider = V2Provider(reaction_blocks=[GOOD_REACTION])
        plugin, _gov, _mail, _state, store = _wake(tmp_path, provider=provider)
        for mid in plugin._fixture_mail_ids:  # 选品序不定：全条目预存
            store.save_reaction(
                mail_id=mid, concern_ref="ref",
                noticed_why="缓存为何停下", stance="缓存立场",
                doubt="缓存存疑", memory_hooks=[], share_worthy=True,
                now=BASE - HOUR)
        assert asyncio.run(plugin.tick(BASE)) == 1
        reaction_calls = [c for c in provider.calls
                          if "entry_reaction" in c["prompt"]]
        assert reaction_calls == []  # 未过期反应直接复用，零 LLM
        draft_prompt = provider.calls[0]["prompt"]
        assert "缓存为何停下" in draft_prompt  # 复用缓存为注入主材料

    def test_expired_reaction_regenerated(self, tmp_path):
        provider = V2Provider(reaction_blocks=[GOOD_REACTION])
        plugin, _gov, _mail, _state, store = _wake(
            tmp_path, provider=provider, reaction_ttl=72)
        for mid in plugin._fixture_mail_ids:  # 选品序不定：全条目预存
            store.save_reaction(
                mail_id=mid, noticed_why="旧反应", stance="旧", doubt="旧",
                memory_hooks=[], share_worthy=True, now=BASE - 73 * HOUR)
        assert asyncio.run(plugin.tick(BASE)) == 1
        reaction_calls = [c for c in provider.calls
                          if "entry_reaction" in c["prompt"]]
        assert len(reaction_calls) == 1  # 过期重生成
        msg = plugin._ctx.bus.inbound[0]
        shared_mid = msg.metadata["job_id"][len("wake:"):]  # 实际选品
        assert store.get_reaction(shared_mid)["noticed_why"] == \
            "它正面撞上了我在想的算法透明度问题"

    def test_cached_no_reaction_silences(self, tmp_path):
        provider = V2Provider()
        plugin, _gov, _mail, state, store = _wake(tmp_path, provider=provider)
        for mid in plugin._fixture_mail_ids:  # 选品序不定：全条目预存
            store.save_reaction(
                mail_id=mid, noticed_why="a", stance="b", doubt="c",
                memory_hooks=[], share_worthy=False, now=BASE - HOUR)
        assert asyncio.run(plugin.tick(BASE)) == 0
        assert plugin._ctx.bus.inbound == []
        assert provider.calls == []  # 复用缓存即沉默，零 LLM
        assert state.last_attempt()["outcome"] == "model_skip"

    def test_parse_failure_fails_closed_silence(self, tmp_path):
        provider = V2Provider(reaction_blocks=["模型胡说八道没有结构块"])
        plugin, _gov, _mail, state, store = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 0
        assert plugin._ctx.bus.inbound == []  # 解析失败=无反应=不开口
        assert provider.calls[-1]["prompt"].count("entry_reaction") >= 1
        assert len(provider.calls) == 1  # 不再进入生成稿回合
        assert all(store.get_reaction(mid) is None
                   for mid in plugin._fixture_mail_ids)  # 零落库
        assert state.last_attempt()["outcome"] == "model_skip"

    def test_share_worthy_no_silences_but_records(self, tmp_path):
        provider = V2Provider(reaction_blocks=[NO_REACTION])
        plugin, _gov, _mail, state, store = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 0
        assert plugin._ctx.bus.inbound == []  # 不值得说 → 沉默
        assert len(provider.calls) == 1  # 零生成稿回合
        saved = [store.get_reaction(mid)
                 for mid in plugin._fixture_mail_ids]
        saved = [r for r in saved if r is not None]
        assert len(saved) == 1  # 反应照记（可审计）
        assert saved[0]["share_worthy"] is False
        assert state.last_attempt()["outcome"] == "model_skip"

    def test_push_recorded_on_success(self, tmp_path):
        provider = V2Provider(reaction_blocks=[GOOD_REACTION])
        plugin, _gov, _mail, _state, store = _wake(tmp_path, provider=provider)
        assert asyncio.run(plugin.tick(BASE)) == 1
        pushes = store.list_pushes()
        assert len(pushes) == 1 and pushes[0]["source"] == "wake"

    def test_no_push_recorded_on_silence(self, tmp_path):
        provider = V2Provider(reaction_blocks=[NO_REACTION])
        plugin, _gov, _mail, _state, store = _wake(tmp_path, provider=provider)
        asyncio.run(plugin.tick(BASE))
        assert store.list_pushes() == []  # 沉默零落账

    def test_store_absent_compat_form(self, tmp_path):
        """store 缺省=反应阶段未激活（兼容形态）：零反应调用零落库，
        心事闸+模板照常（step2 行为）。"""
        provider = V2Provider()
        plugin, _gov, _mail, state, store = _wake(
            tmp_path, provider=provider, affect=False)
        assert store is None
        assert asyncio.run(plugin.tick(BASE)) == 1
        assert [c for c in provider.calls
                if "entry_reaction" in c["prompt"]] == []  # 零反应调用
        assert plugin._ctx.bus.inbound[0].metadata["reaction_ref"] == ""

    def test_recall_flows_into_reaction_and_hooks(self, tmp_path):
        provider = V2Provider(reaction_blocks=[GOOD_REACTION])
        plugin, _gov, _mail, _state, store = _wake(
            tmp_path, provider=provider,
            recall_readend=lambda q: "用户之前聊过算法焦虑")
        assert asyncio.run(plugin.tick(BASE)) == 1
        reaction_prompt = provider.calls[0]["prompt"]
        assert "算法焦虑" in reaction_prompt  # 真实 recall 入反应注入
        msg = plugin._ctx.bus.inbound[0]
        shared_mid = msg.metadata["job_id"][len("wake:"):]  # 实际选品
        reaction = store.get_reaction(shared_mid)
        assert reaction["memory_hooks"] == ["用户之前聊过算法焦虑"]


# ── config reaction_ttl_hours ────────────────────────────────────

class TestConfigKey:
    def test_default(self):
        fields = Config.__dataclass_fields__
        assert fields["reaction_ttl_hours"].default == 72

    def test_load_maps_key(self, tmp_path):
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({
            "provider": "qwen", "model": "m", "reaction_ttl_hours": 24,
        }), encoding="utf-8")
        assert Config.load(cfg).reaction_ttl_hours == 24

    def test_validation_fail_loud(self):
        for bad in (0, -1, "72", True, 7.5):
            with pytest.raises(ValueError) as ei:
                _validate({"reaction_ttl_hours": bad})
            assert "config.reaction_ttl_hours" in str(ei.value)

    def test_example_synced(self):
        example = json.loads(
            (REPO_ROOT / "config.example.json").read_text(encoding="utf-8"))
        assert example["reaction_ttl_hours"] == 72
