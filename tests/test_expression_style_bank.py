"""主动表达动态风格范本库与插件接线测试（全离线）。"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

from agent.affect import AffectStore
from agent.config import Config
from agent.eventmail import EventMailStore
from agent.expression_delivery import ExpressionDeliveryLedger
from agent.expression_style_bank import (
    EXPANDED_MIN_CHARS,
    ExpressionStyleBank,
    format_style_examples_block,
    parse_corpus_examples,
)
from agent.plugins.base import PluginContext
from agent.plugins.builtin.wake_plugin import WakePlugin
from agent.proactive_governance import ProactiveGovernance
from agent.self_expression import NATURAL_EXPRESSION_SYSTEM, build_expression_prompt
from agent.self_state import SelfStateStore
from agent.wake import WakeState


def _sample_corpus_dict() -> dict:
    return {
        "version": 2,
        "categories": {
            "direct_detail": {
                "label": "直抛细节/反差",
                "examples": [
                    {
                        "id": "dd_short_1",
                        "text": "这设计居然能把功耗压到 15W，我还以为至少得 40W 起步。",
                        "rhythm_note": "直抛反差",
                        "platform": "zhihu",
                        "approved": True,
                    },
                    {
                        "id": "dd_unapproved",
                        "text": "这条未审核不应该被抽到，长度也足够长用来验证过滤是否生效。",
                        "approved": False,
                    },
                ],
            },
            "short_rant": {
                "label": "短吐槽/情绪反应",
                "examples": [
                    {
                        "id": "sr_short_1",
                        "text": "笑死，花三千多买个智能水杯还要充会员才能看水温。",
                        "rhythm_note": "短吐槽",
                        "platform": "xhs",
                        "approved": True,
                    },
                ],
            },
            "skeptical_poke": {
                "label": "轻挑刺/补视角",
                "examples": [
                    {
                        "id": "sp_long_1",
                        "text": "这方案看着账面上省了不少钱，但前提是家里路由器和老设备都得跟着换一遍，算上折腾时间和隐性替换成本，实际真不一定划算。",
                        "rhythm_note": "补前提条件",
                        "platform": "zhihu",
                        "approved": True,
                    },
                ],
            },
            "casual_connect": {
                "label": "联想/日常挂钩",
                "examples": [
                    {
                        "id": "cc_long_1",
                        "text": "看到这个突然想起以前公司每次换新打卡系统，刚上线的时候吹得天花乱坠，结果折腾两周大家还是老老实实回归手写表格，真就一模一样。",
                        "rhythm_note": "日常联想",
                        "platform": "xhs",
                        "approved": True,
                    },
                ],
            },
        },
        "staging": [
            {
                "id": "staging_only",
                "text": "待初筛池里的内容绝对不能进入正式主动表达抽样。",
                "category": "direct_detail",
                "approved": False,
            }
        ],
    }


def test_parse_filters_unapproved_and_staging():
    parsed = parse_corpus_examples(_sample_corpus_dict())
    all_ids = {ex.id for items in parsed.values() for ex in items}
    assert "dd_unapproved" not in all_ids
    assert "staging_only" not in all_ids
    assert {"dd_short_1", "sr_short_1", "sp_long_1", "cc_long_1"} == all_ids


def test_length_stratified_pairing_and_anti_repetition(tmp_path: Path):
    corpus_file = tmp_path / "corpus.json"
    corpus_file.write_text(json.dumps(_sample_corpus_dict(), ensure_ascii=False), encoding="utf-8")

    bank = ExpressionStyleBank(
        corpus_file,
        sample_count=2,
        recent_category_window=2,
        recent_id_window=4,
        rng=random.Random(7),
    )

    first = bank.sample()
    assert len(first.examples) == 2
    assert first.examples[0].category != first.examples[1].category
    # 第 1 条应为展开档（≥55 字），第 2 条为短切口档（<55 字）
    assert len(first.examples[0].text) >= EXPANDED_MIN_CHARS
    assert len(first.examples[1].text) < EXPANDED_MIN_CHARS

    # 验证渲染文本防串味与多轮 few-shot 消息构造
    assert "只借口吻、断句和切入方式，绝不借里面的话题" in first.rendered
    fewshot = first.to_fewshot_messages()
    assert len(fewshot) == 4
    assert [m["role"] for m in fewshot] == ["user", "assistant", "user", "assistant"]
    assert fewshot[1]["content"] == first.examples[0].text
    assert fewshot[3]["content"] == first.examples[1].text

    # 第二次抽样应避开第一次刚用过的两个分类
    second = bank.sample()
    assert len(second.examples) == 2
    assert set(first.categories).isdisjoint(set(second.categories))


def test_hot_reload_and_fail_open(tmp_path: Path):
    missing = tmp_path / "missing.json"
    bank = ExpressionStyleBank(missing, sample_count=2, rng=random.Random(1))
    assert bank.sample().rendered == ""

    # 损坏 JSON fail-open
    missing.write_text("{broken json", encoding="utf-8")
    assert bank.sample().rendered == ""

    # 写入合法文件后热更新立即生效
    missing.write_text(json.dumps(_sample_corpus_dict(), ensure_ascii=False), encoding="utf-8")
    os.utime(missing, (time.time() + 2, time.time() + 2))
    bundle = bank.sample()
    assert len(bundle.examples) == 2 and bundle.rendered


def test_build_expression_prompt_includes_style_examples_when_provided():
    parsed = parse_corpus_examples(_sample_corpus_dict())
    block = format_style_examples_block([parsed["skeptical_poke"][0], parsed["short_rant"][0]])
    prompt = build_expression_prompt(
        content="新协议实际落地成本高",
        title="某行业新标准发布",
        summary="要求年底前全量切换",
        style_examples=block,
    )
    assert "以下是你平时跟熟人随口聊天的语调参考" in prompt
    assert "智能水杯" in prompt


def test_config_loads_style_bank_settings(tmp_path: Path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps({
            "provider": "deepseek",
            "model": "deepseek-flash",
            "api_key": "k",
            "expression_style_corpus_path": "data/expression_corpus.json",
            "expression_style_sample_count": 0,
        }),
        encoding="utf-8",
    )
    cfg = Config.load(str(cfg_path))
    assert cfg.expression_style_corpus_path == "data/expression_corpus.json"
    assert cfg.expression_style_sample_count == 0


def test_wake_plugin_injects_style_examples_and_logs_metadata(tmp_path: Path):
    corpus_file = tmp_path / "corpus.json"
    corpus_file.write_text(json.dumps(_sample_corpus_dict(), ensure_ascii=False), encoding="utf-8")
    bank = ExpressionStyleBank(corpus_file, sample_count=2, rng=random.Random(3))

    base_ts = time.mktime(time.strptime("2026-12-12 12:00:00", "%Y-%m-%d %H:%M:%S"))
    mail = EventMailStore(tmp_path / "eventmail.db")
    mail.submit_content(
        "feeds:zhihu_hot",
        "batch-1",
        [
            {
                "event_id": "ev-1",
                "revision": "1",
                "title": "谷歌用AI发布17.8亿行Lean代码证明",
                "summary": "解决余氏对称Q稳定性猜想，但证明体积远超人类直接阅读极限",
                "url": "https://example.com/1",
            },
            {
                "event_id": "ev-2",
                "revision": "1",
                "title": "马斯克警告数据中心债务危机",
                "summary": "算力资本开支与融资成本错配",
                "url": "https://example.com/2",
            },
            {
                "event_id": "ev-3",
                "revision": "1",
                "title": "OpenAI发布新模型",
                "summary": "多模态推理更新",
                "url": "https://example.com/3",
            },
        ],
        now=base_ts - 25 * 3600,
    )

    reaction_ok = (
        "<entry_reaction>\n"
        "noticed: yes\nnoticed_why: 有意思的技术切口\n"
        "stance: 17.8亿行机器验过但人读不完挺反常识\n"
        "doubt: 这算真正被人类证明了吗\n"
        "memory_link: none\nrelated_memory_ids: \n"
        "continue_thinking: yes\nexpression_motive: self_reaction\n"
        "</entry_reaction>"
    )

    class _Bus:
        def __init__(self):
            self.inbound = []

        async def publish_inbound(self, msg):
            self.inbound.append(msg)

    class _Provider:
        streams_deltas = False

        def __init__(self):
            self.calls = []

        async def chat(self, *, messages, tools, model, max_tokens, system, **kwargs):
            prompt = messages[-1]["content"]
            self.calls.append({"prompt": prompt, "messages": list(messages), "system": system})
            if system == NATURAL_EXPRESSION_SYSTEM:
                return SimpleNamespace(
                    tool_calls=None,
                    content="谷歌刚放了个 17.8 亿行的 Lean 机器证明，说把一个数学猜想证出来了，但人类根本没法通读校验，你觉得这种算真正被证明了吗？",
                )
            return SimpleNamespace(tool_calls=None, content=reaction_ok)

    log_path = tmp_path / "expr.jsonl"
    provider = _Provider()
    plugin = WakePlugin(
        targets=["qqbot:c2c:owner"],
        governance=ProactiveGovernance(targets=["qqbot:c2c:owner"], cooldown_seconds=0, clock=lambda: base_ts),
        wake_state=WakeState(tmp_path / "wake.db"),
        eventmail=mail,
        daily_cap=4,
        residence_hours=0,
        serendipity_every=0,
        clock=lambda: base_ts,
        expression_v2_enabled=True,
        natural_expression_enabled=True,
        affect_enabled=True,
        affect_store=AffectStore(tmp_path / "affect.db"),
        self_state_store=SelfStateStore(tmp_path / "states.db"),
        delivery_ledger=ExpressionDeliveryLedger(tmp_path / "ledger.db"),
        expression_log_path=log_path,
        style_bank=bank,
    )
    plugin.initialize(PluginContext(bus=_Bus(), provider=provider, model="test-model", max_tokens=512))

    assert asyncio.run(plugin.tick(base_ts)) == 1
    natural_calls = [c for c in provider.calls if c["system"] == NATURAL_EXPRESSION_SYSTEM]
    assert len(natural_calls) == 1
    # 风格范本以真实 user/assistant 多轮 few-shot 注入，不再拼在 user prompt 里
    msgs = natural_calls[0]["messages"]
    assert len(msgs) == 5
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert "起话题示例" in msgs[0]["content"] and msgs[1]["content"].strip()

    logged = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(logged) == 1
    assert len(logged[0]["style_example_ids"]) == 2
    assert len(set(logged[0]["style_categories"])) == 2


def test_empty_content_omits_blank_core_line_and_recent_shares_strips_old_body(tmp_path: Path):
    prompt = build_expression_prompt(
        content="",
        title="国家电网电工类招考疑似泄题",
        summary="武汉警方通报疑似泄题，国网称将重新组织考试",
        recent_shares="《假公函调动警力》、《冷冻杀菌误区》",
    )
    assert "这次想说的核心：" not in prompt
    assert "国家电网电工类招考疑似泄题" in prompt
    assert "《假公函调动警力》" in prompt

    # 验证 WakePlugin._recent_shares_material 只输出话题标题，不回灌旧消息正文
    fake_ledger = SimpleNamespace(
        recent_delivered_shares=lambda channel, chat_id, limit=3: [{
            "title": "假公函调动警力",
            "content": "我最想不通的是中间那一步：假公章怎么能通过核验。",
        }],
    )
    plugin = WakePlugin(
        targets=["qqbot:owner"],
        delivery_ledger=fake_ledger,
        wake_state=WakeState(tmp_path / "wake.db"),
    )
    material = plugin._recent_shares_material("qqbot", "owner")
    assert "假公函调动警力" in material
    assert "我最想不通的是" not in material


def test_persona_exploration_plugin_uses_style_bank_and_logs(tmp_path: Path):
    from agent.persona_store import PersonaStore
    from agent.plugins.builtin.persona_exploration_plugin import PersonaExplorationPlugin

    corpus_file = tmp_path / "corpus.json"
    corpus_file.write_text(json.dumps(_sample_corpus_dict(), ensure_ascii=False), encoding="utf-8")
    bank = ExpressionStyleBank(corpus_file, sample_count=2, rng=random.Random(5))

    store = PersonaStore(tmp_path / "persona.db")
    store.add_note(
        "老设计偏好", "物理按键盲操比大屏顺手多了",
        tier="core_trait", origin="conversation", confirmed_in_chat=True, now=1000.0,
    )
    store.add_curiosity("为什么老式物理旋钮比触控屏安全", context="车机交互", origin="conversation", now=1000.0)

    sent = []
    calls = []

    class _Provider:
        streams_deltas = False

        async def chat(self, *, messages, tools, model, max_tokens, system, **kwargs):
            calls.append({"system": system, "prompt": messages[-1]["content"], "messages": list(messages)})
            if "SETTLE" in system or '"want_to_share"' in system:
                return SimpleNamespace(
                    tool_calls=None,
                    finish_reason="stop",
                    content=json.dumps({
                        "topic": "车机实体按键",
                        "note": "盲操旋钮确实比大屏靠谱",
                        "pin_focus": False,
                        "cooled_note_ids": [],
                        "want_to_share": True,
                        "share_text": "原始草稿",
                    }, ensure_ascii=False),
                )
            return SimpleNamespace(
                tool_calls=None,
                finish_reason="stop",
                content="欧洲新车安全评鉴要求关键功能回归实体按键才给五星，车机屏幕铺满中控结果调空调都要翻两层菜单，真挺离谱的。",
            )

    class _Search:
        async def execute(self, *, query, count=3, need_content=False):
            return {"results": [{"title": "欧洲新车安全评鉴要求回归实体按键", "summary": "盲操比触屏安全三倍", "url": "https://example.com/a"}]}

    class _Embedder:
        def embed(self, text: str):
            return [0.1, 0.2, 0.3, 0.4]

    log_path = tmp_path / "expr.jsonl"
    plugin = PersonaExplorationPlugin(
        store,
        embedder=_Embedder(),
        veda_provider=lambda: "# Isla\n松弛损友",
        search_tool=_Search(),
        share_targets=["qqbot:owner"],
        share_sender=lambda msg: sent.append(msg) or True,
        share_enabled=True,
        share_daily_cap=2,
        share_cooldown_seconds=0,
        style_bank=bank,
        expression_log_path=log_path,
    )
    plugin.initialize(PluginContext(bus=SimpleNamespace(), provider=_Provider(), model="test-model", max_tokens=512))

    res = asyncio.run(plugin.run_cycle(now=2000.0))
    assert res["status"] == "done" and res["shared"] is True
    assert len(sent) == 1
    assert "实体按键" in sent[0].text
    # 第二次 LLM 调用应注入了 Persona V2 热层 + 多轮 few-shot 风格范本
    assert len(calls) == 2
    assert "老设计偏好" in calls[1]["system"]
    assert len(calls[1]["messages"]) == 5
    assert [m["role"] for m in calls[1]["messages"]] == ["user", "assistant", "user", "assistant", "user"]
    logged = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(logged) == 1 and logged[0]["source"] == "persona_exploration"
    assert len(logged[0]["style_example_ids"]) == 2

