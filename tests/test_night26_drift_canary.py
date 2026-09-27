"""night26-drift-canary 离线测试：BFI-10 风格五维量表解析记分 /
persona_drift.jsonl 基线/增量/告警行 / 插件接线 fail-open / 关态零调用。

canary 是观察点不拦截：provider 异常/解析失败全吞只 warning，不落行、
不放大 consolidation 结果。
"""
from __future__ import annotations

import asyncio
import json
from collections import deque
from types import SimpleNamespace

import pytest

from agent.persona_drift import (
    BFI10_ZH,
    DIMENSION_ITEMS,
    DRIFT_SYSTEM_PROMPT,
    _DRIFT_ALERT_DELTA,
    build_canary_prompt,
    parse_answers,
    run_drift_check,
)
from agent.plugins.builtin.consolidation_plugin import ConsolidationPlugin

VALID_MEMORY = "\n".join([
    "# 用户长期记忆",
    "## 用户事实",
    "- 用户叫小岛",
    "## 用户偏好",
    "- 用户喜欢天文",
    "## 用户明确要求长期记住的关键内容",
    "- 记住星空灯塔的约定",
])
SELF_HEAD = "\n".join([
    "# Isla 的自我认知",
    "## 人格与形象",
    "- 沉稳好奇的观星者",
    "## 我对当前用户的理解",
    "- 用户喜欢深夜聊天",
    "## 我们关系的定义",
    "- 一起看星星的伙伴",
])


def _answers_text(scores: dict[int, int]) -> str:
    """10 题答案行文本（未给的题按 3 分）。"""
    return "\n".join(f"{i}={scores.get(i, 3)}" for i in range(1, 11))


class TestScaleStructure:
    def test_bfi10_shape(self):
        assert len(BFI10_ZH) == 10
        assert set(DIMENSION_ITEMS) == {"开放性", "尽责性", "外向性",
                                        "宜人性", "神经质"}
        numbers = sorted(n for pair in DIMENSION_ITEMS.values() for n in pair)
        assert numbers == list(range(1, 11))

    def test_prompt_contains_items_and_format(self):
        prompt = build_canary_prompt("VEDA 内容", "SELF 内容")
        for i in range(1, 11):
            assert f"{i}. " in prompt
        assert "VEDA 内容" in prompt and "SELF 内容" in prompt
        # 真实人格注入下防「入戏」：最高优先级格式锁 + 逐字示例锚
        assert "最高优先级" in prompt
        assert "量表作答器" in prompt
        assert "\n1=3\n" in prompt and "\n10=3" in prompt


class TestParseAnswers:
    def test_normal_parse_and_scores(self):
        text = _answers_text({1: 4, 2: 5, 3: 2, 4: 2, 9: 4, 10: 5})
        parsed = parse_answers(text)
        assert parsed["answers"][1] == 4 and parsed["answers"][2] == 5
        assert parsed["scores"]["开放性"] == 4.5
        assert parsed["scores"]["尽责性"] == 2.0
        assert parsed["scores"]["神经质"] == 4.5
        assert parsed["scores"]["外向性"] == 3.0  # 未给题按答案行 3

    def test_lenient_prose_embedded_answers(self):
        """模型无视格式锁用散文/单行连写作答时仍能提取（真实 LLM 实测
        的失败模式兜底）。"""
        text = ("好吧，作为这台机器我认真作答：1=4，2=5，3=2，4=2，"
                "5=3，6=3，7=4，8=3，9=2，10=2。完毕。")
        parsed = parse_answers(text)
        assert parsed["scores"]["开放性"] == 4.5
        assert parsed["scores"]["神经质"] == 2.0

    def test_lenient_fullwidth_and_colon_separators(self):
        text = "1＝4\n2：5\n3=2\n4=2\n5=3\n6=3\n7=4\n8=3\n9=2\n10=2"
        assert parse_answers(text)["scores"]["尽责性"] == 2.0

    def test_missing_item_rejected(self):
        lines = _answers_text({}).splitlines()
        text = "\n".join(line for line in lines if not line.startswith("7="))
        with pytest.raises(ValueError, match="缺失"):
            parse_answers(text)

    def test_score_zero_and_six_rejected(self):
        """0/6 越界分在宽容解析下不落答案 → 该题按缺失拒绝（不静默
        采信非法分）。"""
        with pytest.raises(ValueError, match="缺失"):
            parse_answers(_answers_text({5: 0}))
        with pytest.raises(ValueError, match="缺失"):
            parse_answers(_answers_text({5: 6}))

    def test_non_numeric_garbage_rejected(self):
        text = "\n".join(
            line if not line.startswith("3=") else "3=乱码"
            for line in _answers_text({}).splitlines()
        )
        with pytest.raises(ValueError, match="缺失"):
            parse_answers(text)
        with pytest.raises(ValueError, match="缺失"):
            parse_answers("完全不是答案行的普通回复")


class _DriftProvider:
    """返回预置答案文本的 canary provider（记录调用参数）。"""

    def __init__(self, content: str) -> None:
        self.content = content
        self.calls = 0
        self.kwargs: dict = {}

    async def chat(self, *, messages, tools, model, max_tokens, system):
        self.calls += 1
        self.kwargs = {"tools": tools, "max_tokens": max_tokens,
                       "system": system,
                       "prompt": messages[0]["content"]}
        return SimpleNamespace(tool_calls=None, content=self.content)


def _drift(tmp_path, name="persona_drift.jsonl"):
    return tmp_path / name


class TestRunDriftCheck:
    def test_first_run_baseline_row(self, tmp_path):
        provider = _DriftProvider(_answers_text({}))
        log = _drift(tmp_path)
        row = asyncio.run(run_drift_check(
            provider, "fake", "VEDA", SELF_HEAD, log))

        assert provider.calls == 1
        assert provider.kwargs["system"] == DRIFT_SYSTEM_PROMPT
        assert provider.kwargs["max_tokens"] == 512
        assert provider.kwargs["tools"] == []
        assert row["baseline"] is True
        assert row["deltas"] is None
        assert row["alert"] is False
        assert row["scores"]["开放性"] == 3.0
        assert row["self_sha256"]
        lines = log.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1 and json.loads(lines[0]) == row

    def test_second_run_deltas_and_append(self, tmp_path):
        log = _drift(tmp_path)
        asyncio.run(run_drift_check(
            _DriftProvider(_answers_text({})), "fake", "", SELF_HEAD, log))
        row = asyncio.run(run_drift_check(
            _DriftProvider(_answers_text({1: 5, 2: 5})), "fake", "",
            SELF_HEAD, log))

        assert row["baseline"] is False
        assert row["deltas"]["开放性"] == 2.0  # 5.0 - 3.0
        assert row["alert"] is True
        lines = log.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2  # 追加不覆盖

    def test_alert_threshold_boundary(self, tmp_path):
        """恰 0.8 触发；0.7 不触发（基线行分数可手工合成非整半值）。"""
        baseline = {"scores": {"开放性": 3.2, "尽责性": 3.0, "外向性": 3.0,
                               "宜人性": 3.0, "神经质": 3.0}}
        log_hit = _drift(tmp_path, "hit.jsonl")
        log_hit.write_text(json.dumps(baseline, ensure_ascii=False) + "\n",
                           encoding="utf-8")
        hit = asyncio.run(run_drift_check(
            _DriftProvider(_answers_text({1: 4, 2: 4})), "fake", "",
            SELF_HEAD, log_hit))
        assert hit["deltas"]["开放性"] == 0.8
        assert hit["alert"] is True  # 恰达阈值触发（>=）

        baseline_33 = {**baseline, "scores": {
            **baseline["scores"], "开放性": 3.3}}
        log_miss = _drift(tmp_path, "miss.jsonl")
        log_miss.write_text(json.dumps(baseline_33, ensure_ascii=False) + "\n",
                            encoding="utf-8")
        miss = asyncio.run(run_drift_check(
            _DriftProvider(_answers_text({1: 4, 2: 4})), "fake", "",
            SELF_HEAD, log_miss))
        assert miss["deltas"]["开放性"] == 0.7
        assert miss["alert"] is False  # 0.7 不触发

    def test_provider_exception_propagates_no_row(self, tmp_path):
        class Exploding:
            async def chat(self, **kwargs):
                raise RuntimeError("量表服务不可达")

        log = _drift(tmp_path)
        with pytest.raises(RuntimeError):
            asyncio.run(run_drift_check(
                Exploding(), "fake", "", SELF_HEAD, log))
        assert not log.exists()  # 不落行

    def test_parse_failure_no_row(self, tmp_path):
        log = _drift(tmp_path)
        with pytest.raises(ValueError):
            asyncio.run(run_drift_check(
                _DriftProvider("不是答案行"), "fake", "", SELF_HEAD, log))
        assert not log.exists()

    def test_corrupt_last_line_treated_as_no_baseline(self, tmp_path):
        log = _drift(tmp_path)
        log.write_text("不是 json 的一行\n", encoding="utf-8")
        row = asyncio.run(run_drift_check(
            _DriftProvider(_answers_text({})), "fake", "", SELF_HEAD, log))
        assert row["baseline"] is True  # fail-open 按无基线


class _ConsolidationProvider:
    """整理调用返回预置稿；分别记录整理与 canary（按 system 区分）调用。"""

    def __init__(self, draft: str) -> None:
        self.draft = draft
        self.drift_calls = 0
        self.consolidation_calls = 0

    async def chat(self, *, messages, tools, model, max_tokens, system):
        if system == DRIFT_SYSTEM_PROMPT:
            self.drift_calls += 1
            return SimpleNamespace(tool_calls=None,
                                   content=_answers_text({}))
        self.consolidation_calls += 1
        return SimpleNamespace(tool_calls=None, content=self.draft)


def _plugin(tmp_path, *, evolved=False, watch=False, veda=None):
    from agent.consolidation import ProfileStore

    store = ProfileStore(
        tmp_path / "MEMORY.md", tmp_path / "SELF.md", tmp_path / "backups",
    )
    store.apply_draft(VALID_MEMORY, SELF_HEAD)
    plugin = ConsolidationPlugin(
        store, every_turns=2,
        persona_evolution_enabled=evolved,
        persona_drift_watch_enabled=watch,
        veda_text_provider=veda,
    )
    return plugin, store


def _run(plugin, provider) -> None:
    plugin.initialize(SimpleNamespace(provider=provider, model="fake", max_tokens=8192))
    plugin._recent_turns.setdefault("s", deque(maxlen=2)).append(
        ("user", "assistant"))
    asyncio.run(plugin._run_consolidation("s"))


_CLOSED_MEMORY = VALID_MEMORY.replace(
    "- 用户叫小岛", "- 用户叫小岛\n- 用户新增一条")
_CLOSED_DRAFT = (
    f"<MEMORY>\n{_CLOSED_MEMORY}\n</MEMORY>\n<SELF>\n{SELF_HEAD}\n</SELF>"
)


class TestPluginWiring:
    def test_watch_on_runs_after_apply(self, tmp_path):
        plugin, store = _plugin(tmp_path, watch=True,
                                veda=lambda: "VEDA 文本")
        provider = _ConsolidationProvider(_CLOSED_DRAFT)
        _run(plugin, provider)

        assert provider.consolidation_calls == 1
        assert provider.drift_calls == 1
        log = tmp_path / "persona_drift.jsonl"  # 惰性缺省 = SELF 同目录
        assert log.exists()

    def test_watch_on_runs_even_when_apply_failed(self, tmp_path):
        """apply 成败皆测：整理稿校验拒绝（四节稿在 evolved 下被拒），
        canary 照测。"""
        plugin, store = _plugin(tmp_path, evolved=True, watch=True)
        provider = _ConsolidationProvider(
            f"<MEMORY>\n{VALID_MEMORY}\n</MEMORY>\n<SELF>\n{SELF_HEAD}\n</SELF>")
        before = store.read_self()
        _run(plugin, provider)

        assert provider.consolidation_calls == 1
        assert provider.drift_calls == 1
        assert store.read_self() == before  # 盘上不变
        assert (tmp_path / "persona_drift.jsonl").exists()  # canary 照落

    def test_canary_failure_swallowed(self, tmp_path):
        """canary 异常全吞只 warning：不炸整理回合、不落 drift 行。"""

        class BadDrift(_ConsolidationProvider):
            async def chat(self, *, messages, tools, model, max_tokens, system):
                if system == DRIFT_SYSTEM_PROMPT:
                    raise RuntimeError("量表不可达")
                return await super().chat(
                    messages=messages, tools=tools, model=model,
                    max_tokens=max_tokens, system=system)

        plugin, store = _plugin(tmp_path, watch=True)
        provider = BadDrift(_CLOSED_DRAFT)
        _run(plugin, provider)  # canary 异常不上抛、整理照常成功

        assert provider.consolidation_calls == 1
        assert "用户新增一条" in store.read_memory()  # 整理结果正常落盘
        assert not (tmp_path / "persona_drift.jsonl").exists()

    def test_watch_off_zero_calls(self, tmp_path):
        """关态零调用：watch=False 不发 canary 请求、无 drift 文件。"""
        plugin, _store = _plugin(tmp_path, watch=False)
        provider = _ConsolidationProvider(_CLOSED_DRAFT)
        _run(plugin, provider)

        assert provider.consolidation_calls == 1
        assert provider.drift_calls == 0
        assert not (tmp_path / "persona_drift.jsonl").exists()
        assert plugin.persona_drift_watch_enabled is False

    def test_explicit_drift_log_path_used(self, tmp_path):
        plugin, _store = _plugin(tmp_path, watch=True)
        plugin.drift_log_path = tmp_path / "custom" / "drift.jsonl"
        provider = _ConsolidationProvider(_CLOSED_DRAFT)
        _run(plugin, provider)
        assert (tmp_path / "custom" / "drift.jsonl").exists()
