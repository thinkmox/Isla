"""mem0 基线对照 harness（night24-mem0-regate）：第六策略 mem0 × 同判分面。

独立 venv 纪律（PLAN-night24 第 0 节）：本文件 stdlib-only，mem0ai 只在
Mem0Memory 适配类方法内 lazy import（未装配 .venv-mem0/ 时 fail-loud 提
示），绝不进主仓 requirements/生产装配/agent 代码。主仓 Python 3.9 兼容。

判分面公平硬门：同题集（esmem 40 分层抽样 seed 20260922 + companion 12
全量 = 52 题）、同作答模型/同裁判（config.model 端点实际 id）、冻结
rubric bench-qa-rubric-v1 与作答 bench-qa-answer-v1 常量逐字节副本（主
仓测试断言与 tools/bench_qa 一致，防副本漂移）、同重试语义（空作答内联
重试 3 次 + 裁判解析失败重判一次）。mem0 用默认全管线（LLM 事实抽取，
infer 默认开）；检索 k 用 mem0 默认并在 meta 如实记录，逐行
context_chars / retrieved_count 如实对照。

产物：benchmarks/baseline-mem0-n24.json（schema baseline-mem0-v1，行形状
与 baseline-z-v1 行兼容 + strategy="mem0" + retrieved_count）。已存在须
--force（不覆盖既有资产语义）。真实触网只归 CLI 受控执行（owner/夜间自
动化），全离线 pytest 走 --mode fake。

用法示例：
  python harness_mem0/bench_mem0_harness.py --mode fake --persona c1 \
      --workdir <tmp> --out <tmp>.json
  .venv-mem0/Scripts/python harness_mem0/bench_mem0_harness.py --mode real \
      --sample 40 --seed 20260922 --timeout 180 --budget-minutes 480 \
      --concurrency 8 --workdir <tmp> --out benchmarks/baseline-mem0-n24.json
  # 修复轮（初跑备份后就地更新）：
  ... --repair --out benchmarks/baseline-mem0-n24.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ── 冻结判分面常量（tools/bench_qa.py 同源副本，逐字节一致由主仓测试
#    机械保证——判分面公平的硬门；改 tools/bench_qa 常量必须同步本副本
#    并重新登记 NOTES/benchmark-assumptions.md）─────────────────────

# 内联重试（night22-bench-hardening 语义）：空作答最多重试 3 次（指数退
# 避小睡眠）、裁判 JSON 解析失败同 prompt 重判 1 次——rubric
# bench-qa-rubric-v1 与作答 bench-qa-answer-v1 版本零改动（重试不换
# prompt 只加次数）。重试的每次调用 usage 全额累计进行成本。
ANSWER_MAX_RETRIES = 3
JUDGE_PARSE_RETRIES = 1
RETRY_BACKOFF_BASE_SECONDS = 1.0
ANSWER_SYSTEM_PROMPT = (
    "你是用户的长期陪伴助手。下面提供你的记忆（历史对话摘录），"
    "结合记忆回答用户的问题；记忆里没有的信息就直说不知道，不要编造。"
)
JUDGE_PROMPT_VERSION = "bench-qa-rubric-v1"
JUDGE_SYSTEM_PROMPT = (
    "你是记忆评测的严格裁判。根据【参考答案】与【判据】给【助手回答】"
    "打 0-5 分：5=正确且含全部要点；4=正确但表述不完整；3=部分正确；"
    "2=明显不完整或含轻微编造；1=沾边或大量编造；0=答非所问、幻觉、"
    "或该拒答未拒答。只输出 JSON："
    '{"score":<0-5 整数>,"rationale":"<一句话理由>"}'
)
# 作答/裁判 max_tokens 与 tools/bench_qa.answer_with_context 同值（2048/1024）
ANSWER_MAX_TOKENS = 2048
JUDGE_MAX_TOKENS = 1024
ANSWER_SYSTEM_VERSION = "bench-qa-answer-v1"

SCHEMA_VERSION = "baseline-mem0-v1"
STRATEGY_ID = "mem0"
SCHEMA_VERSIONS = {"esmem-zh-v1", "companion-zh-v1"}
ESMEM_ABILITIES = {
    "information_extraction", "temporal_reasoning", "conflict_detection",
    "abstention", "user_modeling",
}
COMPANION_ABILITIES = {"noise", "reunion", "combination", "abstention"}

# mem0 侧常量：add 请求级重试（指数退避；护栏语义与判分面重试同款）
MEM0_ADD_MAX_RETRIES = 3
# token 估算口径（ingestion 的 mem0 内部调用拿不到 usage，只能按字符量
# 估算并如实登记：中文经验系数 ≈0.6 token/字符，非精确计数）
EST_TOKENS_PER_CHAR = 0.6


class BudgetExceededError(TimeoutError):
    """全局预算耗尽（--budget-minutes）；断点标记已写盘，同 --workdir 续跑。"""


# ── 题库加载与校验（tools/bench_qa.load_bench 同源副本，stdlib-only）──


def load_bench(path: Any) -> dict:
    """加载并校验题库资产（schema 版本 + 指纹完整性 + 条目形状）。"""

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    schema = raw.get("schema_version")
    if schema not in SCHEMA_VERSIONS:
        raise ValueError(f"不支持的 schema 版本: {schema!r}")
    fingerprint = raw.get("source_fingerprint")
    if not isinstance(fingerprint, dict):
        raise ValueError("题库缺 source_fingerprint（来源指纹必需）")
    if schema == "esmem-zh-v1":
        if fingerprint.get("translation_prompt_version") != "bench-translate-v1":
            raise ValueError("翻译 prompt 版本未登记（须为 bench-translate-v1）")
        for key in ("source_commit", "sampling_seed", "translation_model"):
            if not fingerprint.get(key) and fingerprint.get(key) != 0:
                raise ValueError(f"指纹缺字段: {key}")
        sha = str(fingerprint.get("source_file_sha256", ""))
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("source_file_sha256 非法（须 64 位十六进制）")
    else:
        if not fingerprint.get("author"):
            raise ValueError("自出题指纹须含 author 署名")
    personas = raw.get("personas")
    items = raw.get("items")
    if not isinstance(personas, dict) or not isinstance(items, list) or not items:
        raise ValueError("题库缺 personas/items 或 items 为空")
    for pid, persona in personas.items():
        if "name_zh" not in persona or not isinstance(persona.get("convs"), list):
            raise ValueError(f"persona {pid} 形状非法")
        for conv in persona["convs"]:
            if not conv.get("id") or not isinstance(conv.get("turns"), list):
                raise ValueError(f"persona {pid} 存在形状非法的对话")
            for turn in conv["turns"]:
                if "idx" not in turn or "content" not in turn:
                    raise ValueError(f"persona {pid} 对话 {conv['id']} 回合缺字段")
    abilities = ESMEM_ABILITIES | COMPANION_ABILITIES
    for item in items:
        for key in ("id", "persona", "ability", "question", "reference"):
            if not item.get(key):
                raise ValueError(f"题 {item.get('id')!r} 缺字段 {key}")
        if item["persona"] not in personas:
            raise ValueError(f"题 {item['id']} 引用不存在的 persona")
        if not isinstance(item.get("evidence", []), list):
            raise ValueError(f"题 {item['id']} evidence 非列表")
        if item["ability"] not in abilities:
            raise ValueError(f"题 {item['id']} 能力标签非法: {item['ability']}")
    return raw


def stratified_sample(benches: List[dict], sample: int, seed: int) -> List[dict]:
    """esmem 题按能力分层抽样（tools/bench_baselines 同源副本，确定性）。"""

    if sample <= 0:
        return [item for bench in benches for item in bench["items"]]
    esmem = [
        item for bench in benches
        if bench["schema_version"] == "esmem-zh-v1"
        for item in bench["items"]
    ]
    companion = [
        item for bench in benches
        if bench["schema_version"] == "companion-zh-v1"
        for item in bench["items"]
    ]
    by_ability: Dict[str, List[dict]] = {}
    for item in esmem:
        by_ability.setdefault(item["ability"], []).append(item)
    rng = __import__("random").Random(seed)
    picked: List[dict] = []
    ability_ids = sorted(by_ability)
    per_ability = max(1, sample // max(len(ability_ids), 1))
    for ability in ability_ids:
        pool = by_ability[ability]
        picked.extend(rng.sample(pool, min(per_ability, len(pool))))
    return companion + picked


# ── ingest 对话语面（tools/bench_qa.ingest_persona 的配对同源副本）──
#
# Isla 写路径按 commit_turn(user, assistant) 逐对提交（无配对用户回合以
# "（倾听中）" 占位）。mem0 harness 以同一配对语料逐对 mem0.add——两边
# 吃进的是同一对话内容面，公平性以"同语料同判分"界定。


def _conv_sort_key(conv: dict) -> Tuple[str, str]:
    return (str(conv.get("timestamp") or ""), str(conv.get("id") or ""))


def persona_pairs(persona: dict) -> List[Tuple[str, str]]:
    """一个 persona 全部场次按时间序展开为 (user, assistant) 对序列
    （与 tools/bench_qa.ingest_persona 的 commit 序列逐位一致）。"""

    pairs: List[Tuple[str, str]] = []
    for conv in sorted(persona["convs"], key=_conv_sort_key):
        pending_user: Optional[str] = None
        for turn in sorted(conv["turns"], key=lambda t: int(t["idx"])):
            content = str(turn["content"]).strip()
            if turn.get("role") == "seeker" or pending_user is None:
                if pending_user is not None:
                    pairs.append((pending_user, "（倾听中）"))
                pending_user = content
            else:
                pairs.append((pending_user, content))
                pending_user = None
        if pending_user is not None:
            pairs.append((pending_user, "（倾听中）"))
    return pairs


def build_context(memories: List[str]) -> str:
    """mem0 命中记忆逐行拼接（每条记忆一行，命中序即 mem0 返回序）。

    与 naive_rag 选择器的 user:/assistant: 行格式的差异如实登记在
    meta.mem0_context_format：mem0 存的是抽取事实（无对话角色结构），
    强造角色前缀是伪证。判分面公平性以"同题同判分"界定。"""

    return "\n".join(memories)


# ── 裁判解析（tools/bench_qa._parse_judge 同源副本）──────────────


def _parse_judge(raw: str) -> Tuple[int, str]:
    """宽松解析裁判 JSON（剥围栏取大括号）；失败按 0 分如实记录。"""

    text = (raw or "").strip()
    fence = re.match(r"^```(?:json)?\s*(.+?)\s*```$", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            data = json.loads(text[start:end + 1])
            return int(data["score"]), str(data.get("rationale", ""))
        except Exception:  # noqa: BLE001 —— 裁判输出畸形按 0 分记录
            pass
    return 0, f"裁判输出解析失败: {text[:120]}"


def merge_usage(target: Optional[dict], extra: Optional[dict]) -> dict:
    """把一次调用的 usage 并入累计面（重试的成本全额留痕）。"""

    target = dict(target or {})
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        target[key] = int(target.get(key) or 0) + int((extra or {}).get(key) or 0)
    return target


# ── config 读取（运行时 json.load，键值零打印零落盘）──────────────

# 内置 OpenAI 兼容服务的 base_url 预设（agent/config.py 同款解析语义：
# 显式 base_url > 内置预设 > None）
_BASE_URL_PRESETS = {
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "openai": "https://api.openai.com/v1",
}
_EMBEDDING_DEFAULTS = {
    "model": "text-embedding-v4",
    "dimensions": 1024,
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
}
_ENV_PATTERN = re.compile(r"\$\{([^}]+)\}")


def _interpolate_env(value: str) -> str:
    return _ENV_PATTERN.sub(
        lambda m: os.environ.get(m.group(1), ""), value
    )


class RuntimeConfig:
    """real 模式运行时配置面（绝不打印/落盘内容；错误只提键名）。"""

    def __init__(self, data: dict):
        self.provider = str(data.get("provider") or "")
        self.model = str(data.get("model") or "")
        self.api_key = _interpolate_env(str(data.get("api_key") or ""))
        base_url = data.get("base_url")
        self.base_url = (
            _interpolate_env(str(base_url)) if base_url
            else _BASE_URL_PRESETS.get(self.provider)
        )
        self.embedding_model = str(
            data.get("embedding_model") or _EMBEDDING_DEFAULTS["model"]
        )
        self.embedding_api_key = _interpolate_env(
            str(data.get("embedding_api_key") or "")
        )
        embedding_base_url = data.get("embedding_base_url")
        self.embedding_base_url = (
            _interpolate_env(str(embedding_base_url)) if embedding_base_url
            else _EMBEDDING_DEFAULTS["base_url"]
        )
        self.embedding_dimensions = int(
            data.get("embedding_dimensions") or _EMBEDDING_DEFAULTS["dimensions"]
        )

    @classmethod
    def load(cls, path: Any) -> "RuntimeConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = cls(data if isinstance(data, dict) else {})
        if not cfg.model or not cfg.api_key or not cfg.embedding_api_key:
            raise ValueError(
                "real 模式需要 config 的 api_key 与 embedding_api_key"
                "（触网受控执行，不进 pytest）"
            )
        return cfg


# ── provider（real: stdlib urllib 直连 OpenAI 兼容端点；fake: 确定性假）


_USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")


class OpenAICompatProvider:
    """stdlib urllib 直连 OpenAI 兼容 chat/completions（非流式）。

    与基线判分面对齐点：同 model、同 system+user 消息形、同 max_tokens、
    usage 三键；temperature 不传（端点默认，与 LLMProvider 基线同款）。
    传输级瞬态重试 ×3 指数退避（同 night11 provider 重试语义；4xx 除
    408/429 不重试）。"""

    RETRY_MAX_ATTEMPTS = 3

    def __init__(self, base_url: str, api_key: str, model: str):
        if not base_url:
            raise ValueError("provider 需要 base_url（config.base_url 或内置预设）")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def chat(self, *, system: str, user: str, max_tokens: int,
             timeout: float) -> dict:
        url = self.base_url + "/chat/completions"
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_exc: Optional[BaseException] = None
        for attempt in range(1, self.RETRY_MAX_ATTEMPTS + 1):
            request = urllib.request.Request(url, data=data, headers=headers,
                                             method="POST")
            try:
                with urllib.request.urlopen(request, timeout=timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                content = (((body.get("choices") or [{}])[0]
                            .get("message") or {}).get("content")) or ""
                usage = body.get("usage") or {}
                return {
                    "content": content,
                    "usage": {k: int(usage.get(k) or 0) for k in _USAGE_KEYS},
                }
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code < 500 and exc.code not in (408, 429):
                    raise  # 请求面错误（鉴权/参数）重试无意义，fail-loud
            except Exception as exc:  # noqa: BLE001 —— 瞬态传输错误重试
                last_exc = exc
            if attempt >= self.RETRY_MAX_ATTEMPTS:
                raise last_exc  # type: ignore[misc]
            time.sleep(RETRY_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)))
        raise last_exc  # type: ignore[misc]  # 理论不可达（循环内必返回或抛）


class FakeProvider:
    """确定性假 provider：作答复述记忆面，裁判恒 4 分（管线冒烟用）。"""

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, *, system: str, user: str, max_tokens: int,
             timeout: float) -> dict:
        self.calls += 1
        if "裁判" in (system or ""):
            content = json.dumps(
                {"score": 4, "rationale": "fake 裁判恒定分"},
                ensure_ascii=False,
            )
        else:
            content = f"（fake 回答）就你说的这些，我记得：{user[:80]}"
        return {
            "content": content,
            "usage": {"prompt_tokens": 12, "completion_tokens": 8,
                      "total_tokens": 20},
        }


# ── 记忆适配层（mem0 lazy import / fake 确定性）──────────────────


class Mem0Memory:
    """mem0 适配类：add/search 两方法，方法内 lazy import mem0。

    per-persona 独立实例（chroma 持久化 {workdir}/mem0-{pid}/，实例互不
    相交）；llm/embedder 经 config 键装配（provider openai、temperature
    0）；检索不传 limit——用 mem0 默认并由 meta 如实记录默认值与逐行
    retrieved_count。mem0 键名随版本演进（openai_base_url/base_url 等），
    构造用候选键探测，命中配方进程内缓存。"""

    # 构造探测链：llm/embedder 的 base_url 键名（mem0ai 2.1.0 实测为
    # openai_base_url；候选链兜住版本演进）
    _PROBE_CHAIN = ["openai_base_url", "base_url"]
    _RECIPE_LOCK = threading.Lock()
    _RECIPE: Optional[str] = None  # 进程内命中配方缓存

    def __init__(self, persona_id: str, workdir: Any,
                 llm_cfg: Optional[dict] = None,
                 embedder_cfg: Optional[dict] = None):
        self.persona_id = persona_id
        self.persist_path = Path(workdir) / f"mem0-{persona_id}"
        self.llm_cfg = dict(llm_cfg or {})
        self.embedder_cfg = dict(embedder_cfg or {})
        self._memory: Any = None
        self.add_requests = 0
        self.kwarg_mode: Optional[str] = None  # "user_id" | "filters"（add）
        self.search_mode: Optional[str] = None  # "filters" | "user_id"（search）

    # -- 构造 --

    def _config_for(self, base_url_key: str) -> dict:
        llm_config = {
            "model": self.llm_cfg["model"],
            "api_key": self.llm_cfg["api_key"],
            "temperature": 0,
            base_url_key: self.llm_cfg["base_url"],
        }
        embedder_config = {
            "model": self.embedder_cfg["model"],
            "api_key": self.embedder_cfg["api_key"],
            "embedding_dims": self.embedder_cfg["dims"],
            base_url_key: self.embedder_cfg["base_url"],
        }
        return {
            "llm": {"provider": "openai", "config": llm_config},
            "embedder": {"provider": "openai", "config": embedder_config},
            "vector_store": {
                "provider": "chroma",
                "config": {
                    "path": str(self.persist_path),
                    "collection_name": f"mem0-{self.persona_id}",
                },
            },
            # history db 收进本 harness 的 workdir（mem0ai 2.1.0 键名；
            # 兼容链见 _strip_history——旧版缺此键时回退其默认落点）
            "history_db_path": str(self.persist_path / "history.db"),
        }

    def _strip_history(self, config: dict) -> dict:
        config = dict(config)
        config.pop("history_db_path", None)
        return config

    def _construct(self):
        try:
            os.environ.setdefault("MEM0_TELEMETRY", "False")
            from mem0 import Memory  # lazy import：主仓零依赖纪律
        except ImportError as exc:
            raise RuntimeError(
                "mem0ai 未安装：请先按 harness_mem0/README.md 装配独立 venv"
                " .venv-mem0/（bash harness_mem0/setup_env.sh）；主仓零依赖"
                "纪律下 mem0 绝不进主仓 requirements"
            ) from exc
        cls = type(self)
        with cls._RECIPE_LOCK:
            recipe = cls._RECIPE
        candidates = ([recipe] if recipe else []) + [
            r for r in self._PROBE_CHAIN if r != recipe
        ]
        last_exc: Optional[BaseException] = None
        for base_url_key in candidates:
            try:
                memory = self._from_config(base_url_key)
                with cls._RECIPE_LOCK:
                    cls._RECIPE = base_url_key
                return memory
            except Exception as exc:  # noqa: BLE001 —— 探测下一候选键
                last_exc = exc
        raise RuntimeError(
            f"mem0 Memory.from_config 装配失败（探测链耗尽）: {last_exc}"
        )

    def _from_config(self, base_url_key: str):
        from mem0 import Memory

        config = self._config_for(base_url_key)
        try:
            return Memory.from_config(config)
        except Exception:
            # history 键名随版本演进：剥离后回退 mem0 默认（其默认落
            # 用户目录，仍非本仓 data/；vector_store path 始终在 workdir）
            return Memory.from_config(self._strip_history(config))

    def _ensure(self):
        if self._memory is None:
            self._memory = self._construct()
        return self._memory

    # -- 写路径 --

    def _add_once(self, memory, messages: List[dict]):
        if self.kwarg_mode == "filters":
            return memory.add(messages=messages,
                              filters={"user_id": self.persona_id}, infer=True)
        try:
            result = memory.add(messages=messages,
                                user_id=self.persona_id, infer=True)
            self.kwarg_mode = "user_id"
            return result
        except TypeError:
            result = memory.add(messages=messages,
                                filters={"user_id": self.persona_id},
                                infer=True)
            self.kwarg_mode = "filters"
            return result

    def add(self, user_text: str, assistant_text: str) -> dict:
        """逐对话对 mem0.add（默认全管线 LLM 事实抽取）；请求级重试×3。"""

        memory = self._ensure()
        messages = [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ]
        attempts = 1
        while True:
            self.add_requests += 1
            try:
                result = self._add_once(memory, messages)
                return result if isinstance(result, dict) else {"results": []}
            except Exception:
                if attempts >= MEM0_ADD_MAX_RETRIES:
                    raise
                time.sleep(RETRY_BACKOFF_BASE_SECONDS * (2 ** (attempts - 1)))
                attempts += 1

    # -- 读路径 --

    def search(self, query: str) -> List[str]:
        """mem0.search 默认参数（top_k/threshold 默认值由 meta 如实记录）；
        返回记忆文本列表。mem0ai 2.x 的 search 只认 filters 作用域
        （顶层 user_id 会 ValueError），候选链兜住旧版 user_id 形。"""

        memory = self._ensure()
        if self.search_mode == "user_id":
            result = memory.search(query=query, user_id=self.persona_id)
        else:
            try:
                result = memory.search(
                    query=query, filters={"user_id": self.persona_id}
                )
                self.search_mode = "filters"
            except (TypeError, ValueError):
                result = memory.search(query=query, user_id=self.persona_id)
                self.search_mode = "user_id"
        if isinstance(result, dict):
            result = result.get("results", [])
        texts: List[str] = []
        for entry in result or []:
            if isinstance(entry, dict):
                text = str(entry.get("memory") or entry.get("text") or "")
            else:
                text = str(entry)
            if text.strip():
                texts.append(text.strip())
        return texts

    @staticmethod
    def search_defaults(memory) -> dict:
        """探测 mem0.search 的默认检索参数（meta 如实登记用）。"""

        defaults: Dict[str, Any] = {"top_k": "unknown", "threshold": "unknown"}
        try:
            import inspect

            params = inspect.signature(memory.search).parameters
            for param, key in (("top_k", "top_k"), ("limit", "top_k"),
                               ("threshold", "threshold")):
                if param in params:
                    value = params[param].default
                    if isinstance(value, int) or isinstance(value, float):
                        defaults[key] = value
        except Exception:  # noqa: BLE001 —— 探测失败如实记 unknown
            pass
        return defaults


class FakeMemory:
    """确定性假记忆（离线端到端）：词面 2-gram 相交即命中，入库序返回。"""

    DEFAULT_K = 6

    def __init__(self, persona_id: str, workdir: Any,
                 llm_cfg: Optional[dict] = None,
                 embedder_cfg: Optional[dict] = None):
        self.persona_id = persona_id
        self.entries: List[str] = []
        self.add_requests = 0

    @staticmethod
    def _grams(text: str) -> List[str]:
        cleaned = "".join(text.split()) or "空"
        return [cleaned[i:i + 2] for i in range(max(len(cleaned) - 1, 1))]

    def add(self, user_text: str, assistant_text: str) -> dict:
        self.add_requests += 1
        self.entries.append(f"user: {user_text}\nassistant: {assistant_text}")
        return {"results": []}

    def search(self, query: str) -> List[str]:
        query_grams = set(self._grams(query))
        hits = [e for e in self.entries if query_grams & set(self._grams(e))]
        return hits[-self.DEFAULT_K:]


def build_memory(mode: str, persona_id: str, workdir: Any,
                 llm_cfg: dict, embedder_cfg: dict):
    if mode == "fake":
        return FakeMemory(persona_id, workdir)
    return Mem0Memory(persona_id, workdir, llm_cfg, embedder_cfg)


def mem0_installed_version() -> Any:
    try:
        import importlib.metadata as metadata

        return metadata.version("mem0ai")
    except Exception:  # noqa: BLE001 —— fake 模式/未装配环境如实记 None
        return None


# ── QA 管线（重试语义与 tools/bench_qa.answer_with_context 同款）──


def guarded_call(provider, system: str, user: str, max_tokens: int,
                 args, deadline: float, max_retries: int) -> Tuple[dict, int, dict]:
    """传输级重试后的判分调用 + 空回复内联重试（指数退避，usage 全留痕）。"""

    if time.monotonic() > deadline:
        raise TimeoutError("总预算耗尽（--budget-minutes 护栏触发）")
    response = provider.chat(system=system, user=user,
                             max_tokens=max_tokens, timeout=args.timeout)
    attempts = 1
    usage = response["usage"]
    while not (response["content"] or "").strip() and attempts <= max_retries:
        time.sleep(RETRY_BACKOFF_BASE_SECONDS * (2 ** (attempts - 1)))
        response = provider.chat(system=system, user=user,
                                 max_tokens=max_tokens, timeout=args.timeout)
        usage = merge_usage(usage, response["usage"])
        attempts += 1
    return response, attempts, usage


def answer_and_judge(item: dict, context: str, provider, answer_model: str,
                     args, deadline: float) -> dict:
    """给定上下文的单题作答+裁判（与 bench_qa.answer_with_context 同语义）。"""

    criteria = item.get("criteria") or "按参考答案要点判分。"
    answer_user = (
        f"【记忆】\n{context or '（无可用记忆）'}\n\n【用户问题】\n{item['question']}"
    )
    answer_resp, answer_attempts, answer_usage = guarded_call(
        provider, ANSWER_SYSTEM_PROMPT, answer_user, ANSWER_MAX_TOKENS,
        args, deadline, ANSWER_MAX_RETRIES,
    )
    answer = (answer_resp["content"] or "").strip()
    judge_user = json.dumps({
        "question": item["question"],
        "reference": item["reference"],
        "criteria": criteria,
        "answer": answer,
    }, ensure_ascii=False)
    judge_resp, judge_attempts, judge_usage = guarded_call(
        provider, JUDGE_SYSTEM_PROMPT, judge_user, JUDGE_MAX_TOKENS,
        args, deadline, JUDGE_PARSE_RETRIES,
    )
    score, rationale = _parse_judge(judge_resp["content"] or "")
    if "裁判输出解析失败" in rationale:
        # JSON 解析失败：同 prompt 重判一次（不换 prompt 只加次数）；
        # 重判结果如实采用（仍失败则按 0 分记录，逐行 rationale 留痕）
        if time.monotonic() > deadline:
            raise TimeoutError("总预算耗尽（--budget-minutes 护栏触发）")
        re_resp = provider.chat(system=JUDGE_SYSTEM_PROMPT, user=judge_user,
                                max_tokens=JUDGE_MAX_TOKENS,
                                timeout=args.timeout)
        judge_usage = merge_usage(judge_usage, re_resp["usage"])
        judge_attempts += 1
        score, rationale = _parse_judge(re_resp["content"] or "")
    return {
        "id": item["id"],
        "persona": item["persona"],
        "ability": item["ability"],
        "question": item["question"],
        "reference": item["reference"],
        "answer": answer,
        "context_chars": len(context),
        "judge": {"score": score, "rationale": rationale},
        "answer_usage": answer_usage,
        "judge_usage": judge_usage,
        "answer_attempts": answer_attempts,
        "judge_attempts": judge_attempts,
    }


# ── ingest（per-persona 并行 + 断点标记）─────────────────────────


class IngestStats:
    """ingest 计数面（线程安全聚合）：配对数/请求数/字符量/命中记忆数。"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.pairs_added = 0
        self.add_requests = 0
        self.chars_in = 0
        self.memories_extracted = 0
        self.extracted_chars = 0
        self.skipped_personas: List[str] = []
        self.failed_personas: List[str] = []

    def merge_add(self, requests: int, user_text: str, assistant_text: str,
                  result: dict) -> None:
        """并入一次 add 的计数（requests=本次调用实际请求次数，含重试）。"""
        results = result.get("results") if isinstance(result, dict) else None
        extracted = 0
        extracted_chars = 0
        for entry in results or []:
            if isinstance(entry, dict):
                text = str(entry.get("memory") or entry.get("text") or "")
            else:
                text = str(entry)
            if text.strip():
                extracted += 1
                extracted_chars += len(text.strip())
        with self.lock:
            self.pairs_added += 1
            self.add_requests += requests
            self.chars_in += len(user_text) + len(assistant_text)
            self.memories_extracted += extracted
            self.extracted_chars += extracted_chars

    def skip(self, persona_id: str) -> None:
        with self.lock:
            self.skipped_personas.append(persona_id)

    def failure(self, persona_id: str) -> None:
        with self.lock:
            self.failed_personas.append(persona_id)

    def estimated_usage(self) -> dict:
        """token 口径：mem0 内部调用拿不到 usage，按请求数×字符量估算并
        如实登记（中文经验系数 ≈0.6 token/字符，非精确计数）。"""

        return {
            "method": (
                "add 请求数×输入字符量×0.6 + 抽取事实字符量×0.6（中文经验"
                "系数估算，非精确计数；embedding 请求面未计，如实声明）"
            ),
            "add_requests": self.add_requests,
            "input_tokens_est": round(self.chars_in * EST_TOKENS_PER_CHAR),
            "output_tokens_est": round(
                self.extracted_chars * EST_TOKENS_PER_CHAR
            ),
        }


def run_ingest(args, personas: dict, persona_ids: List[str], workdir: Path,
               llm_cfg: dict, embedder_cfg: dict, deadline: float,
               stats: IngestStats) -> None:
    """per-persona 并行 ingest（mem0 实例互不相交）；断点标记
    {workdir}/ingested-{pid}.json，重跑跳过已完成 persona。"""

    stop = threading.Event()

    def do_persona(pid: str) -> None:
        marker = workdir / f"ingested-{pid}.json"
        if marker.exists():
            stats.skip(pid)
            return
        memory = build_memory(args.mode, pid, workdir, llm_cfg, embedder_cfg)
        pairs = persona_pairs(personas[pid])
        for user_text, assistant_text in pairs:
            if stop.is_set() or time.monotonic() > deadline:
                stop.set()
                return
            before = memory.add_requests
            try:
                result = memory.add(user_text, assistant_text)
            except Exception:
                with stats.lock:
                    stats.add_requests += memory.add_requests - before
                stats.failure(pid)
                raise
            stats.merge_add(memory.add_requests - before, user_text,
                            assistant_text, result)
        marker.write_text(json.dumps({
            "persona": pid,
            "pairs": len(pairs),
            "mode": args.mode,
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }, ensure_ascii=False), encoding="utf-8")

    with ThreadPoolExecutor(max_workers=max(args.concurrency, 1)) as pool:
        futures = [pool.submit(do_persona, pid) for pid in persona_ids]
        for future in futures:
            future.result()
    if stop.is_set():
        raise BudgetExceededError(
            "总预算耗尽（--budget-minutes 护栏触发）：已完成 persona 的断点"
            "标记已写盘，同 --workdir 重跑即断点续跑"
        )


# ── 聚合与产出校验（schema baseline-mem0-v1）─────────────────────


def aggregate_rows(rows: List[dict]) -> dict:
    by_ability: Dict[str, List[int]] = {}
    for row in rows:
        by_ability.setdefault(row["ability"], []).append(row["score"])
    scores = [row["score"] for row in rows]
    return {
        "abilities": {
            ability: sum(per) / len(per)
            for ability, per in sorted(by_ability.items())
        },
        "overall": sum(scores) / len(scores) if scores else 0.0,
    }


def validate_mem0_output(raw: dict) -> None:
    """校验 baseline-mem0-v1 形状：策略行齐备、逐行有分数/成本/检索数。"""

    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"不支持的 schema 版本: {raw.get('schema_version')!r}")
    strategies = raw.get("strategies")
    if not isinstance(strategies, dict) or set(strategies) != {STRATEGY_ID}:
        raise ValueError(f"策略面须恰为 {{{STRATEGY_ID!r}}}: {sorted(strategies)}")
    agg = strategies[STRATEGY_ID]
    if "abilities" not in agg or "overall" not in agg:
        raise ValueError(f"策略 {STRATEGY_ID} 聚合缺 abilities/overall")
    rows = raw.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows 为空")
    for row in rows:
        if row.get("strategy") != STRATEGY_ID:
            raise ValueError(f"非法策略行: {row.get('strategy')!r}")
        for key in ("score", "context_chars", "retrieved_count", "judge"):
            if key not in row:
                raise ValueError(f"行 {row.get('id')} 缺 {key}")
    meta = raw.get("meta") or {}
    if not meta.get("fingerprints"):
        raise ValueError("缺题库指纹（meta.fingerprints）")
    if meta.get("items") != len(rows):
        raise ValueError(
            f"meta.items 与 rows 数不一致: {meta.get('items')} != {len(rows)}"
        )


# ── 主流程（ingest → QA → 聚合）─────────────────────────────────


def run_pipeline(args) -> dict:
    started = time.monotonic()
    benches = [load_bench(path) for path in args.bench]
    items_all = stratified_sample(benches, args.sample, args.seed)
    if args.persona:
        items_all = [
            item for item in items_all
            if item["persona"] in set(args.persona)
        ]
    personas = {
        pid: persona
        for bench in benches
        for pid, persona in bench["personas"].items()
    }
    persona_ids = sorted({item["persona"] for item in items_all})

    llm_cfg: dict = {}
    embedder_cfg: dict = {}
    if args.mode == "fake":
        provider: Any = FakeProvider()
        answer_model = args.model or "fake-model"
    else:
        config = RuntimeConfig.load(Path(args.config))
        provider = OpenAICompatProvider(config.base_url, config.api_key,
                                        config.model)
        llm_cfg = {
            "model": config.model,
            "api_key": config.api_key,
            "base_url": config.base_url,
        }
        embedder_cfg = {
            "model": config.embedding_model,
            "api_key": config.embedding_api_key,
            "base_url": config.embedding_base_url,
            "dims": config.embedding_dimensions,
        }
        answer_model = args.model or config.model
    deadline = time.monotonic() + args.budget_minutes * 60.0

    if args.workdir:
        workdir = Path(args.workdir)
        workdir.mkdir(parents=True, exist_ok=True)
    else:
        workdir = Path(tempfile.mkdtemp(prefix="isla-mem0-"))

    stats = IngestStats()
    run_ingest(args, personas, persona_ids, workdir, llm_cfg, embedder_cfg,
               deadline, stats)

    usage_total = {"prompt_tokens": 0, "completion_tokens": 0,
                   "total_tokens": 0}
    rows: List[dict] = []
    search_defaults: Dict[str, Any] = (
        {"top_k": f"fake-memory-{FakeMemory.DEFAULT_K}", "threshold": None}
        if args.mode == "fake" else {}
    )
    for pid in persona_ids:
        memory = build_memory(args.mode, pid, workdir, llm_cfg, embedder_cfg)
        if args.mode == "real" and not search_defaults:
            search_defaults = Mem0Memory.search_defaults(memory._ensure())
        for item in items_all:
            if item["persona"] != pid:
                continue
            texts = memory.search(item["question"])
            context = build_context(texts)
            row = answer_and_judge(item, context, provider, answer_model,
                                   args, deadline)
            for part in ("answer_usage", "judge_usage"):
                usage = row.pop(part) or {}
                for key in usage_total:
                    usage_total[key] += int(usage.get(key) or 0)
            row["strategy"] = STRATEGY_ID
            row["score"] = row["judge"]["score"]
            row["retrieved_count"] = len(texts)
            rows.append(row)

    fingerprints = [bench["source_fingerprint"] for bench in benches]
    doc = {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "mode": args.mode,
            "strategy": STRATEGY_ID,
            "model": answer_model,
            "judge_prompt_version": JUDGE_PROMPT_VERSION,
            "answer_system_version": ANSWER_SYSTEM_VERSION,
            "mem0_version": mem0_installed_version(),
            "mem0_pipeline": "default-full-infer（LLM 事实抽取，非 infer=false 纯向量）",
            "mem0_search_top_k_default": search_defaults.get("top_k", "unknown"),
            "mem0_search_threshold_default": search_defaults.get(
                "threshold", "unknown"
            ),
            "mem0_context_format": (
                "search 命中记忆逐行拼接（每条一行、命中序；mem0 事实无对话"
                "角色结构，与 naive_rag 的 user:/assistant: 行格式差异如实"
                "登记）"
            ),
            "sample": args.sample,
            "seed": args.seed,
            "bench_schemas": [bench["schema_version"] for bench in benches],
            "fingerprints": fingerprints,
            "personas": len(persona_ids),
            "items": len(rows),
            "workdir": str(workdir),
            "elapsed_seconds": round(time.monotonic() - started, 1),
            "timeout": args.timeout,
            "budget_minutes": args.budget_minutes,
            "concurrency": args.concurrency,
            "usage": usage_total,
            "ingestion": {
                "personas": len(persona_ids),
                "skipped_personas": sorted(stats.skipped_personas),
                "failed_personas": sorted(stats.failed_personas),
                "pairs_added": stats.pairs_added,
                "add_requests": stats.add_requests,
                "usage_estimated": stats.estimated_usage(),
            },
            "runtime": {
                "python": platform.python_version(),
                "platform": platform.platform(),
            },
        },
        "strategies": {STRATEGY_ID: aggregate_rows(rows)},
        "rows": rows,
    }
    validate_mem0_output(doc)
    return doc


# ── 修复轮（同 tools/bench_baselines.run_repair 语义）────────────


def run_repair(args) -> dict:
    """修复轮：只重做初跑失败行（管线缺陷不冒充策略差距）。

    - 作答为空的行：重建记忆读面（real 用原 --workdir 持久 chroma，不重
      add 防重复记忆）重算上下文后整行重跑（作答+裁判）；
    - 裁判解析失败且作答非空的行：仅重判（作答原文不动）。
    rubric 语义零改动；修复行打 repair 审计标记，聚合按修复后全量重算；
    初跑产物备份后就地更新（{out}.bak-<时间戳>）。"""

    started = time.monotonic()
    out_path = Path(args.out)
    raw = json.loads(out_path.read_text(encoding="utf-8"))
    backup = out_path.with_name(
        out_path.name + ".bak-" + time.strftime("%Y%m%d%H%M%S")
    )
    shutil.copy2(out_path, backup)

    benches = [load_bench(path) for path in args.bench]
    criteria_by_id = {
        item["id"]: item.get("criteria") or "按参考答案要点判分。"
        for bench in benches
        for item in bench["items"]
    }
    personas = {
        pid: persona
        for bench in benches
        for pid, persona in bench["personas"].items()
    }
    items_by_id = {
        item["id"]: item
        for bench in benches
        for item in bench["items"]
    }

    llm_cfg: dict = {}
    embedder_cfg: dict = {}
    if args.mode == "fake":
        provider: Any = FakeProvider()
        answer_model = args.model or "fake-model"
    else:
        config = RuntimeConfig.load(Path(args.config))
        provider = OpenAICompatProvider(config.base_url, config.api_key,
                                        config.model)
        llm_cfg = {
            "model": config.model,
            "api_key": config.api_key,
            "base_url": config.base_url,
        }
        embedder_cfg = {
            "model": config.embedding_model,
            "api_key": config.embedding_api_key,
            "base_url": config.embedding_base_url,
            "dims": config.embedding_dimensions,
        }
        answer_model = args.model or config.model
    deadline = time.monotonic() + args.budget_minutes * 60.0
    # real 修复轮用初跑 workdir（持久 chroma 里已有该 persona 的记忆）
    workdir = Path(raw["meta"]["workdir"])

    rows = raw["rows"]
    rejudge_rows = [
        r for r in rows
        if "裁判输出解析失败" in r["judge"]["rationale"] and r["answer"].strip()
    ]
    rerun_rows = [r for r in rows if not r["answer"].strip()]
    rerun_pids = sorted({r["persona"] for r in rerun_rows})

    usage_total = {"prompt_tokens": 0, "completion_tokens": 0,
                   "total_tokens": 0, "requests": 0}

    # 1) 仅重判（作答原文不动）
    for row in rejudge_rows:
        item = items_by_id[row["id"]]
        judge_user = json.dumps({
            "question": item["question"],
            "reference": item["reference"],
            "criteria": criteria_by_id.get(row["id"]),
            "answer": row["answer"],
        }, ensure_ascii=False)
        response, attempts, usage = guarded_call(
            provider, JUDGE_SYSTEM_PROMPT, judge_user, JUDGE_MAX_TOKENS,
            args, deadline, JUDGE_PARSE_RETRIES,
        )
        usage_total["requests"] += attempts
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage_total[key] += int(usage.get(key) or 0)
        score, rationale = _parse_judge(response["content"] or "")
        row["judge"] = {"score": score, "rationale": rationale}
        row["score"] = score
        row["repair"] = {"rejudged": True}

    # 2) 空作答行：重建记忆读面重跑整行
    for pid in rerun_pids:
        memory = build_memory(args.mode, pid, workdir, llm_cfg, embedder_cfg)
        for row in rerun_rows:
            if row["persona"] != pid:
                continue
            item = items_by_id[row["id"]]
            texts = memory.search(item["question"])
            context = build_context(texts)
            fresh = answer_and_judge(item, context, provider, answer_model,
                                     args, deadline)
            for part in ("answer_usage", "judge_usage"):
                usage = fresh.pop(part) or {}
                usage_total["requests"] += 1
                for key in ("prompt_tokens", "completion_tokens",
                            "total_tokens"):
                    usage_total[key] += int(usage.get(key) or 0)
            fresh["strategy"] = STRATEGY_ID
            fresh["score"] = fresh["judge"]["score"]
            fresh["retrieved_count"] = len(texts)
            fresh["repair"] = {"reanswered": True, "row": row["id"]}
            row.clear()
            row.update(fresh)

    raw["strategies"] = {STRATEGY_ID: aggregate_rows(rows)}
    raw["meta"]["repair"] = {
        "rejudged": len(rejudge_rows),
        "reanswered": len(rerun_rows),
        "usage": usage_total,
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "backup": str(backup),
        "workdir": str(workdir),
        "notes": "修复轮：裁判解析失败行仅重判（作答原文不动）；空作答行"
                 "重建记忆读面整行重跑（real 用原 workdir 持久 chroma，"
                 "不重 add 防重复记忆）；rubric 语义零改动",
    }
    validate_mem0_output(raw)
    return raw


# ── CLI ──────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="mem0 基线对照 harness：ingest → search → 作答 → 裁判"
                    "（schema baseline-mem0-v1）")
    parser.add_argument(
        "--bench", action="append", default=None,
        help="题库路径（可重复；默认 esmem-zh + companion-zh）")
    parser.add_argument("--mode", choices=["fake", "real"], default="fake",
                        help="fake=离线管线冒烟；real=触网受控执行")
    parser.add_argument("--model", default="",
                        help="作答与裁判模型（默认取 config.model；冻结协议）")
    parser.add_argument("--config", default="config.json",
                        help="Isla 配置路径（real 模式；不打印内容）")
    parser.add_argument("--sample", type=int, default=40,
                        help="esmem 题按能力分层抽样 N 题（companion 全保留；"
                             "0=全量；默认 40 = 同 n22 判分面）")
    parser.add_argument("--seed", type=int, default=20260922,
                        help="分层抽样种子（默认 20260922 = 同 n22 判分面）")
    parser.add_argument("--persona", action="append", default=None,
                        help="只跑指定 persona（可重复；大语料分批/试跑用）")
    parser.add_argument("--timeout", type=float, default=180.0,
                        help="单次 LLM 请求超时秒数（护栏，默认 180）")
    parser.add_argument("--budget-minutes", type=float, default=480.0,
                        help="总预算分钟数（护栏，默认 480；超时即停）")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="ingest 逐 persona 并行数（默认 8）")
    parser.add_argument("--workdir", default="",
                        help="mem0 持久化与断点标记目录（缺省 tempfile；"
                             "显式传参支持跨次断点续跑）")
    parser.add_argument("--out", default="benchmarks/baseline-mem0-n24.json",
                        help="产出路径（schema baseline-mem0-v1；已存在须 --force）")
    parser.add_argument("--force", action="store_true",
                        help="产物已存在时允许覆盖（不覆盖既有资产语义）")
    parser.add_argument("--repair", action="store_true",
                        help="修复模式：对 --out 初跑产物只重做失败行"
                             "（裁判解析失败仅重判；空作答整行重跑），"
                             "备份后就地更新")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.bench:
        args.bench = ["benchmarks/esmem-zh.json", "benchmarks/companion-zh.json"]
    try:
        if not args.repair:
            out_path = Path(args.out)
            if out_path.exists() and not args.force:
                print(json.dumps({
                    "ok": False,
                    "error": f"产物已存在: {args.out}（不覆盖语义；确认重跑"
                             "请显式 --force；只修失败行用 --repair）",
                }, ensure_ascii=False))
                return 1
            doc = run_pipeline(args)
        else:
            doc = run_repair(args)
    except Exception as exc:  # noqa: BLE001 —— CLI 边界统一 fail-loud JSON
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps({"ok": True, "meta": doc["meta"],
                      "strategies": doc["strategies"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
