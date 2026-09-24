# harness_mem0 · mem0 基线对照 harness（night24）

mem0（第六策略 `strategy="mem0"`）对照 Isla 五行基线的独立评测
harness。立项背景：owner 2026-09-24 指示「把 mem0 当作基线，跑一下
水平，做好自动化」；选型与落选理由存档见
`NOTES/benchmark-assumptions.md` §11。判分面公平硬门与不做清单见
`PLAN-night24.md` 第 0/3 节。

## 纪律速览

- **主仓零依赖**：mem0ai 只装在独立 venv `.venv-mem0/`（repo 根），
  绝不进主仓 `requirements.txt` / 生产装配 / agent 代码；本目录源码
  stdlib-only，mem0 在 `Mem0Memory` 方法内 lazy import。
- **判分面公平**：同题集（esmem 40 分层抽样 seed 20260922 +
  companion 12 全量 = 52 题）、同作答模型/同裁判（config.model 端点
  实际 id）、冻结 rubric `bench-qa-rubric-v1` 与作答
  `bench-qa-answer-v1` 常量逐字节副本（`tests/`
  test_bench_mem0_harness.py 机械断言）、同重试语义（空作答内联重试
  3 次 + 裁判解析失败重判一次）。
- **mem0 默认全管线**：LLM 事实抽取（infer 默认开），不用
  `infer=false` 纯向量模式（那只是又一个 naive_rag）；检索 k 用
  mem0 默认并在 meta 如实记录；逐行 `context_chars` /
  `retrieved_count` 如实对照（条数≠预算如实写明）。
- **凭据零打印**：real 模式运行时 `json.load` 读 config.json 的
  model/api_key/base_url/embedding_*，绝不 cat / 落日志。
- **生产零触碰**：mem0 持久化全在 `--workdir`（缺省 tempfile），
  绝不落 `data/`；生产 `data/memory.db` 零触碰。
- **真实跑归夜间自动化受控执行**（护栏必挂）；pytest 全离线走
  `--mode fake`。

## venv 装配（Python 3.10/3.11；主仓 3.9 不满足 mem0ai 最低要求）

```bash
bash harness_mem0/setup_env.sh          # 建 .venv-mem0/ → 装依赖 → import 预检
# 显式指定解释器（示例：本机 3.11）：
PY_BIN=/path/to/python bash harness_mem0/setup_env.sh
```

预检失败梯子三级：`py -0` 查可用版本 → `uv venv --python 3.11
.venv-mem0` → pinned 旧版 mem0ai（改 requirements 后重跑）。
装配成功后把安装日实际版本回写 `requirements-mem0.txt` 为 `==pin`
并登记 NOTES §11。

## 运行

```bash
# 离线冒烟（pytest 同款路径）：
python harness_mem0/bench_mem0_harness.py --mode fake --persona c1 \
    --workdir <tmp> --out <tmp>/out.json

# real 全量跑（ingest 小时级；中断用同一 --workdir 续跑）：
.venv-mem0/Scripts/python harness_mem0/bench_mem0_harness.py \
    --mode real --sample 40 --seed 20260922 \
    --timeout 180 --budget-minutes 480 --concurrency 8 \
    --workdir <tmp> --out benchmarks/baseline-mem0-n24.json

# 修复轮（裁判解析失败行仅重判；空作答行重建记忆读面整行重跑；
# real 用原 --workdir 持久 chroma，不重 add；备份后就地更新）：
.venv-mem0/Scripts/python harness_mem0/bench_mem0_harness.py \
    --mode real --repair --workdir <原 tmp> \
    --out benchmarks/baseline-mem0-n24.json
```

断点续跑：每 persona 完成后写 `{workdir}/ingested-{pid}.json` 标记，
重跑自动跳过；预算耗尽（`--budget-minutes`）已完成的 persona 不丢。

`--out` 已存在时拒绝执行（不覆盖语义）；确认重跑须显式 `--force`；
只修失败行走 `--repair`。

## 成本口径

- QA 作答/裁判：usage 三键精确计数（重试的每次调用全额累计）。
- ingest（mem0 内部 LLM/向量调用拿不到 usage）：按 add 请求数 ×
  输入字符量 ×0.6 + 抽取事实字符量 ×0.6 估算（中文经验系数，非精确
  计数），`meta.ingestion.usage_estimated.method` 如实登记口径；
  embedding 请求面未计，如实声明。
- 护栏：单请求 `--timeout 180` + 全局 `--budget-minutes 480` +
  ingest 并发 `--concurrency 8` + 请求级重试×3 指数退避。

## 产物

`benchmarks/baseline-mem0-n24.json`（schema `baseline-mem0-v1`）：
`strategies.mem0.{abilities,overall}` + `rows[]`（baseline-z-v1 行形
状 + `strategy="mem0"` + `retrieved_count`）。对照面 =
`benchmarks/baseline-z-n22.json` 五行（同题同判分）。
