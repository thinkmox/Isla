#!/usr/bin/env bash
# night24 mem0 基线对照 harness：独立 venv 可重复装配脚本。
#
# 纪律（PLAN-night24 第 0 节）：
# - venv 固定建在 repo 根 .venv-mem0/（路径以 .venv 开头，命中
#   tools/verify.py 门 2.5 的忽略豁免；.gitignore 已有 .venv-mem0/ 条目）；
# - 不触网推理、不碰 config.json（只装依赖 + import 预检 + 版本打印）；
# - 预检失败梯子三级：py -0 查可用版本 → uv 建 3.11 环境 → pinned 旧版
#   mem0ai（改本 requirements 后重跑）。
set -euo pipefail
cd "$(dirname "$0")/.."

VENV_DIR=".venv-mem0"

find_host_python() {
  # 1) 显式 PY_BIN；2) py launcher 找 3.10/3.11/3.12；3) PATH 上的
  #    python3.1x。mem0ai 需 Python >= 3.10（主仓 3.9 不满足，绝不复用）。
  if [ -n "${PY_BIN:-}" ] && "$PY_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    echo "$PY_BIN"; return
  fi
  if command -v py >/dev/null 2>&1; then
    for v in 3.11 3.10 3.12; do
      if py "-$v" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        py "-$v" -c 'import sys; print(sys.executable)'; return
      fi
    done
  fi
  for c in python3.11 python3.10 python3.12 python3 python; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      "$c" -c 'import sys; print(sys.executable)'; return
    fi
  done
  echo "未找到 Python >= 3.10（mem0ai 最低要求；主仓 3.9 不复用）" >&2
  echo "梯子：①py -0 查可用版本；②uv venv --python 3.11 .venv-mem0；③pinned 旧版 mem0ai" >&2
  exit 1
}

HOST_PY="$(find_host_python)"
echo "[setup_env] host python: $HOST_PY ($("$HOST_PY" --version 2>&1))"

if [ ! -x "$VENV_DIR/Scripts/python.exe" ] && [ ! -x "$VENV_DIR/bin/python" ]; then
  # uv 梯子（第二级）：有 uv 且直接建 venv 失败时改走 uv
  if ! "$HOST_PY" -m venv "$VENV_DIR" 2>/dev/null; then
    if command -v uv >/dev/null 2>&1; then
      echo "[setup_env] 直接 venv 失败，改走 uv（第二级梯子）"
      uv venv --python "$HOST_PY" "$VENV_DIR"
    else
      "$HOST_PY" -m venv "$VENV_DIR"
    fi
  fi
fi

if [ -x "$VENV_DIR/Scripts/python.exe" ]; then
  VPY="$VENV_DIR/Scripts/python.exe"   # Windows
else
  VPY="$VENV_DIR/bin/python"           # posix
fi

"$VPY" -m pip install --upgrade pip
"$VPY" -m pip install -r harness_mem0/requirements-mem0.txt

# import 预检 + 版本打印（不触网推理、不碰 config）
"$VPY" - <<'EOF'
import importlib.metadata
import mem0
import sys

version = importlib.metadata.version("mem0ai")
assert sys.version_info >= (3, 10), f"venv python 过低: {sys.version}"
print(f"[setup_env] mem0ai {version} on python {sys.version.split()[0]} — import 预检 OK")
print("[setup_env] 下一步：版本号登记 NOTES §11，并把实际版本回写 "
      "harness_mem0/requirements-mem0.txt 为 ==pin")
EOF
