#!/usr/bin/env bash
# Isla 数据整组快照/恢复（PLAN-proactive-identity-receipt-closure 设计四）。
#
# 背景：automation/deploy.sh 的归档明确排除 data（--exclude=./data），
# rollback.sh 只恢复代码——「按原流程回滚」不恢复任何数据库。本脚本
# 提供独立、可 review 的数据备份/恢复流程，与代码回滚链路配合使用。
#
# 快照范围（默认三库 = 本轮修改面）：data/isla.db（事件库，含
# share_sources/channel_sequences/expression_identities）、
# data/compaction.db（摘要 checkpoint）、data/expression_delivery.db
# （投递账本 + share_records 缓存）。主 .db 与伴随的 -wal/-shm 一并
# 复制（只拷主文件忽略 WAL 不可接受）；停服并确认写进程退出后复制
# 才是状态一致快照，--stop-service 负责停服等待。
#
# manifest.json 记录文件清单、字节数、sha256、schema 指纹（表+列序）、
# 代码 VERSION 与生成时刻——不含任何凭据明文。归档 chmod 600（既有
# 生产备份要求）。
#
# 用法（在数据所在机器上执行；远程部署流程经 ssh 调用）：
#   bash data_snapshot.sh snapshot --dir /opt/isla [--dest /tmp] \
#        [--stop-service isla-qqbot] [--restart] [--extra data/eventmail.db]
#   bash data_snapshot.sh verify ARCHIVE.tgz
#   bash data_snapshot.sh restore --dir /opt/isla ARCHIVE.tgz \
#        [--stop-service isla-qqbot] [--restart]
#
# 回滚纪律（设计四）：回滚必须停服 → 恢复配套旧代码（rollback.sh）
# 与**整组**数据快照（本脚本 restore）→ 校验 manifest → 启动。不得
# 把新数据库直接交给旧代码当成安全回滚；不得批量把未知消息改成
# delivered。
set -euo pipefail

PY=${ISLA_PY:-python3}
DEFAULT_DBS=(data/isla.db data/compaction.db data/expression_delivery.db)

die() { echo "[data-snapshot] $*" >&2; exit 2; }

DIR=""

wait_service_down() {
    local unit=$1
    systemctl stop "$unit"
    for _ in $(seq 1 60); do
        if [ "$(systemctl is-active "$unit" 2>/dev/null || true)" != "active" ] \
           && ! pgrep -f "python.*$DIR" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    die "停服等待超时：$unit 仍有活动写进程（SQLite 快照须静默）"
}

cmd_snapshot() {
    local dir="" dest="" unit="" restart=0
    local extras=()
    shift # 子命令
    while [ $# -gt 0 ]; do
        case "$1" in
            --dir) dir=$2; shift 2 ;;
            --dest) dest=$2; shift 2 ;;
            --stop-service) unit=$2; shift 2 ;;
            --restart) restart=1; shift ;;
            --extra) extras+=("$2"); shift 2 ;;
            *) die "snapshot 未知参数: $1" ;;
        esac
    done
    [ -n "$dir" ] || die "snapshot 需要 --dir"
    dir=$(cd "$dir" && pwd)
    DIR="$dir"
    export SNAPSHOT_DIR="$dir"
    [ -n "$unit" ] && wait_service_down "$unit"

    local stamp work out
    stamp=$(date +%Y%m%d-%H%M%S)
    dest=${dest:-/tmp}
    mkdir -p "$dest"
    out="$dest/isla-data-$stamp.tgz"
    work=$(mktemp -d)
    mkdir -p "$work/data"

    local found=0 f base
    for f in "${DEFAULT_DBS[@]}" "${extras[@]:-}"; do
        [ -n "${f:-}" ] || continue
        if [ -f "$dir/$f" ]; then
            base=$(basename "$f")
            cp "$dir/$f" "$work/data/$base"
            # WAL/SHM 伴随文件存在则一并快照（一致快照必须含 WAL）
            [ -f "$dir/$f-wal" ] && cp "$dir/$f-wal" "$work/data/$base-wal"
            [ -f "$dir/$f-shm" ] && cp "$dir/$f-shm" "$work/data/$base-shm"
            found=1
        else
            echo "[data-snapshot] 跳过不存在的库: $f"
        fi
    done
    [ "$found" -eq 1 ] || die "未找到任何可快照的数据库"
    [ -f "$dir/VERSION" ] && cp "$dir/VERSION" "$work/VERSION"

    SNAPSHOT_WORK="$work" "$PY" - <<'PYEOF'
import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone

work = os.environ["SNAPSHOT_WORK"]
dir_ = os.environ["SNAPSHOT_DIR"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def schema_fingerprint(path):
    """schema 指纹：表名 + 列名（按序）的确定性清单——旧代码/新代码
    schema 差异可核对。"""
    try:
        conn = sqlite3.connect(path)
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
            " ORDER BY name")]
        out = {}
        for t in tables:
            cols = [r[1] for r in conn.execute(
                f"PRAGMA table_info({t})")]
            out[t] = cols
        conn.close()
        return out
    except Exception as e:
        return {"error": str(e)}


data_dir = os.path.join(work, "data")
files = []
for name in sorted(os.listdir(data_dir)):
    p = os.path.join(data_dir, name)
    entry = {"path": f"data/{name}", "bytes": os.path.getsize(p),
             "sha256": sha256(p)}
    if name.endswith(".db"):
        entry["schema"] = schema_fingerprint(p)
    files.append(entry)
version = ""
vp = os.path.join(work, "VERSION")
if os.path.exists(vp):
    version = open(vp, encoding="utf-8").read().strip()
manifest = {
    "generated_at": datetime.now(timezone.utc).isoformat(
        timespec="seconds"),
    "code_version": version,
    "snapshot_dir": dir_,
    "files": files,
    "wal_policy": "主库与伴随 -wal/-shm 一并快照（停服静默态复制）",
    "credentials": "本清单不含凭据明文",
}
with open(os.path.join(work, "manifest.json"), "w",
          encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)
print(f"[data-snapshot] manifest: {len(files)} 个文件，"
      f"代码版本 {version or '未知'}")
PYEOF

    # --force-local：Windows 盘符路径（E:\…）不被 GNU tar 当作远程
    # 主机（Linux 服务器上无影响）
    tar czf "$out" --force-local -C "$work" data manifest.json \
        $( [ -f "$work/VERSION" ] && echo VERSION )
    chmod 600 "$out"
    rm -rf "$work"
    echo "[data-snapshot] 快照完成: $out"
    if [ "$restart" -eq 1 ] && [ -n "$unit" ]; then
        systemctl start "$unit"
        echo "[data-snapshot] 已重启 $unit"
    fi
    return 0
}

cmd_verify() {
    local archive=$1
    [ -f "$archive" ] || die "归档不存在: $archive"
    export VERIFY_ARCHIVE=$(cd "$(dirname "$archive")" && pwd)/$(basename "$archive")
    "$PY" - <<'PYEOF'
import hashlib
import json
import os
import tarfile
import tempfile

archive = os.environ["VERIFY_ARCHIVE"]
with tarfile.open(archive, "r:gz") as tar:
    manifest = json.load(tar.extractfile("manifest.json"))
    ok = True
    with tempfile.TemporaryDirectory() as td:
        tar.extractall(td)
        for entry in manifest["files"]:
            p = os.path.join(td, entry["path"])
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            size = os.path.getsize(p)
            status = "ok" if (h == entry["sha256"]
                              and size == entry["bytes"]) else "MISMATCH"
            if status != "ok":
                ok = False
            print(f"  {entry['path']}: {size}B {status}")
    print(f"[data-snapshot] verify {archive}: "
          f"{'PASS' if ok else 'FAIL'}（生成于 {manifest['generated_at']}，"
          f"代码 {manifest['code_version'] or '未知'}）")
    raise SystemExit(0 if ok else 1)
PYEOF
}

cmd_restore() {
    local dir="" archive="" unit="" restart=0
    shift # 子命令
    while [ $# -gt 0 ]; do
        case "$1" in
            --dir) dir=$2; shift 2 ;;
            --stop-service) unit=$2; shift 2 ;;
            --restart) restart=1; shift ;;
            *) archive=$1; shift ;;
        esac
    done
    [ -n "$dir" ] || die "restore 需要 --dir"
    [ -n "$archive" ] || die "restore 需要归档路径"
    dir=$(cd "$dir" && pwd)
    DIR="$dir"
    export RESTORE_DIR="$dir"
    export RESTORE_ARCHIVE=$(cd "$(dirname "$archive")" && pwd)/$(basename "$archive")

    echo "[data-snapshot] restore 前校验归档完整性"
    cmd_verify "$archive" || die "归档校验失败，拒绝恢复"

    [ -n "$unit" ] && wait_service_down "$unit"

    "$PY" - <<'PYEOF'
import hashlib
import json
import os
import shutil
import tarfile
import tempfile

dir_ = os.environ["RESTORE_DIR"]
archive = os.environ["RESTORE_ARCHIVE"]
with tarfile.open(archive, "r:gz") as tar:
    manifest = json.load(tar.extractfile("manifest.json"))
    with tempfile.TemporaryDirectory() as td:
        tar.extractall(td)
        # 安装前二次校验（verify 已做过一遍；双检防归档在两步之间变化）
        for entry in manifest["files"]:
            p = os.path.join(td, entry["path"])
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            if h != entry["sha256"]:
                raise SystemExit(f"[data-snapshot] 校验失败: {entry['path']}")
        for entry in manifest["files"]:
            p = os.path.join(td, entry["path"])
            name = os.path.basename(entry["path"])
            target = os.path.join(dir_, "data", name)
            # 清掉被恢复库在本机的陈旧 WAL/SHM（换库不换 WAL 必损坏）
            for suffix in ("-wal", "-shm"):
                stale = target + suffix
                if os.path.exists(stale) and not any(
                        f["path"].endswith(name + suffix)
                        for f in manifest["files"]):
                    os.remove(stale)
                    print(f"[data-snapshot] 移除陈旧 {name}{suffix}")
            shutil.copy2(p, target)
            # 装机后逐文件哈希复核（不信任复制过程）
            h = hashlib.sha256(open(target, "rb").read()).hexdigest()
            if h != entry["sha256"]:
                raise SystemExit(
                    f"[data-snapshot] 装机后校验失败: {entry['path']}")
            print(f"[data-snapshot] 恢复 {entry['path']} → {target}（哈希复核 ok）")
print("[data-snapshot] 恢复完成（安装后哈希与 manifest 一致）")
PYEOF

    echo "[data-snapshot] 回滚纪律：恢复配套旧代码请另跑 rollback.sh；"
    echo "                不要把新数据库交给旧代码当成安全回滚。"
    if [ "$restart" -eq 1 ] && [ -n "$unit" ]; then
        systemctl start "$unit"
        echo "[data-snapshot] 已重启 $unit"
    fi
    return 0
}

case "${1:-}" in
    snapshot) cmd_snapshot "$@" ;;
    verify) [ $# -ge 2 ] || die "verify 需要归档路径"; cmd_verify "$2" ;;
    restore) [ $# -ge 2 ] || die "restore 需要参数"; cmd_restore "$@" ;;
    *) sed -n '2,30p' "$0"; exit 2 ;;
esac
