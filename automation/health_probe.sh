#!/usr/bin/env bash
# Isla 服务器健康探针（night13 sched13-alert）。
#
# systemd timer 每 15 分钟触发一次；异常经 eventmail 信箱报 Alert
# （tools/eventmail_submit.py 直投 sqlite）。同源同日幂等去重防
# flapping：event_id 含日期（<check>-YYYYMMDD），同一天同一检查项的
# 重复异常只记一次，次日状态持续才重报。
#
# 检查项：
#   1. 根分区磁盘使用率 > 85%（DISK_THRESHOLD 可覆盖）
#   2. systemctl is-active isla-qqbot 失败
#   3. 最新备份文件（BACKUP_DIR，默认 /opt/backups）缺失或超 48h
#
# 环境变量可覆盖：ISLA_DIR（缺省 /opt/isla）、DISK_THRESHOLD、
# BACKUP_DIR、BACKUP_MAX_AGE_H。
# 任一检查异常不影响其余检查；脚本恒 exit 0（异常已转 Alert，
# oneshot 服务不因此标 failed）。
set -uo pipefail

ISLA_DIR=${ISLA_DIR:-/opt/isla}
DISK_THRESHOLD=${DISK_THRESHOLD:-85}
BACKUP_DIR=${BACKUP_DIR:-/opt/backups}
BACKUP_MAX_AGE_H=${BACKUP_MAX_AGE_H:-48}

PYTHON="$ISLA_DIR/.venv/bin/python"
[ -x "$PYTHON" ] || PYTHON=python3
SUBMIT="$ISLA_DIR/tools/eventmail_submit.py"
DB="$ISLA_DIR/data/eventmail.db"
TODAY=$(date +%Y%m%d)

report() { # $1=check 名  $2=detail（单行文本，进 payload JSON）
  "$PYTHON" "$SUBMIT" --db "$DB" --type alert --source health \
    --event-id "$1-$TODAY" \
    --payload "{\"check\": \"$1\", \"detail\": \"$2\", \"observed_at\": \"$(date -Is)\"}" \
    || echo "[health-probe] report_alert 失败: $1" >&2
}

FAILED=0

# 1) 磁盘使用率（根分区）
USAGE=$(df -P / | awk 'NR==2 {gsub(/%/, "", $5); print $5}')
if [ -n "$USAGE" ] && [ "$USAGE" -gt "$DISK_THRESHOLD" ]; then
  report disk "根分区使用率 ${USAGE}% 超过阈值 ${DISK_THRESHOLD}%"
  FAILED=$((FAILED+1))
fi

# 2) isla-qqbot 服务状态
if ! systemctl is-active --quiet isla-qqbot; then
  report isla-qqbot "systemctl is-active isla-qqbot 失败（服务非 active）"
  FAILED=$((FAILED+1))
fi

# 3) 最新备份文件（缺失 / 超 48h）
LATEST=""
if [ -d "$BACKUP_DIR" ]; then
  LATEST=$(find "$BACKUP_DIR" -type f -printf '%T@ %p\n' 2>/dev/null \
    | sort -rn | head -1 | cut -d' ' -f2-)
fi
if [ -z "$LATEST" ]; then
  report backup "备份目录 $BACKUP_DIR 不存在或无任何备份文件"
  FAILED=$((FAILED+1))
else
  NOW_EPOCH=$(date +%s)
  FILE_EPOCH=$(stat -c %Y "$LATEST" 2>/dev/null || echo 0)
  AGE_H=$(( (NOW_EPOCH - FILE_EPOCH) / 3600 ))
  if [ "$AGE_H" -gt "$BACKUP_MAX_AGE_H" ]; then
    report backup "最新备份 $LATEST 已 ${AGE_H}h（阈值 ${BACKUP_MAX_AGE_H}h）"
    FAILED=$((FAILED+1))
  fi
fi

if [ "$FAILED" -eq 0 ]; then
  echo "[health-probe] all checks passed"
else
  echo "[health-probe] $FAILED 项异常已报 Alert（eventmail: $DB）"
fi
exit 0
