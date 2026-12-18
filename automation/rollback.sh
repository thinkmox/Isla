#!/usr/bin/env bash
# Isla 回滚（night11 r11-deploy-e2e）：恢复远程 /tmp/isla-backup-*.tgz
# 指定或最新一份 → 重启 isla-qqbot → is-active 健康检查。
# 用法：bash automation/rollback.sh [备份文件名]（缺省取按名排序最新）
set -euo pipefail

HOST=${ISLA_DEPLOY_HOST:?请先设置环境变量 ISLA_DEPLOY_HOST，例如 user@your-server}
DIR=${ISLA_DEPLOY_DIR:-/opt/isla}

echo "[rollback 1/4] 选定远程备份"
if [ "$#" -ge 1 ]; then
  BACKUP=$1
else
  BACKUP=$(ssh "$HOST" "ls -1 /tmp/isla-backup-*.tgz 2>/dev/null | sort | tail -1")
fi
if [ -z "$BACKUP" ]; then
  echo "[rollback] 未找到远程备份（/tmp/isla-backup-*.tgz）" >&2
  exit 1
fi
echo "[rollback] 使用备份: $BACKUP"

echo "[rollback 2/4] 停服 + 覆盖解包恢复（保留 .venv/data/memory/logs）"
ssh "$HOST" "sudo -n systemctl stop isla-qqbot"
ssh "$HOST" "tar xzf '$BACKUP' -C '$DIR' \
  --no-same-owner --overwrite \
  --exclude=.venv --exclude=.venv-feeds \
  --exclude=./data --exclude=./memory --exclude=./logs \
  --exclude=./deployment-backups"
ssh "$HOST" "cat '$DIR/VERSION' 2>/dev/null || true"

echo "[rollback 3/4] 启动 isla-qqbot"
ssh "$HOST" "sudo -n systemctl start isla-qqbot"

echo "[rollback 4/4] 健康检查（sleep 8 → is-active）"
sleep 8
IS_ACTIVE_RC=0
ssh "$HOST" "systemctl is-active isla-qqbot" || IS_ACTIVE_RC=$?
if [ "$IS_ACTIVE_RC" -ne 0 ]; then
  ssh "$HOST" "journalctl -u isla-qqbot -n 10 --no-pager" || true
  echo "[rollback] 健康检查失败（is-active rc=$IS_ACTIVE_RC）" >&2
  exit "$IS_ACTIVE_RC"
fi
echo "[rollback] 完成: $BACKUP → $HOST:$DIR"
