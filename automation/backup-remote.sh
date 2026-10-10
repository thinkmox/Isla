#!/usr/bin/env bash
# Isla 仓库异地备份（night31-backup-remote）：本地 Git Bash 执行。
#
# 目标威胁=开发机单点（git remote 历来为空，全部历史仅存开发机单盘）。
# 缺省备份目标=部署服务器上的 bare 仓 ~/isla-backup.git（零新凭据，
# 复用部署 SSH 通道）；远端 真异地属 owner 可选一步：手动
# `git remote add remote <url>` 后 `ISLA_BACKUP_URL=remote bash
# automation/backup-remote.sh` 复用同脚本，自动化不依赖它。
#
# 用法：bash automation/backup-remote.sh [--init]
#   --init  幂等初始化：服务器建 bare 仓 + 本地 remote backup（已存在
#           则 set-url）。无论是否 --init，末尾都执行
#           `git push backup main --tags`。
#
# 环境变量：ISLA_DEPLOY_HOST（缺省 user@your-server）、
#           ISLA_BACKUP_URL（缺省 $HOST:isla-backup.git，可指 remote）。
set -euo pipefail

HOST=${ISLA_DEPLOY_HOST:-user@your-server}
REMOTE_NAME=backup
REMOTE_URL=${ISLA_BACKUP_URL:-$HOST:isla-backup.git}

if [ "${1:-}" = "--init" ]; then
  echo "[backup] 幂等初始化：服务器 bare 仓 $HOST:~/isla-backup.git"
  ssh "$HOST" "mkdir -p ~/isla-backup.git && git -C ~/isla-backup.git init --bare"
  if git remote get-url "$REMOTE_NAME" >/dev/null 2>&1; then
    git remote set-url "$REMOTE_NAME" "$REMOTE_URL"
    echo "[backup] remote $REMOTE_NAME 已存在，set-url → $REMOTE_URL"
  else
    git remote add "$REMOTE_NAME" "$REMOTE_URL"
    echo "[backup] remote $REMOTE_NAME 已添加 → $REMOTE_URL"
  fi
fi

echo "[backup] git push $REMOTE_NAME main --tags → $REMOTE_URL"
git push "$REMOTE_NAME" main --tags
echo "[backup] 完成"
