#!/usr/bin/env bash
# Isla 一键部署（night11 r11-deploy-e2e）：本地 Git Bash 执行。
#
# 环境变量：ISLA_DEPLOY_HOST（必填，例如 user@your-server）、
# ISLA_DEPLOY_DIR（缺省 /opt/isla）。
#
# 流程：⓪仓库备份推送（backup remote 可用则推全史，失败/未配置仅告警
# 不阻塞——备份是护栏不是门闩）→ ①远程时间戳备份 → ②git archive 推送
# HEAD → ③远程写 VERSION → ④远程 venv 冒烟 + 离线快测子集 → ⑤重启
# isla-qqbot → ⑥健康检查。回滚：automation/rollback.sh（恢复
# /tmp/isla-backup-*.tgz）。
set -euo pipefail

HOST=${ISLA_DEPLOY_HOST:?请先设置环境变量 ISLA_DEPLOY_HOST，例如 user@your-server}
DIR=${ISLA_DEPLOY_DIR:-/opt/isla}
SHORT_COMMIT=$(git rev-parse --short HEAD)

echo "[deploy 0/7] 仓库备份推送（night31-backup-remote stage 0）"
if git remote get-url backup >/dev/null 2>&1; then
  git push backup main --tags \
    || echo "[deploy 0/7] 备份推送失败（告警不阻塞部署）"
else
  echo "[deploy 0/7] 未配置 backup remote（跳过；初始化：bash automation/backup-remote.sh --init）"
fi

echo "[deploy 1/7] 预检权限 + 远程时间戳备份 → $HOST:$DIR"
ssh "$HOST" "set -euo pipefail
  for p in '$DIR' '$DIR/main.py' '$DIR/VERSION'; do
    if [ -e \"\$p\" ] && [ ! -w \"\$p\" ]; then
      echo \"[deploy] 权限不足: \$p 不可写（请先修正属主，如 sudo chown -R \$(id -un):\$(id -gn) '$DIR/main.py' '$DIR/VERSION'）\" >&2
      exit 1
    fi
  done
  f=/tmp/isla-backup-\$(date +%Y%m%d-%H%M%S).tgz
  tar czf \"\$f\" -C '$DIR' \
    --exclude=.venv \
    --exclude=.venv-feeds \
    --exclude=./memory \
    --exclude=./data \
    --exclude=./logs \
    --exclude=./deployment-backups \
    --exclude=./.pytest_cache \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='./config-backup-*' \
    --exclude='./config.json.*' \
    .
  chmod 600 \"\$f\"
  echo \"backup: \$f\""

echo "[deploy 2/7] git archive 推送 HEAD ($SHORT_COMMIT)"
git archive --format=tar HEAD | ssh "$HOST" "tar --no-same-owner --overwrite -xf - -C '$DIR'"

echo "[deploy 3/7] 写 $DIR/VERSION"
VERSION_LINE="$SHORT_COMMIT $(date -u +%Y-%m-%dT%H:%M:%SZ)"
ssh "$HOST" "printf '%s\n' '$VERSION_LINE' > $DIR/VERSION && cat $DIR/VERSION"

echo "[deploy 4/7] 远程 venv 冒烟 + 离线快测子集"
ssh "$HOST" "cd $DIR && .venv/bin/python -c 'import main' && \
  .venv/bin/python -m pytest -q tests/test_night11_scenarios.py tests/test_shell_gate.py tests/test_loop_architecture_gate.py tests/test_plugin_middleware.py tests/test_observability.py"

echo "[deploy 5/7] 重启 isla-qqbot"
ssh "$HOST" "sudo -n systemctl restart isla-qqbot"

echo "[deploy 6/7] 健康检查（sleep 8 → is-active + journal 尾 10 行）"
sleep 8
IS_ACTIVE_RC=0
ssh "$HOST" "systemctl is-active isla-qqbot" || IS_ACTIVE_RC=$?
ssh "$HOST" "journalctl -u isla-qqbot -n 10 --no-pager"
if [ "$IS_ACTIVE_RC" -ne 0 ]; then
  echo "[deploy] 健康检查失败（is-active rc=$IS_ACTIVE_RC）"
  exit "$IS_ACTIVE_RC"
fi
echo "[deploy] 完成: $SHORT_COMMIT → $HOST:$DIR"
