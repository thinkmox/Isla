#!/usr/bin/env bash
# RSSHub 服务器自部署（night13 sched13-rsshub）。本地 Git Bash 执行。
#
# 环境变量可覆盖：ISLA_DEPLOY_HOST（缺省 user@your-server）、
# RSSHUB_DIR（缺省 /opt/rsshub）。
#
# 硬约束：RSSHub 只绑 127.0.0.1:1200；rsshub 容器 mem_limit=500m
# （3.6G 内存服务器）。全部输出供 NOTES/proactive-assumptions.md
# 运维小节留痕。
set -euo pipefail

HOST=${ISLA_DEPLOY_HOST:-user@your-server}
DIR=${RSSHUB_DIR:-/opt/rsshub}
LOCAL_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "[rsshub 1/6] 检测 docker（缺失则 apt 安装 docker.io + docker-compose-v2）"
ssh "$HOST" 'if command -v docker >/dev/null 2>&1; then
  echo "docker 已安装: $(docker --version)"
else
  echo "docker 缺失，开始安装…"
  sudo apt-get update -qq
  sudo apt-get install -y docker.io docker-compose-v2
  sudo systemctl enable --now docker
  sudo docker --version
fi'

echo "[rsshub 2/6] 检测 docker compose 子命令"
ssh "$HOST" 'if sudo docker compose version >/dev/null 2>&1; then
  echo "compose: $(sudo docker compose version)"
elif command -v docker-compose >/dev/null 2>&1; then
  echo "compose: $(docker-compose --version)"
else
  echo "docker compose 不可用，尝试安装 docker-compose-v2…"
  sudo apt-get update -qq && sudo apt-get install -y docker-compose-v2
  sudo docker compose version
fi'

echo "[rsshub 3/6] 准备 $DIR 并推送 compose"
ssh "$HOST" "sudo mkdir -p $DIR && sudo chown \$(whoami) $DIR"
scp -q "$LOCAL_DIR/docker-compose.yml" "$HOST:$DIR/docker-compose.yml"

echo "[rsshub 4/6] compose up -d（rsshub + redis）"
ssh "$HOST" "cd $DIR && (sudo docker compose up -d 2>/dev/null || sudo docker-compose up -d)"

echo "[rsshub 5/6] 等待 10s 后本机验证路由"
sleep 10
# 健康验证用内置 test 路由（2026-09-21 实测：diygod/rsshub:latest 已
# 移除 /ruanyifeng 命名空间——上游路由失效案例，详见 NOTES/
# proactive-assumptions.md 维护手册；周刊源改直连原生 atom 不受影响）
VERIFY_PATH=${RSSHUB_VERIFY_PATH:-/test/1}
ssh "$HOST" "curl -fsS -o /tmp/rsshub-probe.out -w 'HTTP %{http_code}\n' http://127.0.0.1:1200$VERIFY_PATH && head -c 200 /tmp/rsshub-probe.out && echo && rm -f /tmp/rsshub-probe.out"
echo "[rsshub 5b] （可选）ruanyifeng 路由探测（404=上游已移除，非本机故障）"
ssh "$HOST" 'curl -s -o /dev/null -w "ruanyifeng route: HTTP %{http_code}\n" http://127.0.0.1:1200/ruanyifeng/blog || true'

echo "[rsshub 6/6] 摘要（容器状态 / 端口绑定 / 内存）"
ssh "$HOST" "cd $DIR && (sudo docker compose ps 2>/dev/null || sudo docker-compose ps); sudo docker ps --format '{{.Names}} {{.Status}} {{.Ports}}' | grep -E 'rsshub|redis'; free -m | head -2"

echo "[rsshub] 完成"
