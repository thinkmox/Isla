# Isla

Isla 是一个模块化、可扩展的长期陪伴型 AI Agent 核心，支持多渠道接入（CLI / Web / Telegram / QQ / QQ Bot）、长期图记忆与主动表达、上下文压缩与脱水、定时调度、MCP 工具和插件扩展。

## 主要特性

- **多渠道接入**：支持本地 CLI、Web UI (`static/`)、Telegram Bot、OneBot v11 (NapCat QQ) 及 QQ 官方机器人。
- **记忆与上下文管理**：
  - 长期图记忆（向量 + BM25 稀疏混合召回、时间衰减、边级塑性与扩散预算护栏）；
  - 长期档案沉淀（`MEMORY.md` / `SELF.md`）与对话上下文压缩/按需脱水；
  - 可配置的人格提示词（`prompts/VEDA.md`）。
- **插件化微内核**：内置记忆、压缩、沉淀、调度、唤醒、探索、技能、MCP、观测等插件，并支持外部插件目录扩展。
- **工具与安全边界**：内置网页搜索/抓取、历史检索、受控 Shell 工具、子代理派生与安全边界策略。

## 快速开始

1. 安装依赖（Python 3.10+）：

```bash
pip install -r requirements.txt
```

2. 复制配置模板并填入你的 API Key 与渠道参数（`config.json` 已加入 `.gitignore`，请勿提交真实凭据）：

```bash
cp config.example.json config.json
```

3. 启动（按需选择渠道）：

```bash
python main.py              # CLI 模式
python main.py --web        # Web 模式（默认监听 127.0.0.1:8000）
python main.py --telegram   # Telegram Bot 模式
python main.py --qq         # QQ (OneBot/NapCat) 模式
python main.py --qqbot      # QQ 官方机器人模式
```

## 运行测试

```bash
python -m pytest -q
```

## 部署说明

远程部署与回滚脚本位于 `automation/deploy.sh`、`automation/rollback.sh`（以及 Windows 包装脚本 `deploy.bat`、`rollback.bat`）。使用前请通过环境变量显式指定目标主机：

```bash
export ISLA_DEPLOY_HOST="user@your-server"
export ISLA_DEPLOY_DIR="/opt/isla"
bash automation/deploy.sh
```
