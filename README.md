# AISQL

AISQL 是一套轻量、透明、可扩展的智能问数（Text-to-SQL / ChatBI）系统，采用 **FastAPI + LangGraph** 后端引擎与 **Vue 3** 前端交互界面，面向多表复杂业务库提供自然语言查询、安全 SQL 执行与可视化分析能力。

## 核心架构

```text
Vue 3 Frontend (SSE Stream + ECharts + Debug Trace Drawer)
        │
        ▼ HTTP / SSE
FastAPI + LangGraph Backend
  ├── Question Completion & Intent Guard
  ├── Semantic Layer (Whitelist Tables, M-Schema + Examples, Relations, Glossary)
  ├── Hybrid Table Selection (Lexical + Optional Embedding + 1-hop Relations)
  ├── SQL Generation & sqlglot AST Safety/Permission Guard
  ├── Bounded Read-Only Execution & Controlled Self-Repair Loop
  └── Chart Recommendation & Structured Result Formatting
        │
        ▼ Read-Only Connection
Target Database (MySQL / PostgreSQL / Domestic DB Dialects)
```

- **透明可控**：完整记录问题补全、选表、SQL 生成、校验、自修复与执行过程；通过 `DEBUG_TRACE` 开关控制测试期全过程透出与生产期隐藏。
- **安全护栏**：基于 `sqlglot` AST 解析实现只读校验、表白名单强制检查、结果集行数限制与可扩展行级过滤。
- **方言可扩展**：通过适配器与内置方言模板解耦数据库差异，便于从 MySQL 平滑适配 PostgreSQL 或国产数据库。

## 目录规划

```text
AISQL/
├── backend/              # FastAPI + LangGraph 问数服务（uv 管理）
├── frontend/             # Vue 3 + TypeScript + ECharts 前端应用
├── deploy/               # 容器化部署编排与配置模板
│   └── docker-compose.yml
├── .env.example          # 环境变量配置模板（切勿提交真实 .env）
└── README.md
```

## 快速开始

### 1. 准备环境变量

```bash
cp .env.example .env
# 按实际环境填写 LLM_API_KEY、数据库连接与运行端口（.env 已被 .gitignore 忽略）
```

### 2. 本地开发（后续模块就绪后）

- **后端**（Python 3.11+ / `uv`）：
  ```bash
  cd backend
  uv sync
  uv run uvicorn app.main:app --reload --port ${BACKEND_PORT:-8100}
  ```
- **前端**（Node 20+）：
  ```bash
  cd frontend
  npm install
  npm run dev
  ```

### 3. Docker Compose 测试部署

```bash
docker compose --env-file .env -f deploy/docker-compose.yml up -d --build
```

## 分支与协作规范

本仓库采用四分支管理策略，合并严格单向流转：

- `main`：主展示分支（发布说明与文档，同步自 `prod`）
- `dev`：日常开发集成分支（功能分支 `feat/<topic>`、修复分支 `fix/<topic>` 从此拉出）
- `test`：测试环境验证分支（由 `dev` 合并）
- `prod`：生产发布分支（由 `test` 合并并打版本 Tag）
