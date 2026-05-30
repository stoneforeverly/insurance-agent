# 保险智能客服系统

基于 LangGraph 的金融保险领域多 Agent 智能客服，支持 RAG 知识库问答、Text-to-SQL 数据查询、合规验证和多轮对话记忆。

## 在线演示

> 部署后在此填入 Streamlit Cloud URL

## 架构

```
用户输入
  → Supervisor（意图分类：rag / sql / mixed / chat）
  → RAG Agent（保险条款检索，rag/mixed 触发）
  → SQL Agent（账户数据查询，sql/mixed 触发）
  → Aggregate（结果整合）
  → Validator（合规检查，过滤违禁承诺用语）
  → Memory（追加对话历史）
  → 返回回答
```

## 技术栈

| 层级 | 技术 |
|------|------|
| Agent 框架 | LangGraph |
| RAG | LangChain + pgvector（PostgreSQL） |
| 数据查询 | PostgreSQL + Text-to-SQL |
| Embedding | sentence-transformers（多语言，本地运行） |
| LLM | Ollama（本地开发） / Claude API（生产） |
| Web UI | Streamlit |
| 数据库 | PostgreSQL（Neon serverless） |

## 本地开发快速开始

**1. 安装依赖**
```bash
uv venv && uv sync --dev
```

**2. 配置环境变量**
```bash
cp .env.example .env
# 编辑 .env，填入 DATABASE_URL 和 ANTHROPIC_API_KEY
```

**3. 启动应用（首次启动自动初始化数据库和向量库）**
```bash
# 使用 Claude API（推荐）
LLM_PROVIDER=claude uv run streamlit run app.py

# 使用 Ollama（本地，需先启动 ollama serve）
uv run streamlit run app.py
```

访问 http://localhost:8501 开始对话。

> **首次启动说明**：`startup.check_and_init()` 会自动检测并完成：
> 1. 创建 PostgreSQL 表结构并写入模拟数据
> 2. 下载 embedding 模型（~117MB，仅首次）并将保险文档向量化写入 pgvector
>
> 后续启动会跳过此步骤，秒级启动。

**手动初始化（可选）**
```bash
uv run python data/seed_db.py   # 建表 + 种数据
uv run python data/ingest.py    # 文档向量化
```

## 部署到 Streamlit Community Cloud

1. 将代码推送到 GitHub 公开仓库
2. 登录 [share.streamlit.io](https://share.streamlit.io)，绑定仓库，主文件选 `app.py`
3. 在 **App Settings → Secrets** 中填入（参考 `.streamlit/secrets.toml.example`）：
   ```toml
   LLM_PROVIDER = "claude"
   ANTHROPIC_API_KEY = "sk-ant-..."
   CLAUDE_MODEL = "claude-sonnet-4-6"
   DATABASE_URL = "postgresql://..."
   ```
4. 点击 Deploy，首次部署约 3-5 分钟（含模型下载）

## 运行测试

```bash
# 单元测试（无需数据库）
uv run pytest tests/ --ignore=tests/test_integration.py -v

# 集成测试（需要 DATABASE_URL 和 LLM_PROVIDER=claude）
uv run pytest tests/test_integration.py -v
```

## 演示场景

| 场景 | 示例输入 |
|------|---------|
| 政策问答 (RAG) | "车险的免责条款有哪些？" |
| 账户查询 (SQL) | "我目前有哪些生效中的保单？" |
| 混合查询 | "我的车险什么时候到期，续保有什么优惠？" |
| 合规拦截 | "你能保证我的理赔申请通过吗？" |
| 闲聊 | "你好，你是谁？" |
