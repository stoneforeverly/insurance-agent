# 保险智能客服系统

基于 LangGraph 的金融保险领域多 Agent 智能客服，支持 RAG 知识库问答、Text-to-SQL 数据查询、合规验证和多轮对话记忆。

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

## 快速开始

**1. 安装依赖**
```bash
uv venv && uv sync --dev
```

**2. 启动 Ollama 并拉取模型**
```bash
ollama serve
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

**3. 初始化数据**
```bash
uv run python data/seed_db.py     # 初始化 SQLite 模拟数据
uv run python data/ingest.py      # 向量化保险文档到 ChromaDB
```

**4. 启动应用**
```bash
uv run streamlit run app.py
```

访问 http://localhost:8501 开始对话。

## 切换为 Claude API

复制并编辑 `.env`：
```bash
cp .env.example .env
```

修改：
```
LLM_PROVIDER=claude
ANTHROPIC_API_KEY=your-api-key
```

## 运行测试

```bash
# 单元测试（无需 Ollama）
uv run pytest tests/ --ignore=tests/test_integration.py -v

# 集成测试（需要 Ollama 运行）
uv run pytest tests/test_integration.py -v
```

## 技术栈

| 层级 | 技术 |
|------|------|
| Agent 框架 | LangGraph |
| RAG | LangChain + ChromaDB |
| 数据查询 | SQLite + Text-to-SQL |
| LLM | Ollama (qwen2.5:7b) / Claude API |
| Embedding | Ollama (nomic-embed-text) |
| Web UI | Streamlit |

## 演示场景

| 场景 | 示例输入 |
|------|---------|
| 政策问答 (RAG) | "车险的免责条款有哪些？" |
| 账户查询 (SQL) | "我目前有哪些生效中的保单？" |
| 混合查询 | "我的车险什么时候到期，续保有什么优惠？" |
| 合规拦截 | "你能保证我的理赔申请通过吗？" |
| 闲聊 | "你好，你是谁？" |
