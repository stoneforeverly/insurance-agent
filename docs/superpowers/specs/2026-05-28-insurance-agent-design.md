# 金融保险智能客服系统 — 设计文档

**日期：** 2026-05-28
**技术栈：** Python · LangGraph · LangChain · ChromaDB · SQLite · Streamlit · Anthropic Claude API

---

## 1. 项目概述

构建一个面向金融保险场景的智能客服系统，作为 Agent 开发方向的作品集项目。系统具备以下核心能力：

- **RAG 知识库问答**：从保险条款、产品文档、FAQ 中检索并回答政策类问题
- **自然语言数据查询**：将用户的账户查询请求转为 SQL，查询模拟业务数据库
- **多轮对话记忆**：跨轮次保持用户身份和对话上下文
- **合规性验证**：所有回答在输出前经过合规 Agent 审查，过滤违禁表述

---

## 2. 整体架构

```
┌─────────────────────────────────────────────────────┐
│                   Streamlit Web UI                   │
│              （对话框 + 对话历史 + 来源展示）             │
└────────────────────────┬────────────────────────────┘
                         │ 用户消息
                         ▼
┌─────────────────────────────────────────────────────┐
│              Supervisor Agent (LangGraph)            │
│   · 意图识别（政策问题 / 账户查询 / 闲聊）               │
│   · 编排子 Agent 执行顺序                              │
│   · 汇总最终回答                                       │
└──────┬───────────────┬──────────────┬───────────────┘
       │               │              │
       ▼               ▼              ▼
 ┌──────────┐   ┌──────────┐   ┌──────────────┐
 │ RAG Agent│   │SQL Agent │   │Validator     │
 │保险条款   │   │账户/交易  │   │Agent         │
 │产品文档   │   │数据查询   │   │答案合规性检查 │
 └──────────┘   └──────────┘   └──────────────┘
       │               │
       ▼               ▼
 ┌──────────┐   ┌──────────┐   ┌──────────────┐
 │ChromaDB  │   │SQLite    │   │Memory Agent  │
 │向量数据库 │   │模拟业务库 │   │对话记忆存储   │
 └──────────┘   └──────────┘   └──────────────┘
```

Supervisor 持有全局 LangGraph 状态，所有子 Agent 通过状态图节点定义，支持条件分支和并行执行。

---

## 3. Agent 职责

| Agent | 职责 | 触发条件 |
|-------|------|---------|
| **Supervisor** | 意图分类、编排流程、整合输出 | 每次用户消息 |
| **RAG Agent** | 检索保险条款、产品说明、FAQ | 政策/产品类问题 |
| **SQL Agent** | 查询账户余额、保单状态、理赔记录 | 账户/数据类问题 |
| **Validator Agent** | 检查回答合规性，过滤违禁表述 | 每次输出前强制执行 |
| **Memory Agent** | 管理跨轮对话记忆、用户身份上下文 | 每轮对话开始/结束 |

### LangGraph 状态结构

```python
class AgentState(TypedDict):
    messages: list       # 完整对话历史
    intent: str          # 当前意图分类：rag / sql / mixed / chat（chat 由 Supervisor 直接回复，不触发子 Agent）
    rag_result: str      # RAG 检索结果
    sql_result: str      # SQL 查询结果
    final_answer: str    # 验证后的最终回答
    user_id: str         # 当前用户身份
```

### 典型请求流转示例

```
用户："我的车险保单还有多久到期，续保有什么优惠？"

1. Supervisor 识别：mixed 意图（账户查询 + 政策问题）
2. 并行触发：SQL Agent 查保单到期日 + RAG Agent 检索续保优惠政策
3. Supervisor 汇总两个结果
4. Validator Agent 审查（过滤"保证优惠"等承诺性用语）
5. Memory Agent 记录本轮对话摘要
6. 返回最终回答给用户
```

---

## 4. 数据层设计

### 4.1 RAG 知识库（ChromaDB）

模拟保险公司文档库：

| 文档类型 | 示例内容 |
|---------|---------|
| 产品条款 | 车险、寿险、健康险的保障范围、免责条款 |
| 理赔指南 | 理赔流程、所需材料、时效规定 |
| 续保政策 | 续保折扣、等待期、优惠活动 |
| 合规公告 | 监管要求、客户权益声明 |

向量化方案：LangChain 文档加载 + 分块（chunk_size=500，overlap=50）+ Embedding 写入 ChromaDB。
Embedding 模型：本地测试用 Ollama `nomic-embed-text`，Demo 环境用 `langchain-anthropic` 提供的 Claude Embeddings。

### 4.2 业务数据库（SQLite）

```sql
users     -- 用户信息（姓名、身份证、联系方式）
policies  -- 保单信息（险种、金额、起止日期、状态）
claims    -- 理赔记录（申请时间、金额、审核状态）
payments  -- 缴费记录（金额、日期、方式）
```

所有数据为项目内置模拟数据，`seed_db.py` 一键初始化，开箱即可 Demo。

---

## 5. 技术栈

| 层级 | 选型 | 说明 |
|------|------|------|
| LLM | Anthropic Claude API (`claude-sonnet-4-6`) | 生产/Demo 环境 |
| LLM（测试） | Ollama（Qwen2.5:7b 或 14b） | 本地开发零成本调试 |
| Agent 框架 | LangGraph | 有状态多 Agent 图编排 |
| RAG 框架 | LangChain | 文档加载、分块、检索链 |
| 向量数据库 | ChromaDB | 本地运行，无需服务器 |
| 业务数据库 | SQLite | 轻量模拟业务数据 |
| Web UI | Streamlit | 快速搭建聊天界面 |
| 依赖管理 | `uv` + `pyproject.toml` | Python 项目标准 |
| 环境配置 | `python-dotenv` | API Key 管理 |

LLM 通过 `config.py` 环境变量切换，开发阶段用 Ollama，Demo 阶段换 Claude：

```python
# config.py
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")  # "ollama" | "claude"
```

---

## 6. 项目结构

```
insurance-agent/
├── agents/
│   ├── supervisor.py     # Supervisor Agent + LangGraph 图定义
│   ├── rag_agent.py      # RAG 检索 Agent
│   ├── sql_agent.py      # Text-to-SQL Agent
│   ├── validator.py      # 合规验证 Agent
│   └── memory.py         # 记忆管理 Agent
├── data/
│   ├── docs/             # 保险文档（.txt / .pdf）
│   ├── seed_db.py        # 初始化 SQLite 模拟数据
│   └── ingest.py         # 文档向量化并写入 ChromaDB
├── app.py                # Streamlit 入口
├── config.py             # 配置常量与 LLM 切换
└── pyproject.toml
```

---

## 7. 测试策略

### 单元测试
- RAG Agent：给定问题，验证是否从知识库召回相关文档
- SQL Agent：给定自然语言问题，验证生成的 SQL 正确可执行
- Validator：给定包含违禁词的回答，验证是否被正确拦截

### 集成测试（Golden Set）
准备 10-15 个标准问答对，覆盖三类场景：
- 纯政策问题（仅触发 RAG）
- 纯账户查询（仅触发 SQL）
- 混合问题（RAG + SQL 并行）

自动验证 Supervisor 路由准确率和最终答案关键信息覆盖率。

### Demo 脚本
预设 5 个演示对话场景，每个场景 3-4 轮，确保 Demo 展示完整且流畅。

---

## 8. 里程碑规划

| 阶段 | 内容 | 预计时长 |
|------|------|---------|
| Phase 1 | 环境搭建 + 数据层（ChromaDB + SQLite） | 2-3 天 |
| Phase 2 | RAG Agent + SQL Agent 单独跑通 | 3-4 天 |
| Phase 3 | LangGraph 图 + Supervisor 编排 | 3-4 天 |
| Phase 4 | Validator + Memory Agent | 2 天 |
| Phase 5 | Streamlit UI 集成 + 联调 | 2-3 天 |
| Phase 6 | 测试 + Demo 脚本 + README | 2 天 |

**总计：约 2-3 周**（每天 2-3 小时）
