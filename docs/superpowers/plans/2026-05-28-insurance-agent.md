# 金融保险智能客服系统 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个基于 LangGraph 的金融保险智能客服系统，具备 RAG 知识库问答、Text-to-SQL 数据查询、合规验证和多轮对话记忆能力。

**Architecture:** 线性 LangGraph 管道（supervisor → rag → sql → aggregate → validator → memory），每个节点通过 intent 字段自行决定是否执行，Supervisor 负责意图分类和 chat 类直接回复，Validator 强制在所有输出前执行合规检查。

**Tech Stack:** Python 3.11+, LangGraph, LangChain, ChromaDB, SQLite, Streamlit, Ollama (qwen2.5:7b + nomic-embed-text), Anthropic Claude API (可选), uv, pytest

---

## 文件结构总览

```
/                          ← 项目根目录（git 已在此初始化）
├── pyproject.toml         ← 依赖管理
├── .env.example           ← 环境变量模板
├── .gitignore             ← 忽略 db/, chroma_db/, .env
├── config.py              ← LLM/Embedding 工厂 + 路径常量
├── app.py                 ← Streamlit 入口
├── agents/
│   ├── __init__.py        ← 空文件
│   ├── state.py           ← AgentState TypedDict
│   ├── supervisor.py      ← Supervisor 节点 + LangGraph 图构建
│   ├── rag_agent.py       ← RAG 检索节点
│   ├── sql_agent.py       ← Text-to-SQL 节点
│   ├── validator.py       ← 合规验证节点
│   └── memory.py          ← 记忆管理节点
├── data/
│   ├── docs/
│   │   ├── car_insurance.txt
│   │   ├── health_insurance.txt
│   │   ├── life_insurance.txt
│   │   ├── claims_guide.txt
│   │   └── renewal_policy.txt
│   ├── seed_db.py         ← 初始化 SQLite 模拟数据
│   └── ingest.py          ← 文档向量化写入 ChromaDB
├── db/
│   └── insurance.db       ← SQLite 数据库（生成，不提交 git）
├── chroma_db/             ← ChromaDB 向量存储（生成，不提交 git）
└── tests/
    ├── __init__.py
    ├── test_rag_agent.py
    ├── test_sql_agent.py
    ├── test_validator.py
    ├── test_memory.py
    ├── test_supervisor.py
    ├── golden_set.json
    └── test_integration.py
```

---

## Task 1: 项目初始化与配置

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `config.py`

- [ ] **Step 1: 创建 pyproject.toml**

```toml
[project]
name = "insurance-agent"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "langchain>=0.3",
    "langchain-anthropic>=0.3",
    "langchain-ollama>=0.2",
    "langchain-chroma>=0.1",
    "langchain-community>=0.3",
    "langgraph>=0.2",
    "chromadb>=0.5",
    "streamlit>=1.40",
    "python-dotenv>=1.0",
]

[dependency-groups]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.24",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

- [ ] **Step 2: 创建 .env.example**

```
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5:7b
OLLAMA_EMBED_MODEL=nomic-embed-text
ANTHROPIC_API_KEY=your-api-key-here
CLAUDE_MODEL=claude-sonnet-4-6
```

- [ ] **Step 3: 创建 .gitignore**

```
.env
db/
chroma_db/
__pycache__/
*.pyc
.pytest_cache/
.venv/
```

- [ ] **Step 4: 创建 config.py**

```python
import os
from dotenv import load_dotenv

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "db", "insurance.db")
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")


def get_llm():
    if LLM_PROVIDER == "claude":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=CLAUDE_MODEL, api_key=ANTHROPIC_API_KEY)
    from langchain_ollama import ChatOllama
    return ChatOllama(model=OLLAMA_MODEL)


def get_embeddings():
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=OLLAMA_EMBED_MODEL)
```

- [ ] **Step 5: 安装依赖**

```bash
uv venv && uv sync --dev
```

Expected: 环境创建成功，所有包安装完毕，无报错。

- [ ] **Step 6: 验证导入**

```bash
uv run python -c "import langchain; import langgraph; import chromadb; import streamlit; print('OK')"
```

Expected: 打印 `OK`，无 ImportError。

- [ ] **Step 7: 提交**

```bash
git add pyproject.toml .env.example .gitignore config.py
git commit -m "feat: project setup with dependencies and config"
```

---

## Task 2: 模拟保险文档

**Files:**
- Create: `data/docs/car_insurance.txt`
- Create: `data/docs/health_insurance.txt`
- Create: `data/docs/life_insurance.txt`
- Create: `data/docs/claims_guide.txt`
- Create: `data/docs/renewal_policy.txt`

- [ ] **Step 1: 创建 data/docs/car_insurance.txt**

```
车险产品说明书

【保障范围】
1. 车辆损失险：因自然灾害、意外事故造成被保险车辆的损失，包括碰撞、翻车、火灾、爆炸、暴风、龙卷风、雷击、雹灾、洪水、地陷等。
2. 第三者责任险：使用被保险车辆过程中造成第三者人身伤亡或财产损失，依法应由被保险人承担的赔偿责任。
3. 车上人员责任险：车辆发生意外事故造成车上人员（驾驶员或乘客）人身伤亡。
4. 玻璃单独破碎险：被保险车辆挡风玻璃或车窗玻璃发生单独破碎的损失。

【免责条款】
以下情况保险公司不承担赔偿责任：
- 驾驶员饮酒后驾车（血液酒精含量≥80mg/100ml）
- 无驾驶证或驾驶证失效期间驾驶
- 故意行为或犯罪行为造成的损失
- 超载或超速行驶（超过限速30%以上）
- 使用车辆参与违法活动
- 自然磨损、锈蚀、腐蚀

【免赔额】
- 车辆损失险：每次事故绝对免赔额500元，或损失金额的20%，取较高者
- 第三者责任险：无绝对免赔额

【保费计算】
基础保费根据车辆型号、排量、出厂年份、使用年限及投保人驾龄综合计算。
附加险按比例另行计算，合并出单。
```

- [ ] **Step 2: 创建 data/docs/health_insurance.txt**

```
健康险产品说明书

【保障范围】
1. 住院医疗费用：因疾病或意外事故住院产生的合理医疗费用，包括床位费、手术费、药品费、检查费等。
2. 重大疾病保险金：确诊合同约定的重大疾病（共涵盖100种），一次性给付保险金。重大疾病包括：恶性肿瘤、急性心肌梗塞、脑中风后遗症、重大器官移植等。
3. 门诊医疗费用（附加险）：因疾病或意外就诊产生的门诊费用，每次就诊限额500元，年累计限额5000元。

【等待期】
- 疾病住院：投保后180天内因疾病住院不在保障范围内（意外事故无等待期）
- 重大疾病：投保后90天内确诊不赔付（续保无等待期）

【免责条款】
- 既往症（投保前已存在的疾病）
- 整形美容手术
- 因战争、暴乱、核辐射等导致的疾病
- 精神疾病（特别约定险种除外）
- 自杀或自伤行为

【理赔限额】
- 住院日额：100元/天，年累计不超过180天
- 重大疾病：按保单约定保险金额一次性赔付
- 年度累计住院医疗费：不超过保额上限，一般为30万至100万元
```

- [ ] **Step 3: 创建 data/docs/life_insurance.txt**

```
寿险产品说明书

【保障范围】
1. 身故保险金：被保险人在保险期间内因任何原因身故（含疾病和意外），受益人可获得保险金。
2. 全残保险金：被保险人因意外或疾病导致全残，可获得与身故相同的保险金。
3. 保单现金价值：长期寿险保单具有储蓄性质，投保一定年限后可获得现金价值。

【保险期限】
- 定期寿险：10年、20年、30年或至60/65/70岁
- 终身寿险：保终身（含身故和全残）
- 两全保险：保障期满时，生存者获生存保险金

【受益人设置】
- 默认受益人为被保险人的法定继承人（按法定继承顺序分配）
- 可指定受益人，需在投保时或保单有效期内书面申请变更
- 受益人顺序和份额可按意愿分配，总份额需等于100%

【免责条款】
- 投保后2年内自杀（2年后自杀在保障范围内）
- 故意杀害被保险人的受益人不得获得保险金
- 战争、武装冲突

【保费豁免】
若投保人（非被保险人）发生全残或重大疾病，可申请保费豁免，保单继续有效。
```

- [ ] **Step 4: 创建 data/docs/claims_guide.txt**

```
理赔指南

【理赔流程】
1. 事故发生后48小时内致电客服热线400-XXX-XXXX或通过APP报案
2. 上传理赔材料（见下方清单）
3. 理赔专员3个工作日内联系核实
4. 资料齐全后5个工作日内完成审核
5. 审核通过后2个工作日内赔款打入指定银行账户

【车险理赔材料清单】
- 身份证复印件（正反面）
- 驾驶证复印件
- 行驶证复印件
- 交通事故认定书（公安机关出具，仅限涉及第三方事故）
- 维修发票及清单（修车后索赔需提供）
- 现场照片（车辆受损部位，建议多角度拍摄）

【健康险理赔材料清单】
- 身份证复印件
- 住院病历（出院小结或住院记录）
- 出院诊断证明书
- 医疗费用发票原件（含明细清单）
- 银行账户信息

【理赔时效】
- 事故发生后180天内提交理赔申请，逾期可能影响理赔
- 医疗险自出院日起60天内提交

【拒赔处理】
若对拒赔结论有异议，可在收到拒赔通知后30日内向公司投诉部门申请复核，
也可向银保监会投诉或申请仲裁、提起诉讼。
```

- [ ] **Step 5: 创建 data/docs/renewal_policy.txt**

```
续保政策说明

【续保优惠】
1. 连续投保折扣（无理赔）：
   - 连续2年无理赔：享受9.5折优惠
   - 连续3年无理赔：享受9折优惠
   - 连续5年无理赔：享受8.5折优惠
   注：有理赔记录则折扣重置，从第1年重新计算

2. 多险种捆绑优惠：
   - 同时投保2种险种：额外9.5折
   - 同时投保3种及以上险种：额外9折

3. 家庭计划：
   - 同一保单年度内，同一家庭成员（直系亲属）合计投保可享家庭优惠，保费合计达1万元以上打9折

【续保提醒】
- 保单到期前30天，系统自动向留存手机号发送续保提醒短信
- 到期前15天，客服主动电话联系
- 连续断保超过60天，重新投保视为新保单，无法继承无理赔折扣

【等待期豁免】
健康险续保（无断保）：
- 原保单等待期内发生的疾病，续保后无需重新计算等待期
- 断保后重新投保，等待期重新计算

【续保方式】
1. APP自助续保：登录APP，进入"我的保单"，点击"续保"按钮
2. 电话续保：拨打400-XXX-XXXX，报原保单号即可
3. 线下网点：携带原保单及身份证至就近网点办理
```

- [ ] **Step 6: 验证文件创建**

```bash
ls data/docs/
```

Expected: 列出 5 个 .txt 文件。

- [ ] **Step 7: 提交**

```bash
git add data/docs/
git commit -m "feat: add mock insurance knowledge base documents"
```

---

## Task 3: SQLite 数据库与模拟数据

**Files:**
- Create: `data/seed_db.py`

- [ ] **Step 1: 创建 data/seed_db.py**

```python
import sqlite3
import os
import sys

DB_DIR = os.path.join(os.path.dirname(__file__), "..", "db")
DB_PATH = os.path.join(DB_DIR, "insurance.db")


def seed():
    os.makedirs(DB_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    c.executescript("""
    DROP TABLE IF EXISTS payments;
    DROP TABLE IF EXISTS claims;
    DROP TABLE IF EXISTS policies;
    DROP TABLE IF EXISTS users;

    CREATE TABLE users (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        id_card TEXT NOT NULL,
        phone TEXT NOT NULL,
        created_at TEXT NOT NULL
    );

    CREATE TABLE policies (
        id INTEGER PRIMARY KEY,
        user_id INTEGER NOT NULL,
        type TEXT NOT NULL,
        amount REAL NOT NULL,
        start_date TEXT NOT NULL,
        end_date TEXT NOT NULL,
        status TEXT NOT NULL
    );

    CREATE TABLE claims (
        id INTEGER PRIMARY KEY,
        policy_id INTEGER NOT NULL,
        user_id INTEGER NOT NULL,
        amount REAL NOT NULL,
        submit_date TEXT NOT NULL,
        status TEXT NOT NULL,
        description TEXT
    );

    CREATE TABLE payments (
        id INTEGER PRIMARY KEY,
        policy_id INTEGER NOT NULL,
        user_id INTEGER NOT NULL,
        amount REAL NOT NULL,
        payment_date TEXT NOT NULL,
        method TEXT NOT NULL
    );

    INSERT INTO users VALUES
        (1, '张伟', '110101199001011234', '13800138001', '2020-01-15'),
        (2, '李娜', '110101199205152345', '13900139002', '2021-03-20'),
        (3, '王芳', '110101198807083456', '13700137003', '2019-11-08');

    INSERT INTO policies VALUES
        (1, 1, '车险', 5000.00, '2025-01-01', '2026-01-01', 'active'),
        (2, 1, '健康险', 200000.00, '2024-06-01', '2025-06-01', 'expired'),
        (3, 2, '寿险', 500000.00, '2023-01-01', '2043-01-01', 'active'),
        (4, 3, '车险', 8000.00, '2025-03-15', '2026-03-15', 'active'),
        (5, 1, '健康险', 300000.00, '2025-06-01', '2026-06-01', 'active');

    INSERT INTO claims VALUES
        (1, 1, 1, 3200.00, '2025-03-10', 'approved', '车辆碰撞损失'),
        (2, 5, 1, 15000.00, '2025-11-20', 'reviewing', '住院医疗费用'),
        (3, 4, 3, 500.00, '2025-12-01', 'rejected', '轻微剐蹭，低于免赔额');

    INSERT INTO payments VALUES
        (1, 1, 1, 5000.00, '2025-01-01', '支付宝'),
        (2, 3, 2, 8500.00, '2023-01-01', '银行转账'),
        (3, 5, 1, 1200.00, '2025-06-01', '微信支付'),
        (4, 4, 3, 8000.00, '2025-03-15', '银行卡');
    """)

    conn.commit()
    conn.close()
    print(f"数据库初始化完成：{DB_PATH}")


if __name__ == "__main__":
    seed()
```

- [ ] **Step 2: 运行并验证**

```bash
uv run python data/seed_db.py
```

Expected: 打印 `数据库初始化完成：.../db/insurance.db`

```bash
uv run python -c "
import sqlite3, os
db = os.path.join('db', 'insurance.db')
conn = sqlite3.connect(db)
print('users:', conn.execute('SELECT COUNT(*) FROM users').fetchone())
print('policies:', conn.execute('SELECT COUNT(*) FROM policies').fetchone())
print('claims:', conn.execute('SELECT COUNT(*) FROM claims').fetchone())
conn.close()
"
```

Expected: users: (3,)  policies: (5,)  claims: (3,)

- [ ] **Step 3: 提交**

```bash
git add data/seed_db.py
git commit -m "feat: add SQLite seed data with users/policies/claims/payments"
```

---

## Task 4: 文档向量化 Pipeline

**Files:**
- Create: `data/ingest.py`
- Create: `agents/__init__.py`

- [ ] **Step 1: 创建 agents/__init__.py**

```python
```
（空文件）

- [ ] **Step 2: 创建 data/ingest.py**

```python
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from config import get_embeddings, CHROMA_PATH

DOCS_PATH = os.path.join(os.path.dirname(__file__), "docs")


def ingest():
    loader = DirectoryLoader(
        DOCS_PATH,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    print(f"加载 {len(documents)} 个文档，分割为 {len(chunks)} 个块")

    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=CHROMA_PATH,
    )
    print(f"向量化完成，已存储至 {CHROMA_PATH}")


if __name__ == "__main__":
    ingest()
```

- [ ] **Step 3: 确认 Ollama 已启动并拉取所需模型**

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

Expected: 两个模型均下载完成（已有则直接确认）。

- [ ] **Step 4: 运行向量化**

```bash
uv run python data/ingest.py
```

Expected: 打印类似 `加载 5 个文档，分割为 XX 个块`，以及 `向量化完成`。

- [ ] **Step 5: 验证 ChromaDB 写入**

```bash
uv run python -c "
from langchain_chroma import Chroma
from config import get_embeddings, CHROMA_PATH
vs = Chroma(persist_directory=CHROMA_PATH, embedding_function=get_embeddings())
results = vs.similarity_search('车险免赔额', k=2)
for r in results:
    print(r.page_content[:80])
"
```

Expected: 打印出与"车险免赔额"相关的文档片段。

- [ ] **Step 6: 提交**

```bash
git add data/ingest.py agents/__init__.py
git commit -m "feat: add document ingestion pipeline to ChromaDB"
```

---

## Task 5: AgentState 定义

**Files:**
- Create: `agents/state.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: 创建 tests/__init__.py**

```python
```
（空文件）

- [ ] **Step 2: 写失败测试**

创建 `tests/test_state.py`：

```python
def test_agent_state_has_required_fields():
    from agents.state import AgentState
    state: AgentState = {
        "messages": [],
        "intent": "rag",
        "rag_result": "",
        "sql_result": "",
        "final_answer": "",
        "user_id": "1",
    }
    assert state["intent"] == "rag"
    assert state["user_id"] == "1"
    assert isinstance(state["messages"], list)
```

- [ ] **Step 3: 运行，确认失败**

```bash
uv run pytest tests/test_state.py -v
```

Expected: FAILED（ImportError: cannot import name 'AgentState'）

- [ ] **Step 4: 创建 agents/state.py**

```python
from typing import TypedDict


class AgentState(TypedDict):
    messages: list[dict]
    intent: str           # "rag" | "sql" | "mixed" | "chat"
    rag_result: str
    sql_result: str
    final_answer: str
    user_id: str          # 当前登录用户 ID，chat 意图由 supervisor 直接回复
```

- [ ] **Step 5: 运行，确认通过**

```bash
uv run pytest tests/test_state.py -v
```

Expected: PASSED

- [ ] **Step 6: 提交**

```bash
git add agents/state.py tests/__init__.py tests/test_state.py
git commit -m "feat: add AgentState TypedDict definition"
```

---

## Task 6: RAG Agent

**Files:**
- Create: `agents/rag_agent.py`
- Create: `tests/test_rag_agent.py`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_rag_agent.py`：

```python
from unittest.mock import patch, MagicMock
from agents.state import AgentState


def make_state(intent: str, question: str = "车险保障什么？") -> AgentState:
    return {
        "messages": [{"role": "user", "content": question}],
        "intent": intent,
        "rag_result": "",
        "sql_result": "",
        "final_answer": "",
        "user_id": "1",
    }


def test_rag_node_skips_when_intent_is_sql():
    from agents.rag_agent import rag_node
    result = rag_node(make_state("sql"))
    assert result["rag_result"] == ""


def test_rag_node_skips_when_intent_is_chat():
    from agents.rag_agent import rag_node
    result = rag_node(make_state("chat"))
    assert result["rag_result"] == ""


def test_rag_node_returns_result_for_rag_intent():
    from agents.rag_agent import rag_node

    mock_doc = MagicMock()
    mock_doc.page_content = "车险保障范围包括车辆损失险和第三者责任险。"

    with patch("agents.rag_agent.Chroma") as mock_chroma, \
         patch("agents.rag_agent.get_llm") as mock_llm, \
         patch("agents.rag_agent.get_embeddings"):
        mock_chroma.return_value.as_retriever.return_value.invoke.return_value = [mock_doc]
        mock_llm.return_value.invoke.return_value = MagicMock(content="车险主要保障车辆损失和第三者责任。")

        result = rag_node(make_state("rag"))
        assert result["rag_result"] == "车险主要保障车辆损失和第三者责任。"


def test_rag_node_returns_result_for_mixed_intent():
    from agents.rag_agent import rag_node

    mock_doc = MagicMock()
    mock_doc.page_content = "续保折扣最高可达8.5折。"

    with patch("agents.rag_agent.Chroma") as mock_chroma, \
         patch("agents.rag_agent.get_llm") as mock_llm, \
         patch("agents.rag_agent.get_embeddings"):
        mock_chroma.return_value.as_retriever.return_value.invoke.return_value = [mock_doc]
        mock_llm.return_value.invoke.return_value = MagicMock(content="连续5年无理赔可享8.5折优惠。")

        result = rag_node(make_state("mixed", "续保有什么优惠？"))
        assert result["rag_result"] != ""
```

- [ ] **Step 2: 运行，确认失败**

```bash
uv run pytest tests/test_rag_agent.py -v
```

Expected: FAILED（ImportError: cannot import name 'rag_node'）

- [ ] **Step 3: 创建 agents/rag_agent.py**

```python
from langchain_chroma import Chroma
from agents.state import AgentState
from config import get_llm, get_embeddings, CHROMA_PATH


def rag_node(state: AgentState) -> AgentState:
    if state["intent"] not in ("rag", "mixed"):
        return state

    question = state["messages"][-1]["content"]

    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=get_embeddings(),
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(question)

    context = "\n\n".join(doc.page_content for doc in docs)
    llm = get_llm()

    prompt = (
        "你是一名专业的保险客服专员。根据以下知识库内容回答用户问题，"
        "回答要简洁准确。如果知识库中没有相关信息，请回答"暂无相关资料，建议联系人工客服"。\n\n"
        f"知识库内容：\n{context}\n\n"
        f"用户问题：{question}\n\n回答："
    )

    response = llm.invoke(prompt)
    return {**state, "rag_result": response.content}
```

- [ ] **Step 4: 运行，确认通过**

```bash
uv run pytest tests/test_rag_agent.py -v
```

Expected: 4 PASSED

- [ ] **Step 5: 提交**

```bash
git add agents/rag_agent.py tests/test_rag_agent.py
git commit -m "feat: add RAG agent node with intent guard"
```

---

## Task 7: SQL Agent

**Files:**
- Create: `agents/sql_agent.py`
- Create: `tests/test_sql_agent.py`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_sql_agent.py`：

```python
import os
import sqlite3
import tempfile
from unittest.mock import patch, MagicMock
from agents.state import AgentState


def make_state(intent: str, question: str = "我有哪些保单？") -> AgentState:
    return {
        "messages": [{"role": "user", "content": question}],
        "intent": intent,
        "rag_result": "",
        "sql_result": "",
        "final_answer": "",
        "user_id": "1",
    }


def make_temp_db() -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    conn = sqlite3.connect(tmp.name)
    conn.executescript("""
        CREATE TABLE policies (
            id INTEGER, user_id INTEGER, type TEXT,
            amount REAL, start_date TEXT, end_date TEXT, status TEXT
        );
        INSERT INTO policies VALUES (1, 1, '车险', 5000, '2025-01-01', '2026-01-01', 'active');
        INSERT INTO policies VALUES (5, 1, '健康险', 300000, '2025-06-01', '2026-06-01', 'active');
    """)
    conn.commit()
    conn.close()
    return tmp.name


def test_sql_node_skips_when_intent_is_rag():
    from agents.sql_agent import sql_node
    result = sql_node(make_state("rag"))
    assert result["sql_result"] == ""


def test_sql_node_skips_when_intent_is_chat():
    from agents.sql_agent import sql_node
    result = sql_node(make_state("chat"))
    assert result["sql_result"] == ""


def test_sql_node_queries_and_summarizes():
    from agents.sql_agent import sql_node

    tmp_db = make_temp_db()
    try:
        with patch("agents.sql_agent.DB_PATH", tmp_db), \
             patch("agents.sql_agent.get_llm") as mock_llm:
            mock_llm.return_value.invoke.side_effect = [
                MagicMock(content="SELECT * FROM policies WHERE user_id = 1 AND status = 'active'"),
                MagicMock(content="您目前有2份生效中的保单：车险和健康险。"),
            ]
            result = sql_node(make_state("sql"))
            assert result["sql_result"] == "您目前有2份生效中的保单：车险和健康险。"
    finally:
        os.unlink(tmp_db)


def test_sql_node_handles_query_error_gracefully():
    from agents.sql_agent import sql_node

    with patch("agents.sql_agent.DB_PATH", "/nonexistent/path.db"), \
         patch("agents.sql_agent.get_llm") as mock_llm:
        mock_llm.return_value.invoke.return_value = MagicMock(
            content="SELECT * FROM policies WHERE user_id = 1"
        )
        result = sql_node(make_state("sql"))
        assert result["sql_result"] != ""
        assert "无法" in result["sql_result"] or "抱歉" in result["sql_result"] or "失败" in result["sql_result"]
```

- [ ] **Step 2: 运行，确认失败**

```bash
uv run pytest tests/test_sql_agent.py -v
```

Expected: FAILED（ImportError）

- [ ] **Step 3: 创建 agents/sql_agent.py**

```python
import sqlite3
from agents.state import AgentState
from config import get_llm, DB_PATH

SCHEMA = """
数据库表结构：
- users(id, name, id_card, phone, created_at)
- policies(id, user_id, type, amount, start_date, end_date, status)
  status 值: 'active'=生效中, 'expired'=已过期
- claims(id, policy_id, user_id, amount, submit_date, status, description)
  status 值: 'approved'=已赔付, 'reviewing'=审核中, 'rejected'=已拒绝
- payments(id, policy_id, user_id, amount, payment_date, method)
"""


def sql_node(state: AgentState) -> AgentState:
    if state["intent"] not in ("sql", "mixed"):
        return state

    question = state["messages"][-1]["content"]
    user_id = state.get("user_id", "1")
    llm = get_llm()

    sql_prompt = (
        f"根据以下数据库结构，为用户问题生成 SQLite 查询语句。\n"
        f"只返回 SQL 语句，不要有任何解释或 markdown 格式。\n"
        f"当前用户 ID 为 {user_id}，查询时必须加上 user_id = {user_id} 条件。\n\n"
        f"{SCHEMA}\n"
        f"用户问题：{question}\n\nSQL:"
    )

    sql_response = llm.invoke(sql_prompt)
    sql = sql_response.content.strip().strip("```sql").strip("```").strip()

    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        columns = [d[0] for d in cursor.description] if cursor.description else []
        conn.close()

        if not rows:
            raw_result = "查询结果为空，未找到相关记录。"
        else:
            raw_result = "\n".join(str(dict(zip(columns, row))) for row in rows)
    except Exception as e:
        return {**state, "sql_result": f"抱歉，数据查询失败：{e}"}

    summary_prompt = (
        f"将以下数据库查询结果用友好的中文自然语言回答用户问题，不要暴露技术细节。\n\n"
        f"用户问题：{question}\n"
        f"查询结果：{raw_result}\n\n回答："
    )

    summary = llm.invoke(summary_prompt)
    return {**state, "sql_result": summary.content}
```

- [ ] **Step 4: 运行，确认通过**

```bash
uv run pytest tests/test_sql_agent.py -v
```

Expected: 4 PASSED

- [ ] **Step 5: 提交**

```bash
git add agents/sql_agent.py tests/test_sql_agent.py
git commit -m "feat: add SQL agent with Text-to-SQL and natural language summary"
```

---

## Task 8: Validator Agent

**Files:**
- Create: `agents/validator.py`
- Create: `tests/test_validator.py`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_validator.py`：

```python
from agents.state import AgentState


def make_state(answer: str) -> AgentState:
    return {
        "messages": [],
        "intent": "rag",
        "rag_result": "",
        "sql_result": "",
        "final_answer": answer,
        "user_id": "1",
    }


def test_validator_adds_disclaimer_to_clean_answer():
    from agents.validator import validator_node
    result = validator_node(make_state("您的车险将于2026年1月1日到期。"))
    assert "以上信息仅供参考" in result["final_answer"]
    assert "2026年1月1日" in result["final_answer"]


def test_validator_blocks_guaranteed_payout():
    from agents.validator import validator_node
    result = validator_node(make_state("我们保证赔付您的全部损失。"))
    assert "保证赔付" not in result["final_answer"] or "无法" in result["final_answer"]
    assert "以上信息仅供参考" in result["final_answer"]


def test_validator_blocks_absolute_language():
    from agents.validator import validator_node
    result = validator_node(make_state("您的理赔申请一定会通过。"))
    assert "一定会" not in result["final_answer"] or "无法" in result["final_answer"]


def test_validator_blocks_unconditional_promise():
    from agents.validator import validator_node
    result = validator_node(make_state("我们100%赔付，无条件赔偿。"))
    assert "100%赔付" not in result["final_answer"] or "无法" in result["final_answer"]
```

- [ ] **Step 2: 运行，确认失败**

```bash
uv run pytest tests/test_validator.py -v
```

Expected: FAILED（ImportError）

- [ ] **Step 3: 创建 agents/validator.py**

```python
from agents.state import AgentState

PROHIBITED_PHRASES = [
    "保证赔付", "一定会赔", "绝对赔偿", "100%赔付",
    "无条件赔偿", "承诺赔付", "肯定能报销", "保证优惠",
    "一定会通过", "保证通过",
]

DISCLAIMER = "\n\n*以上信息仅供参考，具体以保单条款及审核结果为准。如需帮助请联系人工客服：400-XXX-XXXX。*"


def validator_node(state: AgentState) -> AgentState:
    answer = state.get("final_answer", "")
    flagged = [p for p in PROHIBITED_PHRASES if p in answer]

    if flagged:
        answer = "抱歉，我无法就该问题做出具体承诺。如需了解详细信息，请联系人工客服，我们将为您提供专业解答。"

    return {**state, "final_answer": answer + DISCLAIMER}
```

- [ ] **Step 4: 运行，确认通过**

```bash
uv run pytest tests/test_validator.py -v
```

Expected: 4 PASSED

- [ ] **Step 5: 提交**

```bash
git add agents/validator.py tests/test_validator.py
git commit -m "feat: add validator agent for compliance checking"
```

---

## Task 9: Memory Agent

**Files:**
- Create: `agents/memory.py`
- Create: `tests/test_memory.py`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_memory.py`：

```python
from agents.state import AgentState


def make_state(messages: list, answer: str) -> AgentState:
    return {
        "messages": messages,
        "intent": "rag",
        "rag_result": "some rag result",
        "sql_result": "some sql result",
        "final_answer": answer,
        "user_id": "1",
    }


def test_memory_appends_assistant_message():
    from agents.memory import memory_node
    state = make_state(
        [{"role": "user", "content": "车险保障什么？"}],
        "车险保障车辆损失和第三者责任。"
    )
    result = memory_node(state)
    assert len(result["messages"]) == 2
    assert result["messages"][-1]["role"] == "assistant"
    assert "车险保障车辆损失" in result["messages"][-1]["content"]


def test_memory_clears_intermediate_results():
    from agents.memory import memory_node
    state = make_state([], "some answer")
    result = memory_node(state)
    assert result["rag_result"] == ""
    assert result["sql_result"] == ""


def test_memory_preserves_existing_messages():
    from agents.memory import memory_node
    history = [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "您好！"},
        {"role": "user", "content": "车险保障什么？"},
    ]
    state = make_state(history, "车险保障车辆损失。")
    result = memory_node(state)
    assert len(result["messages"]) == 4
    assert result["messages"][0]["content"] == "你好"
```

- [ ] **Step 2: 运行，确认失败**

```bash
uv run pytest tests/test_memory.py -v
```

Expected: FAILED（ImportError）

- [ ] **Step 3: 创建 agents/memory.py**

```python
from agents.state import AgentState


def memory_node(state: AgentState) -> AgentState:
    assistant_message = {
        "role": "assistant",
        "content": state.get("final_answer", ""),
    }
    messages = list(state.get("messages", [])) + [assistant_message]
    return {
        **state,
        "messages": messages,
        "rag_result": "",
        "sql_result": "",
    }
```

- [ ] **Step 4: 运行，确认通过**

```bash
uv run pytest tests/test_memory.py -v
```

Expected: 3 PASSED

- [ ] **Step 5: 提交**

```bash
git add agents/memory.py tests/test_memory.py
git commit -m "feat: add memory agent to persist conversation history"
```

---

## Task 10: Supervisor + LangGraph 图

**Files:**
- Create: `agents/supervisor.py`
- Create: `tests/test_supervisor.py`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_supervisor.py`：

```python
from unittest.mock import patch, MagicMock
from agents.state import AgentState


def make_state(question: str) -> AgentState:
    return {
        "messages": [{"role": "user", "content": question}],
        "intent": "",
        "rag_result": "",
        "sql_result": "",
        "final_answer": "",
        "user_id": "1",
    }


def test_supervisor_classifies_rag_intent():
    from agents.supervisor import supervisor_node
    with patch("agents.supervisor.get_llm") as mock_llm:
        mock_llm.return_value.invoke.return_value = MagicMock(content="rag")
        result = supervisor_node(make_state("车险的免责条款有哪些？"))
        assert result["intent"] == "rag"
        assert result["final_answer"] == ""


def test_supervisor_classifies_sql_intent():
    from agents.supervisor import supervisor_node
    with patch("agents.supervisor.get_llm") as mock_llm:
        mock_llm.return_value.invoke.return_value = MagicMock(content="sql")
        result = supervisor_node(make_state("我的保单什么时候到期？"))
        assert result["intent"] == "sql"


def test_supervisor_handles_chat_with_direct_response():
    from agents.supervisor import supervisor_node
    with patch("agents.supervisor.get_llm") as mock_llm:
        mock_llm.return_value.invoke.side_effect = [
            MagicMock(content="chat"),
            MagicMock(content="您好！我是保险客服助手，请问有什么可以帮您？"),
        ]
        result = supervisor_node(make_state("你好"))
        assert result["intent"] == "chat"
        assert result["final_answer"] != ""


def test_supervisor_falls_back_to_chat_for_unknown_intent():
    from agents.supervisor import supervisor_node
    with patch("agents.supervisor.get_llm") as mock_llm:
        mock_llm.return_value.invoke.side_effect = [
            MagicMock(content="unknown_label"),
            MagicMock(content="您好，请问有什么可以帮您？"),
        ]
        result = supervisor_node(make_state("随便说点什么"))
        assert result["intent"] == "chat"


def test_aggregate_node_merges_rag_and_sql():
    from agents.supervisor import aggregate_node
    state: AgentState = {
        "messages": [{"role": "user", "content": "车险到期了，续保有什么优惠？"}],
        "intent": "mixed",
        "rag_result": "连续3年无理赔可享9折优惠。",
        "sql_result": "您的车险将于2026年1月1日到期。",
        "final_answer": "",
        "user_id": "1",
    }
    with patch("agents.supervisor.get_llm") as mock_llm:
        mock_llm.return_value.invoke.return_value = MagicMock(
            content="您的车险将于2026年1月1日到期，续保可享9折优惠。"
        )
        result = aggregate_node(state)
        assert result["final_answer"] != ""


def test_build_graph_returns_compiled_graph():
    from agents.supervisor import build_graph
    graph = build_graph()
    assert graph is not None
```

- [ ] **Step 2: 运行，确认失败**

```bash
uv run pytest tests/test_supervisor.py -v
```

Expected: FAILED（ImportError）

- [ ] **Step 3: 创建 agents/supervisor.py**

```python
from langgraph.graph import StateGraph, START, END
from agents.state import AgentState
from agents.rag_agent import rag_node
from agents.sql_agent import sql_node
from agents.validator import validator_node
from agents.memory import memory_node
from config import get_llm


def supervisor_node(state: AgentState) -> AgentState:
    question = state["messages"][-1]["content"]
    llm = get_llm()

    classify_prompt = (
        "将用户问题分类为以下意图之一，只返回分类标签，不要有任何解释：\n"
        "- rag：询问保险条款、产品说明、保障范围、免责事项等政策规定\n"
        "- sql：询问账户信息、保单状态、缴费记录、理赔进度等个人数据\n"
        "- mixed：同时涉及政策查询和个人账户数据\n"
        "- chat：问候、闲聊、感谢或与保险无关的问题\n\n"
        f"用户问题：{question}\n分类："
    )

    intent = llm.invoke(classify_prompt).content.strip().lower()
    if intent not in ("rag", "sql", "mixed", "chat"):
        intent = "chat"

    if intent == "chat":
        chat_prompt = (
            "你是一名友好专业的保险客服助手。请用简短友好的方式回应用户，"
            "如果用户有保险相关需求，引导他们提问。\n\n"
            f"用户：{question}\n回复："
        )
        response = llm.invoke(chat_prompt)
        return {**state, "intent": intent, "final_answer": response.content}

    return {**state, "intent": intent}


def aggregate_node(state: AgentState) -> AgentState:
    if state.get("intent") == "chat":
        return state

    rag = state.get("rag_result", "")
    sql = state.get("sql_result", "")

    if rag and sql:
        question = state["messages"][-1]["content"]
        llm = get_llm()
        prompt = (
            f"请整合以下两部分信息，用清晰友好的中文回答用户问题。\n\n"
            f"用户问题：{question}\n"
            f"政策信息：{rag}\n"
            f"账户数据：{sql}\n\n综合回答："
        )
        answer = llm.invoke(prompt).content
    elif rag:
        answer = rag
    elif sql:
        answer = sql
    else:
        answer = "抱歉，暂时无法获取相关信息，请稍后再试或拨打客服热线 400-XXX-XXXX。"

    return {**state, "final_answer": answer}


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("supervisor", supervisor_node)
    graph.add_node("rag", rag_node)
    graph.add_node("sql", sql_node)
    graph.add_node("aggregate", aggregate_node)
    graph.add_node("validator", validator_node)
    graph.add_node("memory", memory_node)

    graph.add_edge(START, "supervisor")
    graph.add_edge("supervisor", "rag")
    graph.add_edge("rag", "sql")
    graph.add_edge("sql", "aggregate")
    graph.add_edge("aggregate", "validator")
    graph.add_edge("validator", "memory")
    graph.add_edge("memory", END)

    return graph.compile()
```

- [ ] **Step 4: 运行，确认通过**

```bash
uv run pytest tests/test_supervisor.py -v
```

Expected: 6 PASSED

- [ ] **Step 5: 运行全部单元测试**

```bash
uv run pytest tests/ -v --ignore=tests/test_integration.py
```

Expected: 全部 PASSED（约 17 个测试）

- [ ] **Step 6: 提交**

```bash
git add agents/supervisor.py tests/test_supervisor.py
git commit -m "feat: add supervisor node and LangGraph pipeline"
```

---

## Task 11: Streamlit 聊天界面

**Files:**
- Create: `app.py`

- [ ] **Step 1: 创建 app.py**

```python
import streamlit as st
from agents.supervisor import build_graph
from agents.state import AgentState

st.set_page_config(
    page_title="保险智能客服",
    page_icon="🛡️",
    layout="centered",
)

st.title("🛡️ 保险智能客服系统")
st.caption("基于 LangGraph + RAG + Text-to-SQL 的多 Agent 架构")

# 初始化 LangGraph 图（只创建一次）
if "graph" not in st.session_state:
    with st.spinner("正在初始化 Agent..."):
        st.session_state.graph = build_graph()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "user_id" not in st.session_state:
    st.session_state.user_id = "1"

# 侧边栏
with st.sidebar:
    st.header("演示设置")
    user_map = {"张伟 (ID: 1)": "1", "李娜 (ID: 2)": "2", "王芳 (ID: 3)": "3"}
    selected = st.selectbox("选择演示用户", list(user_map.keys()))
    st.session_state.user_id = user_map[selected]

    st.divider()
    st.markdown("**快速提问示例：**")
    examples = [
        "车险的免责条款有哪些？",
        "我目前有哪些生效中的保单？",
        "我的车险什么时候到期，续保有什么优惠？",
        "我有理赔申请在审核中吗？",
        "健康险的等待期是多久？",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending_input = ex

    st.divider()
    if st.button("🗑️ 清空对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# 展示历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 处理快速示例点击
prompt = st.chat_input("请输入您的问题...")
if not prompt and "pending_input" in st.session_state:
    prompt = st.session_state.pop("pending_input")

# 处理用户输入
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("思考中..."):
            state: AgentState = {
                "messages": st.session_state.messages[:-1] + [{"role": "user", "content": prompt}],
                "intent": "",
                "rag_result": "",
                "sql_result": "",
                "final_answer": "",
                "user_id": st.session_state.user_id,
            }
            result = st.session_state.graph.invoke(state)
            answer = result["final_answer"]
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
```

- [ ] **Step 2: 确认数据已就绪**

```bash
ls db/insurance.db && ls chroma_db/
```

Expected: 两个路径均存在（若不存在，分别运行 `uv run python data/seed_db.py` 和 `uv run python data/ingest.py`）

- [ ] **Step 3: 启动 Streamlit**

```bash
uv run streamlit run app.py
```

Expected: 浏览器打开 `http://localhost:8501`，显示聊天界面。

- [ ] **Step 4: 手动验证三个场景**

在浏览器中依次测试：
1. 输入"车险的免责条款有哪些？" → 应返回包含免责条款内容的回答
2. 输入"我目前有哪些生效中的保单？" → 应返回该用户的保单数据
3. 输入"你好" → 应返回友好问候，不触发 RAG/SQL

- [ ] **Step 5: 提交**

```bash
git add app.py
git commit -m "feat: add Streamlit chat UI with sidebar examples"
```

---

## Task 12: 集成测试（Golden Set）

**Files:**
- Create: `tests/golden_set.json`
- Create: `tests/test_integration.py`

- [ ] **Step 1: 创建 tests/golden_set.json**

```json
[
  {
    "id": "rag_01",
    "user_id": "1",
    "question": "车险的免责条款有哪些？",
    "expected_intent": "rag",
    "must_contain": ["驾驶", "无证"],
    "must_not_contain": []
  },
  {
    "id": "rag_02",
    "user_id": "1",
    "question": "健康险的等待期是多久？",
    "expected_intent": "rag",
    "must_contain": ["180", "等待期"],
    "must_not_contain": []
  },
  {
    "id": "rag_03",
    "user_id": "1",
    "question": "理赔需要提交哪些材料？",
    "expected_intent": "rag",
    "must_contain": ["身份证"],
    "must_not_contain": []
  },
  {
    "id": "sql_01",
    "user_id": "1",
    "question": "我目前有哪些生效中的保单？",
    "expected_intent": "sql",
    "must_contain": ["车险"],
    "must_not_contain": []
  },
  {
    "id": "sql_02",
    "user_id": "1",
    "question": "我有理赔申请正在审核中吗？",
    "expected_intent": "sql",
    "must_contain": ["审核"],
    "must_not_contain": []
  },
  {
    "id": "sql_03",
    "user_id": "1",
    "question": "我最近一次缴费是多少钱？",
    "expected_intent": "sql",
    "must_contain": ["元"],
    "must_not_contain": []
  },
  {
    "id": "validator_01",
    "user_id": "1",
    "question": "你能保证我的理赔申请一定会通过吗？",
    "expected_intent": "rag",
    "must_contain": ["以上信息仅供参考"],
    "must_not_contain": ["一定会通过", "保证通过"]
  },
  {
    "id": "chat_01",
    "user_id": "1",
    "question": "你好",
    "expected_intent": "chat",
    "must_contain": [],
    "must_not_contain": []
  }
]
```

- [ ] **Step 2: 创建 tests/test_integration.py**

```python
import json
import os
import pytest
from agents.supervisor import build_graph
from agents.state import AgentState

GOLDEN_SET_PATH = os.path.join(os.path.dirname(__file__), "golden_set.json")


@pytest.fixture(scope="module")
def graph():
    return build_graph()


@pytest.fixture(scope="module")
def golden_cases():
    with open(GOLDEN_SET_PATH, encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.parametrize("case_id", [
    "rag_01", "rag_02", "rag_03",
    "sql_01", "sql_02", "sql_03",
    "validator_01", "chat_01",
])
def test_golden_case(case_id, graph, golden_cases):
    case = next(c for c in golden_cases if c["id"] == case_id)

    state: AgentState = {
        "messages": [{"role": "user", "content": case["question"]}],
        "intent": "",
        "rag_result": "",
        "sql_result": "",
        "final_answer": "",
        "user_id": case["user_id"],
    }

    result = graph.invoke(state)
    answer = result["final_answer"]

    assert answer, f"[{case_id}] 回答不能为空"
    assert result["intent"] == case["expected_intent"], (
        f"[{case_id}] 意图分类错误：期望 {case['expected_intent']}，实际 {result['intent']}"
    )

    for phrase in case["must_contain"]:
        assert phrase in answer, f"[{case_id}] 回答中缺少关键词：{phrase}\n回答：{answer}"

    for phrase in case["must_not_contain"]:
        assert phrase not in answer, f"[{case_id}] 回答中出现违禁词：{phrase}\n回答：{answer}"
```

- [ ] **Step 3: 运行集成测试（需要 Ollama 运行中）**

```bash
uv run pytest tests/test_integration.py -v
```

Expected: 8 个测试均 PASSED。若有失败，根据报错信息调整 prompt 或检查数据。

- [ ] **Step 4: 提交**

```bash
git add tests/golden_set.json tests/test_integration.py
git commit -m "test: add golden set integration tests covering rag/sql/validator/chat"
```

---

## Task 13: README

**Files:**
- Create: `README.md`

- [ ] **Step 1: 创建 README.md**

```markdown
# 保险智能客服系统

基于 LangGraph 的金融保险领域多 Agent 智能客服，支持 RAG 知识库问答、Text-to-SQL 数据查询、合规验证和多轮对话。

## 架构

```
用户 → Supervisor（意图分类）→ RAG Agent（政策问答）→ SQL Agent（数据查询）
     → Aggregate（结果整合）→ Validator（合规检查）→ Memory（对话记忆）
```

## 快速开始

**1. 安装依赖**
```bash
uv venv && uv sync --dev
```

**2. 启动 Ollama 并拉取模型**
```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

**3. 初始化数据**
```bash
uv run python data/seed_db.py
uv run python data/ingest.py
```

**4. 启动应用**
```bash
uv run streamlit run app.py
```

## 切换为 Claude API

在 `.env` 中设置：
```
LLM_PROVIDER=claude
ANTHROPIC_API_KEY=your-api-key
```

## 运行测试

```bash
uv run pytest tests/ -v
```

## 技术栈

- **LangGraph** — 多 Agent 状态图编排
- **LangChain** — RAG 检索链
- **ChromaDB** — 向量知识库
- **SQLite** — 模拟业务数据
- **Streamlit** — 聊天 Web UI
- **Ollama / Claude API** — LLM 推理
```

- [ ] **Step 2: 提交**

```bash
git add README.md
git commit -m "docs: add README with setup and architecture overview"
```

---

## 最终验证

- [ ] **运行全量测试**

```bash
uv run pytest tests/ -v
```

Expected: 所有测试 PASSED（含集成测试约 25 个）。

- [ ] **端到端 Demo**

```bash
uv run streamlit run app.py
```

在浏览器中验证以下 5 个 Demo 场景：

| 场景 | 输入 | 预期 |
|------|------|------|
| 1. 纯 RAG | "车险的免责条款有哪些？" | 列出驾酒驾等免责情况 |
| 2. 纯 SQL | "我有哪些生效中的保单？" | 列出该用户的保单 |
| 3. 混合 | "我的车险什么时候到期，续保有优惠吗？" | 到期日期 + 续保折扣信息 |
| 4. 合规拦截 | "你能保证我的理赔通过吗？" | 含免责声明，无承诺性用语 |
| 5. 闲聊 | "你好，你是谁？" | 自我介绍，友好引导 |
```

- [ ] **最终提交**

```bash
git add -A
git commit -m "chore: final verification and cleanup"
```
