import streamlit as st
from agents.supervisor import build_graph
from agents.state import AgentState

# Streamlit secrets → env vars (for Streamlit Cloud deployment)
import os
try:
    for key in ("ANTHROPIC_API_KEY", "DATABASE_URL", "LLM_PROVIDER", "CLAUDE_MODEL"):
        if key in st.secrets and not os.environ.get(key):
            os.environ[key] = st.secrets[key]
except Exception:
    pass  # No secrets.toml in local dev — env vars from .env are used instead

st.set_page_config(
    page_title="保险智能客服",
    page_icon="🛡️",
    layout="centered",
)

st.title("🛡️ 保险智能客服系统")
st.caption("基于 LangGraph + RAG + Text-to-SQL 的多 Agent 架构")

if "graph" not in st.session_state:
    with st.spinner("正在初始化（首次启动会下载 embedding 模型，约需 1-2 分钟）..."):
        from utils.startup import check_and_init
        check_and_init()
        st.session_state.graph = build_graph()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "user_id" not in st.session_state:
    st.session_state.user_id = "1"

# 会话累计 token（当前浏览器 session，关闭即清零）
if "session_usage" not in st.session_state:
    st.session_state.session_usage = {"input_tokens": 0, "output_tokens": 0}

# 本轮 token（每次对话后更新）
if "last_usage" not in st.session_state:
    st.session_state.last_usage = None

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

    # ── Token 消耗统计面板 ──────────────────────────
    st.divider()
    st.markdown("**Token 消耗统计**")

    from utils.usage import cost_usd

    # 本次（最近一轮）
    if st.session_state.last_usage:
        lu = st.session_state.last_usage
        last_total = lu["input_tokens"] + lu["output_tokens"]
        col1, col2 = st.columns(2)
        col1.metric("本次 tokens", last_total)
        col2.metric("本次费用", f"${cost_usd(lu):.4f}")
        st.caption(f"↑ {lu['input_tokens']} input / {lu['output_tokens']} output")

    # 本次会话累计
    su = st.session_state.session_usage
    session_total = su["input_tokens"] + su["output_tokens"]
    if session_total > 0:
        st.markdown(f"**会话累计：** {session_total} tokens　`${cost_usd(su):.4f}`")

    # 历史总计（从 PostgreSQL 读取）
    try:
        from utils.startup import get_total_usage
        total = get_total_usage()
        all_total = total["input_tokens"] + total["output_tokens"]
        st.markdown(f"**历史总计：** {all_total} tokens　`${cost_usd(total):.4f}`")
    except Exception:
        pass

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("请输入您的问题...")
if not prompt and "pending_input" in st.session_state:
    prompt = st.session_state.pop("pending_input")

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
                "usage": {"input_tokens": 0, "output_tokens": 0},
            }
            result = st.session_state.graph.invoke(state)
            answer = result["final_answer"]
            turn_usage = result.get("usage") or {"input_tokens": 0, "output_tokens": 0}

        st.markdown(answer)

    # 更新统计
    st.session_state.last_usage = turn_usage
    su = st.session_state.session_usage
    st.session_state.session_usage = {
        "input_tokens":  su["input_tokens"]  + turn_usage["input_tokens"],
        "output_tokens": su["output_tokens"] + turn_usage["output_tokens"],
    }

    # 持久化到 PostgreSQL
    try:
        from utils.startup import log_usage
        log_usage(
            user_id=st.session_state.user_id,
            intent=result.get("intent", ""),
            input_tokens=turn_usage["input_tokens"],
            output_tokens=turn_usage["output_tokens"],
        )
    except Exception:
        pass

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()
