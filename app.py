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

if "graph" not in st.session_state:
    with st.spinner("正在初始化 Agent..."):
        st.session_state.graph = build_graph()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "user_id" not in st.session_state:
    st.session_state.user_id = "1"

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
            }
            result = st.session_state.graph.invoke(state)
            answer = result["final_answer"]
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
