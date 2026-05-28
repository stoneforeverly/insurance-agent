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
