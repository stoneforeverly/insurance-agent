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
