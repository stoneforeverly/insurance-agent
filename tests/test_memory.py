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
