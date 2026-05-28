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
