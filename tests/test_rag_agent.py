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
