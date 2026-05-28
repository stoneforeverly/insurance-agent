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
        assert any(w in result["sql_result"] for w in ["无法", "抱歉", "失败"])
