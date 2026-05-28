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
