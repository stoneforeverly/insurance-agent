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
    assert "一定会通过" not in result["final_answer"] or "无法" in result["final_answer"]


def test_validator_blocks_unconditional_promise():
    from agents.validator import validator_node
    result = validator_node(make_state("我们100%赔付，无条件赔偿。"))
    assert "100%赔付" not in result["final_answer"] or "无法" in result["final_answer"]
