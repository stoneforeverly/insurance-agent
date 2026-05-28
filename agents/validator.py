from agents.state import AgentState

PROHIBITED_PHRASES = [
    "保证赔付", "一定会赔", "绝对赔偿", "100%赔付",
    "无条件赔偿", "承诺赔付", "肯定能报销", "保证优惠",
    "一定会通过", "保证通过",
]

DISCLAIMER = "\n\n*以上信息仅供参考，具体以保单条款及审核结果为准。如需帮助请联系人工客服：400-XXX-XXXX。*"


def validator_node(state: AgentState) -> AgentState:
    answer = state.get("final_answer", "")
    flagged = [p for p in PROHIBITED_PHRASES if p in answer]

    if flagged:
        answer = "抱歉，我无法就该问题做出具体承诺。如需了解详细信息，请联系人工客服，我们将为您提供专业解答。"

    return {**state, "final_answer": answer + DISCLAIMER}
