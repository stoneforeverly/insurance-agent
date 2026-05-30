from langgraph.graph import StateGraph, START, END
from agents.state import AgentState
from agents.rag_agent import rag_node
from agents.sql_agent import sql_node
from agents.validator import validator_node
from agents.memory import memory_node
from config import get_llm
from utils.usage import accumulate


def supervisor_node(state: AgentState) -> AgentState:
    question = state["messages"][-1]["content"]
    print(f"\n[supervisor] 用户问题: {question}")
    llm = get_llm()

    classify_prompt = (
        "将用户问题分类为以下意图之一，只返回分类标签，不要有任何解释：\n"
        "- rag：询问保险条款、产品说明、保障范围、免责事项等政策规定\n"
        "- sql：询问账户信息、保单状态、缴费记录、理赔进度等个人数据\n"
        "- mixed：同时涉及政策查询和个人账户数据\n"
        "- chat：问候、闲聊、感谢或与保险无关的问题\n\n"
        f"用户问题：{question}\n分类："
    )

    intent_resp = llm.invoke(classify_prompt)
    intent = intent_resp.content.strip().lower()
    if intent not in ("rag", "sql", "mixed", "chat"):
        intent = "chat"
    usage = accumulate(state, intent_resp)
    print(f"[supervisor] 识别意图: {intent}")

    if intent == "chat":
        chat_prompt = (
            "你是一名友好专业的保险客服助手。请用简短友好的方式回应用户，"
            "如果用户有保险相关需求，引导他们提问。\n\n"
            f"用户：{question}\n回复："
        )
        response = llm.invoke(chat_prompt)
        usage = accumulate({**state, "usage": usage}, response)
        print(f"[supervisor] chat 直接回复: {response.content[:80]}")
        return {**state, "intent": intent, "final_answer": response.content, "usage": usage}

    return {**state, "intent": intent, "usage": usage}


def aggregate_node(state: AgentState) -> AgentState:
    print(f"\n[aggregate] intent={state.get('intent')}")
    if state.get("intent") == "chat":
        return state

    rag = state.get("rag_result", "")
    sql = state.get("sql_result", "")
    print(f"[aggregate] rag长度={len(rag)}, sql长度={len(sql)}")

    if rag and sql:
        question = state["messages"][-1]["content"]
        llm = get_llm()
        prompt = (
            f"请整合以下两部分信息，用清晰友好的中文回答用户问题。\n\n"
            f"用户问题：{question}\n"
            f"政策信息：{rag}\n"
            f"账户数据：{sql}\n\n综合回答："
        )
        resp = llm.invoke(prompt)
        answer = resp.content
        usage = accumulate(state, resp)
    elif rag:
        answer = rag
        usage = state.get("usage") or {"input_tokens": 0, "output_tokens": 0}
    elif sql:
        answer = sql
        usage = state.get("usage") or {"input_tokens": 0, "output_tokens": 0}
    else:
        answer = "抱歉，暂时无法获取相关信息，请稍后再试或拨打客服热线 400-XXX-XXXX。"
        usage = state.get("usage") or {"input_tokens": 0, "output_tokens": 0}

    print(f"[aggregate] 最终回答(前80字): {answer[:80]}")
    return {**state, "final_answer": answer, "usage": usage}


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("supervisor", supervisor_node)
    graph.add_node("rag", rag_node)
    graph.add_node("sql", sql_node)
    graph.add_node("aggregate", aggregate_node)
    graph.add_node("validator", validator_node)
    graph.add_node("memory", memory_node)

    graph.add_edge(START, "supervisor")
    graph.add_edge("supervisor", "rag")
    graph.add_edge("rag", "sql")
    graph.add_edge("sql", "aggregate")
    graph.add_edge("aggregate", "validator")
    graph.add_edge("validator", "memory")
    graph.add_edge("memory", END)

    return graph.compile()
