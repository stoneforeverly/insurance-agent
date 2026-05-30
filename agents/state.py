from typing import TypedDict


class TokenUsage(TypedDict):
    input_tokens: int
    output_tokens: int


class AgentState(TypedDict):
    messages: list[dict]
    intent: str           # "rag" | "sql" | "mixed" | "chat"
    rag_result: str
    sql_result: str
    final_answer: str
    user_id: str          # 当前登录用户 ID，chat 意图由 supervisor 直接回复
    usage: TokenUsage     # 本轮各 Agent 累计 token 消耗
