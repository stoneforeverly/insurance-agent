from langchain_postgres import PGVector
from agents.state import AgentState
from config import get_llm, get_embeddings, DATABASE_URL, VECTOR_COLLECTION
from utils.usage import accumulate


def rag_node(state: AgentState, database_url: str = None) -> AgentState:
    if state["intent"] not in ("rag", "mixed"):
        return state

    question = state["messages"][-1]["content"]
    url = database_url or DATABASE_URL

    vectorstore = PGVector(
        embeddings=get_embeddings(),
        collection_name=VECTOR_COLLECTION,
        connection=url,
        use_jsonb=True,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(question)

    context = "\n\n".join(doc.page_content for doc in docs)
    llm = get_llm()

    prompt = (
        "你是一名专业的保险客服专员。根据以下知识库内容回答用户问题，"
        "回答要简洁准确。如果知识库中没有相关信息，请回答：暂无相关资料，建议联系人工客服。\n\n"
        f"知识库内容：\n{context}\n\n"
        f"用户问题：{question}\n\n回答："
    )

    response = llm.invoke(prompt)
    usage = accumulate(state, response)
    return {**state, "rag_result": response.content, "usage": usage}
