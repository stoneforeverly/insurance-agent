import psycopg2
import psycopg2.extras
from agents.state import AgentState
from config import get_llm, DATABASE_URL
from utils.usage import accumulate

SCHEMA = """
数据库表结构（PostgreSQL）：
- users(id, name, id_card, phone, created_at)
- policies(id, user_id, type, amount, start_date, end_date, status)
  status 值: 'active'=生效中, 'expired'=已过期
- claims(id, policy_id, user_id, amount, submit_date, status, description)
  status 值: 'approved'=已赔付, 'reviewing'=审核中, 'rejected'=已拒绝
- payments(id, policy_id, user_id, amount, payment_date, method)
"""


def sql_node(state: AgentState, database_url: str = None) -> AgentState:
    if state["intent"] not in ("sql", "mixed"):
        return state

    question = state["messages"][-1]["content"]
    user_id = state.get("user_id", "1")
    llm = get_llm()

    sql_prompt = (
        f"根据以下 PostgreSQL 数据库结构，为用户问题生成查询语句。\n"
        f"只返回 SQL 语句，不要有任何解释或 markdown 格式。\n"
        f"当前用户 ID 为 {user_id}，查询时必须加上 user_id = {user_id} 条件。\n\n"
        f"{SCHEMA}\n"
        f"用户问题：{question}\n\nSQL:"
    )

    sql_response = llm.invoke(sql_prompt)
    sql = sql_response.content.strip().strip("```sql").strip("```").strip()
    usage = accumulate(state, sql_response)

    url = database_url or DATABASE_URL
    try:
        conn = psycopg2.connect(url)
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql)
            rows = cur.fetchall()
        conn.close()

        if not rows:
            raw_result = "查询结果为空，未找到相关记录。"
        else:
            raw_result = "\n".join(str(dict(row)) for row in rows)
    except Exception as e:
        return {**state, "sql_result": f"抱歉，数据查询失败：{e}"}

    summary_prompt = (
        f"将以下数据库查询结果用友好的中文自然语言回答用户问题，不要暴露技术细节。\n\n"
        f"用户问题：{question}\n"
        f"查询结果：{raw_result}\n\n回答："
    )

    summary = llm.invoke(summary_prompt)
    usage = accumulate({**state, "usage": usage}, summary)
    return {**state, "sql_result": summary.content, "usage": usage}
