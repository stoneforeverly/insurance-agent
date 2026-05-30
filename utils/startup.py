"""
Auto-initialization: on first startup, creates DB tables, seeds data,
and ingests documents into pgvector. Idempotent — safe to call every run.
"""

import psycopg2
from config import DATABASE_URL, VECTOR_COLLECTION


def _tables_seeded(conn) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT EXISTS(SELECT 1 FROM information_schema.tables "
            "WHERE table_schema='public' AND table_name='users')"
        )
        if not cur.fetchone()[0]:
            return False
        cur.execute("SELECT COUNT(*) FROM users")
        return cur.fetchone()[0] > 0


def _vectors_ingested(conn) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT EXISTS(SELECT 1 FROM information_schema.tables "
            "WHERE table_schema='public' AND table_name='langchain_pg_collection')"
        )
        if not cur.fetchone()[0]:
            return False
        cur.execute(
            "SELECT COUNT(*) FROM langchain_pg_embedding e "
            "JOIN langchain_pg_collection c ON e.collection_id = c.uuid "
            "WHERE c.name = %s",
            (VECTOR_COLLECTION,),
        )
        return cur.fetchone()[0] > 0


USAGE_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS usage_logs (
    id           SERIAL PRIMARY KEY,
    user_id      VARCHAR(10),
    intent       VARCHAR(10),
    input_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    created_at   TIMESTAMPTZ DEFAULT NOW()
);
"""


def log_usage(user_id: str, intent: str, input_tokens: int, output_tokens: int):
    """Persist one turn's token usage to PostgreSQL."""
    conn = psycopg2.connect(DATABASE_URL)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO usage_logs (user_id, intent, input_tokens, output_tokens) "
                "VALUES (%s, %s, %s, %s)",
                (user_id, intent, input_tokens, output_tokens),
            )
        conn.commit()
    finally:
        conn.close()


def get_total_usage() -> dict:
    """Return all-time token totals from PostgreSQL."""
    conn = psycopg2.connect(DATABASE_URL)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0) "
                "FROM usage_logs"
            )
            row = cur.fetchone()
            return {"input_tokens": row[0], "output_tokens": row[1]}
    finally:
        conn.close()


def check_and_init():
    """Called at Streamlit startup. Initializes DB and vectors if absent."""
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not set. Add it to .env or Streamlit secrets.")

    conn = psycopg2.connect(DATABASE_URL)
    try:
        needs_seed = not _tables_seeded(conn)
        needs_ingest = not _vectors_ingested(conn)
    finally:
        conn.close()

    # 确保 usage_logs 表存在（独立于业务数据初始化）
    conn2 = psycopg2.connect(DATABASE_URL)
    try:
        with conn2.cursor() as cur:
            cur.execute(USAGE_TABLE_DDL)
        conn2.commit()
    finally:
        conn2.close()

    if needs_seed:
        print("[startup] Tables/data not found → seeding PostgreSQL...")
        from data.seed_db import seed
        seed()

    if needs_ingest:
        print("[startup] Vector data not found → ingesting documents...")
        from data.ingest import ingest
        ingest()

    if not needs_seed and not needs_ingest:
        print("[startup] DB and vectors already initialized, skipping.")
