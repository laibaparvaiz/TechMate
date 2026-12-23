"""
File: TechMate/app/memory/memory.py
Description: PostgreSQL-backed LangGraph checkpointer factory
             (long-term persistent conversation state, e.g. on Neon).
"""

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


def get_checkpointer(db_url: str):
    """
    Returns (checkpointer, pool). The caller keeps the pool open for
    the app's lifetime (here, a cached Streamlit resource).

    Raises:
        ConnectionError if PostgreSQL can't be reached or set up.
    """
    pool = ConnectionPool(
        conninfo=db_url,
        min_size=1,
        max_size=5,
        max_idle=240,
        check=ConnectionPool.check_connection,
        kwargs={
            "autocommit": True,
            "row_factory": dict_row,
            "prepare_threshold": None,
        },
        open=False,
    )

    try:
        pool.open(wait=True, timeout=30)
        checkpointer = PostgresSaver(pool)
        # Creates checkpoint tables if they don't already exist.
        checkpointer.setup()
    except Exception as e:
        pool.close()
        raise ConnectionError(
            "Could not connect to or set up PostgreSQL. Check DATABASE_URL "
            "in your .env and that the database is reachable. "
            f"Original error: {e}"
        ) from e

    return checkpointer, pool