"""Persistent LangGraph checkpointer (PostgreSQL on Neon/Docker, SQLite locally).

Distinction between the three persistence layers in RouteWise AI:
1. Conversation history (`conversations`, `conversation_messages`): user-facing chat
   transcript and rolling summary restored when a user signs back in.
2. Agent continuity state (`agent_state_snapshots`): lightweight cross-turn memory
   (`last_shipment_ids`, `last_ports`, `turn_count`) carried across turns in a thread.
3. Durable workflow checkpoints (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`):
   LangGraph per-node execution snapshots enabling an interrupted graph run to resume
   from its last completed node without repeating already-finished tool calls or
   duplicating side effects.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from routewise.config import Settings
from routewise.observability.logging_config import get_logger

logger = get_logger("routewise.agent.checkpointer")


class CheckpointerManager:
    """Lifecycle wrapper around LangGraph `PostgresSaver` / `SqliteSaver`."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.enabled: bool = bool(settings.durable_checkpoints_enabled)
        self.backend_name: str = "disabled"
        self.saver: Any | None = None
        self._conn_or_pool: Any | None = None

        if self.enabled:
            self._init_saver()

    def _init_saver(self) -> None:
        if self.settings.storage_backend == "postgresql":
            try:
                from langgraph.checkpoint.postgres import PostgresSaver
                from psycopg.rows import dict_row
                from psycopg_pool import ConnectionPool

                pool = ConnectionPool(
                    conninfo=self.settings.database_url,
                    min_size=1,
                    max_size=max(2, int(self.settings.db_pool_size)),
                    kwargs={
                        "autocommit": True,
                        "prepare_threshold": 0,
                        "row_factory": dict_row,
                        "connect_timeout": 10,
                    },
                    open=True,
                )
                saver = PostgresSaver(pool)
                saver.setup()
                self._conn_or_pool = pool
                self.saver = saver
                self.backend_name = "postgres_saver"
                logger.info("Initialized durable LangGraph PostgresSaver checkpoints.")
                return
            except Exception as exc:
                logger.warning(
                    "PostgresSaver initialization failed (%s); falling back to MemorySaver.",
                    type(exc).__name__,
                )
        else:
            try:
                from langgraph.checkpoint.sqlite import SqliteSaver

                db_path: Path = self.settings.resolved_sqlite_path()
                db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(db_path), check_same_thread=False)
                saver = SqliteSaver(conn)
                saver.setup()
                self._conn_or_pool = conn
                self.saver = saver
                self.backend_name = "sqlite_saver"
                logger.info("Initialized durable LangGraph SqliteSaver checkpoints at %s.", db_path)
                return
            except Exception as exc:
                logger.warning(
                    "SqliteSaver initialization failed (%s); falling back to MemorySaver.",
                    type(exc).__name__,
                )

        try:
            from langgraph.checkpoint.memory import MemorySaver

            self.saver = MemorySaver()
            self.backend_name = "memory_saver_fallback"
        except Exception:
            self.saver = None
            self.backend_name = "disabled"

    def close(self) -> None:
        if self._conn_or_pool is not None:
            try:
                self._conn_or_pool.close()
            except Exception:
                pass
            self._conn_or_pool = None

    def health_check(self) -> tuple[bool, str]:
        if not self.enabled:
            return True, "Disabled via DURABLE_CHECKPOINTS_ENABLED=false"
        ok = self.saver is not None
        return ok, f"Active ({self.backend_name})" if ok else "Unavailable"
