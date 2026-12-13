"""Conversation history, rolling summary, and single-agent LangGraph state persistence.

Full messages vs. conversation summary (key architectural distinction):
- Full messages (`conversation_messages` table):
  * Preserves exact audit trail, citations, tool calls, and UI transcript when a user
    returns to an existing `conversation_id`.
  * Sending all raw messages back to an LLM grows token cost linearly over long threads.
- Rolling summary (`conversations.summary` column):
  * Compact representation of prior turns (key shipment IDs, ports, open risks) that
    keeps LLM prompt context bounded in multi-turn conversations.
- Single-agent state snapshot (`agent_state_snapshots` table):
  * Persists the latest single-agent LangGraph orchestrator state (last referenced
    shipment IDs, last tools used, turn count) per `conversation_id` so follow-up
    questions can restore state cleanly. (This application uses a single orchestrator
    agent — NOT a multi-agent state table.)
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from routewise.storage.database import DatabaseManager


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_json(value: Any, default: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return default
    return default


class ConversationAccessError(PermissionError):
    """Raised when a user or tenant attempts to access another user's conversation."""


class ConversationRepository:
    """Stores and retrieves conversations strictly scoped to `(tenant_id, user_id)`."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def verify_conversation_access(
        self, tenant_id: str, user_id: str, conversation_id: str
    ) -> dict[str, Any] | None:
        """Verify ownership of `conversation_id`.

        Returns the conversation row if owned by `(tenant_id, user_id)`, returns
        `None` if the conversation does not exist, and raises
        `ConversationAccessError` if it belongs to a different user or tenant.
        """
        with self.db.write_connection() as conn:
            row = self.db.execute_fetchone(
                conn,
                """
                SELECT conversation_id, tenant_id, user_id, title, summary, created_at, updated_at
                FROM conversations
                WHERE conversation_id = %s
                """,
                (conversation_id,),
            )
        if not row:
            return None
        if row["tenant_id"] != tenant_id or row["user_id"] != user_id:
            raise ConversationAccessError(
                "Access denied: this conversation belongs to a different user or organization."
            )
        return row

    def ensure_conversation(
        self,
        tenant_id: str,
        user_id: str,
        conversation_id: str | None,
        initial_message: str,
    ) -> str:
        """Return existing owned conversation_id or create a new conversation.

        Raises `ConversationAccessError` if the caller supplies an existing
        `conversation_id` owned by another user or tenant.
        """
        if conversation_id:
            existing = self.verify_conversation_access(tenant_id, user_id, conversation_id)
            if existing:
                return conversation_id

        conv_id = conversation_id or f"conv-{uuid.uuid4().hex[:12]}"
        with self.db.write_connection() as conn:
            row = self.db.execute_fetchone(
                conn,
                "SELECT tenant_id, user_id FROM conversations WHERE conversation_id = %s",
                (conv_id,),
            )
            if row and (row["tenant_id"] != tenant_id or row["user_id"] != user_id):
                raise ConversationAccessError(
                    "Access denied: this conversation belongs to a different user or organization."
                )

            title = initial_message.strip().replace("\n", " ")[:72] or "New Dairy Shipping Session"
            now = _now_iso()
            self.db.execute_write(
                conn,
                """
                INSERT INTO conversations (conversation_id, tenant_id, user_id, title, summary, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (conversation_id) DO NOTHING
                """,
                (conv_id, tenant_id, user_id, title, "", now, now),
            )
            conn.commit()
        return conv_id

    def get_conversation_meta(
        self, tenant_id: str, user_id: str, conversation_id: str
    ) -> dict[str, Any] | None:
        with self.db.write_connection() as conn:
            return self.db.execute_fetchone(
                conn,
                """
                SELECT conversation_id, tenant_id, user_id, title, summary, created_at, updated_at
                FROM conversations
                WHERE conversation_id = %s AND tenant_id = %s AND user_id = %s
                """,
                (conversation_id, tenant_id, user_id),
            )

    def append_message(
        self,
        conversation_id: str,
        tenant_id: str,
        user_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.verify_conversation_access(tenant_id, user_id, conversation_id)
        now = _now_iso()
        meta_str = json.dumps(metadata or {})
        with self.db.write_connection() as conn:
            self.db.execute_write(
                conn,
                """
                INSERT INTO conversation_messages (
                    conversation_id, tenant_id, user_id, role, content, metadata_json, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (conversation_id, tenant_id, user_id, role, content, meta_str, now),
            )
            self.db.execute_write(
                conn,
                """
                UPDATE conversations
                SET updated_at = %s
                WHERE conversation_id = %s AND tenant_id = %s AND user_id = %s
                """,
                (now, conversation_id, tenant_id, user_id),
            )
            conn.commit()

    def update_summary(self, conversation_id: str, tenant_id: str, user_id: str, summary: str) -> None:
        self.verify_conversation_access(tenant_id, user_id, conversation_id)
        with self.db.write_connection() as conn:
            self.db.execute_write(
                conn,
                """
                UPDATE conversations
                SET summary = %s, updated_at = %s
                WHERE conversation_id = %s AND tenant_id = %s AND user_id = %s
                """,
                (summary[:1500], _now_iso(), conversation_id, tenant_id, user_id),
            )
            conn.commit()

    def save_agent_state(
        self,
        conversation_id: str,
        tenant_id: str,
        user_id: str,
        state_payload: dict[str, Any],
    ) -> None:
        self.verify_conversation_access(tenant_id, user_id, conversation_id)
        now = _now_iso()
        state_str = json.dumps(state_payload)
        with self.db.write_connection() as conn:
            self.db.execute_write(
                conn,
                """
                INSERT INTO agent_state_snapshots (conversation_id, tenant_id, user_id, state_json, updated_at)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (conversation_id) DO UPDATE SET
                    state_json = EXCLUDED.state_json,
                    updated_at = EXCLUDED.updated_at
                """,
                (conversation_id, tenant_id, user_id, state_str, now),
            )
            conn.commit()

    def load_agent_state(
        self, tenant_id: str, user_id: str, conversation_id: str
    ) -> dict[str, Any] | None:
        self.verify_conversation_access(tenant_id, user_id, conversation_id)
        with self.db.write_connection() as conn:
            row = self.db.execute_fetchone(
                conn,
                """
                SELECT state_json FROM agent_state_snapshots
                WHERE conversation_id = %s AND tenant_id = %s AND user_id = %s
                """,
                (conversation_id, tenant_id, user_id),
            )
        if not row:
            return None
        return _parse_json(row["state_json"], {})

    def list_conversations(
        self, tenant_id: str, user_id: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        with self.db.write_connection() as conn:
            rows = self.db.execute_fetchall(
                conn,
                """
                SELECT c.conversation_id, c.title, c.summary, c.updated_at,
                       COUNT(m.message_id) AS message_count
                FROM conversations c
                LEFT JOIN conversation_messages m
                    ON c.conversation_id = m.conversation_id
                   AND c.tenant_id = m.tenant_id
                   AND c.user_id = m.user_id
                WHERE c.tenant_id = %s AND c.user_id = %s
                GROUP BY c.conversation_id, c.title, c.summary, c.updated_at
                ORDER BY c.updated_at DESC
                LIMIT %s
                """,
                (tenant_id, user_id, limit),
            )
        return [
            {
                "conversation_id": r["conversation_id"],
                "title": r["title"],
                "summary": r["summary"] or "",
                "updated_at": str(r["updated_at"]),
                "message_count": int(r["message_count"]),
            }
            for r in rows
        ]

    def get_conversation_detail(
        self, tenant_id: str, user_id: str, conversation_id: str
    ) -> dict[str, Any] | None:
        meta = self.verify_conversation_access(tenant_id, user_id, conversation_id)
        if not meta:
            return None
        with self.db.write_connection() as conn:
            msg_rows = self.db.execute_fetchall(
                conn,
                """
                SELECT role, content, metadata_json, created_at
                FROM conversation_messages
                WHERE conversation_id = %s AND tenant_id = %s AND user_id = %s
                ORDER BY message_id ASC
                """,
                (conversation_id, tenant_id, user_id),
            )
        agent_state = self.load_agent_state(tenant_id, user_id, conversation_id)
        return {
            "conversation_id": meta["conversation_id"],
            "tenant_id": meta["tenant_id"],
            "user_id": meta["user_id"],
            "title": meta["title"],
            "summary": meta["summary"] or "",
            "messages": [
                {
                    "role": m["role"],
                    "content": m["content"],
                    "created_at": str(m["created_at"]),
                    "metadata": _parse_json(m["metadata_json"], {}),
                }
                for m in msg_rows
            ],
            "agent_state": agent_state,
        }
