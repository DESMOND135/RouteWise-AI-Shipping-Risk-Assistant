"""Database connection manager for PostgreSQL (primary) and SQLite (zero-Docker fallback).

Read-only enforcement design:
- In PostgreSQL mode:
  * Write/admin operations use `DATABASE_URL` (`routewise_app`).
  * The Shipment Tool uses `SHIPMENT_READONLY_DATABASE_URL` (`routewise_readonly`),
    whose role has ONLY `GRANT SELECT ON TABLE shipments` and
    `default_transaction_read_only = on` (configured in `docker/postgres/init.sql`).
- In SQLite mode:
  * Read-only connections open with URI `?mode=ro` and execute `PRAGMA query_only = ON`,
    so the SQLite engine itself rejects any INSERT/UPDATE/DELETE/DDL statement.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from routewise.config import Settings
from routewise.observability.logging_config import get_logger

logger = get_logger("routewise.storage.database")

SQLITE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS shipments (
    shipment_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    owner_user_id TEXT NOT NULL,
    product_type TEXT NOT NULL DEFAULT '',
    quantity TEXT NOT NULL DEFAULT '',
    origin_port TEXT NOT NULL,
    origin_country TEXT NOT NULL,
    destination_port TEXT NOT NULL,
    destination_country TEXT NOT NULL,
    carrier TEXT NOT NULL,
    vessel_name TEXT NOT NULL,
    status TEXT NOT NULL,
    eta_utc TEXT NOT NULL,
    cargo_description TEXT NOT NULL,
    required_temp_c TEXT NOT NULL DEFAULT '',
    current_temp_c REAL,
    cold_chain_status TEXT NOT NULL DEFAULT 'NOMINAL',
    hs_code TEXT NOT NULL,
    incoterms TEXT NOT NULL,
    cargo_value_usd REAL NOT NULL,
    is_hazmat INTEGER NOT NULL DEFAULT 0,
    hazmat_class TEXT,
    customs_status TEXT NOT NULL,
    risk_notes TEXT,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_shipments_tenant ON shipments (tenant_id);

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_conversations_tenant_user ON conversations (tenant_id, user_id, updated_at);

CREATE TABLE IF NOT EXISTS conversation_messages (
    message_id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_conv_messages_conv ON conversation_messages (conversation_id, message_id);

CREATE TABLE IF NOT EXISTS agent_state_snapshots (
    conversation_id TEXT PRIMARY KEY REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    state_json TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS hitl_review_queue (
    review_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    question TEXT NOT NULL,
    draft_answer TEXT NOT NULL,
    risk_reasons_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'PENDING_REVIEW' CHECK (status IN ('PENDING_REVIEW', 'APPROVED', 'REJECTED')),
    reviewer_note TEXT NOT NULL DEFAULT '',
    approval_token_hash TEXT NOT NULL DEFAULT '',
    email_status TEXT NOT NULL DEFAULT 'NOT_SENT',
    email_error TEXT NOT NULL DEFAULT '',
    decided_by TEXT NOT NULL DEFAULT '',
    decided_at TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS local_users (
    username TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user',
    password_salt TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS local_sessions (
    session_token_hash TEXT PRIMARY KEY,
    username TEXT NOT NULL REFERENCES local_users(username) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    expires_at TEXT NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_local_sessions_user ON local_sessions (username, revoked);

CREATE TABLE IF NOT EXISTS revoked_tokens (
    jti TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    revoked_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS semantic_cache (
    cache_key TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL,
    embedding_json TEXT NOT NULL DEFAULT '[]',
    embedding_dim INTEGER NOT NULL DEFAULT 384,
    shipment_ids TEXT NOT NULL DEFAULT '[]',
    document_ids TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    expires_at_epoch REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_semantic_cache_lookup
    ON semantic_cache (tenant_id, user_id, expires_at_epoch);
CREATE INDEX IF NOT EXISTS idx_semantic_cache_expires
    ON semantic_cache (expires_at_epoch);

CREATE TABLE IF NOT EXISTS compliance_document_versions (
    document_name TEXT PRIMARY KEY,
    content_sha256 TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS document_hashes (
    sha256_hash TEXT PRIMARY KEY,
    document_name TEXT NOT NULL,
    document_type TEXT NOT NULL DEFAULT 'compliance',
    status TEXT NOT NULL DEFAULT 'INDEXED' CHECK (status IN ('INDEXED', 'FAILED')),
    chunk_count INTEGER NOT NULL DEFAULT 0,
    indexed_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_document_hashes_name
    ON document_hashes (document_name);

CREATE TABLE IF NOT EXISTS compliance_chunks (
    chunk_id TEXT PRIMARY KEY,
    document_name TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    embedding_json TEXT NOT NULL DEFAULT '[]',
    embedding_dim INTEGER NOT NULL DEFAULT 384,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_compliance_chunks_doc_page
    ON compliance_chunks (document_name, page_number);

CREATE TABLE IF NOT EXISTS application_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_time TEXT NOT NULL,
    event_time_epoch REAL NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('INFO', 'WARNING', 'ERROR', 'CRITICAL')),
    event_category TEXT NOT NULL,
    event_type TEXT NOT NULL,
    request_id TEXT,
    tenant_id TEXT,
    user_id TEXT,
    message TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    expires_at TEXT NOT NULL,
    expires_at_epoch REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_app_logs_event_time
    ON application_logs (event_time_epoch DESC);
CREATE INDEX IF NOT EXISTS idx_app_logs_type_time
    ON application_logs (event_type, event_time_epoch DESC);
CREATE INDEX IF NOT EXISTS idx_app_logs_expires_at
    ON application_logs (expires_at_epoch);

CREATE TABLE IF NOT EXISTS uploaded_question_documents (
    doc_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    sha256_hash TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    page_count INTEGER NOT NULL DEFAULT 0,
    extraction_method TEXT NOT NULL DEFAULT 'pypdf',
    extracted_questions_json TEXT NOT NULL DEFAULT '[]',
    warnings_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    last_used_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    UNIQUE (tenant_id, user_id, sha256_hash)
);
CREATE INDEX IF NOT EXISTS idx_uploaded_qdocs_owner_hash
    ON uploaded_question_documents (tenant_id, user_id, sha256_hash);

CREATE TABLE IF NOT EXISTS pdf_qa_runs (
    run_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    sha256_hash TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    page_count INTEGER NOT NULL DEFAULT 0,
    extraction_method TEXT NOT NULL DEFAULT 'pypdf',
    duplicate_reused INTEGER NOT NULL DEFAULT 0,
    warnings_json TEXT NOT NULL DEFAULT '[]',
    items_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_pdf_qa_runs_owner
    ON pdf_qa_runs (tenant_id, user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS pending_clarifications (
    clarification_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    original_question TEXT NOT NULL,
    prompt_title TEXT NOT NULL,
    prompt_message TEXT NOT NULL,
    fields_json TEXT NOT NULL DEFAULT '[]',
    independent_summary TEXT NOT NULL DEFAULT '',
    workflow_state_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'RESUMED', 'SKIPPED', 'EXPIRED')),
    user_response_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    expires_at TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_pending_clarifications_owner
    ON pending_clarifications (tenant_id, user_id, status, created_at DESC);

CREATE TRIGGER IF NOT EXISTS trg_shipments_cache_inv_del
AFTER DELETE ON shipments
FOR EACH ROW
BEGIN
    DELETE FROM semantic_cache
    WHERE tenant_id = OLD.tenant_id
      AND EXISTS (
          SELECT 1 FROM json_each(semantic_cache.shipment_ids)
          WHERE value IN (UPPER(OLD.shipment_id), '__ALL_SHIPMENTS__')
      );
END;

CREATE TRIGGER IF NOT EXISTS trg_shipments_cache_inv_ins
AFTER INSERT ON shipments
FOR EACH ROW
BEGIN
    DELETE FROM semantic_cache
    WHERE tenant_id = NEW.tenant_id
      AND EXISTS (
          SELECT 1 FROM json_each(semantic_cache.shipment_ids)
          WHERE value IN (UPPER(NEW.shipment_id), '__ALL_SHIPMENTS__')
      );
END;

CREATE TRIGGER IF NOT EXISTS trg_shipments_cache_inv_upd
AFTER UPDATE ON shipments
FOR EACH ROW
WHEN (
    OLD.tenant_id IS NOT NEW.tenant_id
    OR OLD.owner_user_id IS NOT NEW.owner_user_id
    OR OLD.product_type IS NOT NEW.product_type
    OR OLD.quantity IS NOT NEW.quantity
    OR OLD.origin_port IS NOT NEW.origin_port
    OR OLD.origin_country IS NOT NEW.origin_country
    OR OLD.destination_port IS NOT NEW.destination_port
    OR OLD.destination_country IS NOT NEW.destination_country
    OR OLD.carrier IS NOT NEW.carrier
    OR OLD.vessel_name IS NOT NEW.vessel_name
    OR OLD.status IS NOT NEW.status
    OR OLD.eta_utc IS NOT NEW.eta_utc
    OR OLD.cargo_description IS NOT NEW.cargo_description
    OR OLD.required_temp_c IS NOT NEW.required_temp_c
    OR OLD.current_temp_c IS NOT NEW.current_temp_c
    OR OLD.cold_chain_status IS NOT NEW.cold_chain_status
    OR OLD.hs_code IS NOT NEW.hs_code
    OR OLD.incoterms IS NOT NEW.incoterms
    OR OLD.cargo_value_usd IS NOT NEW.cargo_value_usd
    OR OLD.is_hazmat IS NOT NEW.is_hazmat
    OR OLD.hazmat_class IS NOT NEW.hazmat_class
    OR OLD.customs_status IS NOT NEW.customs_status
    OR OLD.risk_notes IS NOT NEW.risk_notes
)
BEGIN
    DELETE FROM semantic_cache
    WHERE (
        tenant_id = OLD.tenant_id
        AND EXISTS (
            SELECT 1 FROM json_each(semantic_cache.shipment_ids)
            WHERE value IN (UPPER(OLD.shipment_id), '__ALL_SHIPMENTS__')
        )
    )
    OR (
        tenant_id = NEW.tenant_id
        AND EXISTS (
            SELECT 1 FROM json_each(semantic_cache.shipment_ids)
            WHERE value IN (UPPER(NEW.shipment_id), '__ALL_SHIPMENTS__')
        )
    );
END;
"""

POSTGRES_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS shipments (
    shipment_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    owner_user_id TEXT NOT NULL,
    product_type TEXT NOT NULL DEFAULT '',
    quantity TEXT NOT NULL DEFAULT '',
    origin_port TEXT NOT NULL,
    origin_country TEXT NOT NULL,
    destination_port TEXT NOT NULL,
    destination_country TEXT NOT NULL,
    carrier TEXT NOT NULL,
    vessel_name TEXT NOT NULL,
    status TEXT NOT NULL,
    eta_utc TEXT NOT NULL,
    cargo_description TEXT NOT NULL,
    required_temp_c TEXT NOT NULL DEFAULT '',
    current_temp_c NUMERIC(5, 2),
    cold_chain_status TEXT NOT NULL DEFAULT 'NOMINAL',
    hs_code TEXT NOT NULL,
    incoterms TEXT NOT NULL,
    cargo_value_usd NUMERIC(14, 2) NOT NULL,
    is_hazmat BOOLEAN NOT NULL DEFAULT FALSE,
    hazmat_class TEXT,
    customs_status TEXT NOT NULL,
    risk_notes TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_shipments_tenant ON shipments (tenant_id);

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_conversations_tenant_user ON conversations (tenant_id, user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS conversation_messages (
    message_id BIGSERIAL PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_conv_messages_conv ON conversation_messages (conversation_id, message_id ASC);

CREATE TABLE IF NOT EXISTS agent_state_snapshots (
    conversation_id TEXT PRIMARY KEY REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    state_json JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS hitl_review_queue (
    review_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    question TEXT NOT NULL,
    draft_answer TEXT NOT NULL,
    risk_reasons_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    status TEXT NOT NULL DEFAULT 'PENDING_REVIEW' CHECK (status IN ('PENDING_REVIEW', 'APPROVED', 'REJECTED')),
    reviewer_note TEXT NOT NULL DEFAULT '',
    approval_token_hash TEXT NOT NULL DEFAULT '',
    email_status TEXT NOT NULL DEFAULT 'NOT_SENT',
    email_error TEXT NOT NULL DEFAULT '',
    decided_by TEXT NOT NULL DEFAULT '',
    decided_at TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_hitl_tenant_status ON hitl_review_queue (tenant_id, status, created_at DESC);

CREATE TABLE IF NOT EXISTS local_users (
    username TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user',
    password_salt TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS revoked_tokens (
    jti TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    revoked_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS semantic_cache (
    cache_key TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL DEFAULT '',
    payload_json JSONB NOT NULL,
    embedding_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    embedding_dim INTEGER NOT NULL DEFAULT 384,
    shipment_ids TEXT[] NOT NULL DEFAULT '{}',
    document_ids TEXT[] NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_semantic_cache_lookup
    ON semantic_cache (tenant_id, user_id, expires_at);
CREATE INDEX IF NOT EXISTS idx_semantic_cache_expires
    ON semantic_cache (expires_at);
CREATE INDEX IF NOT EXISTS idx_semantic_cache_shipment_ids
    ON semantic_cache USING gin (shipment_ids);
CREATE INDEX IF NOT EXISTS idx_semantic_cache_document_ids
    ON semantic_cache USING gin (document_ids);

CREATE TABLE IF NOT EXISTS compliance_document_versions (
    document_name TEXT PRIMARY KEY,
    content_sha256 TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS document_hashes (
    sha256_hash TEXT PRIMARY KEY,
    document_name TEXT NOT NULL,
    document_type TEXT NOT NULL DEFAULT 'compliance',
    status TEXT NOT NULL DEFAULT 'INDEXED' CHECK (status IN ('INDEXED', 'FAILED')),
    chunk_count INTEGER NOT NULL DEFAULT 0,
    indexed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_document_hashes_name
    ON document_hashes (document_name);

CREATE TABLE IF NOT EXISTS compliance_chunks (
    chunk_id TEXT PRIMARY KEY,
    document_name TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    embedding_dim INTEGER NOT NULL DEFAULT 384,
    text_search TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_compliance_chunks_doc_page
    ON compliance_chunks (document_name, page_number);
CREATE INDEX IF NOT EXISTS idx_compliance_chunks_fts
    ON compliance_chunks USING gin (text_search);

CREATE TABLE IF NOT EXISTS application_logs (
    log_id BIGSERIAL PRIMARY KEY,
    event_time TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    severity TEXT NOT NULL CHECK (severity IN ('INFO', 'WARNING', 'ERROR', 'CRITICAL')),
    event_category TEXT NOT NULL,
    event_type TEXT NOT NULL,
    request_id TEXT,
    tenant_id TEXT,
    user_id TEXT,
    message TEXT NOT NULL,
    details_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    expires_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_app_logs_event_time
    ON application_logs (event_time DESC);
CREATE INDEX IF NOT EXISTS idx_app_logs_type_time
    ON application_logs (event_type, event_time DESC);
CREATE INDEX IF NOT EXISTS idx_app_logs_severity_time
    ON application_logs (severity, event_time DESC);
CREATE INDEX IF NOT EXISTS idx_app_logs_expires_at
    ON application_logs (expires_at);

CREATE TABLE IF NOT EXISTS uploaded_question_documents (
    doc_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    sha256_hash TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    page_count INTEGER NOT NULL DEFAULT 0,
    extraction_method TEXT NOT NULL DEFAULT 'pypdf',
    extracted_questions_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    warnings_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_used_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (tenant_id, user_id, sha256_hash)
);
CREATE INDEX IF NOT EXISTS idx_uploaded_qdocs_owner_hash
    ON uploaded_question_documents (tenant_id, user_id, sha256_hash);

CREATE TABLE IF NOT EXISTS pdf_qa_runs (
    run_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    sha256_hash TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    page_count INTEGER NOT NULL DEFAULT 0,
    extraction_method TEXT NOT NULL DEFAULT 'pypdf',
    duplicate_reused BOOLEAN NOT NULL DEFAULT FALSE,
    warnings_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    items_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_pdf_qa_runs_owner
    ON pdf_qa_runs (tenant_id, user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS pending_clarifications (
    clarification_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    original_question TEXT NOT NULL,
    prompt_title TEXT NOT NULL,
    prompt_message TEXT NOT NULL,
    fields_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    independent_summary TEXT NOT NULL DEFAULT '',
    workflow_state_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    status TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'RESUMED', 'SKIPPED', 'EXPIRED')),
    user_response_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_pending_clarifications_owner
    ON pending_clarifications (tenant_id, user_id, status, created_at DESC);

CREATE OR REPLACE FUNCTION fn_invalidate_semantic_cache_on_shipment_change()
RETURNS TRIGGER AS $$
BEGIN
    IF (TG_OP = 'DELETE') THEN
        DELETE FROM semantic_cache
        WHERE tenant_id = OLD.tenant_id
          AND (UPPER(OLD.shipment_id) = ANY(shipment_ids) OR '__ALL_SHIPMENTS__' = ANY(shipment_ids));
        RETURN OLD;
    ELSIF (TG_OP = 'UPDATE') THEN
        IF (
            OLD.tenant_id IS DISTINCT FROM NEW.tenant_id
            OR OLD.owner_user_id IS DISTINCT FROM NEW.owner_user_id
            OR OLD.product_type IS DISTINCT FROM NEW.product_type
            OR OLD.quantity IS DISTINCT FROM NEW.quantity
            OR OLD.origin_port IS DISTINCT FROM NEW.origin_port
            OR OLD.origin_country IS DISTINCT FROM NEW.origin_country
            OR OLD.destination_port IS DISTINCT FROM NEW.destination_port
            OR OLD.destination_country IS DISTINCT FROM NEW.destination_country
            OR OLD.carrier IS DISTINCT FROM NEW.carrier
            OR OLD.vessel_name IS DISTINCT FROM NEW.vessel_name
            OR OLD.status IS DISTINCT FROM NEW.status
            OR OLD.eta_utc IS DISTINCT FROM NEW.eta_utc
            OR OLD.cargo_description IS DISTINCT FROM NEW.cargo_description
            OR OLD.required_temp_c IS DISTINCT FROM NEW.required_temp_c
            OR OLD.current_temp_c IS DISTINCT FROM NEW.current_temp_c
            OR OLD.cold_chain_status IS DISTINCT FROM NEW.cold_chain_status
            OR OLD.hs_code IS DISTINCT FROM NEW.hs_code
            OR OLD.incoterms IS DISTINCT FROM NEW.incoterms
            OR OLD.cargo_value_usd IS DISTINCT FROM NEW.cargo_value_usd
            OR OLD.is_hazmat IS DISTINCT FROM NEW.is_hazmat
            OR OLD.hazmat_class IS DISTINCT FROM NEW.hazmat_class
            OR OLD.customs_status IS DISTINCT FROM NEW.customs_status
            OR OLD.risk_notes IS DISTINCT FROM NEW.risk_notes
        ) THEN
            DELETE FROM semantic_cache
            WHERE (
                tenant_id = OLD.tenant_id
                AND (UPPER(OLD.shipment_id) = ANY(shipment_ids) OR '__ALL_SHIPMENTS__' = ANY(shipment_ids))
            )
            OR (
                tenant_id = NEW.tenant_id
                AND (UPPER(NEW.shipment_id) = ANY(shipment_ids) OR '__ALL_SHIPMENTS__' = ANY(shipment_ids))
            );
        END IF;
        RETURN NEW;
    ELSIF (TG_OP = 'INSERT') THEN
        DELETE FROM semantic_cache
        WHERE tenant_id = NEW.tenant_id
          AND (UPPER(NEW.shipment_id) = ANY(shipment_ids) OR '__ALL_SHIPMENTS__' = ANY(shipment_ids));
        RETURN NEW;
    END IF;
    RETURN NULL;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_shipments_invalidate_semantic_cache ON shipments;
CREATE TRIGGER trg_shipments_invalidate_semantic_cache
AFTER INSERT OR UPDATE OR DELETE ON shipments
FOR EACH ROW
EXECUTE FUNCTION fn_invalidate_semantic_cache_on_shipment_change();
"""


class DatabaseManager:
    """Pooled PostgreSQL (SQLAlchemy + psycopg) and SQLite database manager."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.backend = settings.storage_backend
        self.sqlite_path: Path = settings.resolved_sqlite_path()
        self.pgvector_enabled: bool = False
        self.pgvector_version: str | None = None
        self._write_engine: Any | None = None
        self._readonly_engine: Any | None = None
        if self.backend == "sqlite":
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        elif self.backend == "postgresql":
            self._init_sqlalchemy_pools()

    @staticmethod
    def _to_sqlalchemy_psycopg_url(raw_url: str) -> str:
        url = (raw_url or "").strip()
        if url.startswith("postgres://"):
            return "postgresql+psycopg://" + url[len("postgres://") :]
        if url.startswith("postgresql://") and "+psycopg" not in url:
            return "postgresql+psycopg://" + url[len("postgresql://") :]
        return url

    def _init_sqlalchemy_pools(self) -> None:
        """Create pooled SQLAlchemy engines for read-write and read-only PostgreSQL access."""
        try:
            from sqlalchemy import create_engine

            write_url = self._to_sqlalchemy_psycopg_url(self.settings.database_url)
            self._write_engine = create_engine(
                write_url,
                pool_size=int(self.settings.db_pool_size),
                max_overflow=int(self.settings.db_max_overflow),
                pool_timeout=int(self.settings.db_pool_timeout_seconds),
                pool_recycle=int(self.settings.db_pool_recycle_seconds),
                pool_pre_ping=True,
                connect_args={"connect_timeout": 10},
            )

            ro_raw = (self.settings.shipment_readonly_database_url or "").strip()
            use_ro_role = bool(ro_raw and "change_me_local_ro_pw" not in ro_raw)
            ro_target = ro_raw if use_ro_role else self.settings.database_url
            ro_url = self._to_sqlalchemy_psycopg_url(ro_target)
            self._readonly_engine = create_engine(
                ro_url,
                pool_size=max(2, int(self.settings.db_pool_size)),
                max_overflow=int(self.settings.db_max_overflow),
                pool_timeout=int(self.settings.db_pool_timeout_seconds),
                pool_recycle=int(self.settings.db_pool_recycle_seconds),
                pool_pre_ping=True,
                connect_args={"connect_timeout": 10},
            )
        except Exception as exc:
            logger.warning(
                "SQLAlchemy pool initialization skipped (%s); using direct psycopg connections.",
                type(exc).__name__,
            )
            self._write_engine = None
            self._readonly_engine = None

    def dispose(self) -> None:
        """Dispose pooled SQLAlchemy connections cleanly on application shutdown."""
        for eng in (self._write_engine, self._readonly_engine):
            if eng is not None:
                try:
                    eng.dispose()
                except Exception:
                    pass

    def pool_status(self) -> str:
        if self._write_engine is None:
            return "direct" if self.backend == "postgresql" else "sqlite_file"
        try:
            return f"sqlalchemy_pool({self._write_engine.pool.status()})"
        except Exception:
            return "sqlalchemy_pool"

    @property
    def placeholder(self) -> str:
        """Parameter placeholder: `%s` for psycopg, `?` for sqlite3."""
        return "%s" if self.backend == "postgresql" else "?"

    def adapt_sql(self, sql: str) -> str:
        """Convert `%s` placeholders to `?` when running on SQLite."""
        if self.backend == "sqlite":
            return sql.replace("%s", "?")
        return sql

    def init_schema(self) -> None:
        """Initialize tables for SQLite (with safe column migrations); verify PostgreSQL."""
        if self.backend == "sqlite":
            with self.write_connection() as conn:
                conn.executescript(SQLITE_SCHEMA_SQL)
                # Ensure newer HITL columns exist on pre-existing local SQLite databases
                cols = {
                    r["name"]
                    for r in conn.execute("PRAGMA table_info(hitl_review_queue)").fetchall()
                }
                for col_name, col_def in (
                    ("approval_token_hash", "TEXT NOT NULL DEFAULT ''"),
                    ("email_status", "TEXT NOT NULL DEFAULT 'NOT_SENT'"),
                    ("email_error", "TEXT NOT NULL DEFAULT ''"),
                    ("decided_by", "TEXT NOT NULL DEFAULT ''"),
                    ("decided_at", "TEXT NOT NULL DEFAULT ''"),
                ):
                    if col_name not in cols:
                        conn.execute(
                            f"ALTER TABLE hitl_review_queue ADD COLUMN {col_name} {col_def}"
                        )

                # Ensure dairy cold-chain columns exist on pre-existing local SQLite databases
                shp_cols = {
                    r["name"] for r in conn.execute("PRAGMA table_info(shipments)").fetchall()
                }
                for col_name, col_def in (
                    ("product_type", "TEXT NOT NULL DEFAULT ''"),
                    ("quantity", "TEXT NOT NULL DEFAULT ''"),
                    ("required_temp_c", "TEXT NOT NULL DEFAULT ''"),
                    ("current_temp_c", "REAL"),
                    ("cold_chain_status", "TEXT NOT NULL DEFAULT 'NOMINAL'"),
                ):
                    if col_name not in shp_cols:
                        conn.execute(f"ALTER TABLE shipments ADD COLUMN {col_name} {col_def}")

                user_cols = {
                    r["name"] for r in conn.execute("PRAGMA table_info(local_users)").fetchall()
                }
                if "role" not in user_cols:
                    conn.execute("ALTER TABLE local_users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'")
                conn.commit()
            logger.info("Initialized SQLite schema at %s", self.sqlite_path)
        else:
            # Auto-initialize tables idempotently for managed PostgreSQL (e.g., Neon / Supabase)
            with self.write_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(POSTGRES_SCHEMA_SQL)
                    cur.execute(
                        "ALTER TABLE hitl_review_queue ADD COLUMN IF NOT EXISTS decided_by TEXT NOT NULL DEFAULT ''"
                    )
                    cur.execute(
                        "ALTER TABLE hitl_review_queue ADD COLUMN IF NOT EXISTS decided_at TEXT NOT NULL DEFAULT ''"
                    )
                    # Attempt to enable pgvector for native HNSW cosine similarity search on Neon / pgvector hosts
                    cur.execute("SAVEPOINT rw_pgvector_setup")
                    try:
                        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                        cur.execute(
                            "ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS embedding vector(384)"
                        )
                        cur.execute(
                            "CREATE INDEX IF NOT EXISTS idx_semantic_cache_embedding_hnsw "
                            "ON semantic_cache USING hnsw (embedding vector_cosine_ops)"
                        )
                        cur.execute(
                            "ALTER TABLE compliance_chunks ADD COLUMN IF NOT EXISTS embedding vector(384)"
                        )
                        cur.execute(
                            "CREATE INDEX IF NOT EXISTS idx_compliance_chunks_embedding_hnsw "
                            "ON compliance_chunks USING hnsw (embedding vector_cosine_ops)"
                        )
                        cur.execute(
                            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
                        )
                        ext_row = cur.fetchone()
                        self.pgvector_enabled = bool(ext_row)
                        self.pgvector_version = ext_row["extversion"] if ext_row else None
                        cur.execute("RELEASE SAVEPOINT rw_pgvector_setup")
                    except Exception as exc:
                        cur.execute("ROLLBACK TO SAVEPOINT rw_pgvector_setup")
                        self.pgvector_enabled = False
                        self.pgvector_version = None
                        logger.info(
                            "pgvector extension unavailable (%s); semantic_cache will use JSONB vector cosine mode.",
                            type(exc).__name__,
                        )
                conn.commit()
            logger.info(
                "Initialized/verified PostgreSQL schema (pgvector=%s, version=%s).",
                self.pgvector_enabled,
                self.pgvector_version or "n/a",
            )

    @contextmanager
    def write_connection(self, connect_timeout: int = 10) -> Iterator[Any]:
        """Read-write pooled connection for conversations, agent state, cache, RAG, HITL, and logs."""
        if self.backend == "postgresql":
            import psycopg
            from psycopg.rows import dict_row

            # Fast-fail background callers (connect_timeout <= 3) bypass the shared pool
            # so transient outages cannot starve user request connections.
            if self._write_engine is not None and int(connect_timeout) > 3:
                pooled = self._write_engine.raw_connection()
                try:
                    pooled.driver_connection.row_factory = dict_row
                    yield pooled
                except Exception:
                    try:
                        pooled.rollback()
                    except Exception:
                        pass
                    raise
                finally:
                    pooled.close()
                return

            conn = psycopg.connect(
                self.settings.database_url,
                row_factory=dict_row,
                connect_timeout=max(1, int(connect_timeout)),
            )
            try:
                yield conn
            finally:
                conn.close()
        else:
            conn = sqlite3.connect(
                str(self.sqlite_path),
                timeout=float(max(1, int(connect_timeout))),
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            try:
                yield conn
            finally:
                conn.close()

    @contextmanager
    def readonly_shipment_connection(self) -> Iterator[Any]:
        """Database-enforced READ-ONLY pooled connection exclusively for the Shipment Tool."""
        if self.backend == "postgresql":
            import psycopg
            from psycopg.rows import dict_row

            if self._readonly_engine is not None:
                pooled = self._readonly_engine.raw_connection()
                try:
                    # Clear any open transaction left by SQLAlchemy pool_pre_ping before toggling read_only
                    pooled.rollback()
                    driver_conn = pooled.driver_connection
                    driver_conn.row_factory = dict_row
                    driver_conn.read_only = True
                    yield pooled
                finally:
                    try:
                        pooled.rollback()
                    except Exception:
                        pass
                    pooled.close()
                return

            ro_url = (self.settings.shipment_readonly_database_url or "").strip()
            use_ro_role = bool(ro_url and "change_me_local_ro_pw" not in ro_url)
            target_url = ro_url if use_ro_role else self.settings.database_url
            conn = psycopg.connect(
                target_url,
                row_factory=dict_row,
                connect_timeout=10,
            )
            try:
                conn.read_only = True
                yield conn
            finally:
                conn.close()
        else:
            uri = f"file:{self.sqlite_path.as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only = ON")
            try:
                yield conn
            finally:
                conn.close()

    def execute_fetchall(self, conn: Any, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        query = self.adapt_sql(sql)
        if self.backend == "postgresql":
            with conn.cursor() as cur:
                cur.execute(query, params)
                return [dict(r) for r in cur.fetchall()]
        cur = conn.execute(query, params)
        return [dict(r) for r in cur.fetchall()]

    def execute_fetchone(self, conn: Any, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        query = self.adapt_sql(sql)
        if self.backend == "postgresql":
            with conn.cursor() as cur:
                cur.execute(query, params)
                row = cur.fetchone()
                return dict(row) if row else None
        cur = conn.execute(query, params)
        row = cur.fetchone()
        return dict(row) if row else None

    def execute_write(self, conn: Any, sql: str, params: tuple[Any, ...] = ()) -> int:
        query = self.adapt_sql(sql)
        if self.backend == "postgresql":
            with conn.cursor() as cur:
                cur.execute(query, params)
                return cur.rowcount
        cur = conn.execute(query, params)
        return cur.rowcount

    def health_check(self) -> tuple[bool, str]:
        try:
            with self.readonly_shipment_connection() as conn:
                row = self.execute_fetchone(conn, "SELECT COUNT(*) AS cnt FROM shipments")
                count = row["cnt"] if row else 0
            return True, f"Connected ({self.backend}, {self.pool_status()}), shipments_loaded={count}"
        except Exception as exc:
            return False, f"Unavailable ({self.backend}): {type(exc).__name__}"
