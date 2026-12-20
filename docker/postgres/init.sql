-- =============================================================================
-- RouteWise AI — PostgreSQL Initialization Script
-- =============================================================================
-- Creates application tables AND a dedicated database-level read-only role
-- (`routewise_readonly`) used exclusively by the Shipment Tool.
--
-- Security design:
--   Do NOT rely only on LLM prompt instructions to keep the shipment tool
--   read-only. PostgreSQL enforces SELECT-only permissions on `shipments`
--   for `routewise_readonly` and denies INSERT/UPDATE/DELETE/DDL and access
--   to unrelated tables.
-- =============================================================================

-- 1. Create dedicated read-only role for the Shipment Tool (local dev password)
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'routewise_readonly') THEN
        CREATE ROLE routewise_readonly LOGIN PASSWORD 'change_me_local_ro_pw';
    END IF;
END
$$;

-- 2. Shipments table (fictional maritime dairy records, scoped by tenant_id)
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
CREATE INDEX IF NOT EXISTS idx_shipments_tenant_status ON shipments (tenant_id, status);

-- 3. Conversations & Messages (full history + rolling summary)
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

-- 4. Single-Agent LangGraph State Snapshots (NOT a multi-agent state table)
CREATE TABLE IF NOT EXISTS agent_state_snapshots (
    conversation_id TEXT PRIMARY KEY REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    state_json JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 5. Human-in-the-Loop (HITL) Review Queue (token-protected approval)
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
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_hitl_tenant_status ON hitl_review_queue (tenant_id, status, created_at DESC);

-- 5b. Demo users (salted PBKDF2-SHA256 hashes) & revoked JWT tracking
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

-- 5c. Persistent Semantic Cache (90-day TTL, pgvector cosine similarity, trigger invalidation)
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS semantic_cache (
    cache_key TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL DEFAULT '',
    payload_json JSONB NOT NULL,
    embedding_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    embedding_dim INTEGER NOT NULL DEFAULT 384,
    embedding vector(384),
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
CREATE INDEX IF NOT EXISTS idx_semantic_cache_embedding_hnsw
    ON semantic_cache USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS compliance_document_versions (
    document_name TEXT PRIMARY KEY,
    content_sha256 TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS compliance_chunks (
    chunk_id TEXT PRIMARY KEY,
    document_name TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    embedding_dim INTEGER NOT NULL DEFAULT 384,
    embedding vector(384),
    text_search TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_compliance_chunks_doc_page
    ON compliance_chunks (document_name, page_number);
CREATE INDEX IF NOT EXISTS idx_compliance_chunks_fts
    ON compliance_chunks USING gin (text_search);
CREATE INDEX IF NOT EXISTS idx_compliance_chunks_embedding_hnsw
    ON compliance_chunks USING hnsw (embedding vector_cosine_ops);

-- 5d. Selected Operational & Security Event Logs (30-day default retention, zero secrets/chat content)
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

-- 6. Strictly enforce read-only permissions for `routewise_readonly`
REVOKE ALL ON DATABASE routewise FROM routewise_readonly;
GRANT CONNECT ON DATABASE routewise TO routewise_readonly;
REVOKE ALL ON SCHEMA public FROM routewise_readonly;
GRANT USAGE ON SCHEMA public TO routewise_readonly;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM routewise_readonly;
GRANT SELECT ON TABLE shipments TO routewise_readonly;
ALTER ROLE routewise_readonly SET default_transaction_read_only = on;
