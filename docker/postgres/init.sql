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

-- 5b. Local-development users (salted PBKDF2-SHA256 hashes) & server-side sessions
CREATE TABLE IF NOT EXISTS local_users (
    username TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    password_salt TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS local_sessions (
    session_token_hash TEXT PRIMARY KEY,
    username TEXT NOT NULL REFERENCES local_users(username) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL,
    revoked BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_local_sessions_user ON local_sessions (username, revoked);

-- 6. Strictly enforce read-only permissions for `routewise_readonly`
REVOKE ALL ON DATABASE routewise FROM routewise_readonly;
GRANT CONNECT ON DATABASE routewise TO routewise_readonly;
REVOKE ALL ON SCHEMA public FROM routewise_readonly;
GRANT USAGE ON SCHEMA public TO routewise_readonly;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM routewise_readonly;
GRANT SELECT ON TABLE shipments TO routewise_readonly;
ALTER ROLE routewise_readonly SET default_transaction_read_only = on;
