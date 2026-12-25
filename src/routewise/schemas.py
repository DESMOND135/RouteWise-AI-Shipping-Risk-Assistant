"""Pydantic v2 request, response, and domain schemas for RouteWise AI."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    document_name: str
    page_number: int
    score: float
    excerpt: str


class ToolCallTrace(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: Literal["ok", "error", "timeout", "skipped"] = "ok"
    duration_ms: float = 0.0
    summary: str = ""
    is_mock: bool = False


class GuardrailReport(BaseModel):
    input_allowed: bool = True
    input_flags: list[str] = Field(default_factory=list)
    output_flags: list[str] = Field(default_factory=list)
    pii_redacted: bool = False


class HitlReviewSummary(BaseModel):
    requires_review: bool = False
    review_id: str | None = None
    reasons: list[str] = Field(default_factory=list)
    status: str = "NOT_REQUIRED"
    email_status: str = "NOT_SENT"
    email_error: str = ""
    reviewer_note: str = ""


class ClarificationOption(BaseModel):
    value: str
    label: str


class ClarificationField(BaseModel):
    field_id: str
    label: str
    field_type: Literal["single_select", "multi_select", "text"]
    required: bool = False
    options: list[ClarificationOption] = Field(default_factory=list)
    placeholder: str = ""
    default: Any = None


class ClarificationPrompt(BaseModel):
    clarification_id: str
    conversation_id: str
    title: str
    message: str
    independent_summary: str = ""
    allow_skip: bool = True
    skip_label: str = "Skip"
    fields: list[ClarificationField] = Field(default_factory=list)
    status: Literal["PENDING", "RESUMED", "SKIPPED", "EXPIRED"] = "PENDING"


class ClarificationResumeRequest(BaseModel):
    responses: dict[str, Any] = Field(default_factory=dict)
    skipped: bool = False
    bypass_cache: bool = False


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    conversation_id: str | None = Field(
        default=None,
        description="Optional existing conversation ID to resume a thread.",
    )
    user_id: str = Field(
        default="user1",
        min_length=1,
        max_length=64,
        description="Local user identifier (overridden server-side by verified session token).",
    )
    tenant_id: str = Field(
        default="tenant-acme",
        min_length=1,
        max_length=64,
        description="Tenant identifier scoping shipment data, history, and cache.",
    )
    bypass_cache: bool = Field(
        default=False,
        description="Set true to force fresh execution and skip semantic cache lookup.",
    )


class ChatResponse(BaseModel):
    request_id: str
    conversation_id: str
    answer: str
    mode: str = Field(
        description="Execution mode: 'demo' (mock/rule-routed) or LLM provider name."
    )
    cache_status: Literal["HIT", "MISS", "BYPASS_CONTEXTUAL", "BYPASS_REQUESTED", "DISABLED"]
    cache_similarity: float | None = None
    citations: list[Citation] = Field(default_factory=list)
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    referenced_shipment_ids: list[str] = Field(default_factory=list)
    guardrails: GuardrailReport = Field(default_factory=GuardrailReport)
    hitl: HitlReviewSummary = Field(default_factory=HitlReviewSummary)
    clarification: ClarificationPrompt | None = None
    latency_ms: float = 0.0
    notice: str = (
        "DATA NOTICE: Uses clearly labelled fictional maritime dairy shipment records, sample "
        "compliance documents, and mock external feeds where live providers are not configured. "
        "Not real-world regulatory, food-safety, or legal advice."
    )


class ConversationMessageOut(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str
    created_at: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConversationListItem(BaseModel):
    conversation_id: str
    title: str
    summary: str
    updated_at: str
    message_count: int = 0


class ConversationDetail(BaseModel):
    conversation_id: str
    tenant_id: str
    user_id: str
    title: str
    summary: str
    messages: list[ConversationMessageOut] = Field(default_factory=list)
    agent_state: dict[str, Any] | None = None


class ComponentHealth(BaseModel):
    status: Literal["ok", "degraded", "disabled"]
    backend: str
    details: str = ""


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    mode: str
    timestamp_utc: datetime
    components: dict[str, ComponentHealth]


class ShipmentInvalidateResponse(BaseModel):
    shipment_id: str
    tenant_id: str
    invalidated_cache_entries: int
    message: str


class HitlReviewItem(BaseModel):
    review_id: str
    conversation_id: str
    tenant_id: str
    user_id: str
    question: str
    draft_answer: str
    risk_reasons: list[str]
    status: Literal["PENDING_REVIEW", "APPROVED", "REJECTED"]
    reviewer_note: str = ""
    email_status: str = "NOT_SENT"
    email_error: str = ""
    decided_by: str = ""
    decided_at: str = ""
    created_at: str
    updated_at: str


class HitlReviewStatusPublic(BaseModel):
    """User-safe live status view for a review item in chat (hides unapproved/rejected drafts)."""

    review_id: str
    status: Literal["PENDING_REVIEW", "APPROVED", "REJECTED"]
    risk_reasons: list[str] = Field(default_factory=list)
    reviewer_note: str = ""
    email_status: str = "NOT_SENT"
    email_error: str = ""
    decided_by: str = ""
    decided_at: str = ""
    approved_answer: str | None = None
    updated_at: str


class HitlDecisionRequest(BaseModel):
    decision: Literal["APPROVED", "REJECTED"]
    approval_token: str = Field(
        ...,
        min_length=8,
        max_length=256,
        description="Per-review cryptographic approval token delivered to the reviewer.",
    )
    reviewer_note: str = Field(default="", max_length=1000)


class HitlAdminDecisionRequest(BaseModel):
    """Decision payload for an already-authenticated admin/reviewer inside the Admin Review Portal."""

    decision: Literal["APPROVED", "REJECTED"]
    reviewer_note: str = Field(default="", max_length=1000)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class AuthUserResponse(BaseModel):
    username: str
    display_name: str
    tenant_id: str
    role: str = "user"
    expires_at: str


class LoginResponse(BaseModel):
    session_token: str
    token_type: str = "bearer"
    user: AuthUserResponse
    notice: str = (
        "DEMO AUTHENTICATION: Signed HS256 JWT session for demo user isolation; "
        "not a full enterprise IAM/SSO deployment."
    )


class PdfQaItem(BaseModel):
    index: int
    question: str
    answer: str
    status: Literal["answered", "blocked", "pending_review", "error"] = "answered"
    citations: list[Citation] = Field(default_factory=list)
    cache_status: str = "MISS"
    cache_similarity: float | None = None
    data_freshness: str = ""
    tools_used: list[str] = Field(default_factory=list)
    guardrail_flags: list[str] = Field(default_factory=list)
    hitl_review_id: str | None = None
    latency_ms: float = 0.0
    error: str = ""


class PdfQaRunResponse(BaseModel):
    run_id: str
    doc_id: str
    filename: str
    sha256_hash: str
    file_size_bytes: int
    page_count: int
    extraction_method: str
    duplicate_reused: bool = False
    total_questions: int
    answered_count: int
    blocked_count: int = 0
    pending_review_count: int = 0
    error_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    items: list[PdfQaItem] = Field(default_factory=list)
    generated_at_utc: str
    report_download_path: str
    notice: str = (
        "DATA NOTICE: Uploaded question PDFs are NEVER automatically indexed as compliance "
        "knowledge. Answers use clearly labelled fictional dairy shipment records, sample "
        "compliance documents, and mock external feeds where live providers are not configured."
    )


class PdfQaRunSummary(BaseModel):
    run_id: str
    doc_id: str
    filename: str
    sha256_hash: str
    extraction_method: str
    duplicate_reused: bool = False
    total_questions: int
    answered_count: int
    generated_at_utc: str
    report_download_path: str


class PdfQaBatchResponse(BaseModel):
    total_files: int
    total_bytes: int
    total_questions: int
    total_answered: int
    generated_at_utc: str
    runs: list[PdfQaRunResponse] = Field(default_factory=list)
