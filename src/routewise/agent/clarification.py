"""Asynchronous clarification detection, PostgreSQL/SQLite persistence, and resume planning.

Design:
- When a user request is ambiguous (e.g., asks about "my shipment risk" or "port weather"
  without specifying a shipment ID or port), independent tasks (such as retrieving
  general cold-chain compliance policies and listing the user's available shipments)
  execute immediately.
- The pending workflow state is persisted to `pending_clarifications` in PostgreSQL/SQLite
  and the HTTP/SSE turn finishes immediately—releasing FastAPI's concurrency semaphore
  while waiting for the user's response.
- When the user submits their selections/checkboxes/text (or clicks Skip), the resume
  endpoint acquires a fresh concurrency slot, reloads the saved independent results,
  and executes only the dependent tasks.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from routewise.schemas import ClarificationField, ClarificationOption, ClarificationPrompt
from routewise.storage.database import DatabaseManager

_SHIPMENT_ID_RE = re.compile(r"\bSHP-\d{4}-\d{4}\b", re.IGNORECASE)
_AGGREGATE_SHIPMENT_RE = re.compile(
    r"\b(?:all|every|list|show\s+me\s+all|which\s+shipments|delayed\s+shipments|active\s+alerts|flagged)\b",
    re.IGNORECASE,
)
_AMBIGUOUS_SHIPMENT_RE = re.compile(
    r"\b(?:my|our|the|this|a)\s+(?:dairy\s+)?(?:shipment|cargo|container|reefer|order)\b"
    r"|\b(?:check|assess|review|inspect|evaluate|track)\s+(?:a\s+|the\s+|my\s+|our\s+)?(?:dairy\s+)?(?:shipment|cargo|container|reefer)\b"
    r"|\bshipment\s+(?:risk|status|check|assessment|update|delay)\b",
    re.IGNORECASE,
)
_WEATHER_ASK_RE = re.compile(
    r"\b(?:weather|storm|wind|forecast|swell|port\s+conditions?)\b",
    re.IGNORECASE,
)
_COMPLIANCE_HINT_RE = re.compile(
    r"\b(?:compliance|sop|policy|temperature|cold[- ]?chain|customs|hold|excursion|risk|rule|health|veterinary)\b",
    re.IGNORECASE,
)
_ADVISORY_HINT_RE = re.compile(
    r"\b(?:advisory|advisories|news|congestion|disruption|strike|alert)\b",
    re.IGNORECASE,
)
_KNOWN_PORTS = [
    "Rotterdam",
    "New York",
    "Hamburg",
    "Singapore",
    "Antwerp",
    "Auckland",
    "Piraeus",
    "Cork",
    "Genoa",
    "Los Angeles",
    "Long Beach",
]
_DAIRY_PRODUCTS = ["milk", "cheese", "gouda", "mozzarella", "yoghurt", "yogurt", "butter"]


class ClarificationAccessError(PermissionError):
    """Raised when a user tries to view or resume another user's pending clarification."""


class ClarificationStateError(ValueError):
    """Raised when a clarification has already been resumed/skipped or has expired."""


@dataclass
class ClarificationNeed:
    reason: str  # "missing_shipment" | "missing_port"
    title: str
    message: str
    run_independent_compliance: bool = False
    wants_weather: bool = False
    wants_advisories: bool = False


@dataclass
class StoredClarification:
    clarification_id: str
    conversation_id: str
    tenant_id: str
    user_id: str
    original_question: str
    prompt_title: str
    prompt_message: str
    fields: list[ClarificationField] = field(default_factory=list)
    independent_summary: str = ""
    workflow_state: dict[str, Any] = field(default_factory=dict)
    status: str = "PENDING"
    user_response: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    expires_at: str = ""
    updated_at: str = ""

    def to_prompt(self) -> ClarificationPrompt:
        return ClarificationPrompt(
            clarification_id=self.clarification_id,
            conversation_id=self.conversation_id,
            title=self.prompt_title,
            message=self.prompt_message,
            independent_summary=self.independent_summary,
            allow_skip=True,
            skip_label="Skip",
            fields=self.fields,
            status=self.status,  # type: ignore[arg-type]
        )


_REFERENTIAL_FOLLOWUP_RE = re.compile(
    r"\b(?:that\s+shipment|this\s+shipment|the\s+same\s+shipment|its\s+(?:status|weather|risk|temperature|eta|customs)|for\s+it|about\s+it)\b",
    re.IGNORECASE,
)


def detect_clarification_need(
    question: str,
    prior_shipment_ids: list[str] | None = None,
) -> ClarificationNeed | None:
    """Detect whether a user's request is underspecified and benefits from async clarification.

    Returns `None` for already-specific questions (explicit shipment ID, named port,
    general product SOP policy questions without an ambiguous shipment ask, aggregate/list
    queries, or explicit referential follow-ups like "that shipment" / "its weather").
    """
    q = (question or "").strip()
    if not q or len(q) < 6:
        return None

    q_low = q.lower()
    has_shipment_id = bool(_SHIPMENT_ID_RE.search(q))
    has_port = any(p.lower() in q_low for p in _KNOWN_PORTS)
    is_aggregate = bool(_AGGREGATE_SHIPMENT_RE.search(q))
    is_referential_followup = bool(prior_shipment_ids) and bool(_REFERENTIAL_FOLLOWUP_RE.search(q))

    wants_compliance = bool(_COMPLIANCE_HINT_RE.search(q))
    wants_weather = bool(_WEATHER_ASK_RE.search(q))
    wants_advisories = bool(_ADVISORY_HINT_RE.search(q))

    # Case 1: Ambiguous shipment request without a specific SHP-ID, aggregate, or explicit follow-up
    if (
        _AMBIGUOUS_SHIPMENT_RE.search(q)
        and not has_shipment_id
        and not is_aggregate
        and not is_referential_followup
    ):
        return ClarificationNeed(
            reason="missing_shipment",
            title="Select shipment details",
            message="Which shipment would you like me to check?",
            run_independent_compliance=wants_compliance,
            wants_weather=wants_weather,
            wants_advisories=wants_advisories,
        )

    # Case 2: Port weather request without naming a port, shipment ID, or explicit follow-up
    if wants_weather and not has_port and not has_shipment_id and not is_referential_followup:
        return ClarificationNeed(
            reason="missing_port",
            title="Select destination port",
            message="Which port should I check for marine weather conditions?",
            run_independent_compliance=wants_compliance,
            wants_weather=True,
            wants_advisories=wants_advisories,
        )

    return None


def build_clarification_fields(
    need: ClarificationNeed,
    tenant_shipments: list[dict[str, Any]],
) -> list[ClarificationField]:
    """Build interactive fields (selectable options, checkboxes, text input) for the UI card."""
    fields: list[ClarificationField] = []

    if need.reason == "missing_shipment" and tenant_shipments:
        shp_options = [
            ClarificationOption(
                value=str(s["shipment_id"]),
                label=(
                    f"{s['shipment_id']} — {s.get('product_type') or s.get('cargo_description', 'Dairy cargo')} "
                    f"({s.get('destination_port', 'Port')})"
                ),
            )
            for s in tenant_shipments[:6]
        ]
        fields.append(
            ClarificationField(
                field_id="shipment_id",
                label="Shipment",
                field_type="single_select",
                required=False,
                options=shp_options,
                default=shp_options[0].value if shp_options else None,
            )
        )
    else:
        port_options = [
            ClarificationOption(value=p, label=p)
            for p in ["Rotterdam", "New York", "Hamburg", "Singapore", "Antwerp"]
        ]
        fields.append(
            ClarificationField(
                field_id="port_name",
                label="Port",
                field_type="single_select",
                required=False,
                options=port_options,
                default="Rotterdam",
            )
        )

    default_checks: list[str] = []
    if need.wants_weather:
        default_checks.append("weather")
    if need.wants_advisories:
        default_checks.append("advisories")
    if need.run_independent_compliance:
        default_checks.append("compliance")

    fields.append(
        ClarificationField(
            field_id="include_checks",
            label="Additional checks (optional)",
            field_type="multi_select",
            required=False,
            options=[
                ClarificationOption(value="weather", label="Port weather forecast"),
                ClarificationOption(value="advisories", label="Maritime port advisories"),
                ClarificationOption(value="compliance", label="Cold-chain compliance policies"),
            ],
            default=default_checks,
        )
    )

    fields.append(
        ClarificationField(
            field_id="additional_notes",
            label="Additional details (optional)",
            field_type="text",
            required=False,
            placeholder="e.g., port name, temperature concern, or customs question",
            default="",
        )
    )
    return fields


def _parse_json(value: Any, default: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return default
    return default


class ClarificationRepository:
    """Persists pending clarification workflow state in PostgreSQL or SQLite."""

    def __init__(self, db: DatabaseManager, ttl_hours: int = 24) -> None:
        self.db = db
        self.ttl_hours = max(1, int(ttl_hours))

    def create_pending(
        self,
        *,
        conversation_id: str,
        tenant_id: str,
        user_id: str,
        original_question: str,
        prompt_title: str,
        prompt_message: str,
        fields: list[ClarificationField],
        independent_summary: str,
        workflow_state: dict[str, Any],
    ) -> StoredClarification:
        cid = f"clar-{uuid.uuid4().hex[:12]}"
        now_dt = datetime.now(timezone.utc)
        exp_dt = now_dt + timedelta(hours=self.ttl_hours)
        now_val: Any = now_dt if self.db.backend == "postgresql" else now_dt.isoformat()
        exp_val: Any = exp_dt if self.db.backend == "postgresql" else exp_dt.isoformat()

        fields_json = json.dumps([f.model_dump(mode="json") for f in fields])
        state_json = json.dumps(workflow_state, default=str)

        with self.db.write_connection() as conn:
            if self.db.backend == "postgresql":
                self.db.execute_write(
                    conn,
                    """
                    INSERT INTO pending_clarifications (
                        clarification_id, conversation_id, tenant_id, user_id,
                        original_question, prompt_title, prompt_message,
                        fields_json, independent_summary, workflow_state_json,
                        status, user_response_json, created_at, expires_at, updated_at
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s,
                        %s::jsonb, %s, %s::jsonb,
                        'PENDING', '{}'::jsonb, %s, %s, %s
                    )
                    """,
                    (
                        cid,
                        conversation_id,
                        tenant_id,
                        user_id,
                        original_question,
                        prompt_title,
                        prompt_message,
                        fields_json,
                        independent_summary,
                        state_json,
                        now_val,
                        exp_val,
                        now_val,
                    ),
                )
            else:
                self.db.execute_write(
                    conn,
                    """
                    INSERT INTO pending_clarifications (
                        clarification_id, conversation_id, tenant_id, user_id,
                        original_question, prompt_title, prompt_message,
                        fields_json, independent_summary, workflow_state_json,
                        status, user_response_json, created_at, expires_at, updated_at
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s,
                        'PENDING', '{}', %s, %s, %s
                    )
                    """,
                    (
                        cid,
                        conversation_id,
                        tenant_id,
                        user_id,
                        original_question,
                        prompt_title,
                        prompt_message,
                        fields_json,
                        independent_summary,
                        state_json,
                        now_val,
                        exp_val,
                        now_val,
                    ),
                )
            conn.commit()

        return StoredClarification(
            clarification_id=cid,
            conversation_id=conversation_id,
            tenant_id=tenant_id,
            user_id=user_id,
            original_question=original_question,
            prompt_title=prompt_title,
            prompt_message=prompt_message,
            fields=fields,
            independent_summary=independent_summary,
            workflow_state=workflow_state,
            status="PENDING",
            user_response={},
            created_at=now_dt.isoformat(),
            expires_at=exp_dt.isoformat(),
            updated_at=now_dt.isoformat(),
        )

    def get(
        self,
        clarification_id: str,
        tenant_id: str,
        user_id: str,
    ) -> StoredClarification | None:
        with self.db.write_connection() as conn:
            row = self.db.execute_fetchone(
                conn,
                """
                SELECT clarification_id, conversation_id, tenant_id, user_id,
                       original_question, prompt_title, prompt_message,
                       fields_json, independent_summary, workflow_state_json,
                       status, user_response_json, created_at, expires_at, updated_at
                FROM pending_clarifications
                WHERE clarification_id = %s
                """,
                (clarification_id,),
            )
        if not row:
            return None
        if str(row["tenant_id"]) != tenant_id or str(row["user_id"]) != user_id:
            raise ClarificationAccessError(
                "Access denied: you do not own this clarification request."
            )

        raw_fields = _parse_json(row["fields_json"], [])
        fields = [ClarificationField(**f) for f in raw_fields if isinstance(f, dict)]
        return StoredClarification(
            clarification_id=str(row["clarification_id"]),
            conversation_id=str(row["conversation_id"]),
            tenant_id=str(row["tenant_id"]),
            user_id=str(row["user_id"]),
            original_question=str(row["original_question"]),
            prompt_title=str(row["prompt_title"]),
            prompt_message=str(row["prompt_message"]),
            fields=fields,
            independent_summary=str(row["independent_summary"] or ""),
            workflow_state=dict(_parse_json(row["workflow_state_json"], {})),
            status=str(row["status"]),
            user_response=dict(_parse_json(row["user_response_json"], {})),
            created_at=str(row["created_at"]),
            expires_at=str(row["expires_at"]),
            updated_at=str(row["updated_at"]),
        )

    def mark_resolved(
        self,
        clarification_id: str,
        status: str,
        user_response: dict[str, Any],
    ) -> None:
        now_dt = datetime.now(timezone.utc)
        now_val: Any = now_dt if self.db.backend == "postgresql" else now_dt.isoformat()
        resp_json = json.dumps(user_response, default=str)
        with self.db.write_connection() as conn:
            if self.db.backend == "postgresql":
                self.db.execute_write(
                    conn,
                    """
                    UPDATE pending_clarifications
                    SET status = %s, user_response_json = %s::jsonb, updated_at = %s
                    WHERE clarification_id = %s
                    """,
                    (status, resp_json, now_val, clarification_id),
                )
            else:
                self.db.execute_write(
                    conn,
                    """
                    UPDATE pending_clarifications
                    SET status = %s, user_response_json = %s, updated_at = %s
                    WHERE clarification_id = %s
                    """,
                    (status, resp_json, now_val, clarification_id),
                )
            conn.commit()
