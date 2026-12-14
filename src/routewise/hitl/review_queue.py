"""Human-in-the-Loop (HITL) risk evaluator, token-protected review queue, and email alerts.

Security design:
- Each review item receives a unique `review_id` AND a cryptographically random
  one-time `approval_token` (`secrets.token_urlsafe(24)`).
- Only the SHA-256 hash (`approval_token_hash`) is stored in PostgreSQL/SQLite;
  the raw token is sent exclusively via the reviewer notification email (or local
  simulated outbox when `EMAIL_PROVIDER=simulated`).
- Approving or rejecting a review requires presenting the matching token (verified
  with `hmac.compare_digest`), so guessing a `review_id` alone fails with HTTP 403.
- Decided reviews cannot be overwritten (`HTTP 409 Conflict`).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from routewise.config import Settings
from routewise.hitl.notifier import ReviewEmailNotifier
from routewise.observability.metrics import record_hitl_event
from routewise.schemas import HitlReviewItem, HitlReviewStatusPublic, HitlReviewSummary
from routewise.storage.database import DatabaseManager

if TYPE_CHECKING:
    from routewise.observability.event_logger import ApplicationEventLogger


class ReviewAuthorizationError(PermissionError):
    """Raised when an approval/rejection attempt supplies an invalid or missing token."""


class ReviewAlreadyDecidedError(ValueError):
    """Raised when attempting to decide a review item that is no longer PENDING_REVIEW."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _parse_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return [str(x) for x in parsed] if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


class HitlReviewQueue:
    """Evaluates escalation rules, sends reviewer alerts, and enforces token-protected decisions."""

    def __init__(
        self,
        db: DatabaseManager,
        settings: Settings,
        event_logger: ApplicationEventLogger | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.event_logger = event_logger
        self.notifier = ReviewEmailNotifier(settings)

    def assess_risk_reasons(
        self,
        shipments: list[dict[str, Any]],
        weather_results: list[dict[str, Any]],
        rag_result: dict[str, Any] | None,
        tool_errors: list[str],
    ) -> list[str]:
        reasons: list[str] = []

        for shp in shipments:
            val = float(shp.get("cargo_value_usd", 0.0))
            if val >= self.settings.hitl_high_value_usd:
                reasons.append(
                    f"High-value dairy cargo ({shp['shipment_id']}: USD {val:,.0f} >= "
                    f"USD {self.settings.hitl_high_value_usd:,.0f})"
                )
            c_status = str(shp.get("customs_status", "")).upper()
            if "HOLD" in c_status or "DUAL_USE" in c_status:
                reasons.append(
                    f"Active customs/veterinary hold on {shp['shipment_id']} ({c_status})"
                )
            cc_status = str(shp.get("cold_chain_status", "NOMINAL")).upper()
            if cc_status != "NOMINAL":
                reasons.append(
                    f"Active dairy cold-chain alert on {shp['shipment_id']} "
                    f"({cc_status}, current={shp.get('current_temp_c')}C vs req={shp.get('required_temp_c')})"
                )
                high_wx = any(
                    str(w.get("risk_level", "")).upper() == "HIGH" for w in weather_results
                )
                if high_wx:
                    reasons.append(
                        f"Combined Cold-Chain Alert ({cc_status}) + Severe Marine Weather risk for {shp['shipment_id']}"
                    )
            elif shp.get("is_hazmat"):
                high_wx = any(
                    str(w.get("risk_level", "")).upper() == "HIGH" for w in weather_results
                )
                if high_wx:
                    reasons.append(
                        f"Combined Hazmat ({shp.get('hazmat_class')}) + Severe Weather risk for {shp['shipment_id']}"
                    )

        if rag_result is not None:
            if not rag_result.get("has_sufficient_evidence", False):
                reasons.append(
                    "Compliance RAG returned insufficient evidence — human compliance verification required"
                )
            elif float(rag_result.get("top_score", 0.0)) < self.settings.hitl_min_rag_confidence:
                reasons.append(
                    f"Low compliance retrieval confidence (top_score={rag_result.get('top_score'):.2f})"
                )

        if tool_errors:
            reasons.append(f"One or more tools failed/timed out: {', '.join(tool_errors)}")

        return list(dict.fromkeys(reasons))

    def enqueue_if_needed(
        self,
        conversation_id: str,
        tenant_id: str,
        user_id: str,
        question: str,
        draft_answer: str,
        reasons: list[str],
        request_id: str | None = None,
    ) -> HitlReviewSummary:
        if not reasons:
            return HitlReviewSummary(requires_review=False, status="NOT_REQUIRED")

        review_id = f"rev-{uuid.uuid4().hex[:10]}"
        raw_token = secrets.token_urlsafe(24)
        token_hash = _hash_token(raw_token)
        now = _now_iso()

        # Notify reviewer (simulated local outbox or real SMTP; failures never crash chat)
        delivery = self.notifier.notify_reviewer(
            review_id=review_id,
            tenant_id=tenant_id,
            reasons=reasons,
            approval_token=raw_token,
        )

        with self.db.write_connection() as conn:
            self.db.execute_write(
                conn,
                """
                INSERT INTO hitl_review_queue (
                    review_id, conversation_id, tenant_id, user_id, question,
                    draft_answer, risk_reasons_json, status, reviewer_note,
                    approval_token_hash, email_status, email_error, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    review_id,
                    conversation_id,
                    tenant_id,
                    user_id,
                    question,
                    draft_answer,
                    json.dumps(reasons),
                    "PENDING_REVIEW",
                    "",
                    token_hash,
                    delivery.status,
                    delivery.error,
                    now,
                    now,
                ),
            )
            conn.commit()
        record_hitl_event("created")
        if self.event_logger is not None:
            sev = "WARNING" if delivery.status == "FAILED" else "INFO"
            self.event_logger.record(
                event_category="hitl",
                event_type="hitl_review_created",
                severity=sev,
                request_id=request_id,
                tenant_id=tenant_id,
                user_id=user_id,
                message=(
                    f"Created pending human review {review_id} "
                    f"(reasons={len(reasons)}, email_status={delivery.status})."
                ),
                details={
                    "review_id": review_id,
                    "conversation_id": conversation_id,
                    "reason_count": len(reasons),
                    "email_status": delivery.status,
                },
                emit_to_stdout=True,
            )

        return HitlReviewSummary(
            requires_review=True,
            review_id=review_id,
            reasons=reasons,
            status="PENDING_REVIEW",
            email_status=delivery.status,
            email_error=delivery.error,
        )

    @staticmethod
    def _row_to_item(r: dict[str, Any]) -> HitlReviewItem:
        return HitlReviewItem(
            review_id=r["review_id"],
            conversation_id=r["conversation_id"],
            tenant_id=r["tenant_id"],
            user_id=r["user_id"],
            question=r["question"],
            draft_answer=r["draft_answer"],
            risk_reasons=_parse_list(r["risk_reasons_json"]),
            status=r["status"],
            reviewer_note=r.get("reviewer_note") or "",
            email_status=r.get("email_status") or "NOT_SENT",
            email_error=r.get("email_error") or "",
            decided_by=r.get("decided_by") or "",
            decided_at=str(r.get("decided_at") or ""),
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
        )

    def list_reviews(self, tenant_id: str | None = None, limit: int = 25) -> list[HitlReviewItem]:
        with self.db.write_connection() as conn:
            if tenant_id:
                rows = self.db.execute_fetchall(
                    conn,
                    """
                    SELECT * FROM hitl_review_queue
                    WHERE tenant_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (tenant_id, limit),
                )
            else:
                rows = self.db.execute_fetchall(
                    conn,
                    """
                    SELECT * FROM hitl_review_queue
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
        return [self._row_to_item(r) for r in rows]

    def get_public_status(
        self,
        tenant_id: str,
        review_id: str,
        requesting_user_id: str | None = None,
        allow_any_user: bool = False,
    ) -> HitlReviewStatusPublic | None:
        """Return chat-safe live review status (only reveals approved_answer when APPROVED).

        When `allow_any_user=False` and `requesting_user_id` is supplied, enforces that
        only the user who owns the review can view its status or approved answer.
        """
        with self.db.write_connection() as conn:
            row = self.db.execute_fetchone(
                conn,
                "SELECT * FROM hitl_review_queue WHERE review_id = %s AND tenant_id = %s",
                (review_id, tenant_id),
            )
        if not row:
            return None
        if not allow_any_user and requesting_user_id and row.get("user_id") != requesting_user_id:
            return None
        status = row["status"]
        return HitlReviewStatusPublic(
            review_id=row["review_id"],
            status=status,
            risk_reasons=_parse_list(row["risk_reasons_json"]),
            reviewer_note=row.get("reviewer_note") or "",
            email_status=row.get("email_status") or "NOT_SENT",
            email_error=row.get("email_error") or "",
            decided_by=row.get("decided_by") or "",
            decided_at=str(row.get("decided_at") or ""),
            approved_answer=row["draft_answer"] if status == "APPROVED" else None,
            updated_at=str(row["updated_at"]),
        )

    def get_review_with_token(
        self, tenant_id: str, review_id: str, approval_token: str
    ) -> HitlReviewItem | None:
        """Fetch full review item ONLY when the caller presents the matching cryptographic token."""
        with self.db.write_connection() as conn:
            row = self.db.execute_fetchone(
                conn,
                "SELECT * FROM hitl_review_queue WHERE review_id = %s AND tenant_id = %s",
                (review_id, tenant_id),
            )
        if not row:
            return None
        stored_hash = row.get("approval_token_hash") or ""
        provided_hash = _hash_token((approval_token or "").strip())
        if not stored_hash or not hmac.compare_digest(provided_hash, stored_hash):
            if self.event_logger is not None:
                self.event_logger.record(
                    event_category="hitl",
                    event_type="hitl_unauthorized_token",
                    severity="WARNING",
                    tenant_id=tenant_id,
                    message=f"Rejected invalid approval token while inspecting review {review_id}.",
                    details={"review_id": review_id, "action": "inspect"},
                    emit_to_stdout=True,
                )
            raise ReviewAuthorizationError("Invalid or missing reviewer approval token.")
        return self._row_to_item(row)

    def record_decision(
        self,
        tenant_id: str,
        review_id: str,
        decision: str,
        approval_token: str = "",
        reviewer_note: str = "",
        decided_by: str = "",
        require_token: bool = True,
    ) -> HitlReviewItem | None:
        """Approve or reject a PENDING_REVIEW item.

        When `require_token=True` (email-link flow), verifies the per-review cryptographic
        approval token in constant time. When `require_token=False` (authenticated Admin
        Review Portal flow), authorization is enforced by the verified admin/reviewer JWT.
        """
        now = _now_iso()
        with self.db.write_connection() as conn:
            row = self.db.execute_fetchone(
                conn,
                "SELECT * FROM hitl_review_queue WHERE review_id = %s AND tenant_id = %s",
                (review_id, tenant_id),
            )
            if not row:
                return None

            if require_token:
                stored_hash = row.get("approval_token_hash") or ""
                provided_hash = _hash_token((approval_token or "").strip())
                if not stored_hash or not hmac.compare_digest(provided_hash, stored_hash):
                    if self.event_logger is not None:
                        self.event_logger.record(
                            event_category="hitl",
                            event_type="hitl_unauthorized_token",
                            severity="WARNING",
                            tenant_id=tenant_id,
                            user_id=decided_by or None,
                            message=f"Rejected invalid approval token on decision for review {review_id}.",
                            details={"review_id": review_id, "action": "decision"},
                            emit_to_stdout=True,
                        )
                    raise ReviewAuthorizationError("Invalid or missing reviewer approval token.")

            if row["status"] != "PENDING_REVIEW":
                raise ReviewAlreadyDecidedError(
                    f"Review {review_id} has already been finalized ({row['status']})."
                )

            self.db.execute_write(
                conn,
                """
                UPDATE hitl_review_queue
                SET status = %s, reviewer_note = %s, decided_by = %s, decided_at = %s, updated_at = %s
                WHERE review_id = %s AND tenant_id = %s
                """,
                (decision, reviewer_note, decided_by, now, now, review_id, tenant_id),
            )
            conn.commit()
            record_hitl_event("approved" if decision == "APPROVED" else "rejected")
            if self.event_logger is not None:
                self.event_logger.record(
                    event_category="hitl",
                    event_type="hitl_review_decided",
                    severity="INFO",
                    tenant_id=tenant_id,
                    user_id=decided_by or None,
                    message=f"Review {review_id} marked {decision} by '{decided_by or 'reviewer'}'.",
                    details={
                        "review_id": review_id,
                        "decision": decision,
                        "requesting_user_id": row.get("user_id"),
                    },
                    emit_to_stdout=True,
                )
            updated_row = self.db.execute_fetchone(
                conn,
                "SELECT * FROM hitl_review_queue WHERE review_id = %s AND tenant_id = %s",
                (review_id, tenant_id),
            )
        return self._row_to_item(updated_row) if updated_row else None
