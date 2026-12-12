"""Human-in-the-Loop (HITL) risk evaluator and local review queue placeholder.

Prototype scope note:
- This module demonstrates WHERE and WHY an uncertain or high-risk shipping risk
  recommendation should be escalated to a human compliance/operations reviewer.
- It stores review items locally in PostgreSQL/SQLite (`hitl_review_queue`) and
  exposes approve/reject endpoints for demonstration.
- It is NOT a full production approval workflow (no RBAC, SLA timers, Slack/email
  paging, or dual-control audit signing).
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from routewise.config import Settings
from routewise.schemas import HitlReviewItem, HitlReviewSummary
from routewise.storage.database import DatabaseManager


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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
    """Evaluates escalation rules and persists flagged items to a local review table."""

    def __init__(self, db: DatabaseManager, settings: Settings) -> None:
        self.db = db
        self.settings = settings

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
                    f"High-value cargo ({shp['shipment_id']}: USD {val:,.0f} >= "
                    f"USD {self.settings.hitl_high_value_usd:,.0f})"
                )
            c_status = str(shp.get("customs_status", "")).upper()
            if "HOLD" in c_status or "DUAL_USE" in c_status:
                reasons.append(
                    f"Active customs/regulatory hold on {shp['shipment_id']} ({c_status})"
                )
            if shp.get("is_hazmat"):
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

        # Deduplicate while preserving order
        return list(dict.fromkeys(reasons))

    def enqueue_if_needed(
        self,
        conversation_id: str,
        tenant_id: str,
        user_id: str,
        question: str,
        draft_answer: str,
        reasons: list[str],
    ) -> HitlReviewSummary:
        if not reasons:
            return HitlReviewSummary(requires_review=False, status="NOT_REQUIRED")

        review_id = f"rev-{uuid.uuid4().hex[:10]}"
        now = _now_iso()
        with self.db.write_connection() as conn:
            self.db.execute_write(
                conn,
                """
                INSERT INTO hitl_review_queue (
                    review_id, conversation_id, tenant_id, user_id, question,
                    draft_answer, risk_reasons_json, status, reviewer_note, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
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
                    now,
                    now,
                ),
            )
            conn.commit()

        return HitlReviewSummary(
            requires_review=True,
            review_id=review_id,
            reasons=reasons,
            status="PENDING_REVIEW",
        )

    def list_reviews(self, tenant_id: str, limit: int = 25) -> list[HitlReviewItem]:
        with self.db.write_connection() as conn:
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
        return [
            HitlReviewItem(
                review_id=r["review_id"],
                conversation_id=r["conversation_id"],
                tenant_id=r["tenant_id"],
                user_id=r["user_id"],
                question=r["question"],
                draft_answer=r["draft_answer"],
                risk_reasons=_parse_list(r["risk_reasons_json"]),
                status=r["status"],
                reviewer_note=r.get("reviewer_note") or "",
                created_at=str(r["created_at"]),
                updated_at=str(r["updated_at"]),
            )
            for r in rows
        ]

    def record_decision(
        self, tenant_id: str, review_id: str, decision: str, reviewer_note: str
    ) -> HitlReviewItem | None:
        now = _now_iso()
        with self.db.write_connection() as conn:
            updated = self.db.execute_write(
                conn,
                """
                UPDATE hitl_review_queue
                SET status = %s, reviewer_note = %s, updated_at = %s
                WHERE review_id = %s AND tenant_id = %s
                """,
                (decision, reviewer_note, now, review_id, tenant_id),
            )
            conn.commit()
            if updated == 0:
                return None
            row = self.db.execute_fetchone(
                conn,
                "SELECT * FROM hitl_review_queue WHERE review_id = %s AND tenant_id = %s",
                (review_id, tenant_id),
            )
        if not row:
            return None
        return HitlReviewItem(
            review_id=row["review_id"],
            conversation_id=row["conversation_id"],
            tenant_id=row["tenant_id"],
            user_id=row["user_id"],
            question=row["question"],
            draft_answer=row["draft_answer"],
            risk_reasons=_parse_list(row["risk_reasons_json"]),
            status=row["status"],
            reviewer_note=row.get("reviewer_note") or "",
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )
