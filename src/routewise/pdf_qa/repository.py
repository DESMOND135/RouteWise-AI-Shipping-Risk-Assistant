"""PostgreSQL/SQLite repository for uploaded question PDFs and Q&A run history.

Security & Isolation:
- Duplicate detection by `sha256_hash` is ALWAYS scoped to `(tenant_id, user_id)` so one
  user's uploaded question document is never reused or disclosed to another user.
- Retrieving a PDF Q&A run or downloading its generated PDF report enforces ownership
  (`tenant_id == caller_tenant_id and user_id == caller_user_id`), raising
  `PdfQaAccessError` (HTTP 403) on cross-user attempts.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from routewise.schemas import PdfQaItem, PdfQaRunResponse, PdfQaRunSummary
from routewise.storage.database import DatabaseManager


class PdfQaAccessError(PermissionError):
    """Raised when a user tries to access another user's PDF Q&A run or report."""


@dataclass
class StoredQuestionDocument:
    doc_id: str
    tenant_id: str
    user_id: str
    filename: str
    sha256_hash: str
    file_size_bytes: int
    page_count: int
    extraction_method: str
    extracted_questions: list[str]
    warnings: list[str]
    created_at: str
    last_used_at: str


def _parse_json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


class PdfQaRepository:
    """Persists uploaded question document hashes/metadata and Q&A run results."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def find_document_by_hash(
        self,
        tenant_id: str,
        user_id: str,
        sha256_hash: str,
    ) -> StoredQuestionDocument | None:
        """Look up a previously uploaded PDF strictly for `(tenant_id, user_id)`."""
        with self.db.write_connection() as conn:
            row = self.db.execute_fetchone(
                conn,
                """
                SELECT doc_id, tenant_id, user_id, filename, sha256_hash,
                       file_size_bytes, page_count, extraction_method,
                       extracted_questions_json, warnings_json, created_at, last_used_at
                FROM uploaded_question_documents
                WHERE tenant_id = %s AND user_id = %s AND sha256_hash = %s
                """,
                (tenant_id, user_id, sha256_hash),
            )
            if not row:
                return None

            now_val: Any = (
                datetime.now(timezone.utc)
                if self.db.backend == "postgresql"
                else datetime.now(timezone.utc).isoformat()
            )
            self.db.execute_write(
                conn,
                """
                UPDATE uploaded_question_documents
                SET last_used_at = %s
                WHERE doc_id = %s
                """,
                (now_val, row["doc_id"]),
            )
            conn.commit()

        return StoredQuestionDocument(
            doc_id=str(row["doc_id"]),
            tenant_id=str(row["tenant_id"]),
            user_id=str(row["user_id"]),
            filename=str(row["filename"]),
            sha256_hash=str(row["sha256_hash"]),
            file_size_bytes=int(row["file_size_bytes"]),
            page_count=int(row["page_count"]),
            extraction_method=str(row["extraction_method"]),
            extracted_questions=[str(q) for q in _parse_json_list(row["extracted_questions_json"])],
            warnings=[str(w) for w in _parse_json_list(row["warnings_json"])],
            created_at=str(row["created_at"]),
            last_used_at=str(now_val),
        )

    def save_document(
        self,
        tenant_id: str,
        user_id: str,
        filename: str,
        sha256_hash: str,
        file_size_bytes: int,
        page_count: int,
        extraction_method: str,
        extracted_questions: list[str],
        warnings: list[str],
    ) -> StoredQuestionDocument:
        """Store a newly extracted PDF's SHA-256 hash, metadata, and ordered questions."""
        doc_id = f"qdoc-{uuid.uuid4().hex[:12]}"
        now_dt = datetime.now(timezone.utc)
        now_val: Any = now_dt if self.db.backend == "postgresql" else now_dt.isoformat()
        questions_json = json.dumps(extracted_questions)
        warnings_json = json.dumps(warnings)

        with self.db.write_connection() as conn:
            if self.db.backend == "postgresql":
                self.db.execute_write(
                    conn,
                    """
                    INSERT INTO uploaded_question_documents (
                        doc_id, tenant_id, user_id, filename, sha256_hash,
                        file_size_bytes, page_count, extraction_method,
                        extracted_questions_json, warnings_json, created_at, last_used_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s)
                    ON CONFLICT (tenant_id, user_id, sha256_hash) DO UPDATE SET
                        filename = EXCLUDED.filename,
                        page_count = EXCLUDED.page_count,
                        extraction_method = EXCLUDED.extraction_method,
                        extracted_questions_json = EXCLUDED.extracted_questions_json,
                        warnings_json = EXCLUDED.warnings_json,
                        last_used_at = EXCLUDED.last_used_at
                    """,
                    (
                        doc_id,
                        tenant_id,
                        user_id,
                        filename,
                        sha256_hash,
                        int(file_size_bytes),
                        int(page_count),
                        extraction_method,
                        questions_json,
                        warnings_json,
                        now_val,
                        now_val,
                    ),
                )
            else:
                self.db.execute_write(
                    conn,
                    """
                    INSERT INTO uploaded_question_documents (
                        doc_id, tenant_id, user_id, filename, sha256_hash,
                        file_size_bytes, page_count, extraction_method,
                        extracted_questions_json, warnings_json, created_at, last_used_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (tenant_id, user_id, sha256_hash) DO UPDATE SET
                        filename = excluded.filename,
                        page_count = excluded.page_count,
                        extraction_method = excluded.extraction_method,
                        extracted_questions_json = excluded.extracted_questions_json,
                        warnings_json = excluded.warnings_json,
                        last_used_at = excluded.last_used_at
                    """,
                    (
                        doc_id,
                        tenant_id,
                        user_id,
                        filename,
                        sha256_hash,
                        int(file_size_bytes),
                        int(page_count),
                        extraction_method,
                        questions_json,
                        warnings_json,
                        now_val,
                        now_val,
                    ),
                )
            conn.commit()
            row = self.db.execute_fetchone(
                conn,
                """
                SELECT doc_id, created_at, last_used_at
                FROM uploaded_question_documents
                WHERE tenant_id = %s AND user_id = %s AND sha256_hash = %s
                """,
                (tenant_id, user_id, sha256_hash),
            )

        actual_doc_id = str(row["doc_id"]) if row else doc_id
        return StoredQuestionDocument(
            doc_id=actual_doc_id,
            tenant_id=tenant_id,
            user_id=user_id,
            filename=filename,
            sha256_hash=sha256_hash,
            file_size_bytes=int(file_size_bytes),
            page_count=int(page_count),
            extraction_method=extraction_method,
            extracted_questions=list(extracted_questions),
            warnings=list(warnings),
            created_at=str(row["created_at"]) if row else now_dt.isoformat(),
            last_used_at=str(row["last_used_at"]) if row else now_dt.isoformat(),
        )

    def save_run(
        self,
        run: PdfQaRunResponse,
        tenant_id: str,
        user_id: str,
    ) -> None:
        """Persist a completed PDF Q&A batch run for later viewing and PDF report download."""
        now_dt = datetime.now(timezone.utc)
        now_val: Any = now_dt if self.db.backend == "postgresql" else run.generated_at_utc
        items_json = json.dumps([item.model_dump(mode="json") for item in run.items])
        warnings_json = json.dumps(run.warnings)

        with self.db.write_connection() as conn:
            if self.db.backend == "postgresql":
                self.db.execute_write(
                    conn,
                    """
                    INSERT INTO pdf_qa_runs (
                        run_id, doc_id, tenant_id, user_id, filename, sha256_hash,
                        file_size_bytes, page_count, extraction_method, duplicate_reused,
                        warnings_json, items_json, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s)
                    """,
                    (
                        run.run_id,
                        run.doc_id,
                        tenant_id,
                        user_id,
                        run.filename,
                        run.sha256_hash,
                        run.file_size_bytes,
                        run.page_count,
                        run.extraction_method,
                        bool(run.duplicate_reused),
                        warnings_json,
                        items_json,
                        now_val,
                    ),
                )
            else:
                self.db.execute_write(
                    conn,
                    """
                    INSERT INTO pdf_qa_runs (
                        run_id, doc_id, tenant_id, user_id, filename, sha256_hash,
                        file_size_bytes, page_count, extraction_method, duplicate_reused,
                        warnings_json, items_json, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        run.run_id,
                        run.doc_id,
                        tenant_id,
                        user_id,
                        run.filename,
                        run.sha256_hash,
                        run.file_size_bytes,
                        run.page_count,
                        run.extraction_method,
                        1 if run.duplicate_reused else 0,
                        warnings_json,
                        items_json,
                        now_val,
                    ),
                )
            conn.commit()

    def get_run(
        self,
        run_id: str,
        tenant_id: str,
        user_id: str,
    ) -> PdfQaRunResponse | None:
        """Fetch a PDF Q&A run, enforcing strict `(tenant_id, user_id)` ownership."""
        with self.db.write_connection() as conn:
            row = self.db.execute_fetchone(
                conn,
                """
                SELECT run_id, doc_id, tenant_id, user_id, filename, sha256_hash,
                       file_size_bytes, page_count, extraction_method, duplicate_reused,
                       warnings_json, items_json, created_at
                FROM pdf_qa_runs
                WHERE run_id = %s
                """,
                (run_id,),
            )
        if not row:
            return None
        if str(row["tenant_id"]) != tenant_id or str(row["user_id"]) != user_id:
            raise PdfQaAccessError("Access denied: you do not own this PDF Q&A run.")

        raw_items = _parse_json_list(row["items_json"])
        items = [PdfQaItem(**it) for it in raw_items if isinstance(it, dict)]
        warnings = [str(w) for w in _parse_json_list(row["warnings_json"])]
        return PdfQaRunResponse(
            run_id=str(row["run_id"]),
            doc_id=str(row["doc_id"]),
            filename=str(row["filename"]),
            sha256_hash=str(row["sha256_hash"]),
            file_size_bytes=int(row["file_size_bytes"]),
            page_count=int(row["page_count"]),
            extraction_method=str(row["extraction_method"]),
            duplicate_reused=bool(row["duplicate_reused"]),
            total_questions=len(items),
            answered_count=sum(1 for i in items if i.status == "answered"),
            blocked_count=sum(1 for i in items if i.status == "blocked"),
            pending_review_count=sum(1 for i in items if i.status == "pending_review"),
            error_count=sum(1 for i in items if i.status == "error"),
            warnings=warnings,
            items=items,
            generated_at_utc=str(row["created_at"]),
            report_download_path=f"/api/v1/pdf-qa/runs/{row['run_id']}/report",
        )

    def list_runs(
        self,
        tenant_id: str,
        user_id: str,
        limit: int = 20,
    ) -> list[PdfQaRunSummary]:
        """List recent PDF Q&A runs owned strictly by `(tenant_id, user_id)`."""
        with self.db.write_connection() as conn:
            rows = self.db.execute_fetchall(
                conn,
                """
                SELECT run_id, doc_id, filename, sha256_hash, extraction_method,
                       duplicate_reused, items_json, created_at
                FROM pdf_qa_runs
                WHERE tenant_id = %s AND user_id = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (tenant_id, user_id, max(1, min(int(limit), 100))),
            )
        summaries: list[PdfQaRunSummary] = []
        for row in rows:
            raw_items = _parse_json_list(row["items_json"])
            answered = sum(
                1 for it in raw_items if isinstance(it, dict) and it.get("status") == "answered"
            )
            summaries.append(
                PdfQaRunSummary(
                    run_id=str(row["run_id"]),
                    doc_id=str(row["doc_id"]),
                    filename=str(row["filename"]),
                    sha256_hash=str(row["sha256_hash"]),
                    extraction_method=str(row["extraction_method"]),
                    duplicate_reused=bool(row["duplicate_reused"]),
                    total_questions=len(raw_items),
                    answered_count=answered,
                    generated_at_utc=str(row["created_at"]),
                    report_download_path=f"/api/v1/pdf-qa/runs/{row['run_id']}/report",
                )
            )
        return summaries
