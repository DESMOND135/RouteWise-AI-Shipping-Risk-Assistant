"""Document ingestion pipeline — strictly separated from Question Answering.

Ingestion flow:
    1. Load documents (text-based PDFs in `data/compliance_docs/`)
    2. Extract text page-by-page (preserving `document_name` and `page_number`)
       * Optional extension: PaddleOCR hook if `ENABLE_PADDLE_OCR=true` and a page
         appears to be scanned (empty extracted text).
       * Optional extension: Vision-Language Model (VLM) table/diagram extraction
         is intentionally NOT enabled in the default configuration.
    3. Chunk text with `RecursiveCharacterTextSplitter`
    4. Embed chunks locally
    5. Index into Weaviate or LocalHybridVectorStore
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from routewise.config import Settings
from routewise.observability.logging_config import get_logger
from routewise.rag.embeddings import BaseEmbedder
from routewise.rag.vector_store import DocumentChunk, DocumentStore

if TYPE_CHECKING:
    from routewise.cache.semantic_cache import SemanticCache
    from routewise.storage.database import DatabaseManager

logger = get_logger("routewise.rag.ingestion")


@dataclass
class ExtractedPage:
    document_name: str
    page_number: int
    text: str
    extraction_method: str = "pypdf"


@dataclass
class IngestionSummary:
    documents_processed: int
    pages_extracted: int
    chunks_indexed: int
    backend: str
    ocr_pages: int = 0
    changed_documents: list[str] = field(default_factory=list)
    invalidated_cache_entries: int = 0


def compute_compliance_corpus_digests(docs_dir: Path) -> dict[str, str]:
    """Compute SHA-256 digests for all compliance PDFs in `docs_dir`."""
    if not docs_dir.exists():
        return {}
    digests: dict[str, str] = {}
    for pdf_path in sorted(docs_dir.glob("*.pdf")):
        if pdf_path.is_file():
            digests[pdf_path.name] = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    return digests


def sync_compliance_document_versions(
    docs_dir: Path,
    db: DatabaseManager,
    semantic_cache: SemanticCache | None = None,
) -> tuple[list[str], int]:
    """Compare PDF SHA-256 digests against `compliance_document_versions` and invalidate stale cache rows.

    Returns `(changed_document_names, invalidated_cache_count)`.
    On an initially empty `compliance_document_versions` table, baseline digests are recorded
    without triggering redundant cache invalidation.
    """
    current = compute_compliance_corpus_digests(docs_dir)
    now_iso = datetime.now(timezone.utc).isoformat()
    now_dt = datetime.now(timezone.utc)

    with db.write_connection() as conn:
        rows = db.execute_fetchall(
            conn,
            "SELECT document_name, content_sha256 FROM compliance_document_versions",
        )
        stored = {str(r["document_name"]): str(r["content_sha256"]) for r in rows}

        had_baseline = len(stored) > 0
        modified = [d for d, sha in current.items() if d in stored and stored[d] != sha]
        removed = [d for d in stored if d not in current]
        added = [d for d in current if d not in stored] if had_baseline else []
        changed = sorted(set(modified) | set(removed) | set(added))

        for doc_name in removed:
            db.execute_write(
                conn,
                "DELETE FROM compliance_document_versions WHERE document_name = %s",
                (doc_name,),
            )

        for doc_name, sha in current.items():
            if stored.get(doc_name) == sha:
                continue
            if db.backend == "postgresql":
                db.execute_write(
                    conn,
                    """
                    INSERT INTO compliance_document_versions (document_name, content_sha256, updated_at)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (document_name) DO UPDATE SET
                        content_sha256 = EXCLUDED.content_sha256,
                        updated_at = EXCLUDED.updated_at
                    """,
                    (doc_name, sha, now_dt),
                )
            else:
                db.execute_write(
                    conn,
                    """
                    INSERT INTO compliance_document_versions (document_name, content_sha256, updated_at)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (document_name) DO UPDATE SET
                        content_sha256 = excluded.content_sha256,
                        updated_at = excluded.updated_at
                    """,
                    (doc_name, sha, now_iso),
                )
        conn.commit()

    invalidated = 0
    if changed and semantic_cache is not None:
        invalidated = semantic_cache.invalidate_by_documents(changed)
        logger.info(
            "Detected compliance document changes (%s); invalidated %d cached answers.",
            changed,
            invalidated,
            extra={"event": "compliance_docs_changed", "invalidated": invalidated},
        )
    return changed, invalidated


def _try_paddle_ocr_page(pdf_path: Path, page_number: int) -> str:
    """Optional PaddleOCR fallback for scanned PDF pages (only when ENABLE_PADDLE_OCR=true)."""
    try:
        import numpy as np
        from paddleocr import PaddleOCR
        from pdf2image import convert_from_path

        images = convert_from_path(str(pdf_path), first_page=page_number, last_page=page_number)
        if not images:
            return ""
        ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        result = ocr.ocr(np.array(images[0]), cls=True)
        lines: list[str] = []
        for block in result or []:
            for entry in block or []:
                if entry and len(entry) >= 2:
                    lines.append(str(entry[1][0]))
        return "\n".join(lines).strip()
    except ImportError:
        logger.warning(
            "ENABLE_PADDLE_OCR is true, but optional OCR packages (paddleocr, pdf2image) "
            "are not installed. Skipping OCR for %s p.%d.",
            pdf_path.name,
            page_number,
        )
        return ""
    except Exception as exc:
        logger.warning("PaddleOCR failed on %s p.%d: %s", pdf_path.name, page_number, exc)
        return ""


def extract_pdf_pages(pdf_path: Path, enable_paddle_ocr: bool = False) -> list[ExtractedPage]:
    """Extract text from every page of a PDF, preserving exact document name and 1-based page number."""
    reader = PdfReader(str(pdf_path))
    pages: list[ExtractedPage] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        method = "pypdf"
        if not text and enable_paddle_ocr:
            text = _try_paddle_ocr_page(pdf_path, idx)
            if text:
                method = "paddleocr"
        if text:
            pages.append(
                ExtractedPage(
                    document_name=pdf_path.name,
                    page_number=idx,
                    text=text,
                    extraction_method=method,
                )
            )
    return pages


def ingest_compliance_documents(
    docs_dir: Path,
    embedder: BaseEmbedder,
    store: DocumentStore,
    settings: Settings,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    db: DatabaseManager | None = None,
    semantic_cache: SemanticCache | None = None,
) -> IngestionSummary:
    """Run the full offline ingestion pipeline over all PDFs in `docs_dir`."""
    pdf_files = sorted(docs_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found in %s", docs_dir)
        changed_docs: list[str] = []
        inv_count = 0
        if db is not None:
            changed_docs, inv_count = sync_compliance_document_versions(
                docs_dir, db, semantic_cache
            )
        return IngestionSummary(
            0,
            0,
            0,
            store.backend_name,
            changed_documents=changed_docs,
            invalidated_cache_entries=inv_count,
        )

    if settings.enable_vlm_extraction:
        logger.info(
            "ENABLE_VLM_EXTRACTION=true noted, but VLM extraction is an optional extension "
            "not bundled in the default configuration; using text extraction."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_pages: list[ExtractedPage] = []
    ocr_pages = 0
    processed_docs = 0
    for pdf_path in pdf_files:
        try:
            pages = extract_pdf_pages(pdf_path, enable_paddle_ocr=settings.enable_paddle_ocr)
        except Exception as exc:
            logger.error(
                "Failed to extract PDF %s (%s); skipping file.",
                pdf_path.name,
                type(exc).__name__,
                extra={"event": "pdf_ingestion_failed", "error_type": type(exc).__name__},
            )
            continue
        processed_docs += 1
        ocr_pages += sum(1 for p in pages if p.extraction_method == "paddleocr")
        all_pages.extend(pages)

    if not all_pages:
        logger.warning("No readable text extracted from PDFs in %s", docs_dir)
        return IngestionSummary(0, 0, 0, store.backend_name)

    raw_chunks: list[tuple[str, int, int, str, str]] = []
    for page in all_pages:
        splits = splitter.split_text(page.text)
        for c_idx, chunk_text in enumerate(splits):
            raw_chunks.append(
                (page.document_name, page.page_number, c_idx, chunk_text, page.extraction_method)
            )

    vectors = embedder.embed_texts([c[3] for c in raw_chunks])
    chunks: list[DocumentChunk] = []
    for (doc_name, page_num, c_idx, text, method), vec in zip(raw_chunks, vectors):
        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc_name}::p{page_num}::c{c_idx}",
                document_name=doc_name,
                page_number=page_num,
                chunk_index=c_idx,
                text=text,
                vector=vec,
                metadata={"extraction_method": method},
            )
        )

    indexed = store.clear_and_upsert(chunks)
    changed_docs = []
    invalidated_entries = 0
    if db is not None:
        changed_docs, invalidated_entries = sync_compliance_document_versions(
            docs_dir, db, semantic_cache
        )
    logger.info(
        "Ingestion complete: docs=%d pages=%d chunks=%d backend=%s changed_docs=%d invalidated_cache=%d",
        processed_docs,
        len(all_pages),
        indexed,
        store.backend_name,
        len(changed_docs),
        invalidated_entries,
    )
    return IngestionSummary(
        documents_processed=processed_docs,
        pages_extracted=len(all_pages),
        chunks_indexed=indexed,
        backend=store.backend_name,
        ocr_pages=ocr_pages,
        changed_documents=changed_docs,
        invalidated_cache_entries=invalidated_entries,
    )
