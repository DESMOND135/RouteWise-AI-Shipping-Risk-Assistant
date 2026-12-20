"""CLI script to ingest fictional compliance PDFs into the configured vector store.

Pipeline:
    Load PDFs -> Extract text (preserving filename & page) -> Chunk -> Embed -> Index

Usage:
    python scripts/ingest_docs.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from routewise.cache.semantic_cache import SemanticCache
from routewise.config import get_settings
from routewise.observability.logging_config import configure_logging
from routewise.rag.embeddings import build_embedder
from routewise.rag.ingestion import ingest_compliance_documents
from routewise.rag.vector_store import build_document_store
from routewise.storage.database import DatabaseManager


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    if not list(settings.compliance_docs_dir.glob("*.pdf")):
        print("No sample PDFs found yet; generating fictional sample compliance PDFs first...")
        from scripts.generate_sample_docs import generate_all_sample_docs

        generate_all_sample_docs(settings.compliance_docs_dir)

    db = DatabaseManager(settings)
    db.init_schema()
    embedder = build_embedder(settings)
    semantic_cache = SemanticCache(embedder=embedder, settings=settings, db=db)
    store = build_document_store(settings, db=db)
    summary = ingest_compliance_documents(
        docs_dir=settings.compliance_docs_dir,
        embedder=embedder,
        store=store,
        settings=settings,
        db=db,
        semantic_cache=semantic_cache,
    )
    print(
        f"Ingestion finished: {summary.documents_processed} documents, "
        f"{summary.pages_extracted} pages, {summary.chunks_indexed} chunks indexed "
        f"in backend '{summary.backend}' "
        f"(changed_docs={summary.changed_documents}, invalidated_cache={summary.invalidated_cache_entries})."
    )


if __name__ == "__main__":
    main()
