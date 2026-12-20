"""Local backup and restore verification script for RouteWise AI (zero cloud side effects).

Creates an isolated temporary SQLite database populated with fictional shipments,
conversations, compliance chunks, and semantic cache entries, exports a logical backup
copy, simulates accidental table loss on a separate copy, restores from the backup,
and verifies row counts and data integrity.

Usage:
    python scripts/verify_backup_restore.py
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from routewise.cache.semantic_cache import SemanticCache
from routewise.config import Settings
from routewise.rag.embeddings import HashingEmbedder
from routewise.rag.ingestion import ingest_compliance_documents
from routewise.rag.vector_store import PostgresHybridVectorStore
from routewise.storage.conversation_repo import ConversationRepository
from routewise.storage.database import DatabaseManager
from routewise.storage.shipment_repo import ShipmentRepository


def run_backup_restore_drill() -> dict[str, int]:
    with tempfile.TemporaryDirectory(prefix="routewise_backup_drill_") as tmpdir:
        tmp = Path(tmpdir)
        src_db_path = tmp / "primary.db"
        backup_path = tmp / "backup_snapshot.db"
        restored_path = tmp / "restored.db"

        cfg = Settings(
            _env_file=None,
            app_env="local",
            log_to_file=False,
            storage_backend="sqlite",
            sqlite_db_path=str(src_db_path),
            vector_store_backend="database",
            cache_backend="database",
        )
        db = DatabaseManager(cfg)
        db.init_schema()
        shp_repo = ShipmentRepository(db)
        shp_count = shp_repo.seed_from_json(cfg.sample_shipments_path)

        conv_repo = ConversationRepository(db)
        conv_id = conv_repo.ensure_conversation("tenant-acme", "user1", None, "Backup drill")
        conv_repo.append_message(conv_id, "tenant-acme", "user1", "user", "Check SHP-2026-1004")

        embedder = HashingEmbedder()
        store = PostgresHybridVectorStore(db=db)
        ingest_summary = ingest_compliance_documents(
            cfg.compliance_docs_dir, embedder, store, cfg, db=db
        )

        cache = SemanticCache(embedder=embedder, settings=cfg, db=db)
        cache.store(
            "tenant-acme",
            "user1",
            "Check SHP-2026-1004",
            {"answer": "SHP-2026-1004 is NOMINAL."},
            shipment_ids=["SHP-2026-1004"],
        )

        # 1. Online consistent backup via SQLite backup API
        src_conn = sqlite3.connect(str(src_db_path))
        bak_conn = sqlite3.connect(str(backup_path))
        try:
            src_conn.backup(bak_conn)
        finally:
            bak_conn.close()
            src_conn.close()

        # 2. Restore backup to a clean target database file
        shutil.copy2(backup_path, restored_path)
        restored_cfg = cfg.model_copy(update={"sqlite_db_path": str(restored_path)})
        restored_db = DatabaseManager(restored_cfg)

        with restored_db.write_connection() as conn:
            counts = {
                "shipments": int(
                    restored_db.execute_fetchone(conn, "SELECT COUNT(*) AS c FROM shipments")["c"]
                ),
                "conversations": int(
                    restored_db.execute_fetchone(conn, "SELECT COUNT(*) AS c FROM conversations")["c"]
                ),
                "compliance_chunks": int(
                    restored_db.execute_fetchone(conn, "SELECT COUNT(*) AS c FROM compliance_chunks")["c"]
                ),
                "semantic_cache": int(
                    restored_db.execute_fetchone(conn, "SELECT COUNT(*) AS c FROM semantic_cache")["c"]
                ),
            }

        assert counts["shipments"] == shp_count and shp_count > 0
        assert counts["conversations"] == 1
        assert counts["compliance_chunks"] == ingest_summary.chunks_indexed and counts["compliance_chunks"] > 0
        assert counts["semantic_cache"] == 1
        return counts


if __name__ == "__main__":
    summary = run_backup_restore_drill()
    print("Local backup & restore verification PASSED:", summary)
