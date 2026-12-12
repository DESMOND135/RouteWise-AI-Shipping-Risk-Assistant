"""CLI script to load fictional sample shipments into PostgreSQL or SQLite.

Usage:
    python scripts/load_shipments.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from routewise.config import get_settings
from routewise.observability.logging_config import configure_logging
from routewise.storage.database import DatabaseManager
from routewise.storage.shipment_repo import ShipmentRepository


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    db = DatabaseManager(settings)
    db.init_schema()
    repo = ShipmentRepository(db)
    count = repo.seed_from_json(settings.sample_shipments_path)
    print(
        f"Successfully loaded {count} FICTIONAL shipment records into "
        f"storage backend '{settings.storage_backend}'."
    )


if __name__ == "__main__":
    main()
