"""Read-only, tenant-scoped shipment repository using predefined parameterized queries.

Why predefined parameterized queries instead of LLM-generated SQL?
- Trade-off: Predefined parameterized queries cover the high-value shipping workflows
  (lookup by ID, filter by status/port/hazmat, list tenant shipments) with ZERO risk
  of SQL injection, syntax hallucinations, or accidental cross-tenant joins.
- Even if a future extension adds constrained Text-to-SQL, this repository ALSO
  connects via `readonly_shipment_connection()` (PostgreSQL `routewise_readonly`
  role or SQLite `?mode=ro` + `PRAGMA query_only = ON`) so the database itself
  enforces read-only access as defense in depth.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routewise.observability.logging_config import get_logger
from routewise.storage.database import DatabaseManager

logger = get_logger("routewise.storage.shipment_repo")


def _normalize_shipment(row: dict[str, Any]) -> dict[str, Any]:
    cur_temp = row.get("current_temp_c")
    return {
        "shipment_id": row["shipment_id"],
        "tenant_id": row["tenant_id"],
        "owner_user_id": row["owner_user_id"],
        "product_type": row.get("product_type") or "",
        "quantity": row.get("quantity") or "",
        "origin_port": row["origin_port"],
        "origin_country": row["origin_country"],
        "destination_port": row["destination_port"],
        "destination_country": row["destination_country"],
        "carrier": row["carrier"],
        "vessel_name": row["vessel_name"],
        "status": row["status"],
        "eta_utc": str(row["eta_utc"]),
        "cargo_description": row["cargo_description"],
        "required_temp_c": row.get("required_temp_c") or "",
        "current_temp_c": float(cur_temp) if cur_temp is not None else None,
        "cold_chain_status": row.get("cold_chain_status") or "NOMINAL",
        "hs_code": row["hs_code"],
        "incoterms": row["incoterms"],
        "cargo_value_usd": float(row["cargo_value_usd"]),
        "is_hazmat": bool(row["is_hazmat"]),
        "hazmat_class": row.get("hazmat_class"),
        "customs_status": row["customs_status"],
        "risk_notes": row.get("risk_notes") or "",
        "is_fictional_sample": True,
    }


class ShipmentRepository:
    """Tenant-scoped read-only shipment lookups + explicit admin seeding helper."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def seed_from_json(self, json_path: Path) -> int:
        """Load clearly labelled fictional maritime dairy shipments using the read-write app connection."""
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        records = raw.get("shipments", [])
        sql = """
        INSERT INTO shipments (
            shipment_id, tenant_id, owner_user_id, product_type, quantity,
            origin_port, origin_country, destination_port, destination_country,
            carrier, vessel_name, status, eta_utc, cargo_description,
            required_temp_c, current_temp_c, cold_chain_status,
            hs_code, incoterms, cargo_value_usd, is_hazmat, hazmat_class,
            customs_status, risk_notes
        ) VALUES (
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s
        )
        ON CONFLICT (shipment_id) DO UPDATE SET
            tenant_id = EXCLUDED.tenant_id,
            owner_user_id = EXCLUDED.owner_user_id,
            product_type = EXCLUDED.product_type,
            quantity = EXCLUDED.quantity,
            origin_port = EXCLUDED.origin_port,
            origin_country = EXCLUDED.origin_country,
            destination_port = EXCLUDED.destination_port,
            destination_country = EXCLUDED.destination_country,
            carrier = EXCLUDED.carrier,
            vessel_name = EXCLUDED.vessel_name,
            status = EXCLUDED.status,
            eta_utc = EXCLUDED.eta_utc,
            cargo_description = EXCLUDED.cargo_description,
            required_temp_c = EXCLUDED.required_temp_c,
            current_temp_c = EXCLUDED.current_temp_c,
            cold_chain_status = EXCLUDED.cold_chain_status,
            hs_code = EXCLUDED.hs_code,
            incoterms = EXCLUDED.incoterms,
            cargo_value_usd = EXCLUDED.cargo_value_usd,
            is_hazmat = EXCLUDED.is_hazmat,
            hazmat_class = EXCLUDED.hazmat_class,
            customs_status = EXCLUDED.customs_status,
            risk_notes = EXCLUDED.risk_notes
        """
        loaded = 0
        with self.db.write_connection() as conn:
            for item in records:
                is_hazmat = (
                    bool(item.get("is_hazmat", False))
                    if self.db.backend == "postgresql"
                    else int(bool(item.get("is_hazmat", False)))
                )
                params = (
                    item["shipment_id"],
                    item["tenant_id"],
                    item["owner_user_id"],
                    item.get("product_type", ""),
                    item.get("quantity", ""),
                    item["origin_port"],
                    item["origin_country"],
                    item["destination_port"],
                    item["destination_country"],
                    item["carrier"],
                    item["vessel_name"],
                    item["status"],
                    item["eta_utc"],
                    item["cargo_description"],
                    item.get("required_temp_c", ""),
                    item.get("current_temp_c"),
                    item.get("cold_chain_status", "NOMINAL"),
                    item["hs_code"],
                    item["incoterms"],
                    float(item["cargo_value_usd"]),
                    is_hazmat,
                    item.get("hazmat_class"),
                    item["customs_status"],
                    item.get("risk_notes", ""),
                )
                self.db.execute_write(conn, sql, params)
                loaded += 1
            conn.commit()
        logger.info("Loaded %d fictional dairy shipment records into %s", loaded, self.db.backend)
        return loaded

    def get_by_id(self, tenant_id: str, shipment_id: str) -> dict[str, Any] | None:
        """Fetch a single shipment strictly scoped to `tenant_id` via read-only connection."""
        sql = """
        SELECT * FROM shipments
        WHERE tenant_id = %s AND UPPER(shipment_id) = UPPER(%s)
        """
        with self.db.readonly_shipment_connection() as conn:
            row = self.db.execute_fetchone(conn, sql, (tenant_id, shipment_id.strip()))
        return _normalize_shipment(row) if row else None

    def search_shipments(
        self,
        tenant_id: str,
        status: str | None = None,
        port: str | None = None,
        product: str | None = None,
        cold_chain_alert_only: bool = False,
        hazmat_only: bool = False,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Parameterized search strictly scoped to `tenant_id` via read-only connection."""
        clauses = ["tenant_id = %s"]
        params: list[Any] = [tenant_id]

        if status:
            clauses.append("UPPER(status) = UPPER(%s)")
            params.append(status.strip())

        if port:
            clauses.append("(LOWER(origin_port) LIKE %s OR LOWER(destination_port) LIKE %s)")
            pattern = f"%{port.strip().lower()}%"
            params.extend([pattern, pattern])

        if product:
            clauses.append("(LOWER(product_type) LIKE %s OR LOWER(cargo_description) LIKE %s)")
            prod_pattern = f"%{product.strip().lower()}%"
            params.extend([prod_pattern, prod_pattern])

        if cold_chain_alert_only:
            clauses.append("UPPER(cold_chain_status) != 'NOMINAL'")

        if hazmat_only:
            clauses.append("is_hazmat = %s")
            params.append(True if self.db.backend == "postgresql" else 1)

        safe_limit = max(1, min(limit, 25))
        sql = f"""
        SELECT * FROM shipments
        WHERE {' AND '.join(clauses)}
        ORDER BY eta_utc ASC
        LIMIT %s
        """
        params.append(safe_limit)

        with self.db.readonly_shipment_connection() as conn:
            rows = self.db.execute_fetchall(conn, sql, tuple(params))
        return [_normalize_shipment(r) for r in rows]

    def list_for_tenant(self, tenant_id: str, limit: int = 20) -> list[dict[str, Any]]:
        return self.search_shipments(tenant_id=tenant_id, limit=limit)

    def update_shipment_fields(
        self,
        tenant_id: str,
        shipment_id: str,
        *,
        status: str | None = None,
        eta_utc: str | None = None,
        current_temp_c: float | None = None,
        cold_chain_status: str | None = None,
        customs_status: str | None = None,
        risk_notes: str | None = None,
    ) -> bool:
        """Administrative/loader shipment update path (never exposed to the read-only ShipmentTool).

        Executing an UPDATE on `shipments` automatically fires the database trigger
        `trg_shipments_invalidate_semantic_cache`, purging stale cached answers for this shipment.
        """
        assignments: list[str] = []
        params: list[Any] = []
        field_map: list[tuple[str, Any]] = [
            ("status", status),
            ("eta_utc", eta_utc),
            ("current_temp_c", current_temp_c),
            ("cold_chain_status", cold_chain_status),
            ("customs_status", customs_status),
            ("risk_notes", risk_notes),
        ]
        for col, val in field_map:
            if val is not None:
                assignments.append(f"{col} = %s")
                params.append(val)
        if not assignments:
            return False

        if self.db.backend == "postgresql":
            assignments.append("updated_at = NOW()")
        else:
            assignments.append("updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')")

        params.extend([tenant_id, shipment_id.strip()])
        sql = f"""
        UPDATE shipments
        SET {', '.join(assignments)}
        WHERE tenant_id = %s AND UPPER(shipment_id) = UPPER(%s)
        """
        with self.db.write_connection() as conn:
            updated = self.db.execute_write(conn, sql, tuple(params))
            conn.commit()
        return updated > 0
