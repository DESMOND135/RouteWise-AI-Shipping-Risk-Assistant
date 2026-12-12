"""Read-only, tenant-scoped Shipment Tool."""

from __future__ import annotations

from typing import Any

from routewise.storage.shipment_repo import ShipmentRepository


class ShipmentTool:
    """Retrieves fictional maritime dairy shipment records using read-only parameterized DB queries."""

    name = "shipment_tool"
    description = (
        "Look up tenant-scoped fictional sea-freight dairy shipment records by shipment_id "
        "(e.g. SHP-2026-1001) or filter by status, port, dairy product (milk, cheese, yoghurt, "
        "butter), or cold-chain alert flag. Strictly read-only."
    )

    def __init__(self, repo: ShipmentRepository) -> None:
        self.repo = repo

    def run(
        self,
        tenant_id: str,
        shipment_id: str | None = None,
        status: str | None = None,
        port: str | None = None,
        product: str | None = None,
        cold_chain_alert_only: bool = False,
        hazmat_only: bool = False,
    ) -> dict[str, Any]:
        if shipment_id:
            record = self.repo.get_by_id(tenant_id=tenant_id, shipment_id=shipment_id)
            if not record:
                return {
                    "found": False,
                    "shipments": [],
                    "shipment_ids": [],
                    "message": (
                        f"No dairy shipment '{shipment_id}' found for tenant '{tenant_id}'. "
                        "(Records belonging to other tenants are strictly isolated.)"
                    ),
                    "is_mock": False,
                }
            return {
                "found": True,
                "shipments": [record],
                "shipment_ids": [record["shipment_id"]],
                "message": (
                    f"Retrieved fictional dairy shipment {record['shipment_id']} "
                    f"({record['product_type']} | {record['status']} | "
                    f"Cold-Chain: {record['cold_chain_status']})."
                ),
                "is_mock": False,
            }

        records = self.repo.search_shipments(
            tenant_id=tenant_id,
            status=status,
            port=port,
            product=product,
            cold_chain_alert_only=cold_chain_alert_only,
            hazmat_only=hazmat_only,
            limit=10,
        )
        return {
            "found": bool(records),
            "shipments": records,
            "shipment_ids": [r["shipment_id"] for r in records],
            "message": f"Retrieved {len(records)} fictional dairy shipment record(s) for tenant '{tenant_id}'.",
            "is_mock": False,
        }
