"""Tests for database-level read-only enforcement, tenant isolation, and conversation persistence."""

from __future__ import annotations

import sqlite3

import pytest

from routewise.storage.conversation_repo import ConversationAccessError


def test_shipment_readonly_enforced_at_database_level(container):
    """Even raw SQL executed on readonly_shipment_connection must be rejected by the DB engine."""
    with container.db.readonly_shipment_connection() as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM shipments WHERE shipment_id = 'SHP-2026-1001'")


def test_shipment_tenant_isolation_and_dairy_fields(container):
    acme_rec = container.shipment_repo.get_by_id("tenant-acme", "SHP-2026-1001")
    assert acme_rec is not None
    assert acme_rec["destination_port"] == "Rotterdam"
    assert acme_rec["product_type"] == "Pasteurized Whole Milk"
    assert acme_rec["required_temp_c"] == "0.0C to +4.0C"
    assert acme_rec["cold_chain_status"] == "TEMP_EXCURSION_WARNING"

    # tenant-acme must NOT see tenant-globex's SHP-2026-2001 (Fresh Mozzarella Cheese)
    blocked = container.shipment_repo.get_by_id("tenant-acme", "SHP-2026-2001")
    assert blocked is None

    # tenant-globex CAN see its own dairy shipment
    globex_rec = container.shipment_repo.get_by_id("tenant-globex", "SHP-2026-2001")
    assert globex_rec is not None
    assert globex_rec["destination_port"] == "Long Beach"
    assert globex_rec["product_type"] == "Fresh Mozzarella Cheese"


def test_conversation_history_summary_and_agent_state_isolation(container):
    conv_id = container.conversation_repo.ensure_conversation(
        tenant_id="tenant-acme",
        user_id="alice-ops",
        conversation_id=None,
        initial_message="Check milk shipment SHP-2026-1001",
    )
    container.conversation_repo.append_message(
        conv_id, "tenant-acme", "alice-ops", "user", "Check milk shipment SHP-2026-1001"
    )
    container.conversation_repo.append_message(
        conv_id, "tenant-acme", "alice-ops", "assistant", "SHP-2026-1001 is IN_TRANSIT."
    )
    container.conversation_repo.update_summary(
        conv_id, "tenant-acme", "alice-ops", "Discussed milk shipment SHP-2026-1001 to Rotterdam."
    )
    container.conversation_repo.save_agent_state(
        conv_id, "tenant-acme", "alice-ops", {"turn_count": 1, "last_shipment_ids": ["SHP-2026-1001"]}
    )

    detail = container.conversation_repo.get_conversation_detail("tenant-acme", "alice-ops", conv_id)
    assert detail is not None
    assert len(detail["messages"]) == 2
    assert "SHP-2026-1001" in detail["summary"]
    assert detail["agent_state"]["last_shipment_ids"] == ["SHP-2026-1001"]

    # Another user in the same tenant is explicitly DENIED access (ConversationAccessError)
    with pytest.raises(ConversationAccessError):
        container.conversation_repo.get_conversation_detail("tenant-acme", "bob-logistics", conv_id)

    with pytest.raises(ConversationAccessError):
        container.conversation_repo.load_agent_state("tenant-acme", "bob-logistics", conv_id)

    with pytest.raises(ConversationAccessError):
        container.conversation_repo.ensure_conversation(
            tenant_id="tenant-acme",
            user_id="bob-logistics",
            conversation_id=conv_id,
            initial_message="Hijack attempt",
        )
