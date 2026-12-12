"""Generate clearly labelled FICTIONAL maritime dairy cold-chain PDF documents for RouteWise AI.

These multi-page, text-based PDFs provide a realistic local RAG corpus for sea-freight
dairy shipping (milk, cheese, yoghurt, butter) without presenting sample text as real-world
legal, food-safety, or regulatory advice.

Usage:
    python scripts/generate_sample_docs.py
"""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "compliance_docs"

DISCLAIMER = (
    "DISCLAIMER: FICTIONAL SAMPLE DAIRY SHIPPING DOCUMENT FOR EDUCATIONAL AND "
    "TESTING PURPOSES ONLY. NOT REAL REGULATORY, FOOD-SAFETY, OR LEGAL ADVICE."
)

SAMPLE_DOCUMENTS: list[dict] = [
    {
        "filename": "FICTIONAL_Maritime_Dairy_Cold_Chain_SOP_2026.pdf",
        "title": "Fictional Maritime Dairy Cold-Chain Storage & Monitoring SOP (2026)",
        "pages": [
            {
                "heading": "Section 1: Fictional Sea-Freight Dairy Storage Temperature Bands",
                "body": (
                    "All fictional RouteWise maritime dairy shipments transported in refrigerated "
                    "(reefer) containers must maintain product-specific temperature ranges from "
                    "stuffing at origin through final port discharge:\n"
                    "1. Pasteurized Whole Milk (HS 0401.20.10): 0.0C to +4.0C chilled sea-tank or reefer.\n"
                    "2. Greek Strained Yoghurt with live cultures (HS 0403.20.10): +1.0C to +4.0C.\n"
                    "3. Aged Gouda Cheese (HS 0406.90.12): +2.0C to +6.0C with controlled humidity.\n"
                    "4. Fresh Mozzarella Cheese in brine (HS 0406.10.20): +1.0C to +4.0C.\n"
                    "5. Frozen Cultured or Unsalted Butter (HS 0405.10): -20.0C to -18.0C deep-freeze.\n"
                    "6. UHT Whole Milk in aseptic cartons (HS 0401.20.90): +4.0C to +15.0C climate-controlled."
                ),
            },
            {
                "heading": "Section 2: Fictional Temperature Excursion & Spoilage Quarantine Rules",
                "body": (
                    "Continuous IoT reefer probes record container supply-air and pulp temperatures "
                    "at 15-minute intervals. Under this fictional SOP:\n"
                    "1. Any chilled milk or yoghurt container exceeding +6.0C for more than 2 hours "
                    "triggers a mandatory TEMP_EXCURSION_WARNING alert and arrival quarantine sampling.\n"
                    "2. Any frozen butter shipment warming above -15.0C triggers a CRITICAL_TEMP_BREACH "
                    "hold (HOLD_COLD_CHAIN_INSPECTION) to verify melt-refreeze texture degradation.\n"
                    "3. Receivers must download the complete digital thermograph CSV log prior to "
                    "breaking the container seal at Rotterdam, Hamburg, Antwerp, or New York."
                ),
            },
            {
                "heading": "Section 3: Fictional Pre-Trip Inspection (PTI) & Reefer Calibration",
                "body": (
                    "Before loading dairy cargo at Auckland, Rotterdam, Piraeus, Cork, or Antwerp, "
                    "carriers must issue a Pre-Trip Inspection (PTI) calibration certificate within "
                    "48 hours of gate-in, verify two independent calibrated temperature sensors, "
                    "confirm fresh-air vent settings (closed for frozen butter and sealed yoghurt, "
                    "humidity-vented for waxed cheese wheels), and log shore-power plug-in times."
                ),
            },
        ],
    },
    {
        "filename": "FICTIONAL_Dairy_Import_Health_Docs_Guide_2026.pdf",
        "title": "Fictional Maritime Dairy Export & Import Documentation Guide (2026)",
        "pages": [
            {
                "heading": "Section 1: Fictional Pre-Arrival Dairy Shipping Documents",
                "body": (
                    "For fictional sea-freight dairy consignments entering destination ports such "
                    "as Rotterdam, Hamburg, New York, or Los Angeles, shippers prepare a sample "
                    "pre-arrival packet at least 24 hours before vessel loading:\n"
                    "1. Electronic pre-arrival cargo manifest listing the 6-digit dairy HS code "
                    "(0401 milk, 0403 yoghurt, 0405 butter, 0406 cheese) and exact net weight or liters.\n"
                    "2. Fictional Veterinary / Sanitary Health Certificate referencing the dairy "
                    "processing plant ID, pasteurization statement, and container seal number.\n"
                    "3. Dairy Batch Lot Traceability Sheet and Commercial Invoice / Packing List."
                ),
            },
            {
                "heading": "Section 2: Fictional Resolving a Veterinary Certificate Customs Hold",
                "body": (
                    "When a maritime cheese or milk shipment is placed on HOLD_VET_CERT_MISSING "
                    "(for example, an Aged Gouda Cheese reefer arriving at the Port of New York), "
                    "the fictional operations broker must:\n"
                    "1. Submit an amended fictional Veterinary Health Certificate with the matching "
                    "dairy plant approval ID and verified container seal number.\n"
                    "2. Upload the commercial invoice, packing list, Bill of Lading, and continuous "
                    "reefer shore-power temperature log confirming storage remained within +2.0C to +6.0C.\n"
                    "3. Confirm continuous terminal shore-power connection while the reefer waits.\n"
                    "Typical fictional release window after complete document submission is 24 to 48 hours."
                ),
            },
            {
                "heading": "Section 3: Fictional Cold-Chain Inspection Hold Release Steps",
                "body": (
                    "When frozen butter or chilled dairy is placed on HOLD_COLD_CHAIN_INSPECTION "
                    "after warming out of specification, releasing the shipment requires: "
                    "(a) exporting the full voyage digital thermograph CSV log, "
                    "(b) performing a fictional sensory and microbiological quality sample check, and "
                    "(c) obtaining written sign-off from a qualified human cold-chain quality reviewer."
                ),
            },
        ],
    },
    {
        "filename": "FICTIONAL_Reefer_Failure_and_Storm_Contingency_SOP_2026.pdf",
        "title": "Fictional Reefer Breakdown, Port Delay & Storm Contingency SOP (2026)",
        "pages": [
            {
                "heading": "Section 1: Fictional Reefer Compressor & Power Failure Protocol",
                "body": (
                    "If a vessel reports a REEFER_COMPRESSOR_FAULT or reefer shore/ship power outage "
                    "exceeding 3 hours on chilled milk or yoghurt cargo, operations teams must:\n"
                    "1. Notify the carrier reefer engineering desk and cargo operations within 2 hours.\n"
                    "2. Request immediate switchover to backup shipboard genset power or emergency "
                    "compressor repair kit deployment.\n"
                    "3. Arrange priority container transload into a spare calibrated reefer unit at "
                    "the next available port if internal temperature rises above +8.0C."
                ),
            },
            {
                "heading": "Section 2: Fictional Severe Marine Weather & Storm Escalation",
                "body": (
                    "When a vessel carrying chilled dairy reefers approaches a port corridor with "
                    "gale-force winds above 40 knots or wave heights exceeding 5.0 meters (such as "
                    "North Sea winter gales near Rotterdam or high gusts in the Elbe estuary near "
                    "Hamburg), operations teams must:\n"
                    "1. Verify deck reefer power-cable lashing and surge protection with the carrier.\n"
                    "2. Alert the destination port cold-storage coordinator if ETA shifts by more than 24 hours.\n"
                    "3. Escalate any combined Cold-Chain Excursion + Severe Weather + High-Value "
                    "(>= USD 250,000) dairy shipment to a senior human risk reviewer before authorizing "
                    "port diversion or expedited discharge."
                ),
            },
            {
                "heading": "Section 3: Fictional Remaining Shelf-Life Buffer & Spoilage Action",
                "body": (
                    "Chilled pasteurized milk and Greek strained yoghurt have short commercial "
                    "shelf lives. Under this fictional policy, if vessel delays or port congestion "
                    "leave fewer than 10 days of remaining shelf life upon arrival, the shipment "
                    "must be flagged for priority customs discharge or diversion to local cold storage, "
                    "and final disposition requires human quality review."
                ),
            },
        ],
    },
    {
        "filename": "FICTIONAL_Dairy_Quality_and_Human_Review_Policy_2026.pdf",
        "title": "Fictional Dairy Cold-Chain Escalation & Human Review Policy (2026)",
        "pages": [
            {
                "heading": "Section 1: Fictional Mandatory Human-in-the-Loop Escalation Triggers",
                "body": (
                    "Automated AI assistants may summarize fictional shipment records, marine weather, "
                    "and cold-chain SOP clauses, but MUST route operational recommendations to a human "
                    "reviewer whenever any of the following apply:\n"
                    "1. Active cold-chain anomaly (TEMP_EXCURSION_WARNING, REEFER_COMPRESSOR_FAULT, "
                    "or CRITICAL_TEMP_BREACH).\n"
                    "2. Active customs, veterinary, or cold-chain inspection hold.\n"
                    "3. High-value dairy consignment valued at or above USD 250,000.\n"
                    "4. Insufficient evidence in the retrieved sample compliance documents."
                ),
            },
            {
                "heading": "Section 2: Fictional Traceability & Safe Notification Hygiene",
                "body": (
                    "In this fictional workflow, batch lot IDs and digital temperature logs are "
                    "archived for 12 months. Reviewer notification emails must include only the "
                    "unique review ID, sanitized escalation reason, and protected review link. "
                    "Never include personal emails, SSNs, passwords, API keys, or confidential "
                    "shipment valuation figures inside notification emails or incident logs."
                ),
            },
        ],
    },
]


def _create_pdf(doc_spec: dict, output_dir: Path) -> Path:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    for idx, page in enumerate(doc_spec["pages"], start=1):
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_text_color(160, 40, 40)
        pdf.multi_cell(0, 5, DISCLAIMER)
        pdf.ln(2)

        pdf.set_text_color(20, 40, 80)
        if idx == 1:
            pdf.set_font("Helvetica", "B", 15)
            pdf.multi_cell(0, 8, doc_spec["title"])
            pdf.ln(3)

        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(0, 0, 0)
        pdf.multi_cell(0, 7, page["heading"])
        pdf.ln(2)

        pdf.set_font("Helvetica", "", 10.5)
        pdf.multi_cell(0, 6, page["body"])

        pdf.set_auto_page_break(auto=False)
        pdf.set_y(-15)
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(100, 100, 100)
        pdf.cell(
            0,
            6,
            f"{doc_spec['filename']} - Page {idx} of {len(doc_spec['pages'])} (Fictional Sample Document)",
            align="C",
        )
        pdf.set_auto_page_break(auto=True, margin=20)

    output_path = output_dir / doc_spec["filename"]
    pdf.output(str(output_path))
    return output_path


def generate_all_sample_docs(output_dir: Path | None = None) -> list[Path]:
    target_dir = output_dir or DOCS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale PDFs from earlier non-dairy schemas so only current fictional dairy docs exist
    expected_names = {spec["filename"] for spec in SAMPLE_DOCUMENTS}
    for existing_pdf in target_dir.glob("*.pdf"):
        if existing_pdf.name not in expected_names:
            existing_pdf.unlink(missing_ok=True)
    generated: list[Path] = []
    for spec in SAMPLE_DOCUMENTS:
        generated.append(_create_pdf(spec, target_dir))
    return generated


if __name__ == "__main__":
    paths = generate_all_sample_docs()
    for p in paths:
        print(f"Generated fictional dairy compliance PDF: {p}")
