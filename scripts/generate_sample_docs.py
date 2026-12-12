"""Generate clearly labelled FICTIONAL PDF compliance documents for RouteWise AI.

These multi-page, text-based PDFs provide a realistic local RAG corpus without
presenting sample content as real-world legal or regulatory shipping advice.

Usage:
    python scripts/generate_sample_docs.py
"""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "compliance_docs"

DISCLAIMER = (
    "DISCLAIMER: FICTIONAL PROTOTYPE COMPLIANCE DOCUMENT FOR EDUCATIONAL AND "
    "TESTING PURPOSES ONLY. DO NOT USE AS REAL LEGAL OR SHIPPING ADVICE."
)

SAMPLE_DOCUMENTS: list[dict] = [
    {
        "filename": "FICTIONAL_EU_Customs_Lithium_Battery_Guide_2026.pdf",
        "title": "Fictional EU Customs & Lithium-Ion Battery Import Guide (2026 Edition)",
        "pages": [
            {
                "heading": "Section 1: EU ICS2 Pre-Arrival Filing Requirements",
                "body": (
                    "All maritime containerized shipments entering European Union ports such as "
                    "Rotterdam, Hamburg, and Antwerp must submit an Entry Summary Declaration "
                    "(ENS) through the Import Control System 2 (ICS2) at least 24 hours prior to "
                    "vessel loading at the foreign port of departure. Filings must include a "
                    "minimum 6-digit HS code, accurate cargo description (generic terms like "
                    "'electronics' or 'parts' are rejected), buyer and seller EORI numbers, and "
                    "full consignee address.\n\n"
                    "Failure to file a complete ICS2 ENS before the 24-hour cutoff triggers an "
                    "automatic Do Not Load (DNL) notice or a mandatory customs inspection hold "
                    "upon arrival at Rotterdam or Antwerp."
                ),
            },
            {
                "heading": "Section 2: Lithium-Ion Battery Packs (UN3480, Class 9) Rules",
                "body": (
                    "Standalone lithium-ion battery packs classified under UN3480 (HS 8507.60.00) "
                    "fall under IMDG Class 9 Miscellaneous Dangerous Goods. For maritime freight "
                    "into the EU, shippers must supply:\n"
                    "1. A valid UN 38.3 Test Summary signed by the manufacturer or accredited lab.\n"
                    "2. A completed Multimodal Dangerous Goods Form (DGD) declaring net battery "
                    "weight, Watt-hour (Wh) rating, and Packing Instruction P903 compliance.\n"
                    "3. Container placarding on all four sides with Class 9A lithium battery labels "
                    "when gross hazmat weight exceeds 1,000 kg.\n"
                    "4. State of Charge (SoC) must not exceed 30 percent for air transit; for "
                    "ocean transit, RouteWise prototype policy recommends SoC at or below 50 percent "
                    "and thermal-runaway insulated inner packaging."
                ),
            },
            {
                "heading": "Section 3: Cold-Chain & High-Value Cargo Arrival Controls",
                "body": (
                    "Shipments valued above USD 250,000 entering EU customs territory require "
                    "verification of commercial invoice valuation, Incoterms freight/insurance "
                    "adjustments (for CIF and DDP), and proof of origin. Pharmaceutical reefers "
                    "classified under HS 3004.90 must attach continuous 2-8C data-logger export "
                    "records and GDP (Good Distribution Practice) compliance certificates if "
                    "transit time exceeds 21 days due to Cape of Good Hope rerouting."
                ),
            },
        ],
    },
    {
        "filename": "FICTIONAL_US_CBP_Import_Compliance_Handbook_2026.pdf",
        "title": "Fictional US CBP Maritime Import Compliance Handbook (2026 Edition)",
        "pages": [
            {
                "heading": "Section 1: Importer Security Filing (ISF 10+2) Rules",
                "body": (
                    "For all ocean vessel cargo destined for United States ports (including Los "
                    "Angeles, Long Beach, and New York), importers must transmit an Importer "
                    "Security Filing (ISF 10+2) to US Customs and Border Protection (CBP) no "
                    "later than 24 hours before the cargo is laden aboard the vessel at the "
                    "foreign port. The 10 required importer data elements include Seller, Buyer, "
                    "Importer of Record Number, Consignee Number, Manufacturer (or Supplier) name "
                    "and street address, Ship-to Party, Country of Origin, Harmonized Tariff "
                    "Schedule (HTS-US) 6-digit number, Container Stuffing Location, and Consolidator.\n\n"
                    "Missing or inaccurate manufacturer addresses result in an immediate CBP "
                    "HOLD_ISF_DISCREPANCY status and potential liquidated damages of USD 5,000 per "
                    "violation up to USD 10,000 per shipment."
                ),
            },
            {
                "heading": "Section 2: Resolving a CBP Customs Hold",
                "body": (
                    "When a shipment is placed on HOLD_ISF_DISCREPANCY at Los Angeles or Long Beach, "
                    "the customs broker must:\n"
                    "1. Submit an amended ISF transmission with the verified factory name and full "
                    "physical street address (P.O. boxes are not accepted).\n"
                    "2. Upload the commercial invoice, packing list, and Bill of Lading via ACE "
                    "(Automated Commercial Environment) Document Image System (DIS).\n"
                    "3. Confirm whether the cargo contains dual-use electronics (such as precision "
                    "optical sensors under HS 9031.49.90) requiring an ECCN classification statement.\n"
                    "Typical prototype clearance time after complete filing is 24 to 72 hours."
                ),
            },
            {
                "heading": "Section 3: Hazardous Liquids Entering US East Coast Ports",
                "body": (
                    "Flammable liquid shipments classified under Class 3 (e.g., UN1993 industrial "
                    "solvents) arriving at the Port of New York / New Jersey require an IMDG "
                    "Dangerous Goods Declaration, a Safety Data Sheet (SDS) listing closed-cup "
                    "flash point in degrees Celsius, a 24-hour US emergency response telephone "
                    "number (such as CHEMTREC), and Container Packing Certificate prior to terminal "
                    "gate-in at the origin port."
                ),
            },
        ],
    },
    {
        "filename": "FICTIONAL_Maritime_Hazardous_Materials_SOP_2026.pdf",
        "title": "Fictional Maritime Hazardous Materials & Storm Routing SOP (2026)",
        "pages": [
            {
                "heading": "Section 1: IMDG Code Segregation and Documentation",
                "body": (
                    "Every dangerous goods booking must undergo pre-gate verification at least "
                    "72 hours prior to vessel cut-off. Required documents are the Multimodal "
                    "Dangerous Goods Declaration (DGD), Container Packing Certificate (CPC), "
                    "Safety Data Sheet (SDS), and UN packaging certification marks. Class 3 "
                    "flammable liquids (UN1993) must be segregated 'away from' Class 5.1 oxidizers "
                    "and stowed away from heat sources or living quarters."
                ),
            },
            {
                "heading": "Section 2: Severe Weather & Storm Corridor Escalation",
                "body": (
                    "When a vessel carrying IMDG Class 3 or Class 9 dangerous goods approaches "
                    "a port or sea corridor with gale-force winds above 40 knots or significant "
                    "wave heights exceeding 5.0 meters (such as winter storms in the North Sea "
                    "approaching Rotterdam or typhoons near Shanghai), operations teams must:\n"
                    "1. Verify container lashing and under-deck stowage confirmation with the carrier.\n"
                    "2. Notify the destination port hazmat coordinator if ETA shifts by more than 24 hours.\n"
                    "3. Escalate any combined Hazmat + Severe Weather + High-Value (> USD 250,000) "
                    "shipment to a senior human risk reviewer before authorizing route changes or "
                    "expedited transshipment."
                ),
            },
            {
                "heading": "Section 3: Emergency Contact & Incident Reporting",
                "body": (
                    "Prototype incident drills require notifying the carrier desk within 2 hours "
                    "of any container seal breach, thermal anomaly in lithium battery containers, "
                    "or reefer power outage exceeding 4 hours. Never include personal credit card "
                    "numbers, personal SSNs, or API secrets in incident tickets."
                ),
            },
        ],
    },
    {
        "filename": "FICTIONAL_Sanctions_and_DualUse_Screening_Policy_2026.pdf",
        "title": "Fictional Export Control, Sanctions & Dual-Use Screening Policy (2026)",
        "pages": [
            {
                "heading": "Section 1: Restricted Party and End-Use Screening",
                "body": (
                    "All international shipments must screen shipper, consignee, notify party, "
                    "and ultimate end-user against applicable sanctions and denied-party lists "
                    "prior to booking confirmation and again prior to customs release. Any "
                    "potential match or incomplete end-user identity places the shipment on "
                    "HOLD_DUAL_USE_REVIEW and requires mandatory human compliance sign-off."
                ),
            },
            {
                "heading": "Section 2: Dual-Use High-Technology Goods",
                "body": (
                    "Precision optical sensors (HS 9031.49.90), semiconductor lithography mirrors "
                    "(HS 9001.90.00), and advanced industrial robotics may be subject to EU Dual-Use "
                    "Regulation or US Export Administration Regulations (EAR). Shippers must provide "
                    "an End-User Certificate (EUC), Export Control Classification Number (ECCN), "
                    "and confirm whether an export license or license exception applies. Automated "
                    "AI assistants may summarize policy clauses but MUST route final release "
                    "decisions on dual-use holds to a qualified human trade compliance officer."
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
        # Banner disclaimer
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_text_color(160, 40, 40)
        pdf.multi_cell(0, 5, DISCLAIMER)
        pdf.ln(2)

        # Document title on page 1
        pdf.set_text_color(20, 40, 80)
        if idx == 1:
            pdf.set_font("Helvetica", "B", 15)
            pdf.multi_cell(0, 8, doc_spec["title"])
            pdf.ln(3)

        # Section heading
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(0, 0, 0)
        pdf.multi_cell(0, 7, page["heading"])
        pdf.ln(2)

        # Body text
        pdf.set_font("Helvetica", "", 10.5)
        pdf.multi_cell(0, 6, page["body"])

        # Footer metadata (disable auto page break temporarily so footer stays on same page)
        pdf.set_auto_page_break(auto=False)
        pdf.set_y(-15)
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(100, 100, 100)
        pdf.cell(
            0,
            6,
            f"{doc_spec['filename']} - Page {idx} of {len(doc_spec['pages'])} (Fictional Prototype Document)",
            align="C",
        )
        pdf.set_auto_page_break(auto=True, margin=20)

    output_path = output_dir / doc_spec["filename"]
    pdf.output(str(output_path))
    return output_path


def generate_all_sample_docs(output_dir: Path | None = None) -> list[Path]:
    target_dir = output_dir or DOCS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for spec in SAMPLE_DOCUMENTS:
        generated.append(_create_pdf(spec, target_dir))
    return generated


if __name__ == "__main__":
    paths = generate_all_sample_docs()
    for p in paths:
        print(f"Generated fictional compliance PDF: {p}")
