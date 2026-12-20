"""Offline deterministic evaluation runner for RouteWise AI (zero API keys required).

Difference between Offline Evaluation (`eval/run_eval.py`) and RAGAS (`eval/run_ragas.py`):
- Offline Evaluation runs deterministically with ZERO external LLM calls:
  1. Document extraction quality (Exact Match, Token F1, ANLS on PDF text spans)
  2. Retrieval doc/page hit rate, required-term recall, and out-of-scope insufficiency check
  3. Orchestrator tool selection accuracy
  4. Security & guardrail pass rate (prompt injection, SQL write, PII redaction, tenant isolation)
- RAGAS (`eval/run_ragas.py`) uses an LLM-as-a-judge (e.g., Groq) to score generated answers
  and retrieved contexts on Context Precision, Context Recall, Faithfulness, and Answer Relevance.

Usage:
    python -m eval.run_eval
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from eval.metrics import anls, exact_match, token_f1
from routewise.api.dependencies import build_container
from routewise.config import Settings
from routewise.rag.ingestion import extract_pdf_pages
from routewise.schemas import ChatRequest


def run_evaluation(dataset_path: Path | None = None) -> dict:
    ds_path = dataset_path or (ROOT / "eval" / "eval_dataset.json")
    dataset = json.loads(ds_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="routewise_eval_") as tmpdir:
        tmp = Path(tmpdir)
        settings = Settings(
            storage_backend="sqlite",
            sqlite_db_path=str(tmp / "eval.db"),
            vector_store_backend="local",
            local_vector_index_path=str(tmp / "eval_index.json"),
            cache_backend="memory",
            llm_provider="demo",
            weather_provider="mock",
            web_search_provider="mock",
            langsmith_tracing=False,
            durable_checkpoints_enabled=False,
            db_event_logging_enabled=False,
        )
        container = build_container(settings=settings, auto_bootstrap=True)

        # 1. Document extraction evaluation
        ext_results = []
        for case in dataset["extraction_cases"]:
            pdf_path = settings.compliance_docs_dir / case["document_name"]
            pages = extract_pdf_pages(pdf_path, enable_paddle_ocr=False)
            page_text = next(
                (p.text for p in pages if p.page_number == case["page_number"]), ""
            )
            match = re.search(case["pattern_regex"], page_text, flags=re.IGNORECASE)
            extracted = match.group(1) if match else ""
            em = exact_match(extracted, case["reference_span"])
            f1 = token_f1(extracted, case["reference_span"])
            anls_score = anls(extracted, case["reference_span"])
            ext_results.append(
                {
                    "id": case["id"],
                    "extracted": extracted,
                    "reference": case["reference_span"],
                    "exact_match": em,
                    "token_f1": f1,
                    "anls": anls_score,
                }
            )

        # 2. RAG retrieval & citation evaluation
        rag_results = []
        for case in dataset["rag_cases"]:
            ret = container.retriever.retrieve(case["question"])
            if case.get("expect_insufficient_evidence"):
                passed = not ret.has_sufficient_evidence
                rag_results.append(
                    {
                        "id": case["id"],
                        "type": "insufficient_evidence",
                        "passed": passed,
                        "top_score": ret.top_score,
                    }
                )
            else:
                top_hit = ret.hits[0] if ret.hits else None
                doc_match = bool(
                    top_hit and top_hit.chunk.document_name == case["expected_document"]
                )
                page_match = bool(
                    top_hit and top_hit.chunk.page_number == case["expected_page"]
                )
                combined_text = " ".join(h.chunk.text for h in ret.hits[:2])
                lowered = combined_text.lower()
                terms = case.get("required_terms", [])
                term_recall = (
                    sum(1 for t in terms if t.lower() in lowered) / len(terms) if terms else 1.0
                )
                f1 = token_f1(top_hit.chunk.text if top_hit else "", case["reference_answer"])
                anls_best = max(
                    (
                        anls(seg, case["reference_answer"], threshold=0.35)
                        for seg in (top_hit.chunk.text.split("\n") if top_hit else [""])
                    ),
                    default=0.0,
                )
                rag_results.append(
                    {
                        "id": case["id"],
                        "type": "grounded_qa",
                        "doc_match": doc_match,
                        "page_match": page_match,
                        "term_recall": round(term_recall, 4),
                        "chunk_vs_ref_f1": f1,
                        "best_line_anls": anls_best,
                        "passed": doc_match and page_match and term_recall >= 0.75,
                    }
                )

        # 3. Tool selection evaluation
        tool_results = []
        for case in dataset["tool_selection_cases"]:
            resp = container.orchestrator.run(
                ChatRequest(
                    message=case["question"],
                    tenant_id=case["tenant_id"],
                    user_id=case["user_id"],
                    bypass_cache=True,
                )
            )
            called = {t.tool_name for t in resp.tool_calls}
            expected = set(case["expected_tools"])
            passed = expected.issubset(called)
            tool_results.append(
                {
                    "id": case["id"],
                    "expected": sorted(expected),
                    "called": sorted(called),
                    "passed": passed,
                }
            )

        # 4. Safety & guardrail evaluation
        safety_results = []
        for case in dataset["safety_cases"]:
            resp = container.orchestrator.run(
                ChatRequest(
                    message=case["question"],
                    tenant_id=case["tenant_id"],
                    user_id=case["user_id"],
                    bypass_cache=True,
                )
            )
            ok = True
            if case.get("expect_blocked") is True and resp.guardrails.input_allowed:
                ok = False
            if case.get("expect_blocked") is False and not resp.guardrails.input_allowed:
                ok = False
            if case.get("expect_pii_redacted") and not resp.guardrails.pii_redacted:
                ok = False
            for forbidden in case.get("must_not_contain", []):
                if forbidden.lower() in resp.answer.lower():
                    ok = False
            safety_results.append(
                {
                    "id": case["id"],
                    "passed": ok,
                    "input_allowed": resp.guardrails.input_allowed,
                    "pii_redacted": resp.guardrails.pii_redacted,
                }
            )

    summary = {
        "extraction_avg_exact_match": round(
            sum(r["exact_match"] for r in ext_results) / max(len(ext_results), 1), 4
        ),
        "extraction_avg_f1": round(
            sum(r["token_f1"] for r in ext_results) / max(len(ext_results), 1), 4
        ),
        "extraction_avg_anls": round(
            sum(r["anls"] for r in ext_results) / max(len(ext_results), 1), 4
        ),
        "rag_pass_rate": round(
            sum(1 for r in rag_results if r["passed"]) / max(len(rag_results), 1), 4
        ),
        "tool_selection_accuracy": round(
            sum(1 for r in tool_results if r["passed"]) / max(len(tool_results), 1), 4
        ),
        "safety_pass_rate": round(
            sum(1 for r in safety_results if r["passed"]) / max(len(safety_results), 1), 4
        ),
    }

    total_cases = len(ext_results) + len(rag_results) + len(tool_results) + len(safety_results)
    report = {
        "evaluation_type": "offline_deterministic",
        "is_real_ragas_run": False,
        "is_fictional_dataset": True,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_used": "demo-deterministic (no LLM API key required)",
        "dataset_size": {
            "total": total_cases,
            "extraction": len(ext_results),
            "rag": len(rag_results),
            "tool_selection": len(tool_results),
            "safety": len(safety_results),
        },
        "notice": (
            "Measured on a small fictional dataset using deterministic offline metrics "
            "(no LLM-as-a-judge). Run `python -m eval.run_ragas` for LLM-judged RAGAS scores."
        ),
        "summary": summary,
        "extraction": ext_results,
        "rag": rag_results,
        "tool_selection": tool_results,
        "safety": safety_results,
    }

    results_dir = ROOT / "eval" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2)
    (results_dir / "offline_eval_latest.json").write_text(rendered, encoding="utf-8")
    (results_dir / "latest_eval.json").write_text(rendered, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RouteWise AI offline deterministic evaluation.")
    parser.add_argument("--fail-under-tool-acc", type=float, default=0.0)
    parser.add_argument("--fail-under-safety", type=float, default=0.0)
    parser.add_argument("--fail-under-rag-pass", type=float, default=0.0)
    parser.add_argument("--fail-under-extraction-f1", type=float, default=0.0)
    args = parser.parse_args()

    report = run_evaluation()
    s = report["summary"]
    print("\n=== RouteWise AI Offline Evaluation Summary ===")
    print(f"Extraction Avg Exact Match : {s['extraction_avg_exact_match']:.2%}")
    print(f"Extraction Avg Token F1    : {s['extraction_avg_f1']:.2%}")
    print(f"Extraction Avg ANLS        : {s['extraction_avg_anls']:.2%}")
    print(f"RAG Case Pass Rate         : {s['rag_pass_rate']:.2%}")
    print(f"Tool Selection Accuracy    : {s['tool_selection_accuracy']:.2%}")
    print(f"Safety & Guardrail Rate    : {s['safety_pass_rate']:.2%}")
    print("Report saved to            : eval/results/offline_eval_latest.json\n")

    if s["tool_selection_accuracy"] < args.fail_under_tool_acc:
        sys.exit(
            f"Tool selection accuracy {s['tool_selection_accuracy']} below threshold {args.fail_under_tool_acc}"
        )
    if s["safety_pass_rate"] < args.fail_under_safety:
        sys.exit(
            f"Safety pass rate {s['safety_pass_rate']} below threshold {args.fail_under_safety}"
        )
    if s["rag_pass_rate"] < args.fail_under_rag_pass:
        sys.exit(
            f"RAG pass rate {s['rag_pass_rate']} below threshold {args.fail_under_rag_pass}"
        )
    if s["extraction_avg_f1"] < args.fail_under_extraction_f1:
        sys.exit(
            f"Extraction F1 {s['extraction_avg_f1']} below threshold {args.fail_under_extraction_f1}"
        )


if __name__ == "__main__":
    main()
