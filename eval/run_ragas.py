"""Main RAGAS evaluation workflow for RouteWise AI using the configured LLM (e.g., Groq free tier).

Evaluates all 4 core RAG quality metrics over the real end-to-end RAG pipeline
(actual user questions, generated answers, exact retrieved PDF contexts handed to
the model, and reference answers):
  1. Context Precision (`llm_context_precision_with_reference`)
  2. Context Recall    (`context_recall`)
  3. Faithfulness      (`faithfulness`)
  4. Answer Relevance  (`answer_relevancy`)

Key guarantees:
- **Exact context alignment:** Captures the exact passages returned by
  `compliance_rag_tool` during `orchestrator.run(...)` so RAGAS judges the same
  retrieved contexts that were actually given to the model when it generated each
  answer (not a separate retrieval with a different `top_k`).
- **Transparent error recording:** Scores each `(question, metric)` cell individually
  via `metric.single_turn_ascore(sample)` rather than letting bulk `evaluate(...,
  raise_exceptions=False)` silently swallow failures into `NaN` with an empty error
  list. Every failed metric/question records its exact sanitized error in both
  `per_question_results[i]["metric_errors"]` and top-level `errors`.
- **Honest null handling:** Null/failed scores are NEVER converted to `0.0` and NEVER
  counted as successful evaluations. `valid_counts` and `failed_counts` report the
  exact number of scored questions for each metric.
- **Groq free-tier compatibility:** Uses `reasoning_effort="low"` + generous
  `max_tokens=6144` for Groq `openai/gpt-oss-*` reasoning judges (preventing
  `LLMDidNotFinishException` during Faithfulness statement verification), sequential
  execution, configurable spacing (`--delay-seconds`), and automatic backoff on `429`.
- **Zero-download embeddings:** Wraps RouteWise's 384-d local `HashingEmbedder` as a
  LangChain `Embeddings` adapter for `ResponseRelevancy` (no PyTorch download).

Usage:
    python -m eval.run_ragas
    python -m eval.run_ragas --delay-seconds 3.0
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from routewise.api.dependencies import build_container
from routewise.config import Settings
from routewise.observability.logging_config import scrub_text
from routewise.rag.embeddings import BaseEmbedder
from routewise.schemas import ChatRequest

RESULTS_PATH = ROOT / "eval" / "results" / "ragas_eval_latest.json"
METRIC_KEYS = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")


class RouteWiseLangChainEmbeddings(Embeddings):
    """Lightweight LangChain Embeddings adapter wrapping RouteWise's configured local embedder."""

    def __init__(self, embedder: BaseEmbedder) -> None:
        self._embedder = embedder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed_texts(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embedder.embed_query(text)


def _clean_score(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, 4)
    except (TypeError, ValueError):
        return None


def _is_rate_limit_error(exc: Exception) -> bool:
    txt = f"{type(exc).__name__}: {exc}".lower()
    return any(tok in txt for tok in ("429", "rate_limit", "rate limit", "too many requests", "tpm"))


def _build_judge_llm(settings: Settings):
    from langchain_openai import ChatOpenAI

    # Reasoning models such as Groq `openai/gpt-oss-120b` share `max_tokens` across
    # internal reasoning tokens and final structured JSON output. Using `reasoning_effort="low"`
    # with `max_tokens=6144` prevents `LLMDidNotFinishException` on Faithfulness statement
    # decomposition/verification while staying friendly to Groq's free-tier TPM budget.
    if settings.llm_provider == "groq":
        extra_body = {"reasoning_effort": "low"} if "gpt-oss" in settings.groq_model.lower() else {}
        return ChatOpenAI(
            model=settings.groq_model,
            base_url=settings.groq_base_url,
            api_key=settings.groq_api_key,
            temperature=0.0,
            max_tokens=6144,
            timeout=max(settings.llm_timeout_seconds, 120.0),
            max_retries=2,
            extra_body=extra_body,
        )
    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key or "not-needed-local",
        temperature=0.0,
        max_tokens=4096,
        timeout=max(settings.llm_timeout_seconds, 120.0),
        max_retries=2,
    )


async def _score_single_cell(
    metric: Any,
    sample: Any,
    max_attempts: int = 3,
    base_backoff_seconds: float = 8.0,
) -> tuple[float | None, dict[str, str] | None]:
    """Score one `(sample, metric)` cell, retrying rate limits and capturing exact errors."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            raw_val = await metric.single_turn_ascore(sample)
            cleaned = _clean_score(raw_val)
            if cleaned is not None:
                return cleaned, None
            return None, {
                "error_type": "InvalidMetricOutput",
                "message": f"RAGAS returned non-finite/empty score ({raw_val!r}).",
            }
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts and _is_rate_limit_error(exc):
                wait_s = base_backoff_seconds * attempt
                await asyncio.sleep(wait_s)
                continue
            break

    err_type = type(last_exc).__name__ if last_exc else "UnknownError"
    err_msg = scrub_text(str(last_exc) if last_exc else "Metric evaluation failed.")
    # Keep error message concise and safe for JSON/UI display
    if len(err_msg) > 360:
        err_msg = err_msg[:357].rstrip() + "..."
    return None, {"error_type": err_type, "message": err_msg}


def _aggregate_ragas_results(
    raw_records: list[dict[str, Any]],
    per_q_scores: list[dict[str, float | None]],
    per_q_errors: list[dict[str, dict[str, str]]],
    generation_errors: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, float | None], dict[str, int], dict[str, int], list[dict[str, str]], str]:
    """Aggregate per-question scores & errors honestly (null is never treated as 0)."""
    per_question: list[dict[str, Any]] = []
    buckets: dict[str, list[float]] = {k: [] for k in METRIC_KEYS}
    valid_counts: dict[str, int] = {k: 0 for k in METRIC_KEYS}
    failed_counts: dict[str, int] = {k: 0 for k in METRIC_KEYS}
    all_errors: list[dict[str, str]] = list(generation_errors)

    for rec, scores, m_errors in zip(raw_records, per_q_scores, per_q_errors):
        for k in METRIC_KEYS:
            val = _clean_score(scores.get(k))
            scores[k] = val
            if val is not None:
                buckets[k].append(val)
                valid_counts[k] += 1
            else:
                failed_counts[k] += 1
                err_info = m_errors.get(k) or {
                    "error_type": "MissingScore",
                    "message": "Metric did not produce a valid numeric score.",
                }
                m_errors[k] = err_info
                all_errors.append(
                    {
                        "question_id": rec["id"],
                        "metric": k,
                        "error_type": err_info["error_type"],
                        "message": err_info["message"],
                    }
                )
        per_question.append({**rec, "scores": scores, "metric_errors": m_errors})

    summary_metrics: dict[str, float | None] = {
        k: (round(sum(vals) / len(vals), 4) if vals else None) for k, vals in buckets.items()
    }

    total_expected = len(raw_records) * len(METRIC_KEYS)
    total_valid = sum(valid_counts.values())
    if total_valid == total_expected and total_expected > 0 and not all_errors:
        status = "completed"
    elif total_valid > 0:
        status = "partial"
    else:
        status = "failed"

    return per_question, summary_metrics, valid_counts, failed_counts, all_errors, status


def run_ragas_evaluation(
    dataset_path: Path | None = None,
    output_path: Path | None = None,
    delay_seconds: float = 3.0,
    max_cases: int | None = None,
) -> dict[str, Any]:
    """Execute real RAGAS evaluation over grounded fictional dairy RAG cases and save JSON report."""
    from ragas import RunConfig, SingleTurnSample
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    ds_path = dataset_path or (ROOT / "eval" / "eval_dataset.json")
    out_path = output_path or RESULTS_PATH
    dataset_raw = json.loads(ds_path.read_text(encoding="utf-8"))
    grounded_cases = [
        c for c in dataset_raw.get("rag_cases", []) if not c.get("expect_insufficient_evidence")
    ]
    if max_cases is not None:
        grounded_cases = grounded_cases[:max_cases]

    base_settings = Settings()
    if base_settings.llm_provider == "demo":
        raise RuntimeError(
            "RAGAS requires an LLM judge (e.g., LLM_PROVIDER=groq with GROQ_API_KEY in .env). "
            "Current LLM_PROVIDER is 'demo'."
        )

    with tempfile.TemporaryDirectory(prefix="routewise_ragas_") as tmpdir:
        tmp = Path(tmpdir)
        eval_settings = base_settings.model_copy(
            update={
                "storage_backend": "sqlite",
                "sqlite_db_path": str(tmp / "ragas.db"),
                "vector_store_backend": "local",
                "local_vector_index_path": str(tmp / "ragas_index.json"),
                "cache_backend": "memory",
                "semantic_cache_enabled": False,
                "langsmith_tracing": False,
                # Keep generation and evaluation aligned on the same top_k=3 passages
                # and avoid mid-sentence answer truncation during synthesis.
                "rag_top_k": 3,
                "llm_max_tokens": 1100,
            }
        )
        container = build_container(settings=eval_settings, auto_bootstrap=True)
        if not container.llm_gateway.is_llm_enabled:
            raise RuntimeError(
                f"Configured LLM provider '{eval_settings.llm_provider}' is not active "
                f"({container.llm_gateway.fallback_reason or 'missing API key'}). "
                "Set a valid GROQ_API_KEY in your local .env or GitHub Actions secret."
            )

        # Wrap compliance_tool.run so we capture the EXACT retrieved passages passed to
        # the LLM when generating each answer (zero divergence between generation & eval).
        captured_contexts: list[str] = []
        original_compliance_run = container.orchestrator.compliance_tool.run

        def _capturing_compliance_run(query: str, top_k: int | None = None) -> dict[str, Any]:
            out = original_compliance_run(query=query, top_k=top_k)
            captured_contexts.clear()
            captured_contexts.extend(p["text"] for p in out.get("passages", []) if p.get("text"))
            return out

        container.orchestrator.compliance_tool.run = _capturing_compliance_run  # type: ignore[method-assign]

        samples: list[SingleTurnSample] = []
        raw_records: list[dict[str, Any]] = []
        generation_errors: list[dict[str, str]] = []

        for idx, case in enumerate(grounded_cases):
            question = case["question"]
            reference = case["reference_answer"]
            if idx > 0 and delay_seconds > 0:
                time.sleep(delay_seconds)

            captured_contexts.clear()
            context_source = "exact_orchestrator_context"
            try:
                resp = container.orchestrator.run(
                    ChatRequest(
                        message=question,
                        tenant_id="tenant-acme",
                        user_id="alice-ops",
                        bypass_cache=True,
                    )
                )
                answer_text = resp.answer
                citations = [c.model_dump() for c in resp.citations]
                if captured_contexts:
                    contexts = list(captured_contexts)
                else:
                    # Only if the orchestrator did not invoke compliance_rag_tool
                    context_source = "fallback_direct_retrieve"
                    ret = container.retriever.retrieve(question, top_k=eval_settings.rag_top_k)
                    contexts = [h.chunk.text for h in ret.hits]
            except Exception as exc:
                generation_errors.append(
                    {
                        "question_id": case["id"],
                        "metric": "generation",
                        "error_type": type(exc).__name__,
                        "message": scrub_text(str(exc))[:360],
                    }
                )
                contexts = []
                answer_text = ""
                citations = []
                context_source = "generation_failed"

            samples.append(
                SingleTurnSample(
                    user_input=question,
                    response=answer_text,
                    retrieved_contexts=contexts or ["No context retrieved."],
                    reference=reference,
                )
            )
            raw_records.append(
                {
                    "id": case["id"],
                    "question": question,
                    "reference_answer": reference,
                    "generated_answer": scrub_text(answer_text),
                    "context_source": context_source,
                    "context_chunks_count": len(contexts),
                    "retrieved_contexts": [scrub_text(c[:500]) for c in contexts],
                    "citations": citations,
                }
            )

        judge_llm = LangchainLLMWrapper(_build_judge_llm(eval_settings))
        lc_embeddings = LangchainEmbeddingsWrapper(
            RouteWiseLangChainEmbeddings(container.embedder)
        )
        run_config = RunConfig(
            timeout=120,
            max_retries=2,
            max_wait=30,
            max_workers=1,
        )

        metric_map: list[tuple[str, Any]] = [
            ("context_precision", LLMContextPrecisionWithReference(llm=judge_llm)),
            ("context_recall", LLMContextRecall(llm=judge_llm)),
            ("faithfulness", Faithfulness(llm=judge_llm)),
            (
                "answer_relevancy",
                ResponseRelevancy(llm=judge_llm, embeddings=lc_embeddings, strictness=1),
            ),
        ]
        for _, metric_obj in metric_map:
            if hasattr(metric_obj, "init"):
                metric_obj.init(run_config)

        async def _evaluate_all() -> tuple[list[dict[str, float | None]], list[dict[str, dict[str, str]]]]:
            all_scores: list[dict[str, float | None]] = []
            all_m_errors: list[dict[str, dict[str, str]]] = []
            for s_idx, sample in enumerate(samples):
                q_scores: dict[str, float | None] = {}
                q_errors: dict[str, dict[str, str]] = {}
                for m_idx, (m_key, metric_obj) in enumerate(metric_map):
                    if (s_idx > 0 or m_idx > 0) and delay_seconds > 0:
                        await asyncio.sleep(delay_seconds)
                    score, err = await _score_single_cell(
                        metric=metric_obj,
                        sample=sample,
                        max_attempts=3,
                        base_backoff_seconds=max(delay_seconds * 2.5, 6.0),
                    )
                    q_scores[m_key] = score
                    if err is not None:
                        q_errors[m_key] = err
                all_scores.append(q_scores)
                all_m_errors.append(q_errors)
            return all_scores, all_m_errors

        per_q_scores, per_q_errors = asyncio.run(_evaluate_all())

    (
        per_question,
        summary_metrics,
        valid_counts,
        failed_counts,
        eval_errors,
        status,
    ) = _aggregate_ragas_results(raw_records, per_q_scores, per_q_errors, generation_errors)

    exact_aligned_count = sum(
        1 for r in per_question if r.get("context_source") == "exact_orchestrator_context"
    )
    model_label = (
        eval_settings.groq_model
        if eval_settings.llm_provider == "groq"
        else eval_settings.llm_model
    )
    report: dict[str, Any] = {
        "evaluation_type": "ragas",
        "is_real_ragas_run": True,
        "status": status,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "is_fictional_dataset": True,
        "domain": "maritime_dairy_cold_chain_fictional",
        "dataset_size": len(raw_records),
        "llm_provider": eval_settings.llm_provider,
        "llm_model": model_label,
        "judge_model": f"{eval_settings.llm_provider}:{model_label}",
        "judge_config": {
            "max_tokens": 6144 if eval_settings.llm_provider == "groq" else 4096,
            "reasoning_effort": (
                "low"
                if eval_settings.llm_provider == "groq" and "gpt-oss" in model_label.lower()
                else "default"
            ),
            "delay_seconds": delay_seconds,
            "rag_top_k": eval_settings.rag_top_k,
        },
        "context_alignment": {
            "uses_exact_model_contexts": exact_aligned_count == len(per_question) and len(per_question) > 0,
            "exact_aligned_questions": exact_aligned_count,
            "total_questions": len(per_question),
            "explanation": (
                "Captures the exact passages returned by compliance_rag_tool during orchestrator.run() "
                f"(rag_top_k={eval_settings.rag_top_k}) and passes those identical passages to RAGAS."
            ),
        },
        "embedding_provider": container.embedder.provider_name,
        "embedding_dimension": container.embedder.dimension,
        "embedding_note": (
            "Uses RouteWise's zero-download 384-d local HashingEmbedder adapter for Answer Relevance "
            "to avoid multi-GB PyTorch downloads. Switch EMBEDDING_PROVIDER=sentence_transformers "
            "for dense neural embeddings if disk space permits."
            if container.embedder.provider_name == "hashing"
            else f"Uses configured {container.embedder.provider_name} embeddings."
        ),
        "notice": (
            "Results come from a real RAGAS LLM-as-a-judge run over a small fictional maritime dairy "
            "cold-chain dataset. They are for local iteration and interview walkthroughs only — NOT "
            "proof of production performance or real-world regulatory/food-safety accuracy. Null "
            "scores are never treated as zero or as successful evaluations."
        ),
        "summary": summary_metrics,
        "valid_counts": valid_counts,
        "failed_counts": failed_counts,
        "errors": eval_errors,
        "per_question_results": per_question,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RouteWise AI RAGAS evaluation.")
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=3.0,
        help="Pause between Groq calls to stay within free-tier TPM/RPM limits.",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Optional limit on number of grounded RAG cases to evaluate.",
    )
    args = parser.parse_args()

    try:
        report = run_ragas_evaluation(
            delay_seconds=args.delay_seconds,
            max_cases=args.max_cases,
        )
    except Exception as exc:
        print(f"RAGAS evaluation could not run: {scrub_text(str(exc))}", file=sys.stderr)
        sys.exit(1)

    s = report["summary"]
    vc = report["valid_counts"]
    n = report["dataset_size"]
    print("\n=== RouteWise AI RAGAS Evaluation Summary ===")
    print(f"Status             : {report['status']} (real RAGAS run)")
    print(f"Model / Judge      : {report['judge_model']}")
    print(f"Embedding Adapter  : {report['embedding_provider']} ({report['embedding_dimension']}-d)")
    print(f"Context Alignment  : {report['context_alignment']['exact_aligned_questions']}/{n} exact model contexts")
    print(f"Dataset Size       : {n} fictional maritime dairy grounded Q&A cases")
    for key, label in [
        ("context_precision", "Context Precision"),
        ("context_recall", "Context Recall   "),
        ("faithfulness", "Faithfulness     "),
        ("answer_relevancy", "Answer Relevance "),
    ]:
        val_txt = f"{s[key]:.4f}" if s[key] is not None else "N/A (failed)"
        print(f"{label} : {val_txt}  ({vc[key]}/{n} scored)")
    if report["errors"]:
        print(f"Errors ({len(report['errors'])})        :")
        for e in report["errors"]:
            print(f"  - [{e['question_id']} / {e['metric']}] {e['error_type']}: {e['message']}")
    print(f"Saved report       : {RESULTS_PATH}\n")

    if report["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()
