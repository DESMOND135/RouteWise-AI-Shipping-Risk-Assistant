"""Main RAGAS evaluation workflow for RouteWise AI using the configured LLM (e.g., Groq free tier).

Evaluates all 4 core RAG quality metrics over the real end-to-end RAG pipeline
(actual user questions, generated answers, retrieved PDF contexts, and reference answers):
  1. Context Precision (`llm_context_precision_with_reference`)
  2. Context Recall    (`context_recall`)
  3. Faithfulness      (`faithfulness`)
  4. Answer Relevance  (`answer_relevancy`)

Embedding strategy (zero large downloads):
- `answer_relevancy` requires an embedding model to measure similarity between the user's
  question and reverse-generated questions from the answer.
- By default (`EMBEDDING_PROVIDER=hashing`), we wrap RouteWise's zero-download 384-d
  `HashingEmbedder` as a LangChain `Embeddings` adapter (`RouteWiseLangChainEmbeddings`).
  This avoids multi-gigabyte PyTorch/HuggingFace downloads on disk-constrained machines.
- Trade-off: Hashing embeddings capture word/subword overlap well, but are less expressive
  for pure synonyms than neural embeddings (`sentence_transformers` or `ollama`).

Groq free-tier rate-limit handling:
- Runs RAGAS sequentially (`RunConfig(max_workers=1)`) with configurable spacing between
  samples and `strictness=1` on `ResponseRelevancy` to respect Groq free-tier TPM/RPM caps.
- Never invents scores: any metric or sample that fails or returns NaN is recorded as `null`
  with an explicit `status` (`completed` | `partial` | `failed`) and sanitized error details.

Usage:
    python -m eval.run_ragas
    python -m eval.run_ragas --delay-seconds 3.0
"""

from __future__ import annotations

import argparse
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


def _build_judge_llm(settings: Settings):
    from langchain_openai import ChatOpenAI

    # Note: Reasoning models such as Groq `openai/gpt-oss-120b` spend tokens on internal
    # reasoning before emitting RAGAS structured JSON; max_tokens=2048 avoids
    # LLMDidNotFinishException on Faithfulness statement decomposition.
    if settings.llm_provider == "groq":
        return ChatOpenAI(
            model=settings.groq_model,
            base_url=settings.groq_base_url,
            api_key=settings.groq_api_key,
            temperature=0.0,
            max_tokens=2048,
            timeout=max(settings.llm_timeout_seconds, 90.0),
            max_retries=3,
        )
    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key or "not-needed-local",
        temperature=0.0,
        max_tokens=2048,
        timeout=max(settings.llm_timeout_seconds, 90.0),
        max_retries=3,
    )


def run_ragas_evaluation(
    dataset_path: Path | None = None,
    output_path: Path | None = None,
    delay_seconds: float = 2.0,
    max_cases: int | None = None,
) -> dict[str, Any]:
    """Execute real RAGAS evaluation over grounded RAG cases and save structured JSON report."""
    from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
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
            }
        )
        container = build_container(settings=eval_settings, auto_bootstrap=True)
        if not container.llm_gateway.is_llm_enabled:
            raise RuntimeError(
                f"Configured LLM provider '{eval_settings.llm_provider}' is not active "
                f"({container.llm_gateway.fallback_reason or 'missing API key'}). "
                "Set a valid GROQ_API_KEY in your local .env or GitHub Actions secret."
            )

        samples: list[SingleTurnSample] = []
        raw_records: list[dict[str, Any]] = []
        generation_errors: list[str] = []

        for idx, case in enumerate(grounded_cases):
            question = case["question"]
            reference = case["reference_answer"]
            if idx > 0 and delay_seconds > 0:
                time.sleep(delay_seconds)

            try:
                # Top-2 retrieved passages keep judge prompts concise under Groq's 8K TPM free tier
                ret = container.retriever.retrieve(question, top_k=2)
                contexts = [h.chunk.text for h in ret.hits]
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
            except Exception as exc:
                err_msg = scrub_text(f"{case['id']}: {type(exc).__name__}: {exc}")
                generation_errors.append(err_msg)
                contexts = []
                answer_text = ""
                citations = []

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
                    "retrieved_contexts": [scrub_text(c[:450]) for c in contexts],
                    "citations": citations,
                }
            )

        eval_ds = EvaluationDataset(samples=samples)
        judge_llm = LangchainLLMWrapper(_build_judge_llm(eval_settings))
        lc_embeddings = LangchainEmbeddingsWrapper(
            RouteWiseLangChainEmbeddings(container.embedder)
        )

        # Configure the 4 core RAGAS metrics (strictness=1 keeps Answer Relevance
        # friendly to Groq free-tier RPM/TPM budgets)
        metrics = [
            LLMContextPrecisionWithReference(llm=judge_llm),
            LLMContextRecall(llm=judge_llm),
            Faithfulness(llm=judge_llm),
            ResponseRelevancy(llm=judge_llm, embeddings=lc_embeddings, strictness=1),
        ]

        # Sequential execution avoids free-tier 429 burst throttling on Groq
        run_config = RunConfig(
            timeout=90,
            max_retries=3,
            max_wait=30,
            max_workers=1,
        )

        eval_errors: list[str] = list(generation_errors)
        df_rows: list[dict[str, Any]] = []
        try:
            result = evaluate(
                dataset=eval_ds,
                metrics=metrics,
                run_config=run_config,
                raise_exceptions=False,
                show_progress=False,
            )
            df = result.to_pandas()
            df_rows = df.to_dict(orient="records")
        except Exception as exc:
            eval_errors.append(scrub_text(f"RAGAS evaluate failed ({type(exc).__name__}): {exc}"))

    # Map RAGAS DataFrame columns cleanly to our 4 canonical metric keys
    metric_aliases = {
        "context_precision": ["llm_context_precision_with_reference", "context_precision"],
        "context_recall": ["context_recall"],
        "faithfulness": ["faithfulness"],
        "answer_relevancy": ["answer_relevancy", "response_relevancy"],
    }

    per_question: list[dict[str, Any]] = []
    buckets: dict[str, list[float]] = {k: [] for k in metric_aliases}
    missing_counts: dict[str, int] = {k: 0 for k in metric_aliases}

    for i, rec in enumerate(raw_records):
        row = df_rows[i] if i < len(df_rows) else {}
        scores: dict[str, float | None] = {}
        for canonical, candidates in metric_aliases.items():
            val = None
            for col in candidates:
                if col in row:
                    val = _clean_score(row[col])
                    break
            scores[canonical] = val
            if val is not None:
                buckets[canonical].append(val)
            else:
                missing_counts[canonical] += 1
        per_question.append({**rec, "scores": scores})

    summary_metrics: dict[str, float | None] = {}
    valid_counts: dict[str, int] = {}
    for k, vals in buckets.items():
        summary_metrics[k] = round(sum(vals) / len(vals), 4) if vals else None
        valid_counts[k] = len(vals)

    total_expected = len(raw_records) * len(metric_aliases)
    total_valid = sum(valid_counts.values())
    if total_valid == total_expected and total_expected > 0 and not eval_errors:
        status = "completed"
    elif total_valid > 0:
        status = "partial"
    else:
        status = "failed"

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
        "dataset_size": len(raw_records),
        "llm_provider": eval_settings.llm_provider,
        "llm_model": model_label,
        "judge_model": f"{eval_settings.llm_provider}:{model_label}",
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
            "Results come from a real RAGAS LLM-as-a-judge run over a small fictional compliance "
            "evaluation dataset. Null scores indicate a metric failed or hit provider rate limits."
        ),
        "summary": summary_metrics,
        "valid_counts": valid_counts,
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
        default=2.0,
        help="Pause between RAG generations to stay within Groq free-tier TPM/RPM limits.",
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
    print(f"Dataset Size       : {n} fictional grounded Q&A cases")
    for key, label in [
        ("context_precision", "Context Precision"),
        ("context_recall", "Context Recall   "),
        ("faithfulness", "Faithfulness     "),
        ("answer_relevancy", "Answer Relevance "),
    ]:
        val_txt = f"{s[key]:.4f}" if s[key] is not None else "N/A (failed)"
        print(f"{label} : {val_txt}  ({vc[key]}/{n} scored)")
    if report["errors"]:
        print(f"Errors             : {report['errors']}")
    print(f"Saved report       : {RESULTS_PATH}\n")

    if report["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()
