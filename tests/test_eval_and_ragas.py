"""Tests for offline evaluation, RAGAS adapter/error handling, and Evaluation Results UI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from eval.run_eval import run_evaluation
from eval.run_ragas import (
    RouteWiseLangChainEmbeddings,
    _aggregate_ragas_results,
    _clean_score,
    run_ragas_evaluation,
)
from routewise.rag.embeddings import HashingEmbedder


def test_ragas_aggregation_records_errors_and_never_treats_null_as_zero():
    raw_records = [
        {"id": "rag-01", "question": "Q1"},
        {"id": "rag-02", "question": "Q2"},
    ]
    per_q_scores = [
        {
            "context_precision": 1.0,
            "context_recall": 1.0,
            "faithfulness": None,
            "answer_relevancy": 0.6,
        },
        {
            "context_precision": 1.0,
            "context_recall": 1.0,
            "faithfulness": 0.9,
            "answer_relevancy": 0.8,
        },
    ]
    per_q_errors = [
        {
            "faithfulness": {
                "error_type": "LLMDidNotFinishException",
                "message": "Judge hit max_tokens before emitting structured JSON.",
            }
        },
        {},
    ]
    per_q, summary, valid_counts, failed_counts, all_errors, status = _aggregate_ragas_results(
        raw_records, per_q_scores, per_q_errors, generation_errors=[]
    )
    assert status == "partial"
    # Null faithfulness is NOT averaged as 0.0 -> mean of [0.9] is 0.9 with 1/2 scored!
    assert summary["faithfulness"] == 0.9
    assert valid_counts["faithfulness"] == 1
    assert failed_counts["faithfulness"] == 1
    assert per_q[0]["scores"]["faithfulness"] is None
    assert "faithfulness" in per_q[0]["metric_errors"]
    assert len(all_errors) == 1
    assert all_errors[0]["question_id"] == "rag-01"
    assert all_errors[0]["metric"] == "faithfulness"
    assert all_errors[0]["error_type"] == "LLMDidNotFinishException"


def test_ragas_langchain_embeddings_adapter_uses_zero_download_local_embedder():
    embedder = HashingEmbedder(dimension=384)
    adapter = RouteWiseLangChainEmbeddings(embedder)

    q_vec = adapter.embed_query("pasteurized milk sea freight cold-chain temperature")
    doc_vecs = adapter.embed_documents(["0.0C to +4.0C chilled reefer", "HOLD_VET_CERT_MISSING"])
    assert len(q_vec) == 384
    assert len(doc_vecs) == 2
    assert len(doc_vecs[0]) == 384


def test_clean_score_handles_nan_inf_and_none_honestly():
    assert _clean_score(0.87654) == 0.8765
    assert _clean_score(float("nan")) is None
    assert _clean_score(float("inf")) is None
    assert _clean_score(None) is None
    assert _clean_score("not-a-number") is None


def test_ragas_refuses_to_invent_scores_when_demo_mode(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("LLM_PROVIDER", "demo")
    monkeypatch.setenv("GROQ_API_KEY", "")
    with pytest.raises(RuntimeError, match="RAGAS requires an LLM judge"):
        run_ragas_evaluation(output_path=tmp_path / "ragas_out.json")


def test_offline_evaluation_writes_structured_metadata_and_report():
    report = run_evaluation()
    assert report["evaluation_type"] == "offline_deterministic"
    assert report["is_real_ragas_run"] is False
    assert report["is_fictional_dataset"] is True
    assert report["dataset_size"]["total"] >= 15
    assert report["summary"]["tool_selection_accuracy"] == 1.0
    assert report["summary"]["safety_pass_rate"] == 1.0

    saved = Path("eval/results/offline_eval_latest.json")
    assert saved.exists()
    parsed = json.loads(saved.read_text(encoding="utf-8"))
    assert parsed["summary"]["extraction_avg_exact_match"] == 1.0
    assert not math.isnan(parsed["summary"]["rag_pass_rate"])
