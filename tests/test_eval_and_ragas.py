"""Tests for offline evaluation, RAGAS adapter/error handling, and Evaluation Results UI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from eval.run_eval import run_evaluation
from eval.run_ragas import RouteWiseLangChainEmbeddings, _clean_score, run_ragas_evaluation
from routewise.rag.embeddings import HashingEmbedder


def test_ragas_langchain_embeddings_adapter_uses_zero_download_local_embedder():
    embedder = HashingEmbedder(dimension=384)
    adapter = RouteWiseLangChainEmbeddings(embedder)

    q_vec = adapter.embed_query("UN3480 lithium battery requirements")
    doc_vecs = adapter.embed_documents(["UN 38.3 test summary", "ISF 10+2 filing"])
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
