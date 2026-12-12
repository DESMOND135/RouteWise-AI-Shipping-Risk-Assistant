"""Optional RAGAS evaluation runner using a LOCAL Ollama LLM (no paid API required).

Why optional?
- RAGAS uses an LLM-as-a-judge (faithfulness, answer relevancy, context recall),
  which requires either a local model (e.g., Ollama `llama3.2:3b` or `qwen2.5:7b`)
  or an external API.
- Basic offline evaluation (`python -m eval.run_eval`) works with ZERO LLM downloads.

Prerequisites to run this optional script:
1. Install optional extras: `pip install -e ".[ragas,embeddings]"`
2. Start local Ollama and pull a chat model: `ollama pull llama3.2:3b`
3. Set `LLM_PROVIDER=ollama` in `.env` and run:
       python -m eval.run_ragas_optional
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    try:
        from datasets import Dataset
        from langchain_openai import ChatOpenAI
        from ragas import evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import context_precision, faithfulness
    except ImportError as exc:
        print(
            "Optional RAGAS dependencies are not installed.\n"
            "Install them with: pip install 'ragas>=0.2.0,<0.3.0' 'datasets>=3.0.0,<4.0.0'\n"
            f"Missing module: {exc}"
        )
        sys.exit(1)

    from routewise.api.dependencies import build_container
    from routewise.config import get_settings
    from routewise.schemas import ChatRequest

    settings = get_settings()
    if settings.llm_provider == "demo":
        print(
            "RAGAS LLM-as-a-judge requires a local LLM (e.g., LLM_PROVIDER=ollama) "
            "or OpenAI-compatible endpoint. Set LLM_PROVIDER=ollama in .env first."
        )
        sys.exit(1)

    container = build_container(settings=settings, auto_bootstrap=True)
    ds_raw = json.loads((ROOT / "eval" / "eval_dataset.json").read_text(encoding="utf-8"))

    rows = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    for case in ds_raw["rag_cases"]:
        if case.get("expect_insufficient_evidence"):
            continue
        resp = container.orchestrator.run(
            ChatRequest(message=case["question"], bypass_cache=True)
        )
        ret = container.retriever.retrieve(case["question"])
        rows["question"].append(case["question"])
        rows["answer"].append(resp.answer)
        rows["contexts"].append([h.chunk.text for h in ret.hits] or [""])
        rows["ground_truth"].append(case["reference_answer"])

    judge_llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key or "not-needed-local",
            temperature=0.0,
        )
    )
    dataset = Dataset.from_dict(rows)
    result = evaluate(dataset, metrics=[faithfulness, context_precision], llm=judge_llm)
    print("RAGAS local evaluation results:")
    print(result)


if __name__ == "__main__":
    main()
