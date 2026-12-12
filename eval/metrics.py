"""Standard text & document-extraction evaluation metrics: Exact Match, Token F1, and ANLS.

Why these metrics?
- Exact Match (EM): Strict normalized string equality (ideal for exact regulatory codes,
  HS codes, UN numbers, or structured field extraction).
- Token F1: Harmonic mean of token precision and recall (measures partial overlap on
  longer grounded answers).
- ANLS (Average Normalized Levenshtein Similarity): Standard metric in document AI /
  OCR benchmarks (DocVQA). Scores `1 - edit_distance / max(len(a), len(b))`, applying
  a 0.5 cutoff threshold below which the score becomes 0.0 so completely wrong strings
  do not receive spurious credit.
"""

from __future__ import annotations

import re
from collections import Counter

_PUNCT_RE = re.compile(r"[^\w\s]")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    lowered = (text or "").lower().strip()
    no_punct = _PUNCT_RE.sub(" ", lowered)
    return _SPACE_RE.sub(" ", no_punct).strip()


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if normalize_text(prediction) == normalize_text(reference) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return round(2 * precision * recall / (precision + recall), 4)


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def anls(prediction: str, reference: str, threshold: float = 0.5) -> float:
    """Normalized Levenshtein Similarity with standard DocVQA threshold=0.5."""
    p = normalize_text(prediction)
    r = normalize_text(reference)
    if not p and not r:
        return 1.0
    max_len = max(len(p), len(r))
    if max_len == 0:
        return 1.0
    sim = 1.0 - (levenshtein_distance(p, r) / max_len)
    return round(sim, 4) if sim >= threshold else 0.0
