"""
Stage 1 — Traditional NLP Baseline.

Identifies candidate duplicate pairs using two complementary signals:
  1. TF-IDF cosine similarity on the full entity text (name + company + city)
  2. Levenshtein ratio (via difflib.SequenceMatcher) on the name field only

Both run with zero external dependencies — stdlib only.

Design note: a real pipeline would use a blocking step (e.g. sorted-neighbourhood
or first-n-character prefix) to avoid O(n²) pair comparisons. At demo scale
(≤300 records) brute-force is fine; the blocking threshold comment below marks
where you would add it for production use.
"""

from __future__ import annotations

import difflib
import math
import re
import string
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence

from .synthetic_entities import EntityRecord

# ---------------------------------------------------------------------------
# Stop-words (small subset — enough to suppress noise without a corpus)
# ---------------------------------------------------------------------------
_STOP = frozenset({
    "the", "a", "an", "and", "or", "of", "in", "at", "on", "to", "is",
    "inc", "ltd", "llc", "corp", "co", "group", "solutions", "systems",
    "technologies", "technology", "data", "analytics", "software", "consulting",
})


# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    """Lowercase → strip punctuation → collapse whitespace → remove stopwords."""
    text = text.lower()
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    tokens = [t for t in text.split() if t not in _STOP and len(t) > 1]
    return " ".join(tokens)


def _entity_text(rec: EntityRecord) -> str:
    return f"{rec.name} {rec.company} {rec.city}"


# ---------------------------------------------------------------------------
# TF-IDF cosine similarity
# ---------------------------------------------------------------------------

def _term_freq(tokens: list[str]) -> dict[str, float]:
    n = len(tokens)
    if n == 0:
        return {}
    counts = Counter(tokens)
    return {t: c / n for t, c in counts.items()}


def _build_idf(all_token_lists: list[list[str]]) -> dict[str, float]:
    N = len(all_token_lists)
    df: Counter = Counter()
    for tokens in all_token_lists:
        df.update(set(tokens))
    return {t: math.log((N + 1) / (n + 1)) + 1 for t, n in df.items()}


def _tfidf_vector(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    tf = _term_freq(tokens)
    return {t: tf[t] * idf.get(t, 0.0) for t in tf}


def _cosine(v1: dict[str, float], v2: dict[str, float]) -> float:
    if not v1 or not v2:
        return 0.0
    dot = sum(v1.get(t, 0.0) * v2.get(t, 0.0) for t in v1)
    mag1 = math.sqrt(sum(x * x for x in v1.values()))
    mag2 = math.sqrt(sum(x * x for x in v2.values()))
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot / (mag1 * mag2)


# ---------------------------------------------------------------------------
# Levenshtein ratio (via stdlib difflib)
# ---------------------------------------------------------------------------

def levenshtein_ratio(s1: str, s2: str) -> float:
    """Return edit-distance similarity in [0, 1] using SequenceMatcher."""
    return difflib.SequenceMatcher(None, s1, s2).ratio()


# ---------------------------------------------------------------------------
# Blocking helpers
# ---------------------------------------------------------------------------

def _blocking_key(rec: EntityRecord) -> str:
    """
    Simple prefix block: first 3 chars of normalised name.
    For production, replace with sorted-neighbourhood or LSH.
    """
    norm = normalize(rec.name)
    return norm[:3] if len(norm) >= 3 else norm


# ---------------------------------------------------------------------------
# Public result type
# ---------------------------------------------------------------------------

@dataclass
class Stage1Pair:
    id1: str
    id2: str
    tfidf_score: float
    lev_score: float
    combined_score: float   # max(tfidf, lev_score) — used for escalation thresholds

    @property
    def is_borderline(self) -> bool:
        """Borderline = mid-confidence; sent to Stage 3 LLM resolver."""
        return 0.65 < self.combined_score < 0.92

    @property
    def is_confident_match(self) -> bool:
        return self.combined_score >= 0.92

    @property
    def is_confident_non_match(self) -> bool:
        return self.combined_score < 0.35


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_stage1(
    records: Sequence[EntityRecord],
    tfidf_threshold: float = 0.25,
    lev_threshold: float = 0.60,
) -> list[Stage1Pair]:
    """
    Return all candidate pairs where either TF-IDF cosine ≥ tfidf_threshold
    OR Levenshtein ratio ≥ lev_threshold.

    Args:
        records: entity records to compare
        tfidf_threshold: minimum cosine similarity to flag as candidate
        lev_threshold: minimum Levenshtein ratio on name to flag as candidate

    Returns:
        list of Stage1Pair sorted by combined_score descending
    """
    recs = list(records)
    if len(recs) < 2:
        return []

    # Build TF-IDF vectors
    all_texts = [_entity_text(r) for r in recs]
    all_token_lists = [normalize(t).split() for t in all_texts]
    idf = _build_idf(all_token_lists)
    vectors = [_tfidf_vector(tokens, idf) for tokens in all_token_lists]

    # Build blocking groups to reduce comparisons
    blocks: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(recs):
        blocks[_blocking_key(rec)].append(i)

    # Also add a "catch-all" block so email matches across blocks are caught
    email_blocks: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(recs):
        domain = rec.email.split("@")[-1] if "@" in rec.email else ""
        email_blocks[domain].append(i)

    pairs_seen: set[tuple[int, int]] = set()
    candidates: list[Stage1Pair] = []

    def _compare(i: int, j: int) -> None:
        key = (min(i, j), max(i, j))
        if key in pairs_seen:
            return
        pairs_seen.add(key)

        tfidf = _cosine(vectors[i], vectors[j])
        lev = levenshtein_ratio(
            normalize(recs[i].name),
            normalize(recs[j].name),
        )
        combined = max(tfidf, lev)
        if tfidf >= tfidf_threshold or lev >= lev_threshold:
            candidates.append(Stage1Pair(
                id1=recs[i].entity_id,
                id2=recs[j].entity_id,
                tfidf_score=round(tfidf, 4),
                lev_score=round(lev, 4),
                combined_score=round(combined, 4),
            ))

    # Compare within each name-prefix block
    for block_indices in blocks.values():
        for a in range(len(block_indices)):
            for b in range(a + 1, len(block_indices)):
                _compare(block_indices[a], block_indices[b])

    # Compare within each email-domain block
    for block_indices in email_blocks.values():
        for a in range(len(block_indices)):
            for b in range(a + 1, len(block_indices)):
                _compare(block_indices[a], block_indices[b])

    candidates.sort(key=lambda p: p.combined_score, reverse=True)
    return candidates


def evaluate_stage1(
    pairs: list[Stage1Pair],
    records: Sequence[EntityRecord],
) -> dict:
    """
    Compare detected pairs against ground truth (true_id).
    Returns precision, recall, F1 and counts.
    """
    id_to_true = {r.entity_id: r.true_id for r in records}

    true_positives = sum(
        1 for p in pairs
        if id_to_true[p.id1] == id_to_true[p.id2]
    )
    detected = len(pairs)

    # Total true duplicate pairs in the dataset
    from collections import Counter
    true_counts = Counter(r.true_id for r in records)
    total_true_pairs = sum(
        n * (n - 1) // 2
        for n in true_counts.values()
        if n > 1
    )

    precision = true_positives / detected if detected else 0.0
    recall = true_positives / total_true_pairs if total_true_pairs else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "detected_pairs":    detected,
        "true_positives":    true_positives,
        "total_true_pairs":  total_true_pairs,
        "precision":         round(precision, 3),
        "recall":            round(recall, 3),
        "f1":                round(f1, 3),
    }


if __name__ == "__main__":
    from .synthetic_entities import generate_entities
    recs = generate_entities()
    pairs = run_stage1(recs)
    metrics = evaluate_stage1(pairs, recs)

    print(f"Stage 1 — TF-IDF + Levenshtein baseline")
    print(f"  Records:         {len(recs)}")
    print(f"  Candidate pairs: {metrics['detected_pairs']}")
    print(f"  True positives:  {metrics['true_positives']} / {metrics['total_true_pairs']}")
    print(f"  Precision:       {metrics['precision']:.1%}")
    print(f"  Recall:          {metrics['recall']:.1%}")
    print(f"  F1:              {metrics['f1']:.1%}")
    print()
    print("Top-10 candidate pairs:")
    for p in pairs[:10]:
        print(f"  {p.id1} vs {p.id2}  combined={p.combined_score:.3f}  "
              f"(tfidf={p.tfidf_score:.3f} lev={p.lev_score:.3f})")
