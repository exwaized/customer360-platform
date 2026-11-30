"""
Stage 3 — LLM-Grounded Entity Resolution.

Takes the borderline candidate pairs from Stage 1 (combined_score 0.65–0.92)
and asks an LLM to make the final same/different/needs-review decision using
a structured prompt with explicit entity field comparisons.

Dependency chain:
  1. OPENAI_API_KEY set + openai installed  →  gpt-4o-mini (cheap, fast)
  2. ANTHROPIC_API_KEY set + anthropic installed →  claude-haiku-3-5 (fallback)
  3. Neither available                      →  rule-based mock resolver
     (useful for demos / CI without API keys)

The mock resolver uses the Stage 1 scores plus email-exact-match to simulate
what a real LLM would decide — good enough to show the pipeline end-to-end.
"""

from __future__ import annotations

import os
import re
import textwrap
from dataclasses import dataclass
from typing import Sequence

from .synthetic_entities import EntityRecord
from .stage1_tfidf import Stage1Pair

# ---------------------------------------------------------------------------
# Optional SDK imports
# ---------------------------------------------------------------------------

try:
    import openai as _openai
    _HAS_OPENAI = True
except ImportError:
    _HAS_OPENAI = False

try:
    import anthropic as _anthropic
    _HAS_ANTHROPIC = True
except ImportError:
    _HAS_ANTHROPIC = False


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class Resolution:
    id1: str
    id2: str
    decision: str           # "same" | "different" | "review"
    confidence: float       # 0.0 – 1.0
    reasoning: str
    resolved_by: str        # "openai" | "anthropic" | "mock"


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _build_prompt(rec1: EntityRecord, rec2: EntityRecord) -> str:
    return textwrap.dedent(f"""
        You are an entity resolution expert. Decide whether the two customer
        records below refer to the same real-world person/company.

        Record A:
          Name:    {rec1.name}
          Company: {rec1.company}
          Email:   {rec1.email}
          City:    {rec1.city}
          Source:  {rec1.source}

        Record B:
          Name:    {rec2.name}
          Company: {rec2.company}
          Email:   {rec2.email}
          City:    {rec2.city}
          Source:  {rec2.source}

        Reply with EXACTLY one JSON object (no markdown):
        {{"decision": "<same|different|review>", "confidence": <0.0-1.0>, "reasoning": "<one sentence>"}}

        Rules:
        - "same"      — high confidence these are the same entity
        - "different" — high confidence these are different entities
        - "review"    — genuinely ambiguous; a human should inspect
    """).strip()


# ---------------------------------------------------------------------------
# Backend resolvers
# ---------------------------------------------------------------------------

def _resolve_openai(
    rec1: EntityRecord,
    rec2: EntityRecord,
    model: str = "gpt-4o-mini",
) -> Resolution:
    client = _openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    prompt = _build_prompt(rec1, rec2)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=120,
    )
    raw = response.choices[0].message.content.strip()
    return _parse_llm_response(raw, rec1.entity_id, rec2.entity_id, "openai")


def _resolve_anthropic(
    rec1: EntityRecord,
    rec2: EntityRecord,
    model: str = "claude-haiku-4-5",
) -> Resolution:
    client = _anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    prompt = _build_prompt(rec1, rec2)
    response = client.messages.create(
        model=model,
        max_tokens=120,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text.strip()
    return _parse_llm_response(raw, rec1.entity_id, rec2.entity_id, "anthropic")


def _parse_llm_response(raw: str, id1: str, id2: str, provider: str) -> Resolution:
    """Parse JSON from LLM response; fall back to regex if needed."""
    import json
    # Strip markdown fences if present
    raw = re.sub(r"```(?:json)?", "", raw).strip("` \n")
    try:
        obj = json.loads(raw)
        decision = obj.get("decision", "review")
        confidence = float(obj.get("confidence", 0.5))
        reasoning = obj.get("reasoning", "")
    except (json.JSONDecodeError, ValueError):
        # Last-resort regex parse
        d_match = re.search(r'"decision"\s*:\s*"(\w+)"', raw)
        c_match = re.search(r'"confidence"\s*:\s*([\d.]+)', raw)
        r_match = re.search(r'"reasoning"\s*:\s*"([^"]+)"', raw)
        decision = d_match.group(1) if d_match else "review"
        confidence = float(c_match.group(1)) if c_match else 0.5
        reasoning = r_match.group(1) if r_match else raw[:100]

    if decision not in ("same", "different", "review"):
        decision = "review"
    confidence = max(0.0, min(1.0, confidence))

    return Resolution(
        id1=id1, id2=id2,
        decision=decision,
        confidence=confidence,
        reasoning=reasoning,
        resolved_by=provider,
    )


def _resolve_mock(
    rec1: EntityRecord,
    rec2: EntityRecord,
    pair: Stage1Pair,
) -> Resolution:
    """
    Rule-based mock — no API key required.

    Logic mirrors what a sensible LLM would do:
    - email exact match → same (emails are highly discriminative)
    - combined_score ≥ 0.90 → same
    - combined_score ≤ 0.40 → different
    - otherwise → review
    """
    email_match = rec1.email.lower() == rec2.email.lower()

    if email_match or pair.combined_score >= 0.90:
        decision = "same"
        confidence = 0.95 if email_match else 0.88
        reasoning = "Email addresses match" if email_match else "Very high name/text similarity"
    elif pair.combined_score <= 0.40:
        decision = "different"
        confidence = 0.90
        reasoning = "Low similarity across all fields"
    else:
        decision = "review"
        confidence = 0.60
        reasoning = f"Moderate similarity (score={pair.combined_score:.2f}); human review recommended"

    return Resolution(
        id1=rec1.entity_id, id2=rec2.entity_id,
        decision=decision,
        confidence=confidence,
        reasoning=reasoning,
        resolved_by="mock",
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_stage3(
    records: Sequence[EntityRecord],
    candidate_pairs: list[Stage1Pair],
    openai_model: str = "gpt-4o-mini",
    anthropic_model: str = "claude-haiku-4-5",
    max_pairs: int = 50,
) -> list[Resolution]:
    """
    Resolve borderline candidate pairs from Stage 1.

    Only pairs with is_borderline=True are sent to the LLM — confident
    matches/non-matches are handled by Stage 1 alone, keeping API costs low.

    Args:
        records: full entity record list (for field lookup)
        candidate_pairs: Stage 1 output
        openai_model: model to use if OpenAI is available
        anthropic_model: model to use if Anthropic is available
        max_pairs: cap on LLM calls (cost control)

    Returns:
        list of Resolution objects for the borderline pairs
    """
    id_to_rec = {r.entity_id: r for r in records}

    borderline = [p for p in candidate_pairs if p.is_borderline][:max_pairs]
    if not borderline:
        return []

    use_openai = _HAS_OPENAI and bool(os.environ.get("OPENAI_API_KEY"))
    use_anthropic = _HAS_ANTHROPIC and bool(os.environ.get("ANTHROPIC_API_KEY"))

    provider = "openai" if use_openai else ("anthropic" if use_anthropic else "mock")

    resolutions: list[Resolution] = []
    for pair in borderline:
        rec1 = id_to_rec.get(pair.id1)
        rec2 = id_to_rec.get(pair.id2)
        if not rec1 or not rec2:
            continue
        try:
            if provider == "openai":
                res = _resolve_openai(rec1, rec2, model=openai_model)
            elif provider == "anthropic":
                res = _resolve_anthropic(rec1, rec2, model=anthropic_model)
            else:
                res = _resolve_mock(rec1, rec2, pair)
        except Exception as exc:
            # Degrade gracefully: treat API errors as "review"
            res = Resolution(
                id1=pair.id1, id2=pair.id2,
                decision="review",
                confidence=0.5,
                reasoning=f"Resolver error: {exc!s}",
                resolved_by="error",
            )
        resolutions.append(res)

    return resolutions


def evaluate_stage3(
    resolutions: list[Resolution],
    records: Sequence[EntityRecord],
) -> dict:
    """
    Precision / recall / F1 on the LLM's 'same' decisions vs. ground truth.
    'review' decisions are excluded from precision/recall (treated as abstentions).
    """
    id_to_true = {r.entity_id: r.true_id for r in records}

    same_decisions = [r for r in resolutions if r.decision == "same"]
    tp = sum(1 for r in same_decisions if id_to_true.get(r.id1) == id_to_true.get(r.id2))
    p_count = len(same_decisions)

    # For recall denominator, only count true duplicates that WERE borderline candidates
    id_pairs_in = {(r.id1, r.id2) for r in resolutions}
    true_in_scope = sum(
        1 for a, b in id_pairs_in
        if id_to_true.get(a) == id_to_true.get(b)
    )

    precision = tp / p_count if p_count else 0.0
    recall = tp / true_in_scope if true_in_scope else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "borderline_pairs":   len(resolutions),
        "same_decisions":     p_count,
        "review_decisions":   sum(1 for r in resolutions if r.decision == "review"),
        "different_decisions": sum(1 for r in resolutions if r.decision == "different"),
        "true_positives":     tp,
        "true_in_scope":      true_in_scope,
        "precision":          round(precision, 3),
        "recall":             round(recall, 3),
        "f1":                 round(f1, 3),
    }


if __name__ == "__main__":
    from .synthetic_entities import generate_entities
    from .stage1_tfidf import run_stage1

    recs = generate_entities()
    pairs = run_stage1(recs)
    resolutions = run_stage3(recs, pairs)
    metrics = evaluate_stage3(resolutions, recs)

    provider = resolutions[0].resolved_by if resolutions else "none"
    print(f"Stage 3 — LLM Resolver ({provider})")
    print(f"  Borderline pairs:    {metrics['borderline_pairs']}")
    print(f"  → same:              {metrics['same_decisions']}")
    print(f"  → review:            {metrics['review_decisions']}")
    print(f"  → different:         {metrics['different_decisions']}")
    print(f"  True positives:      {metrics['true_positives']} / {metrics['true_in_scope']}")
    print(f"  Precision:           {metrics['precision']:.1%}")
    print(f"  Recall:              {metrics['recall']:.1%}")
    print(f"  F1:                  {metrics['f1']:.1%}")
    print()
    for r in resolutions[:5]:
        print(f"  {r.id1} vs {r.id2}  → {r.decision:<10s} ({r.confidence:.0%})  {r.reasoning[:60]}")
