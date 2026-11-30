"""
Customer 360 — Entity Deduplication Pipeline (end-to-end demo).

Runs all three deduplication stages in sequence and prints a consolidated
report comparing each stage's precision/recall against the synthetic ground
truth.  No external API keys required — Stage 3 falls back to a rule-based
mock resolver when OPENAI_API_KEY / ANTHROPIC_API_KEY are not set.

Usage:
    python run_dedup.py              # all 3 stages
    python run_dedup.py --stage 1    # Stage 1 only
    python run_dedup.py --persist    # write entity_records table to customer360.db
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup — run from the customer360/ directory (this file's location)
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve()
_ROOT = _HERE.parent   # customer360/ directory
sys.path.insert(0, str(_ROOT.parent))   # so "from customer360.dedup" works from parent

# Support running directly from inside the customer360/ dir too
sys.path.insert(0, str(_ROOT))          # so "from dedup" works from inside

try:
    from dedup import (
        generate_entities,
        load_or_create_table,
        run_stage1,
        evaluate_stage1,
        run_stage2,
        evaluate_stage2,
        run_stage3,
        evaluate_stage3,
    )
except ImportError:
    from customer360.dedup import (
        generate_entities,
        load_or_create_table,
        run_stage1,
        evaluate_stage1,
        run_stage2,
        evaluate_stage2,
        run_stage3,
        evaluate_stage3,
    )

DB_PATH = _ROOT / "customer360.db"


# ---------------------------------------------------------------------------
# Pretty printer helpers
# ---------------------------------------------------------------------------

_LINE = "-" * 68

def _header(title: str) -> None:
    print()
    print(_LINE)
    print(f"  {title}")
    print(_LINE)


def _metrics(label: str, m: dict) -> None:
    print(f"  {'Precision':<18s} {m['precision']:.1%}")
    print(f"  {'Recall':<18s} {m['recall']:.1%}")
    print(f"  {'F1':<18s} {m['f1']:.1%}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Customer 360 entity deduplication")
    parser.add_argument(
        "--stage", type=int, choices=[1, 2, 3],
        help="Run only the given stage (default: all three)"
    )
    parser.add_argument(
        "--persist", action="store_true",
        help="Write entity_records table to customer360.db"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Print sample pairs / clusters"
    )
    args = parser.parse_args()

    # -----------------------------------------------------------------
    # Data generation
    # -----------------------------------------------------------------
    _header("CUSTOMER 360 - Entity Deduplication Pipeline")
    if args.persist:
        print(f"  Persisting to {DB_PATH}")
        records = load_or_create_table(DB_PATH)
    else:
        records = generate_entities()

    from collections import Counter
    true_counts = Counter(r.true_id for r in records)
    n_dupes = sum(1 for n in true_counts.values() if n > 1)
    total_true_pairs = sum(n * (n - 1) // 2 for n in true_counts.values() if n > 1)

    print(f"  Total records:         {len(records)}")
    print(f"  Canonical entities:    {len(true_counts)}")
    print(f"  Entities with dupes:   {n_dupes}")
    print(f"  True duplicate pairs:  {total_true_pairs}")

    # -----------------------------------------------------------------
    # Stage 1 — TF-IDF + Levenshtein
    # -----------------------------------------------------------------
    if args.stage is None or args.stage >= 1:
        _header("STAGE 1 - Traditional NLP Baseline (TF-IDF + Levenshtein)")
        t0 = time.perf_counter()
        pairs = run_stage1(records)
        elapsed = time.perf_counter() - t0
        metrics1 = evaluate_stage1(pairs, records)

        print(f"  Candidate pairs found: {metrics1['detected_pairs']}")
        print(f"  Time:                  {elapsed * 1000:.1f} ms")
        _metrics("Stage 1", metrics1)

        confident_matches    = sum(1 for p in pairs if p.is_confident_match)
        borderline           = sum(1 for p in pairs if p.is_borderline)
        confident_non_matches = sum(1 for p in pairs if p.is_confident_non_match)
        print()
        print(f"  Pair breakdown:")
        print(f"    Confident match:     {confident_matches}  (score >= 0.92)")
        print(f"    Borderline:          {borderline}  (0.65 - 0.92 -> Stage 3)")
        print(f"    Confident non-match: {confident_non_matches}  (score < 0.35)")

        if args.verbose and pairs:
            print()
            print("  Top-10 candidate pairs:")
            for p in pairs[:10]:
                print(f"    {p.id1} vs {p.id2}  combined={p.combined_score:.3f} "
                      f"(tfidf={p.tfidf_score:.3f} lev={p.lev_score:.3f})")
    else:
        pairs = []

    # -----------------------------------------------------------------
    # Stage 2 — Embedding Clustering
    # -----------------------------------------------------------------
    if args.stage is None or args.stage >= 2:
        _header("STAGE 2 - Embedding Clustering")
        t0 = time.perf_counter()
        results2, summary2 = run_stage2(records, stage1_pairs=pairs)
        elapsed = time.perf_counter() - t0
        metrics2 = evaluate_stage2(results2, records)

        print(f"  Method:                {summary2.method}")
        print(f"  Clusters found:        {summary2.n_clusters}")
        print(f"  Noise (singletons):    {summary2.n_noise}")
        if summary2.silhouette_score is not None:
            print(f"  Silhouette score:      {summary2.silhouette_score:.3f}")
        print(f"  Time:                  {elapsed * 1000:.1f} ms")
        _metrics("Stage 2", metrics2)

        if args.verbose and summary2.clusters:
            print()
            print("  Largest clusters (sample):")
            top = sorted(summary2.clusters.items(), key=lambda x: len(x[1]), reverse=True)[:5]
            id_to_true = {r.entity_id: r.true_id for r in records}
            for cid, members in top:
                trues = {id_to_true[m] for m in members}
                print(f"    Cluster {cid}: {members}  -> true_ids={trues}")
    else:
        results2 = []

    # -----------------------------------------------------------------
    # Stage 3 — LLM Resolver
    # -----------------------------------------------------------------
    if args.stage is None or args.stage == 3:
        _header("STAGE 3 - LLM Entity Resolver")
        t0 = time.perf_counter()
        resolutions = run_stage3(records, pairs if pairs else run_stage1(records))
        elapsed = time.perf_counter() - t0
        metrics3 = evaluate_stage3(resolutions, records)

        provider = resolutions[0].resolved_by if resolutions else "none"
        print(f"  Resolver:              {provider}")
        print(f"  Borderline pairs sent: {metrics3['borderline_pairs']}")
        print(f"  Decisions:")
        print(f"    same:                {metrics3['same_decisions']}")
        print(f"    different:           {metrics3['different_decisions']}")
        print(f"    review (abstain):    {metrics3['review_decisions']}")
        print(f"  Time:                  {elapsed * 1000:.1f} ms")
        _metrics("Stage 3", metrics3)

        if args.verbose and resolutions:
            print()
            print("  Sample resolutions:")
            for r in resolutions[:8]:
                print(f"    {r.id1} vs {r.id2}  -> {r.decision:<10s} "
                      f"({r.confidence:.0%})  {r.reasoning[:55]}")

    # -----------------------------------------------------------------
    # Combined summary
    # -----------------------------------------------------------------
    _header("PIPELINE SUMMARY")

    if args.stage is None:
        print("                       Stage 1   Stage 2   Stage 3")
        print(f"  Precision            "
              f"{metrics1['precision']:.1%}     "
              f"{metrics2['precision']:.1%}     "
              f"{metrics3['precision']:.1%}")
        print(f"  Recall               "
              f"{metrics1['recall']:.1%}     "
              f"{metrics2['recall']:.1%}     "
              f"{metrics3['recall']:.1%}")
        print(f"  F1                   "
              f"{metrics1['f1']:.1%}     "
              f"{metrics2['f1']:.1%}     "
              f"{metrics3['f1']:.1%}")
        print()
        print("  Stage 1: cheap, fast, zero deps - high recall, moderate precision")
        print("  Stage 2: semantic grouping - fewer false positives in clusters")
        print("  Stage 3: LLM review of ambiguous pairs - highest precision")
    print()


if __name__ == "__main__":
    main()
