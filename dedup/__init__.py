"""
customer360.dedup — 3-stage Customer/Entity Deduplication System.

Stage 1  stage1_tfidf.py      Traditional NLP baseline (TF-IDF cosine + Levenshtein)
Stage 2  stage2_clustering.py Embedding-based clustering (sentence-transformers / DBSCAN)
Stage 3  stage3_llm_resolver.py LLM-grounded resolution for borderline pairs

Entry point: run_dedup.py (project root) for a full end-to-end demo.
"""

from .synthetic_entities import EntityRecord, generate_entities, load_or_create_table
from .stage1_tfidf import Stage1Pair, run_stage1, evaluate_stage1
from .stage2_clustering import Stage2Result, Stage2Summary, run_stage2, evaluate_stage2
from .stage3_llm_resolver import Resolution, run_stage3, evaluate_stage3

__all__ = [
    "EntityRecord",
    "generate_entities",
    "load_or_create_table",
    "Stage1Pair",
    "run_stage1",
    "evaluate_stage1",
    "Stage2Result",
    "Stage2Summary",
    "run_stage2",
    "evaluate_stage2",
    "Resolution",
    "run_stage3",
    "evaluate_stage3",
]
