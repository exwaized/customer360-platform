"""
Stage 2 — Embedding-based Clustering.

Encodes each entity record as a dense vector and uses DBSCAN to discover
clusters of near-duplicate entities without needing to specify the number
of clusters in advance.

Dependency chain (graceful fallback at each step):
  1. sentence-transformers + scikit-learn  →  full semantic clustering
  2. scikit-learn only                     →  DBSCAN on Stage-1 TF-IDF vectors
  3. neither installed                     →  connected-components fallback
     using Stage-1 pair scores (no clustering library required)

The fallback chain ensures the pipeline always produces *some* output even
in bare environments, while rewarding installations that have the full stack.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Sequence

from .synthetic_entities import EntityRecord
from .stage1_tfidf import Stage1Pair, normalize

# ---------------------------------------------------------------------------
# Optional imports
# ---------------------------------------------------------------------------

try:
    from sentence_transformers import SentenceTransformer as _ST
    _HAS_ST = True
except ImportError:
    _HAS_ST = False

try:
    from sklearn.cluster import DBSCAN as _DBSCAN
    from sklearn.preprocessing import normalize as _sk_normalize
    import numpy as _np
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False


# ---------------------------------------------------------------------------
# Embedding strategies
# ---------------------------------------------------------------------------

def _entity_text(rec: EntityRecord) -> str:
    return f"{rec.name}, {rec.company}, {rec.city}"


def embed_with_sentence_transformers(
    records: Sequence[EntityRecord],
    model_name: str = "all-MiniLM-L6-v2",
) -> list[list[float]]:
    """Dense 384-dim embeddings via sentence-transformers."""
    model = _ST(model_name)
    texts = [_entity_text(r) for r in records]
    embeddings = model.encode(texts, show_progress_bar=False, batch_size=64)
    return embeddings.tolist()


def embed_with_tfidf(records: Sequence[EntityRecord]) -> list[dict[str, float]]:
    """
    Sparse TF-IDF vectors as a fallback.  Returns a list of dicts mapping
    term → weight.  Used when sentence-transformers is not installed.
    """
    import math
    from collections import Counter

    all_texts = [_entity_text(r) for r in records]
    token_lists = [normalize(t).split() for t in all_texts]
    N = len(token_lists)
    df: Counter = Counter()
    for tokens in token_lists:
        df.update(set(tokens))
    idf = {t: math.log((N + 1) / (n + 1)) + 1 for t, n in df.items()}

    vectors = []
    for tokens in token_lists:
        n = len(tokens)
        tf = Counter(tokens)
        vec = {t: (c / n) * idf.get(t, 0.0) for t, c in tf.items()} if n else {}
        vectors.append(vec)
    return vectors


def _cosine_sparse(v1: dict, v2: dict) -> float:
    dot = sum(v1.get(t, 0.0) * v2.get(t, 0.0) for t in v1)
    m1 = math.sqrt(sum(x * x for x in v1.values()))
    m2 = math.sqrt(sum(x * x for x in v2.values()))
    return dot / (m1 * m2) if m1 and m2 else 0.0


# ---------------------------------------------------------------------------
# Clustering backends
# ---------------------------------------------------------------------------

def _cluster_dbscan_dense(
    embeddings: list[list[float]],
    eps: float = 0.25,
    min_samples: int = 2,
) -> list[int]:
    """DBSCAN on L2-normalised dense embeddings (cosine distance = 1 - cosine_sim)."""
    arr = _np.array(embeddings, dtype=_np.float32)
    arr = _sk_normalize(arr)
    labels = _DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit_predict(arr)
    return labels.tolist()


def _cluster_dbscan_sparse(
    vectors: list[dict],
    eps: float = 0.45,
    min_samples: int = 2,
) -> list[int]:
    """DBSCAN on sparse TF-IDF vectors using precomputed cosine distance."""
    n = len(vectors)
    dist = _np.zeros((n, n), dtype=_np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            sim = _cosine_sparse(vectors[i], vectors[j])
            d = 1.0 - sim
            dist[i, j] = d
            dist[j, i] = d
    labels = _DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed").fit_predict(dist)
    return labels.tolist()


def _cluster_connected_components(
    n: int,
    pairs: list[Stage1Pair],
    threshold: float = 0.60,
) -> list[int]:
    """
    Pure-Python fallback: build a graph from high-confidence Stage-1 pairs
    and return connected-component labels (no clustering library needed).
    """
    id_to_idx: dict[str, int] = {}
    # pairs reference entity_ids; rebuild index mapping
    # We'll use external index mapping from caller
    adj: dict[int, set[int]] = defaultdict(set)

    # pairs store entity_id strings; we need position indices
    # This function is called with (n, pairs) where pairs already use indices
    for p in pairs:
        if p.combined_score >= threshold:
            adj[p.id1].add(p.id2)   # type: ignore[arg-type]
            adj[p.id2].add(p.id1)   # type: ignore[arg-type]

    # Simple BFS
    visited: dict = {}
    cluster_id = 0
    all_nodes = set(range(n))

    def _bfs(start):
        nonlocal cluster_id
        q = [start]
        while q:
            node = q.pop()
            if node in visited:
                continue
            visited[node] = cluster_id
            for nb in adj.get(node, set()):  # type: ignore[call-overload]
                if nb not in visited:
                    q.append(nb)

    for node in all_nodes:
        if node not in visited:
            _bfs(node)
            cluster_id += 1

    return [visited[i] for i in range(n)]


# ---------------------------------------------------------------------------
# Public result type
# ---------------------------------------------------------------------------

@dataclass
class Stage2Result:
    entity_id:   str
    true_id:     str
    cluster_id:  int    # -1 = noise (DBSCAN outlier, not in any cluster)
    source:      str


@dataclass
class Stage2Summary:
    n_records:        int
    n_clusters:       int
    n_noise:          int
    method:           str
    clusters:         dict[int, list[str]] = field(default_factory=dict)  # cluster_id → [entity_ids]
    silhouette_score: float | None = None


# ---------------------------------------------------------------------------
# Silhouette score (sklearn optional)
# ---------------------------------------------------------------------------

def _silhouette(embeddings: list, labels: list[int]) -> float | None:
    if not _HAS_SKLEARN:
        return None
    from sklearn.metrics import silhouette_score
    import numpy as np
    unique = set(labels)
    if len(unique) < 2 or -1 in unique and len(unique) < 3:
        return None
    arr = np.array(embeddings, dtype=np.float32)
    lbl = np.array(labels)
    mask = lbl != -1
    if mask.sum() < 2:
        return None
    try:
        return float(silhouette_score(arr[mask], lbl[mask], metric="cosine"))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_stage2(
    records: Sequence[EntityRecord],
    stage1_pairs: list[Stage1Pair] | None = None,
    eps: float = 0.30,
    min_samples: int = 2,
) -> tuple[list[Stage2Result], Stage2Summary]:
    """
    Cluster entity records by semantic similarity.

    Args:
        records: entity records to cluster
        stage1_pairs: Stage 1 output (used by connected-components fallback)
        eps: DBSCAN neighbourhood radius (cosine distance)
        min_samples: minimum cluster size

    Returns:
        (list[Stage2Result], Stage2Summary)
    """
    recs = list(records)
    n = len(recs)
    silhouette: float | None = None
    embeddings = None

    if _HAS_ST and _HAS_SKLEARN:
        method = "sentence-transformers + DBSCAN"
        embeddings = embed_with_sentence_transformers(recs)
        labels = _cluster_dbscan_dense(embeddings, eps=eps, min_samples=min_samples)
        silhouette = _silhouette(embeddings, labels)

    elif _HAS_SKLEARN:
        method = "TF-IDF + DBSCAN (no sentence-transformers)"
        sparse_vecs = embed_with_tfidf(recs)
        labels = _cluster_dbscan_sparse(sparse_vecs, eps=0.45, min_samples=min_samples)
        silhouette = _silhouette(
            [[v.get(t, 0.0) for t in sorted(sparse_vecs[0])] for v in sparse_vecs],
            labels,
        )

    else:
        method = "connected-components fallback (no sklearn)"
        # Remap entity_ids to indices for the connected-components function
        id_to_idx = {r.entity_id: i for i, r in enumerate(recs)}
        idx_pairs = []
        for p in (stage1_pairs or []):
            if p.id1 in id_to_idx and p.id2 in id_to_idx:
                idx_pairs.append(Stage1Pair(
                    id1=id_to_idx[p.id1],  # type: ignore[arg-type]
                    id2=id_to_idx[p.id2],
                    tfidf_score=p.tfidf_score,
                    lev_score=p.lev_score,
                    combined_score=p.combined_score,
                ))
        labels = _cluster_connected_components(n, idx_pairs)
        # Mark singletons as noise (-1) to match DBSCAN semantics
        from collections import Counter
        cnt = Counter(labels)
        labels = [lbl if cnt[lbl] > 1 else -1 for lbl in labels]

    results = [
        Stage2Result(
            entity_id=recs[i].entity_id,
            true_id=recs[i].true_id,
            cluster_id=labels[i],
            source=recs[i].source,
        )
        for i in range(n)
    ]

    # Build cluster map
    clusters: dict[int, list[str]] = defaultdict(list)
    for r in results:
        if r.cluster_id != -1:
            clusters[r.cluster_id].append(r.entity_id)

    unique_clusters = {c for c in labels if c != -1}
    summary = Stage2Summary(
        n_records=n,
        n_clusters=len(unique_clusters),
        n_noise=labels.count(-1),
        method=method,
        clusters=dict(clusters),
        silhouette_score=round(silhouette, 3) if silhouette is not None else None,
    )
    return results, summary


def evaluate_stage2(
    results: list[Stage2Result],
    records: Sequence[EntityRecord],
) -> dict:
    """
    Pairwise precision/recall on the clusters found vs. ground truth.
    Two entities are a 'true pair' if they share the same true_id.
    """
    from collections import Counter

    # Pairs within each predicted cluster
    clusters: dict[int, list[str]] = defaultdict(list)
    id_to_true = {r.entity_id: r.true_id for r in records}
    for res in results:
        if res.cluster_id != -1:
            clusters[res.cluster_id].append(res.entity_id)

    predicted_pairs: set[tuple[str, str]] = set()
    for grp in clusters.values():
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                predicted_pairs.add((min(grp[i], grp[j]), max(grp[i], grp[j])))

    true_counts = Counter(r.true_id for r in records)
    total_true_pairs = sum(n * (n - 1) // 2 for n in true_counts.values() if n > 1)

    tp = sum(
        1 for a, b in predicted_pairs
        if id_to_true[a] == id_to_true[b]
    )
    p = len(predicted_pairs)
    precision = tp / p if p else 0.0
    recall = tp / total_true_pairs if total_true_pairs else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "predicted_pairs":  p,
        "true_positives":   tp,
        "total_true_pairs": total_true_pairs,
        "precision":        round(precision, 3),
        "recall":           round(recall, 3),
        "f1":               round(f1, 3),
    }


if __name__ == "__main__":
    from .synthetic_entities import generate_entities
    from .stage1_tfidf import run_stage1

    recs = generate_entities()
    pairs = run_stage1(recs)
    results, summary = run_stage2(recs, stage1_pairs=pairs)
    metrics = evaluate_stage2(results, recs)

    print(f"Stage 2 — Embedding Clustering ({summary.method})")
    print(f"  Records:   {summary.n_records}")
    print(f"  Clusters:  {summary.n_clusters}  (noise: {summary.n_noise})")
    if summary.silhouette_score is not None:
        print(f"  Silhouette: {summary.silhouette_score:.3f}")
    print(f"  Precision: {metrics['precision']:.1%}")
    print(f"  Recall:    {metrics['recall']:.1%}")
    print(f"  F1:        {metrics['f1']:.1%}")
