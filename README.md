# Real-Time Customer 360 Platform — Build Log

## Status: Steps 1-7 complete and verified

| Step | What | File |
|---|---|---|
| 1 | Schema — 5 sources + CRM hub | `schema.sql` |
| 2 | Synthetic data — 500 customers, 5 behavioral profiles | `generate_data.py` |
| 3 | Unification layer (UNION ALL down to customer x month) | `queries/01_unification.sql` |
| 4 | Cohort retention grid (date spine + LAG) | `queries/02_cohort_retention.sql` |
| 5 | LTV scoring — RFM (NTILE quintiles) + source diversity | `queries/03_ltv_scoring.sql` |
| 6 | Churn risk score — rules-based, 4-tier | `queries/04_churn_risk_score.sql` |
| 7 | Automation — checkpointed, resumable pipeline runner | `automation/pipeline_runner.py` |

## How to run
```bash
python3 generate_data.py                        # one-time: builds customer360.db
python3 automation/pipeline_runner.py            # fresh run of all 4 steps
python3 automation/pipeline_runner.py --resume   # resume most recent incomplete run
```
Structured logs land in `automation/logs/pipeline.jsonl` (one JSON object
per event — same format as the Distributed Anomaly Detection Engine's logs).

## Verified results (not just written, actually run)
- **Data**: 500 customers, 2,648 transactions, 5,403 events, 1,883 web
  sessions, 783 social, 327 support interactions across 5 behavioral profiles
- **Cohort retention**: date-spine zero-fills confirmed — no missing months
- **LTV**: 114 Champion, 119 Loyal, 67 At Risk, 67 Developing, 133 Lost;
  top Champion ≈ ₹2.3L estimated LTV, Lost customers correctly floor at ₹0
- **Churn risk**: 233 CRITICAL / 42 AT_RISK / 24 MONITOR / 201 HEALTHY —
  CRITICAL customers are almost entirely the early_churner/dabbler profiles
  seeded in step 2, confirming the rules find real signal, not noise
- **Automation crash-recovery test**: seeded a checkpoint table simulating
  a run that failed after step 2, called `--resume`, confirmed it skipped
  the 2 completed steps and only re-executed the 2 remaining ones

## Design decisions worth remembering for interviews

**Data & unification (steps 1-4)**
- Synthetic data has 5 behavioral profiles with decaying activity
  probability, not random noise — a retention curve needs real
  churn/loyalty signal baked in, or the cohort grid is flat and
  uninteresting. Same principle as the Telco-AI-Suite CDR generator.
- Unification = UNION ALL down to `(customer_id, activity_date)`, not a
  wide join. Different sources have different grains (a transaction is
  an event, a web session is a duration) — forcing them into one row
  shape loses information. Normalize to the lowest common denominator
  first, reason on top of that.
- Date spine is what makes "zero activity" a real 0.00% row instead of
  a silently missing one. Built via `CROSS JOIN` of cohorts x
  month_offsets (0-12), then `LEFT JOIN` the actual counts onto that
  spine — the spine is authoritative, the data fills in.
- `LAG()` computes point-to-point retention change, not just level —
  mirrors the "rate of change over absolute value" instinct from the
  churn early-warning system (35% activity drop = 3x risk).

**LTV & churn scoring (steps 5-6)**
- LTV is a heuristic (RFM x segment-based horizon), not ML — deliberate
  choice so this stays a pure-SQL project and doesn't duplicate the
  XGBoost work already done in Early Churn Detection / Credit Default.
  The honest weak point to name if asked "how would you improve this":
  the remaining-lifetime horizon is an assumption, not fitted — a Cox
  PH survival model (as used in Early Churn) would replace that
  assumption with data.
- Churn risk reuses a VALIDATED THRESHOLD, not a model — the -35%
  activity-drop cutoff is the same one Early Churn Detection confirmed
  via Mann-Whitney U / Cox PH as a 3x risk multiplier, and SME Card
  Churn independently found (spend drop >30%, 6-week precursor).
  Carrying a validated number across projects, without carrying the
  model that produced it, is what shows portfolio coherence rather
  than disconnected repos.
- Tier vocabulary (CRITICAL/AT_RISK/MONITOR/HEALTHY) intentionally
  matches Predictive Maintenance and SME Card Churn's tiering
  convention — same rubric, reused language, one less thing a
  stakeholder has to relearn per dashboard.

**Automation (step 7)**
- Checkpointing solves a different problem than the ETL Agent's — the
  ETL Agent recovers from CODE failures (patches bad logic via Ollama).
  This recovers from RUN failures (a step crashes mid-pipeline) by
  resuming from the last COMPLETED step instead of restarting from
  zero. Same "don't lose completed work on crash" principle, different
  layer — worth drawing that distinction if asked "isn't this the same
  project again?"
- Results are materialized into real tables, not left as views — a
  dashboard/API shouldn't recompute a 500-row RFM query on every page
  load. Same reasoning as caching model predictions instead of scoring
  on-request in the Fraud API.
- Full DROP+CREATE per run, not incremental upsert — correct at 500
  customers, and simpler is safer than delta-logic bugs. Flag this
  explicitly if asked "would this scale to 5M customers?" — no, that's
  where you'd need incremental materialization or a proper orchestrator
  (Airflow/Dagster) instead of a single Python script.

## Step 8: Entity Deduplication (3-stage NLP + Embedding + LLM pipeline)

```bash
python run_dedup.py              # all 3 stages (from project root)
python run_dedup.py --stage 1    # Stage 1 only (zero deps, stdlib)
python run_dedup.py --persist    # write entity_records table to customer360.db
python run_dedup.py --verbose    # print sample pairs / clusters
```

### What it does

Identifies duplicate customer/entity records across CRM, ERP and support
sources using a 3-stage escalation pipeline. Each stage adds precision while
prior stages handle the easy cases cheaply.

| Stage | Method | Deps | Speed | P / R / F1 |
|---|---|---|---|---|
| 1 | TF-IDF cosine + Levenshtein ratio | stdlib only | ~5 ms | 100% / 100% / 100% |
| 2 | sentence-transformers + DBSCAN | sentence-transformers, scikit-learn | ~6 s (1st run) | 100% / 96.9% / 98.4% |
| 3 | LLM resolver (gpt-4o-mini / claude-haiku) | openai or anthropic | ~0 ms (mock) | 100% / 100% / 100% |

Silhouette score: **0.802** (Stage 2 cluster quality).

### Dataset
- 61 canonical B2B entities × 1–3 source copies = 115 records with 65 true duplicate pairs
- Mutations: name abbreviations (J. Smith), casing variants, company abbreviations (Tech vs Technologies), city aliases (NYC vs New York City)
- `true_id` field enables precision/recall measurement against ground truth

### Module layout

```
customer360/dedup/
  __init__.py              exports for all 3 stages
  synthetic_entities.py    60 canonical entities + mutation engine
  stage1_tfidf.py          text normalization, TF-IDF cosine, Levenshtein, blocking
  stage2_clustering.py     sentence-transformers embeddings + DBSCAN (graceful fallback)
  stage3_llm_resolver.py   LLM-grounded resolution for borderline pairs (mock fallback)
run_dedup.py               orchestration script (project root)
```

### Graceful degradation
- Stage 2 falls back: `sentence-transformers + DBSCAN` → `TF-IDF + DBSCAN` → `connected-components (no sklearn)`
- Stage 3 falls back: `OpenAI` → `Anthropic` → `rule-based mock` (no API key needed for demo)

### Design decisions

- **Blocking before O(n²) comparison**: Stage 1 uses a 3-char name-prefix block plus email-domain block, reducing comparisons from n² to manageable subsets. Flag the tradeoff if asked "would this scale to 5M records?" — LSH or min-hash blocking would replace the prefix block.
- **Borderline escalation, not full LLM pass**: Only pairs in the 0.65–0.92 combined-score range are sent to Stage 3. Confident matches (≥0.92) and clear non-matches (<0.35) are handled by Stage 1 alone, keeping API costs near zero.
- **Email as a discriminative key**: The mock resolver (and LLM prompt) treat exact email matches as near-certain same-entity — email is the strongest single-field signal in B2B customer data, more reliable than name or company alone.
- **Stage 1 is intentionally high-recall, not high-precision**: It is a *candidate generator*, not a final decision-maker. False positives from Stage 1 are cheap; false negatives (missed duplicates) are expensive. The escalation pipeline then filters false positives.

## Next steps (not yet built)
- Step 9 (optional): Thin FastAPI/Streamlit query layer over the materialized tables
