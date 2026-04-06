# Neurosymbolic Credit Scoring Pipeline

A production-grade credit scoring system using Perplexity LLM (neural layer)
combined with a bank-configurable symbolic rule engine.

## Structure

```
credit_pipeline/
├── main.py                  # Entry point
├── config.py                # All settings, weights, thresholds
├── requirements.txt
└── pipeline/
    ├── ingestion.py         # Step 1 — Load bank statements + GST returns
    ├── neural.py            # Step 2 — LLM feature extraction (Perplexity)
    ├── symbolic.py          # Step 3 — Symbolic rule engine (bank layer)
    ├── fusion.py            # Step 4 — Weighted fusion + score computation
    ├── report.py            # Step 5 — Explainability report
    └── audit.py             # Step 6 — Immutable JSONL audit log
```

## Setup

```bash
pip install -r requirements.txt
export PERPLEXITY_API_KEY=your_key_here
python main.py
```

## How the score is computed

```
raw_score      = Σ (feature_score_i × weight_i)          # neural weighted sum
adjusted_score = raw_score × penalty_multiplier × bonus_multiplier
final_score    = clamp(300 + adjusted_score × 600, 300, 900)
```

## Customising the symbolic layer

Edit `pipeline/symbolic.py` to change rules, or update thresholds in `config.py`:

```python
SYMBOLIC_RULES = {
    "gst_filing_streak_min_months": 6,      # hard block below this
    "overdraft_hard_block_threshold": 0.2,  # score below = hard block
    ...
}
```

## Customising feature weights

Edit `FEATURE_WEIGHTS` in `config.py`. Values must sum to 1.0.

## Audit log

Every decision is appended to `audit_log.jsonl`. Each line is a self-contained
JSON record with the full input hash, feature vector, rules fired, weights used,
and final score. Never delete or modify this file.

## Next steps

- Wrap `main.py` logic in a FastAPI endpoint for REST API serving
- Swap `pipeline/symbolic.py` with the LLM code-gen + verifier agent loop
- Connect `pipeline/ingestion.py` to real bank APIs and GSTN portal
- Ship `audit_log.jsonl` writes to an append-only cloud store (S3, Postgres)
