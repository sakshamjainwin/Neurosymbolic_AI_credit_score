"""
config.py — Central configuration for the pipeline.
Set PERPLEXITY_API_KEY via environment variable or replace the default below.
"""

import os

# ── Perplexity API ────────────────────────────────────────────────
PERPLEXITY_API_KEY = os.getenv("PERPLEXITY_API_KEY", "YOUR_API_KEY_HERE")
PERPLEXITY_BASE_URL = "https://api.perplexity.ai"
PERPLEXITY_MODEL = "llama-3.1-sonar-large-128k-online"  # best for structured extraction
LLM_TEMPERATURE = 0.0          # deterministic output for feature extraction
LLM_MAX_TOKENS = 1024

# ── Feature extraction schema ─────────────────────────────────────
# These are the fields the LLM must return. All values 0.0 – 1.0 unless noted.
FEATURE_SCHEMA = {
    "avg_monthly_inflow_score":    "Normalized average monthly credit inflows (0=very low, 1=very high)",
    "income_stability_score":      "Consistency of salary/income credits month-over-month (0=erratic, 1=very stable)",
    "cash_flow_score":             "Net cash flow health — credits vs debits ratio (0=negative, 1=strongly positive)",
    "overdraft_frequency_score":   "Inverse of overdraft usage frequency (0=frequent overdrafts, 1=never)",
    "savings_behavior_score":      "Evidence of investments / FDs / recurring savings (0=none, 1=strong)",
    "debt_burden_score":           "Inverse of EMI/loan debit load relative to income (0=very high burden, 1=low)",
    "irregular_income_score":      "Freelance or bonus income as supplementary positive signal (0=none, 1=significant)",
    "gst_compliance_score":        "GST filing regularity and timeliness (0=non-compliant, 1=fully compliant)",
    "gst_revenue_stability_score": "Consistency of quarterly GST turnover (0=volatile, 1=stable)",
    "itc_utilization_score":       "ITC claimed vs utilized efficiency (0=poor, 1=optimal)",
    "gst_penalty_score":           "Inverse of late filing penalties (0=multiple penalties, 1=none)",
    "gst_filing_streak_months":    "INTEGER — number of consecutive months with on-time GST filings"
}

# ── Bank-configured feature weights ──────────────────────────────
# These would be set per-bank via the symbolic layer config.
# Must sum to 1.0.
FEATURE_WEIGHTS = {
    "avg_monthly_inflow_score":    0.18,
    "income_stability_score":      0.15,
    "cash_flow_score":             0.12,
    "overdraft_frequency_score":   0.10,
    "savings_behavior_score":      0.08,
    "debt_burden_score":           0.10,
    "irregular_income_score":      0.02,
    "gst_compliance_score":        0.12,
    "gst_revenue_stability_score": 0.06,
    "itc_utilization_score":       0.04,
    "gst_penalty_score":           0.03,
}
# Note: gst_filing_streak_months is used by the symbolic layer, not in weighted sum

assert abs(sum(FEATURE_WEIGHTS.values()) - 1.0) < 1e-6, "Weights must sum to 1.0"

# ── Score band mapping ────────────────────────────────────────────
SCORE_MIN = 300
SCORE_MAX = 900

RISK_TIERS = [
    (750, 900, "Low Risk",       "Strong creditworthiness. Eligible for best-rate products."),
    (650, 749, "Medium-Low Risk","Good profile. Standard lending terms apply."),
    (550, 649, "Medium Risk",    "Moderate risk. Enhanced due diligence recommended."),
    (450, 549, "Medium-High Risk","Elevated risk. Collateral or co-applicant advised."),
    (300, 449, "High Risk",      "Poor creditworthiness. Decline or secured-only products."),
]

# ── Symbolic rule thresholds ──────────────────────────────────────
SYMBOLIC_RULES = {
    "gst_filing_streak_min_months": 6,         # hard block below this
    "overdraft_hard_block_threshold": 0.2,     # score below = hard block
    "gst_compliance_hard_block": 0.3,          # score below = hard block
    "overdraft_penalty_threshold": 0.4,        # score below = apply penalty
    "debt_burden_penalty_threshold": 0.35,     # score below = apply penalty
    "low_income_stability_penalty": 0.4,       # score below = minor penalty
    "savings_bonus_threshold": 0.7,            # score above = small bonus
}

PENALTY_MULTIPLIERS = {
    "overdraft_penalty": 0.85,
    "debt_burden_penalty": 0.90,
    "income_instability_penalty": 0.95,
}

BONUS_MULTIPLIERS = {
    "savings_bonus": 1.03,   # capped so final score never exceeds 900
}

# ── Audit log ─────────────────────────────────────────────────────
AUDIT_LOG_PATH = "audit_log.jsonl"
RULE_MODULE_VERSION = "symbolic_v1.0.0"
PIPELINE_VERSION = "1.0.0"
