"""
pipeline/audit.py — Step 6: Immutable audit log.

Every decision is appended as a single JSON line to audit_log.jsonl.
In production, write to an append-only store (S3, PostgreSQL with triggers,
or a blockchain-anchored log). Never update or delete entries.

Each audit record contains:
  - audit_id          : unique decision ID
  - pipeline_version  : code version
  - applicant_id      : borrower identifier
  - ingested_at       : timestamp of data ingestion
  - input_hash        : SHA-256 of raw input documents
  - feature_vector    : full LLM output (neural layer)
  - rule_version      : symbolic module version
  - rules_fired       : list of symbolic rules that activated
  - penalty_mult      : penalty multiplier applied
  - bonus_mult        : bonus multiplier applied
  - feature_weights   : weights used in weighted sum
  - raw_score         : pre-adjustment weighted score
  - adjusted_score    : post-adjustment score
  - final_score       : 300–900 output
  - risk_tier         : Low / Medium / High etc.
  - hard_blocked      : boolean
  - block_reason      : reason if hard blocked
  - flags             : informational flags from symbolic layer
  - evaluated_at      : UTC timestamp of this decision
"""

import json
import uuid
import datetime

from config import AUDIT_LOG_PATH, FEATURE_WEIGHTS, PIPELINE_VERSION
from pipeline.ingestion import DocumentBundle
from pipeline.symbolic import SymbolicResult
from pipeline.fusion import ScoreResult


def log_decision(
    documents: DocumentBundle,
    feature_vector: dict,
    symbolic_result: SymbolicResult,
    score_result: ScoreResult,
) -> str:
    """
    Append one audit record to the JSONL log. Returns the audit_id.
    """
    audit_id = str(uuid.uuid4())
    evaluated_at = datetime.datetime.utcnow().isoformat() + "Z"

    record = {
        "audit_id": audit_id,
        "pipeline_version": PIPELINE_VERSION,
        "applicant_id": documents.applicant_id,
        "ingested_at": documents.ingested_at,
        "input_hash": documents.input_hash,
        "feature_vector": feature_vector,
        "rule_version": symbolic_result.rule_version,
        "rules_fired": symbolic_result.rules_fired,
        "penalty_multiplier": symbolic_result.penalty_multiplier,
        "bonus_multiplier": symbolic_result.bonus_multiplier,
        "feature_weights": FEATURE_WEIGHTS,
        "raw_score": score_result.raw_score,
        "adjusted_score": score_result.adjusted_score,
        "final_score": score_result.final_score,
        "risk_tier": score_result.risk_tier,
        "hard_blocked": score_result.hard_blocked,
        "block_reason": score_result.block_reason,
        "flags": symbolic_result.flags,
        "evaluated_at": evaluated_at,
    }

    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    return audit_id


def read_audit_log() -> list[dict]:
    """Read all audit records. Useful for monitoring and drift detection."""
    try:
        with open(AUDIT_LOG_PATH, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        return []
