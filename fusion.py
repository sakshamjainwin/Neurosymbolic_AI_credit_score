"""
pipeline/fusion.py — Step 4: Neurosymbolic fusion and final score computation.

Combines the LLM feature vector (neural) with the symbolic rule result
to produce a final credit score on the 300–900 band.

Formula:
    raw_score      = Σ (feature_i × weight_i)           # weighted dot product
    adjusted_score = raw_score × penalty_mult × bonus_mult
    final_score    = clamp(300 + adjusted_score × 600, 300, 900)
"""

from dataclasses import dataclass
from config import FEATURE_WEIGHTS, SCORE_MIN, SCORE_MAX, RISK_TIERS
from pipeline.symbolic import SymbolicResult


@dataclass
class ScoreResult:
    final_score: int
    risk_tier: str
    tier_description: str
    raw_score: float            # weighted sum before penalty/bonus (0–1)
    adjusted_score: float       # after penalty/bonus (0–1)
    feature_contributions: dict # {feature: contribution to raw_score}
    hard_blocked: bool
    block_reason: str = ""


def _get_risk_tier(score: int) -> tuple[str, str]:
    for low, high, tier, desc in RISK_TIERS:
        if low <= score <= high:
            return tier, desc
    return "Unknown", ""


def compute_score(feature_vector: dict, symbolic_result: SymbolicResult) -> ScoreResult:
    """
    Step 4: Fuse neural feature vector and symbolic result into a final credit score.
    """

    # Hard block — skip scoring entirely
    if symbolic_result.hard_block:
        return ScoreResult(
            final_score=SCORE_MIN,
            risk_tier="Hard Block",
            tier_description=symbolic_result.hard_block_reason,
            raw_score=0.0,
            adjusted_score=0.0,
            feature_contributions={},
            hard_blocked=True,
            block_reason=symbolic_result.hard_block_reason,
        )

    # ── Weighted dot product ───────────────────────────────────────
    raw_score = 0.0
    contributions = {}

    for feature, weight in FEATURE_WEIGHTS.items():
        value = feature_vector.get(feature, 0.5)
        contribution = round(value * weight, 6)
        contributions[feature] = {
            "score": value,
            "weight": weight,
            "contribution": contribution,
        }
        raw_score += contribution

    raw_score = round(raw_score, 6)

    # ── Apply symbolic multipliers ─────────────────────────────────
    adjusted = raw_score * symbolic_result.penalty_multiplier * symbolic_result.bonus_multiplier
    adjusted = round(adjusted, 6)

    # ── Map to 300–900 band ────────────────────────────────────────
    final_score = int(SCORE_MIN + adjusted * (SCORE_MAX - SCORE_MIN))
    final_score = max(SCORE_MIN, min(SCORE_MAX, final_score))

    tier, tier_desc = _get_risk_tier(final_score)

    return ScoreResult(
        final_score=final_score,
        risk_tier=tier,
        tier_description=tier_desc,
        raw_score=raw_score,
        adjusted_score=adjusted,
        feature_contributions=contributions,
        hard_blocked=False,
    )
