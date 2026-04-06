"""
pipeline/report.py — Step 5: Human-readable explainability report.

Produces a plain-text report showing:
  - Final score and risk tier
  - Top features that drove the score (positive and negative)
  - Symbolic rules that fired
  - Flags and recommendations
"""

from pipeline.ingestion import DocumentBundle
from pipeline.symbolic import SymbolicResult
from pipeline.fusion import ScoreResult


def generate_report(
    documents: DocumentBundle,
    feature_vector: dict,
    symbolic_result: SymbolicResult,
    score_result: ScoreResult,
) -> str:

    lines = []
    sep = "─" * 56

    lines.append(sep)
    lines.append("  CREDIT SCORE REPORT")
    lines.append(sep)
    lines.append(f"  Applicant ID : {documents.applicant_id}")
    lines.append(f"  Evaluated At : {documents.ingested_at}")
    lines.append(f"  Input Hash   : {documents.input_hash}")
    lines.append(sep)

    if score_result.hard_blocked:
        lines.append("  DECISION: HARD BLOCK")
        lines.append(f"  Reason  : {score_result.block_reason}")
        lines.append(sep)
        return "\n".join(lines)

    lines.append(f"  Final Score  : {score_result.final_score} / 900")
    lines.append(f"  Risk Tier    : {score_result.risk_tier}")
    lines.append(f"  Summary      : {score_result.tier_description}")
    lines.append("")
    lines.append(f"  Raw weighted score    : {score_result.raw_score:.4f}")
    lines.append(f"  Penalty multiplier    : {symbolic_result.penalty_multiplier:.4f}")
    lines.append(f"  Bonus multiplier      : {symbolic_result.bonus_multiplier:.4f}")
    lines.append(f"  Adjusted score (0-1)  : {score_result.adjusted_score:.4f}")
    lines.append(sep)

    # Feature contribution breakdown
    lines.append("  FEATURE CONTRIBUTIONS  (sorted by impact)")
    lines.append("")
    sorted_features = sorted(
        score_result.feature_contributions.items(),
        key=lambda x: x[1]["contribution"],
        reverse=True,
    )
    lines.append(f"  {'Feature':<38} {'Score':>6}  {'Weight':>7}  {'Impact':>7}")
    lines.append("  " + "·" * 54)
    for feature, data in sorted_features:
        bar_len = int(data["contribution"] / 0.18 * 12)  # normalize to max weight
        bar = "█" * bar_len
        lines.append(
            f"  {feature:<38} {data['score']:>6.3f}  {data['weight']:>7.2f}  "
            f"{data['contribution']:>7.4f}  {bar}"
        )

    lines.append(sep)

    # Symbolic rules fired
    lines.append("  SYMBOLIC RULES FIRED")
    lines.append("")
    if symbolic_result.rules_fired:
        for rule in symbolic_result.rules_fired:
            lines.append(f"    [x] {rule}")
    else:
        lines.append("    No penalty or bonus rules triggered.")

    lines.append(sep)

    # Flags
    lines.append("  FLAGS & OBSERVATIONS")
    lines.append("")
    if symbolic_result.flags:
        for flag in symbolic_result.flags:
            lines.append(f"    ! {flag}")
    else:
        lines.append("    No flags.")

    lines.append(sep)
    lines.append(f"  Rule module version : {symbolic_result.rule_version}")
    lines.append(sep)

    return "\n".join(lines)
