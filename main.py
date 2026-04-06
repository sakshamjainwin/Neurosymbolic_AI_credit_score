"""
Neurosymbolic Credit Scoring Pipeline
Entry point — run with: python main.py
"""

import json
from pipeline.ingestion import load_documents
from pipeline.neural import extract_features
from pipeline.symbolic import run_symbolic_rules
from pipeline.fusion import compute_score
from pipeline.audit import log_decision
from pipeline.report import generate_report

SAMPLE_BANK_STATEMENT = """
Account Statement — Rajesh Kumar
Account No: XXXX-1234
Period: Jan 2024 – Dec 2024

Date         Description                    Credit (INR)   Debit (INR)   Balance
2024-01-05   Salary Credit - TechCorp Ltd   85,000         -             1,20,500
2024-01-12   Electricity Bill               -              2,300         1,18,200
2024-01-18   Rent Payment                   -              22,000        96,200
2024-02-05   Salary Credit - TechCorp Ltd   85,000         -             1,80,200
2024-02-14   EMI - HDFC Car Loan            -              12,500        1,67,700
2024-02-20   Online Shopping - Amazon       -              4,200         1,63,500
2024-03-05   Salary Credit - TechCorp Ltd   85,000         -             2,45,000
2024-03-22   Medical Expenses               -              18,000        2,27,000
2024-04-05   Salary Credit - TechCorp Ltd   85,000         -             3,08,500
2024-04-10   Freelance Payment - XYZ Co     35,000         -             3,43,500
2024-05-05   Salary Credit - TechCorp Ltd   85,000         -             4,24,000
2024-05-15   Mutual Fund Investment         -              20,000        4,04,000
2024-06-05   Salary Credit - TechCorp Ltd   85,000         -             4,85,000
2024-06-30   Overdraft Used                 -              95,000        3,90,000
2024-07-05   Salary Credit - TechCorp Ltd   85,000         -             4,70,500
2024-07-08   Overdraft Repaid               -              95,000        3,75,500
2024-08-05   Salary Credit - TechCorp Ltd   85,000         -             4,57,000
2024-09-05   Salary Credit - TechCorp Ltd   85,000         -             5,38,500
2024-09-20   FD Deposit                     -              1,00,000      4,38,500
2024-10-05   Salary Credit - TechCorp Ltd   85,000         -             5,20,000
2024-11-05   Salary Credit - TechCorp Ltd   85,000         -             6,01,500
2024-12-05   Salary Credit - TechCorp Ltd   85,000         -             6,83,000
2024-12-25   Year-end Bonus                 50,000         -             7,33,000
"""

SAMPLE_GST_RETURN = """
GST Return Summary — Rajesh Kumar Consulting
GSTIN: 29ABCDE1234F1Z5
Filing Period: FY 2023-24

Quarter       Filed On       Taxable Turnover   CGST     SGST     Total Tax   Status
Q1 (Apr-Jun)  2023-07-18     4,20,000           37,800   37,800   75,600      Filed
Q2 (Jul-Sep)  2023-10-15     3,85,000           34,650   34,650   69,300      Filed
Q3 (Oct-Dec)  2024-01-20     5,10,000           45,900   45,900   91,800      Filed
Q4 (Jan-Mar)  2024-04-16     4,75,000           42,750   42,750   85,500      Filed

ITC Claimed:  2,18,400
ITC Utilized: 2,05,600
Pending ITC:  12,800

Late Filing Penalties: None
Outstanding Dues: None
"""


def main():
    print("=" * 60)
    print("  Neurosymbolic Credit Scoring Pipeline")
    print("=" * 60)

    # Step 1: Ingest
    print("\n[1] Loading documents...")
    documents = load_documents(
        bank_statement=SAMPLE_BANK_STATEMENT,
        gst_return=SAMPLE_GST_RETURN,
        applicant_id="RAJESH_KUMAR_001"
    )

    # Step 2: LLM feature extraction
    print("\n[2] Extracting features via LLM (Perplexity)...")
    feature_vector = extract_features(documents)
    print("    Feature vector:")
    for k, v in feature_vector.items():
        print(f"      {k}: {v}")

    # Step 3: Symbolic rules
    print("\n[3] Running symbolic rule engine...")
    symbolic_result = run_symbolic_rules(feature_vector)
    print(f"    Hard block: {symbolic_result.hard_block}")
    print(f"    Penalty multiplier: {symbolic_result.penalty_multiplier}")
    print(f"    Flags: {symbolic_result.flags}")

    # Step 4: Fusion
    print("\n[4] Fusing scores...")
    score_result = compute_score(feature_vector, symbolic_result)
    print(f"    Raw weighted score: {score_result.raw_score:.4f}")
    print(f"    Final score: {score_result.final_score}")
    print(f"    Risk tier: {score_result.risk_tier}")

    # Step 5: Report
    print("\n[5] Generating explainability report...")
    report = generate_report(documents, feature_vector, symbolic_result, score_result)
    print(report)

    # Step 6: Audit log
    print("\n[6] Writing audit log...")
    audit_id = log_decision(documents, feature_vector, symbolic_result, score_result)
    print(f"    Audit ID: {audit_id}")

    print("\n" + "=" * 60)
    print("  Pipeline complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
