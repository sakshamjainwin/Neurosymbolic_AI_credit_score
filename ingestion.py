"""
pipeline/ingestion.py — Step 1: Load and prepare raw documents.
"""

import hashlib
import datetime
from dataclasses import dataclass, field


@dataclass
class DocumentBundle:
    applicant_id: str
    bank_statement: str
    gst_return: str
    ingested_at: str
    input_hash: str
    metadata: dict = field(default_factory=dict)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def load_documents(
    bank_statement: str,
    gst_return: str,
    applicant_id: str,
    metadata: dict = None
) -> DocumentBundle:
    """
    Accept raw text documents.
    In production: parse PDFs, call bank APIs, fetch GSTN portal data here.
    Returns a DocumentBundle ready for the feature extraction stage.
    """
    bank_statement = bank_statement.strip()
    gst_return = gst_return.strip()

    combined_hash = _hash(bank_statement + gst_return)

    return DocumentBundle(
        applicant_id=applicant_id,
        bank_statement=bank_statement,
        gst_return=gst_return,
        ingested_at=datetime.datetime.utcnow().isoformat() + "Z",
        input_hash=combined_hash,
        metadata=metadata or {}
    )
