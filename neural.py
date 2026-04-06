"""
pipeline/neural.py — Step 2: LLM-based feature extraction via Perplexity API.

Sends raw bank statement + GST return to the LLM and returns a structured
feature vector (dict of float scores, all 0.0–1.0 except streak which is int).
"""

import json
import re
import requests

from config import (
    PERPLEXITY_API_KEY,
    PERPLEXITY_BASE_URL,
    PERPLEXITY_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    FEATURE_SCHEMA,
)
from pipeline.ingestion import DocumentBundle


SYSTEM_PROMPT = """You are a financial analyst AI specializing in credit risk assessment for Indian borrowers.

Your task is to analyze a bank statement and GST return, then extract a structured feature vector.

RULES:
- Return ONLY a valid JSON object. No markdown, no explanation, no preamble.
- All score values must be floats between 0.0 and 1.0 (inclusive).
- gst_filing_streak_months must be an integer (count of consecutive on-time filings).
- Be precise. Base scores strictly on evidence in the documents.
- If a field cannot be determined from the data, use 0.5 as a neutral default.

OUTPUT SCHEMA:
{schema}
""".format(schema=json.dumps(FEATURE_SCHEMA, indent=2))


USER_PROMPT_TEMPLATE = """Analyze the following documents and return the feature vector JSON.

=== BANK STATEMENT ===
{bank_statement}

=== GST RETURN ===
{gst_return}

Return ONLY the JSON object with exactly these keys: {keys}
"""


def _call_perplexity(system: str, user: str) -> str:
    """Make a single call to the Perplexity chat completions endpoint."""
    headers = {
        "Authorization": f"Bearer {PERPLEXITY_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": PERPLEXITY_MODEL,
        "temperature": LLM_TEMPERATURE,
        "max_tokens": LLM_MAX_TOKENS,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }

    response = requests.post(
        f"{PERPLEXITY_BASE_URL}/chat/completions",
        headers=headers,
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def _parse_feature_vector(raw: str) -> dict:
    """Extract and validate the JSON feature vector from LLM output."""
    # Strip any accidental markdown fences
    raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM returned invalid JSON: {e}\nRaw output:\n{raw}")

    expected_keys = set(FEATURE_SCHEMA.keys())
    returned_keys = set(data.keys())

    missing = expected_keys - returned_keys
    if missing:
        raise ValueError(f"LLM feature vector missing keys: {missing}")

    # Validate and clamp float scores
    validated = {}
    for key, value in data.items():
        if key == "gst_filing_streak_months":
            validated[key] = max(0, int(value))
        else:
            try:
                v = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"Feature '{key}' has non-numeric value: {value}")
            validated[key] = round(max(0.0, min(1.0, v)), 4)

    return validated


def extract_features(documents: DocumentBundle) -> dict:
    """
    Step 2: Call Perplexity LLM to extract the feature vector from raw documents.
    Returns a validated feature vector dict.
    """
    keys = list(FEATURE_SCHEMA.keys())
    user_prompt = USER_PROMPT_TEMPLATE.format(
        bank_statement=documents.bank_statement,
        gst_return=documents.gst_return,
        keys=", ".join(keys),
    )

    raw_output = _call_perplexity(SYSTEM_PROMPT, user_prompt)
    feature_vector = _parse_feature_vector(raw_output)
    return feature_vector
