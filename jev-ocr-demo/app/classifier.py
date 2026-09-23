"""Step 2: send the OCR text to Jev (TypeSafe's System One model) and get typed answers back.

Jev is not multimodal, which is why the document is OCR'd first. We ask it three typed questions:
  * document_type  - a Choice between the configured categories
  * contains_pii   - a Noul (yes/no probability)
  * urgency        - a Score against an ordered rubric

If TYPESAFE_API_KEY is not set, a keyword-based mock stands in so the UI can still be explored.
"""

import math
import os
import re
import time
from typing import Any

from typesafe_sdk import Choice, Noul, Score, TypeSafeClient

MAX_STATE_CHARS = 12_000  # keep the request small; the start of a document is usually enough

DEFAULT_CATEGORIES: dict[str, str] = {
    "invoice": "A bill requesting payment for goods or services, with line items, totals and a due date.",
    "receipt": "Proof of a completed purchase or payment, e.g. from a shop or restaurant.",
    "bank_statement": "A periodic statement of account transactions and balances from a bank.",
    "contract": "A legal agreement between parties with terms, clauses and signatures.",
    "resume": "A CV or resume describing a person's work experience, education and skills.",
    "letter": "General correspondence addressed to a person or organization.",
    "id_document": "An identity document such as a passport, driver's licence or ID card.",
    "medical": "A medical record, prescription, lab result or doctor's note.",
    "other": "Anything that does not fit the other categories.",
}

URGENCY_RUBRIC = [
    "Informational only; no action is needed.",
    "Some action is needed, but there is no near-term deadline.",
    "Action is needed soon: there is a payment due, deadline or expiry date.",
]

# Rough keyword hints used only by the mock classifier.
_MOCK_KEYWORDS: dict[str, list[str]] = {
    "invoice": ["invoice", "bill to", "due date", "amount due", "subtotal", "payment terms", "invoice no"],
    "receipt": ["receipt", "thank you for your purchase", "cash", "change", "paid", "visa", "transaction"],
    "bank_statement": ["statement", "opening balance", "closing balance", "account number", "deposits", "withdrawals"],
    "contract": ["agreement", "hereby", "party", "parties", "terms and conditions", "governing law", "witness"],
    "resume": ["experience", "education", "skills", "curriculum vitae", "resume", "references"],
    "letter": ["dear", "sincerely", "regards", "yours faithfully"],
    "id_document": ["passport", "date of birth", "nationality", "licence", "license", "identity"],
    "medical": ["patient", "diagnosis", "prescription", "mg", "clinic", "doctor", "hospital"],
}


def jev_enabled() -> bool:
    return bool(os.environ.get("TYPESAFE_API_KEY", "").strip())


def _build_questions(categories: dict[str, str]) -> dict[str, Any]:
    return {
        "document_type": Choice(
            instructions="Classify the type of this document. The text was extracted by OCR and may contain recognition errors.",
            criteria={label: (desc or None) for label, desc in categories.items()},
        ),
        "contains_pii": Noul(
            instructions="Does this document contain personal information such as names, home addresses, phone numbers, ID or account numbers?",
        ),
        "urgency": Score(
            instructions="How urgently does the recipient of this document need to act on it?",
            criteria=URGENCY_RUBRIC,
        ),
    }


def _classify_with_jev(state: dict[str, Any], categories: dict[str, str]) -> dict[str, Any]:
    with TypeSafeClient(timeout=30.0) as client:
        response = client.system_one(state=state, questions=_build_questions(categories))
    doc_type = response.choices["document_type"]
    urgency = response.scores["urgency"]
    return {
        "model": response.model,
        "document_type": {
            "choice": doc_type.choice,
            "confidence": doc_type.confidence,
            "probabilities": dict(doc_type.probabilities),
        },
        "contains_pii": {"probability": response.nouls["contains_pii"].noul},
        "urgency": {
            "score": urgency.score,
            "confidence": urgency.confidence,
            "legend": {str(k): v for k, v in urgency.legend.items()},
            "probabilities": {str(k): v for k, v in urgency.probabilities.items()},
        },
        "usage": {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens},
    }


def _softmax(scores: dict[str, float], temperature: float = 1.0) -> dict[str, float]:
    peak = max(scores.values())
    exps = {k: math.exp((v - peak) / temperature) for k, v in scores.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()}


def _classify_mock(text: str, categories: dict[str, str]) -> dict[str, Any]:
    lower = text.lower()
    raw: dict[str, float] = {}
    for label, desc in categories.items():
        keywords = _MOCK_KEYWORDS.get(label) or [w for w in re.findall(r"[a-z]{5,}", desc.lower())]
        raw[label] = float(sum(lower.count(k) for k in keywords))
    if "other" in raw:
        raw["other"] = 0.5  # small prior so "other" wins when nothing matches
    probs = _softmax(raw, temperature=1.5)
    best = max(probs, key=probs.get)

    pii_hits = len(re.findall(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b|@\w+\.\w+|\b(?:account|acct|dob|date of birth|address|bill to|dear)\b", lower))
    due = bool(re.search(r"due|deadline|expires?|overdue|pay by", lower))
    urgency_probs = {"0": 0.15, "1": 0.25, "2": 0.6} if due else {"0": 0.6, "1": 0.3, "2": 0.1}
    return {
        "model": "mock (set TYPESAFE_API_KEY to use Jev)",
        "document_type": {"choice": best, "confidence": probs[best], "probabilities": probs},
        "contains_pii": {"probability": min(0.95, 0.1 + 0.2 * pii_hits)},
        "urgency": {
            "score": sum(int(k) * v for k, v in urgency_probs.items()),
            "confidence": max(urgency_probs.values()),
            "legend": {str(i): d for i, d in enumerate(URGENCY_RUBRIC)},
            "probabilities": urgency_probs,
        },
        "usage": {"input_tokens": None, "output_tokens": None},
    }


def classify_text(text: str, filename: str, categories: dict[str, str] | None = None) -> dict[str, Any]:
    """Classify OCR'd text. Returns the answers plus timing and which backend was used."""
    categories = categories or DEFAULT_CATEGORIES
    state = {"filename": filename, "ocr_text": text[:MAX_STATE_CHARS]}
    start = time.perf_counter()
    if jev_enabled():
        result = _classify_with_jev(state, categories)
        result["mode"] = "jev"
    else:
        result = _classify_mock(state["ocr_text"], categories)
        result["mode"] = "mock"
    result["duration_ms"] = round((time.perf_counter() - start) * 1000)
    result["truncated"] = len(text) > MAX_STATE_CHARS
    return result
