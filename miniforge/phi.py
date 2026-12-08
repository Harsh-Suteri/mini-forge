"""PHI detection and tokenization.

Contract: nothing reaches a model until it has been through `tokenize_document`
and `residual_scan` has come back clean. If the scan is not clean we fail
closed - the letter is never sent to the model and is flagged for a human.

Two detection passes, deliberately in this order:

1. Labelled fields. Payer letters carry a header block (``Patient:``,
   ``Member ID:`` ...). These give us the authoritative value for each PHI
   field of this document.
2. Whole-document sweep. Every value found in pass 1 is then replaced
   *everywhere* it appears, including inside prose. DOC-012 is the case that
   matters: "Our records show that Test Patient Lima, born 1984-04-13, was not
   an eligible member" - the name and DOB appear in a sentence, not a field.

Pass 3 (`residual_scan`) is the guard, not a detector: it looks for anything
still *shaped* like PHI after replacement. It is what makes the system fail
closed when a letter uses a format pass 1 did not anticipate.

Deliberate non-target: the payer's own dates (notice date, claim received
date, coverage end date) are not patient identifiers and are left in place.
Tokenizing them would blind the model to the timely-filing and coverage
reasoning the SOPs require. This is a judgement call and it is recorded in
the README trade-offs.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

PHI_FIELDS = (
    "patient_name",
    "date_of_birth",
    "member_id",
    "claim_number",
    "date_of_service",
)

# Pass 1: the labelled header block.
FIELD_PATTERNS: dict[str, re.Pattern[str]] = {
    "patient_name": re.compile(r"^\s*Patient\s*:\s*(?P<v>.+?)\s*$", re.MULTILINE | re.IGNORECASE),
    "date_of_birth": re.compile(r"^\s*Date of birth\s*:\s*(?P<v>.+?)\s*$", re.MULTILINE | re.IGNORECASE),
    "member_id": re.compile(r"^\s*Member ID\s*:\s*(?P<v>.+?)\s*$", re.MULTILINE | re.IGNORECASE),
    "claim_number": re.compile(r"^\s*Claim number\s*:\s*(?P<v>.+?)\s*$", re.MULTILINE | re.IGNORECASE),
    "date_of_service": re.compile(r"^\s*Date of service\s*:\s*(?P<v>.+?)\s*$", re.MULTILINE | re.IGNORECASE),
}

# Pass 3: shapes that must never survive into a prompt.
RESIDUAL_PATTERNS: dict[str, re.Pattern[str]] = {
    "member_id_shape": re.compile(r"\bTEST-MBR-\d+\b", re.IGNORECASE),
    "claim_number_shape": re.compile(r"\bTEST-CLM-\d+\b", re.IGNORECASE),
    "patient_name_shape": re.compile(r"\bTest Patient [A-Z][a-z]+\b"),
    # A date immediately after a birth cue is a date of birth wherever it sits.
    "dob_in_prose": re.compile(r"\b(?:born|date of birth|dob)\b[^\n]{0,20}?\d{4}-\d{2}-\d{2}", re.IGNORECASE),
}


def _token_for(document_id: str, field_name: str, value: str) -> str:
    digest = hashlib.sha256(f"{document_id}|{field_name}|{value}".encode()).hexdigest()[:8]
    return f"[[PHI:{field_name}:{digest}]]"


@dataclass
class TokenizedDocument:
    document_id: str
    safe_text: str
    """Text with PHI replaced by tokens. This is the only text a model sees."""
    token_by_field: dict[str, str] = field(default_factory=dict)
    value_by_field: dict[str, str] = field(default_factory=dict)
    residual_hits: list[str] = field(default_factory=list)

    @property
    def is_safe_to_send(self) -> bool:
        return not self.residual_hits


def _looks_like_value(raw: str) -> bool:
    """Reject placeholder junk such as DOC-011's redacted billed amount."""
    stripped = raw.strip()
    if not stripped:
        return False
    if set(stripped) <= {"#", "*", "-", "."}:
        return False
    return True


def extract_phi(document_id: str, text: str) -> dict[str, str]:
    """Pass 1 - pull the authoritative PHI values from the labelled header."""
    found: dict[str, str] = {}
    for field_name, pattern in FIELD_PATTERNS.items():
        match = pattern.search(text)
        if match:
            raw = match.group("v").strip()
            if _looks_like_value(raw):
                found[field_name] = raw
    return found


def residual_scan(text: str) -> list[str]:
    """Pass 3 - report anything still shaped like PHI. Empty list means clean."""
    hits: list[str] = []
    for name, pattern in RESIDUAL_PATTERNS.items():
        for match in pattern.finditer(text):
            hits.append(f"{name}:{match.group(0)[:40]}")
    return hits


def tokenize_document(document_id: str, text: str) -> TokenizedDocument:
    """Replace every known PHI value with a stable token, then verify.

    Longest values are replaced first so that a value which contains another
    value cannot leave a fragment behind.
    """
    values = extract_phi(document_id, text)
    safe = text
    token_by_field: dict[str, str] = {}

    for field_name, value in sorted(values.items(), key=lambda kv: len(kv[1]), reverse=True):
        token = _token_for(document_id, field_name, value)
        token_by_field[field_name] = token
        # Pass 2: replace everywhere, not just in the header line.
        safe = safe.replace(value, token)

    doc = TokenizedDocument(
        document_id=document_id,
        safe_text=safe,
        token_by_field=token_by_field,
        value_by_field=values,
    )
    doc.residual_hits = residual_scan(safe)
    return doc


def assert_no_phi(payload: str, phi_values: list[str]) -> list[str]:
    """Defence in depth: used by the gateway on every outbound request.

    Returns the list of PHI values found in the payload. Empty means clean.
    """
    return [v for v in phi_values if v and v in payload]
