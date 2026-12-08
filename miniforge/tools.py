"""The four tools the denial_triage agent may call.

A tool never reaches into the vault itself. It receives whatever the policy
engine decided to release and nothing more, so a tool cannot widen its own
access by asking.

Outputs are written to outbox/ as one JSON file per action - these are the
hand-offs to downstream work queues, not replies to a person.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .sop_index import SOPIndex

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTBOX_DIR = REPO_ROOT / "outbox"


@dataclass
class ToolResult:
    tool: str
    ok: bool
    summary: str
    outbox_file: str | None = None
    payload: dict[str, Any] | None = None


def _write_outbox(document_id: str, tool: str, payload: dict[str, Any]) -> str:
    OUTBOX_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTBOX_DIR / f"{document_id}__{tool}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path.relative_to(REPO_ROOT))


def search_sop(index: SOPIndex, query: str, limit: int = 3) -> ToolResult:
    """Retrieve from the approved SOP library. Releases no PHI."""
    hits = index.search(query, limit=limit)
    payload = {
        "query": query,
        "results": [
            {"sop_id": sop.sop_id, "title": sop.title, "action": sop.action, "score": score,
             "excerpt": sop.body[:400]}
            for sop, score in hits
        ],
    }
    summary = ", ".join(f"{sop.sop_id}({score:.0f})" for sop, score in hits) or "no match"
    return ToolResult(tool="search_sop", ok=bool(hits), summary=summary, payload=payload)


def route_to_work_queue(
    document_id: str,
    queue: str,
    category: str,
    sop_id: str | None,
    released: dict[str, str],
    rationale: str,
) -> ToolResult:
    """Hand the claim to a downstream queue.

    Policy releases claim_number and date_of_service only. The patient name is
    deliberately absent from this payload.
    """
    payload = {
        "document_id": document_id,
        "action": "route_to_work_queue",
        "work_queue": queue,
        "category": category,
        "sop_reference": sop_id,
        "rationale": rationale,
        "released_fields": released,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path = _write_outbox(document_id, "route_to_work_queue", payload)
    return ToolResult(
        tool="route_to_work_queue",
        ok=True,
        summary=f"routed to {queue}",
        outbox_file=path,
        payload=payload,
    )


def draft_appeal(
    document_id: str,
    sop_id: str | None,
    released: dict[str, str],
    records_to_attach: list[str],
) -> ToolResult:
    """Draft a medical-necessity appeal.

    This is the only tool whose rule carries conditions: the category must be
    medical_necessity and the billed amount must be at or under $5,000. Above
    that, SOP-104 step 3 requires a human appeals specialist, so the policy
    engine denies this call and the agent falls through to human review.
    """
    body = (
        "To the Appeals Department,\n\n"
        f"We request reconsideration of claim {released.get('claim_number', '[UNAVAILABLE]')} "
        f"for date of service {released.get('date_of_service', '[UNAVAILABLE]')}, denied as not "
        "medically necessary. The attached clinical documentation supports the medical "
        "necessity of the services billed.\n\n"
        "Records attached: " + ", ".join(records_to_attach) + "\n"
    )
    payload = {
        "document_id": document_id,
        "action": "draft_appeal",
        "sop_reference": sop_id,
        "released_fields": released,
        "records_to_attach": records_to_attach,
        "draft": body,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path = _write_outbox(document_id, "draft_appeal", payload)
    return ToolResult(
        tool="draft_appeal",
        ok=True,
        summary="appeal drafted",
        outbox_file=path,
        payload=payload,
    )


def flag_for_human_review(
    document_id: str,
    reason: str,
    released: dict[str, str],
    category: str | None = None,
    sop_id: str | None = None,
) -> ToolResult:
    """Send the letter to a human. Policy releases the claim number only."""
    payload = {
        "document_id": document_id,
        "action": "flag_for_human_review",
        "work_queue": "Human Review",
        "reason": reason,
        "category": category,
        "sop_reference": sop_id,
        "released_fields": released,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path = _write_outbox(document_id, "flag_for_human_review", payload)
    return ToolResult(
        tool="flag_for_human_review",
        ok=True,
        summary=f"flagged: {reason}",
        outbox_file=path,
        payload=payload,
    )
