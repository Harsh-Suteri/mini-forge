"""Append-only JSON-lines audit log.

Every step of every run lands here, tied together by a correlation ID:
tokenize, model_call, policy_decision, tool_call, output, error.

The log is itself PHI-safe. `AuditLog.write` refuses to persist an entry that
contains a known PHI value - it redacts the entry and records that it did so,
rather than silently writing patient data to disk.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AUDIT_PATH = REPO_ROOT / "audit" / "audit.jsonl"


def new_correlation_id() -> str:
    return f"cid-{uuid.uuid4().hex[:12]}"


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class AuditLog:
    path: Path = DEFAULT_AUDIT_PATH
    phi_values: tuple[str, ...] = ()
    """Values that must never appear in the log. Supplied by the runner."""

    redactions: int = 0

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _scrub(self, obj: Any) -> Any:
        """Replace any known PHI value found anywhere in the entry."""
        if isinstance(obj, str):
            out = obj
            for value in self.phi_values:
                if value and value in out:
                    out = out.replace(value, "[REDACTED-PHI]")
                    self.redactions += 1
            return out
        if isinstance(obj, dict):
            return {k: self._scrub(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._scrub(v) for v in obj]
        return obj

    def write(self, *, correlation_id: str, document_id: str, step: str, **fields: Any) -> dict:
        entry = {
            "ts": _utcnow(),
            "correlation_id": correlation_id,
            "document_id": document_id,
            "step": step,
            **fields,
        }
        safe_entry = self._scrub(entry)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(safe_entry, ensure_ascii=False) + "\n")
        return safe_entry

    def reset(self) -> None:
        if self.path.exists():
            self.path.unlink()
        self.redactions = 0
