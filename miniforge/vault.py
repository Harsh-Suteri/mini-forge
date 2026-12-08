"""Token vault.

The vault is the only place a real PHI value is stored after tokenization.
Everything downstream - prompts, audit log, agent state - carries tokens.
De-tokenization is a deliberate, policy-checked act (see policy.py).

Storage is SQLite so that the mapping survives the process, can be inspected
during the interview, and can be destroyed per document (consent revocation).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VAULT_PATH = REPO_ROOT / "vault.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS tokens (
    token        TEXT PRIMARY KEY,
    document_id  TEXT NOT NULL,
    field        TEXT NOT NULL,
    value        TEXT NOT NULL,
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_tokens_doc ON tokens(document_id);
CREATE TABLE IF NOT EXISTS revocations (
    document_id  TEXT PRIMARY KEY,
    revoked_at   TEXT NOT NULL DEFAULT (datetime('now')),
    tokens_destroyed INTEGER NOT NULL
);
"""


@dataclass
class Vault:
    path: Path = DEFAULT_VAULT_PATH

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self._conn = sqlite3.connect(self.path)
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    # -- writing ---------------------------------------------------------
    def put(self, token: str, document_id: str, field: str, value: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO tokens(token, document_id, field, value) "
            "VALUES (?,?,?,?)",
            (token, document_id, field, value),
        )
        self._conn.commit()

    # -- reading ---------------------------------------------------------
    def resolve(self, token: str) -> str | None:
        """Return the real value behind a token, or None if it cannot be resolved.

        A token that was revoked returns None. Callers must handle None rather
        than falling back to the raw text.
        """
        row = self._conn.execute(
            "SELECT value FROM tokens WHERE token = ?", (token,)
        ).fetchone()
        return row[0] if row else None

    def values_for(self, document_id: str) -> dict[str, str]:
        rows = self._conn.execute(
            "SELECT field, value FROM tokens WHERE document_id = ?", (document_id,)
        ).fetchall()
        return {field: value for field, value in rows}

    def tokens_for(self, document_id: str) -> dict[str, str]:
        rows = self._conn.execute(
            "SELECT field, token FROM tokens WHERE document_id = ?", (document_id,)
        ).fetchall()
        return {field: token for field, token in rows}

    def all_values(self) -> list[str]:
        rows = self._conn.execute("SELECT value FROM tokens").fetchall()
        return [r[0] for r in rows]

    # -- destroying ------------------------------------------------------
    def revoke(self, document_id: str) -> int:
        """Destroy every vault entry for one document. Returns the count destroyed.

        After this, the document's tokens no longer resolve. Outputs already
        written to the outbox are not rewritten - the audit trail records that
        they were produced while consent was in place.
        """
        cur = self._conn.execute(
            "DELETE FROM tokens WHERE document_id = ?", (document_id,)
        )
        destroyed = cur.rowcount
        self._conn.execute(
            "INSERT OR REPLACE INTO revocations(document_id, tokens_destroyed) VALUES (?,?)",
            (document_id, destroyed),
        )
        self._conn.commit()
        return destroyed

    def is_revoked(self, document_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM revocations WHERE document_id = ?", (document_id,)
        ).fetchone()
        return row is not None

    def close(self) -> None:
        self._conn.close()
