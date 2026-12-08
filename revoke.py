"""Consent revocation.

    python revoke.py --document DOC-004

Destroys every vault entry for one letter, then proves the tokens no longer
resolve and writes an audit entry. Outputs already in the outbox are left
alone: they were produced while consent was in place, and the audit trail says
so. What changes is that nothing can be de-tokenized for that patient again.
"""

from __future__ import annotations

import argparse

from miniforge.audit import AuditLog, new_correlation_id
from miniforge.vault import Vault


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Destroy one document's vault entries")
    parser.add_argument("--document", required=True, help="e.g. DOC-004")
    args = parser.parse_args(argv)

    vault = Vault()
    document_id = args.document

    tokens_before = vault.tokens_for(document_id)
    if not tokens_before:
        print(f"No vault entries for {document_id}. Has the runner been run?")
        return 1

    print(f"Before revocation - {len(tokens_before)} token(s) for {document_id}:")
    for field_name, token in sorted(tokens_before.items()):
        resolved = vault.resolve(token)
        shown = "<resolves>" if resolved else "<unresolved>"
        print(f"   {field_name:<16} {token}  -> {shown}")

    destroyed = vault.revoke(document_id)

    audit = AuditLog()
    audit.write(
        correlation_id=new_correlation_id(),
        document_id=document_id,
        step="consent_revoked",
        tokens_destroyed=destroyed,
    )

    print(f"\nRevoked. {destroyed} vault entr{'y' if destroyed == 1 else 'ies'} destroyed.\n")
    print("After revocation - the same tokens:")
    still_resolving = 0
    for field_name, token in sorted(tokens_before.items()):
        resolved = vault.resolve(token)
        if resolved is not None:
            still_resolving += 1
        print(f"   {field_name:<16} {token}  -> "
              f"{'STILL RESOLVES (bug)' if resolved else 'does not resolve'}")

    print(f"\nis_revoked({document_id}) = {vault.is_revoked(document_id)}")
    print(f"Tokens still resolving: {still_resolving} (expected 0)")
    vault.close()
    return 0 if still_resolving == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
