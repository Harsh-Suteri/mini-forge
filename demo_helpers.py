"""Small read-only helpers used by demo.ps1, so the walkthrough script does not
have to embed Python one-liners inside PowerShell quoting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def show_prose_phi(document_id: str = "DOC-012") -> None:
    from miniforge.phi import tokenize_document

    text = (ROOT / "documents" / f"{document_id}.txt").read_text(encoding="utf-8")
    doc = tokenize_document(document_id, text)
    line = [l for l in doc.safe_text.splitlines() if "records show" in l]
    print("    " + (line[0].strip() if line else "(line not found)"))


def show_fail_closed() -> None:
    from miniforge.phi import tokenize_document

    rogue = (
        "Northstar Health Plan\nNotice date: 2026-10-20\n\n"
        "Regarding Test Patient Zulu (member TEST-MBR-0099), born 1970-01-05:\n"
        "claim TEST-CLM-2699 was denied for timely filing."
    )
    doc = tokenize_document("DOC-999", rogue)
    print(f"    safe_to_send = {doc.is_safe_to_send}")
    for hit in doc.residual_hits:
        print(f"    residual hit: {hit}")


def show_result(document_id: str = "DOC-010") -> None:
    blob = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    match = [r for r in blob["results"] if r["document_id"] == document_id]
    if not match:
        print(f"    {document_id} not found in results.json")
        return
    r = match[0]
    print(f"    category : {r['category']}")
    print(f"    action   : {r['action']}")
    print(f"    tools    : {', '.join(r['tool_calls'])}")
    print(f"    human    : {r['human_review']}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    if which == "prose":
        show_prose_phi()
    elif which == "failclosed":
        show_fail_closed()
    elif which == "result":
        show_result(sys.argv[2] if len(sys.argv) > 2 else "DOC-010")
    else:
        print("usage: demo_helpers.py prose|failclosed|result [DOC-ID]")
