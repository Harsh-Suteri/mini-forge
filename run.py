"""Mini-Forge batch runner.

    python run.py --input documents/

Unattended: one command, every letter, no chat interface. Each letter gets its
own correlation ID and the whole run writes to audit/audit.jsonl and outbox/.

Order of operations per letter, and the order matters:
    correlation id -> read -> tokenize -> vault -> audit -> gateway -> agent
The gateway is constructed with the document's PHI values so that its final
assert_no_phi check has something to check against.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from miniforge.agent import TriageResult, run_triage
from miniforge.audit import DEFAULT_AUDIT_PATH, AuditLog, new_correlation_id
from miniforge.config import get_agent, load_agents, load_policies
from miniforge.gateway import ModelGateway
from miniforge.phi import tokenize_document
from miniforge.sop_index import SOPIndex
from miniforge.tools import OUTBOX_DIR
from miniforge.vault import DEFAULT_VAULT_PATH, Vault

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_PATH = REPO_ROOT / "results.json"


def reset_state() -> None:
    for path in (DEFAULT_VAULT_PATH, RESULTS_PATH):
        if path.exists():
            path.unlink()
    for directory in (OUTBOX_DIR, DEFAULT_AUDIT_PATH.parent):
        if directory.exists():
            shutil.rmtree(directory)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mini-Forge denial triage batch runner")
    parser.add_argument("--input", default="documents/", help="folder of denial letters")
    parser.add_argument("--agent", default="denial_triage", help="agent name from the catalogue")
    parser.add_argument("--backend", default=None, help="mock | ollama | anthropic")
    parser.add_argument("--model", default=None, help="model name for the chosen backend")
    parser.add_argument("--limit", type=int, default=0, help="process at most N letters")
    parser.add_argument("--reset", action="store_true", help="clear vault, audit and outbox first")
    args = parser.parse_args(argv)

    import os

    if args.backend:
        os.environ["MODEL_BACKEND"] = args.backend
    if args.model:
        os.environ["MODEL_NAME"] = args.model
    backend = os.environ.get("MODEL_BACKEND", "mock")
    model = os.environ.get("MODEL_NAME", "llama3.2:3b" if backend == "ollama" else "mock")
    os.environ["MODEL_NAME"] = model

    if args.reset:
        reset_state()

    # The catalogue is the allow-list. An unlisted agent cannot run.
    agents = load_agents()
    try:
        spec = get_agent(args.agent, agents)
    except PermissionError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2

    policies = load_policies()
    index = SOPIndex.build()
    if index.excluded:
        print(f"SOP library: {len(index.sops)} approved, excluded {', '.join(index.excluded)}")

    vault = Vault()
    input_dir = Path(args.input)
    letters = sorted(input_dir.glob("*.txt"))
    if args.limit:
        letters = letters[: args.limit]

    print(f"Agent '{spec.name}' | backend={backend} model={model} | {len(letters)} letters")
    print(f"Limits: {spec.max_steps} steps, {spec.max_tokens_per_run} tokens, "
          f"${spec.max_cost_usd_per_run}/run\n")

    results: list[TriageResult] = []
    all_requests: list[str] = []

    for path in letters:
        document_id = path.stem
        correlation_id = new_correlation_id()
        text = path.read_text(encoding="utf-8")

        doc = tokenize_document(document_id, text)
        for field_name, value in doc.value_by_field.items():
            vault.put(doc.token_by_field[field_name], document_id, field_name, value)

        phi_values = tuple(doc.value_by_field.values())
        audit = AuditLog(phi_values=phi_values)
        audit.write(
            correlation_id=correlation_id,
            document_id=document_id,
            step="tokenize",
            fields_tokenized=sorted(doc.token_by_field),
            residual_hits=len(doc.residual_hits),
            safe_to_send=doc.is_safe_to_send,
        )

        gateway = ModelGateway(
            audit=audit,
            correlation_id=correlation_id,
            document_id=document_id,
            phi_values=phi_values,
            backend=backend,
            model=model,
            max_tokens_per_run=spec.max_tokens_per_run,
            max_cost_usd_per_run=spec.max_cost_usd_per_run,
        )

        result = run_triage(
            doc=doc, spec=spec, policies=policies, index=index,
            vault=vault, audit=audit, gateway=gateway,
        )
        results.append(result)
        all_requests.extend(gateway.requests_logged)

        audit.write(
            correlation_id=correlation_id,
            document_id=document_id,
            step="output",
            category=result.category,
            action=result.action,
            human_review=result.human_review,
            tool_calls=result.tool_calls,
            outbox_files=result.outbox_files,
        )

        flag = "HUMAN" if result.human_review else "auto "
        denials = f" denials={len(result.policy_denials)}" if result.policy_denials else ""
        print(f"  {document_id}  {flag}  {result.category:<24} -> {result.action:<22}"
              f" {','.join(result.tool_calls):<40}{denials}")

    RESULTS_PATH.write_text(
        json.dumps(
            {
                "backend": backend,
                "model": model,
                "results": [r.__dict__ for r in results],
                "model_requests": all_requests,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    total_cost = sum(r.cost_usd for r in results)
    total_tokens = sum(r.tokens_used for r in results)
    denials = sum(len(r.policy_denials) for r in results)
    print(f"\n{len(results)} letters | {total_tokens} tokens | ${total_cost:.6f} "
          f"| policy denials: {denials}")
    print(f"Results -> {RESULTS_PATH.name}   Audit -> {DEFAULT_AUDIT_PATH.relative_to(REPO_ROOT)}"
          f"   Outbox -> {OUTBOX_DIR.name}/")
    print("Now run:  python evaluate.py")
    vault.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
