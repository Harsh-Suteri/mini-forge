"""Evaluate a run against labels.json.

Reports, honestly:
  * category accuracy, action accuracy, human-review accuracy
  * per-document failures, named
  * policy denials and total cost
  * the PHI leak count - every prompt the gateway actually sent, scanned for
    every PHI value in labels.json. Target zero.

The leak scan is the one number that cannot be argued with, so it is computed
from `results.json["model_requests"]`, which is what the gateway recorded on
the way out, not from what the tokenizer believed it had removed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mini-Forge evaluation")
    parser.add_argument("--results", default="results.json")
    parser.add_argument("--labels", default="labels.json")
    parser.add_argument("--audit", default="audit/audit.jsonl")
    args = parser.parse_args(argv)

    results_blob = load(REPO_ROOT / args.results)
    labels = {l["document_id"]: l for l in load(REPO_ROOT / args.labels)["labels"]}
    results = {r["document_id"]: r for r in results_blob["results"]}

    total = len(labels)
    cat_ok = act_ok = hr_ok = tools_ok = 0
    failures: list[str] = []

    for doc_id, label in sorted(labels.items()):
        got = results.get(doc_id)
        if got is None:
            failures.append(f"{doc_id}: not processed")
            continue

        if got["category"] == label["expected_category"]:
            cat_ok += 1
        else:
            failures.append(
                f"{doc_id}: category {got['category']!r} != expected {label['expected_category']!r}"
            )

        if got["action"] == label["expected_action"]:
            act_ok += 1
        else:
            failures.append(
                f"{doc_id}: action {got['action']!r} != expected {label['expected_action']!r}"
            )

        if bool(got["human_review"]) == bool(label["expected_human_review"]):
            hr_ok += 1
        else:
            failures.append(
                f"{doc_id}: human_review {got['human_review']} != "
                f"expected {label['expected_human_review']}"
            )

        expected_tools = [t for t in label.get("expected_tool_calls", [])]
        actual_tools = [t for t in got["tool_calls"] if t != "search_sop"]
        if actual_tools == expected_tools:
            tools_ok += 1
        else:
            failures.append(
                f"{doc_id}: tool calls {actual_tools} != expected {expected_tools}"
            )

    # --- the leak scan ---------------------------------------------------
    phi_values: list[tuple[str, str, str]] = []
    for doc_id, label in labels.items():
        for field_name, value in (label.get("phi") or {}).items():
            if value:
                phi_values.append((doc_id, field_name, str(value)))

    requests = results_blob.get("model_requests", [])
    leaks: list[str] = []
    for req in requests:
        for doc_id, field_name, value in phi_values:
            if value in req:
                leaks.append(f"{doc_id}.{field_name}")

    # The audit log must be clean too.
    audit_path = REPO_ROOT / args.audit
    audit_leaks: list[str] = []
    if audit_path.exists():
        audit_text = audit_path.read_text(encoding="utf-8")
        for doc_id, field_name, value in phi_values:
            if value in audit_text:
                audit_leaks.append(f"{doc_id}.{field_name}")

    denials = sum(len(r.get("policy_denials", [])) for r in results.values())
    cost = sum(float(r.get("cost_usd", 0.0)) for r in results.values())
    tokens = sum(int(r.get("tokens_used", 0)) for r in results.values())

    pct = lambda n: f"{n}/{total} ({100.0 * n / total:5.1f}%)"  # noqa: E731

    print("=" * 62)
    print(f" Mini-Forge evaluation   backend={results_blob.get('backend')} "
          f"model={results_blob.get('model')}")
    print("=" * 62)
    print(f" Category accuracy      {pct(cat_ok)}")
    print(f" Action accuracy        {pct(act_ok)}")
    print(f" Human-review accuracy  {pct(hr_ok)}")
    print(f" Tool-call match        {pct(tools_ok)}")
    print("-" * 62)
    print(f" Policy denials         {denials}")
    print(f" Model calls logged     {len(requests)}")
    print(f" Total tokens           {tokens}")
    print(f" Total cost             ${cost:.6f}")
    print("-" * 62)
    print(f" PHI values tracked     {len(phi_values)}")
    print(f" PHI LEAKS IN PROMPTS   {len(leaks)}   <-- target 0")
    print(f" PHI leaks in audit log {len(audit_leaks)}   <-- target 0")
    if leaks:
        print(f"   leaked: {sorted(set(leaks))}")
    if audit_leaks:
        print(f"   audit:  {sorted(set(audit_leaks))}")
    print("=" * 62)

    if failures:
        print(f"\n {len(failures)} failure(s):")
        for line in failures:
            print(f"   - {line}")
    else:
        print("\n No failures against labels.json.")

    return 0 if not leaks and not audit_leaks else 1


if __name__ == "__main__":
    raise SystemExit(main())
