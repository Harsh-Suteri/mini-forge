"""Deny-by-default action policy, enforced in code.

The agent cannot run a tool by deciding to. Every tool call is submitted here
first and is only executed if a rule in policies.yaml permits it *and* that
rule's conditions hold. Anything not explicitly allowed is denied.

De-tokenization is bound to the same decision: a permitted tool receives only
the fields its rule lists under `detokenize`. route_to_work_queue gets the
claim number and date of service; it never gets the patient name, even though
the vault could resolve it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import PolicySet
from .vault import Vault


@dataclass(frozen=True)
class PolicyDecision:
    tool: str
    allowed: bool
    reason: str
    detokenize_fields: tuple[str, ...] = ()
    matched_rule: str | None = None

    def as_log(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "effect": "allow" if self.allowed else "deny",
            "reason": self.reason,
            "detokenize_fields": list(self.detokenize_fields),
            "matched_rule": self.matched_rule,
        }


def _condition_holds(when: dict[str, Any], context: dict[str, Any]) -> tuple[bool, str]:
    """Evaluate a rule's `when` block against the run context.

    Supported forms, kept deliberately small and explicit:
      category: <str>          - context category must equal this
      billed_amount_max: <num> - context billed_amount must be present and <=
    """
    for key, expected in when.items():
        if key == "category":
            actual = context.get("category")
            if actual != expected:
                return False, f"category {actual!r} != required {expected!r}"
        elif key == "billed_amount_max":
            actual = context.get("billed_amount")
            if actual is None:
                return False, "billed_amount unknown, cannot satisfy billed_amount_max"
            if float(actual) > float(expected):
                return False, f"billed_amount {actual} exceeds max {expected}"
        else:
            # An unrecognised condition is a denial, not an allowance.
            return False, f"unsupported condition {key!r}"
    return True, "conditions satisfied"


def check(
    tool: str,
    policies: PolicySet,
    context: dict[str, Any] | None = None,
    allowed_tools: tuple[str, ...] = (),
) -> PolicyDecision:
    """Decide whether `tool` may run. Deny by default."""
    context = context or {}

    # The agent catalogue is the first gate: a tool outside the agent's
    # allowed_tools is denied before the policy file is consulted.
    if allowed_tools and tool not in allowed_tools:
        return PolicyDecision(
            tool=tool,
            allowed=False,
            reason="tool is not in the agent's allowed_tools in agents.yaml",
            matched_rule=None,
        )

    rule = policies.rule_for(tool)
    if rule is None:
        return PolicyDecision(
            tool=tool,
            allowed=False,
            reason=f"no rule for tool; policy default is {policies.default!r}",
            matched_rule=None,
        )

    if rule.effect != "allow":
        return PolicyDecision(
            tool=tool,
            allowed=False,
            reason="rule effect is deny",
            matched_rule=rule.tool,
        )

    ok, why = _condition_holds(rule.when, context)
    if not ok:
        return PolicyDecision(
            tool=tool,
            allowed=False,
            reason=f"rule conditions not met: {why}",
            matched_rule=rule.tool,
        )

    return PolicyDecision(
        tool=tool,
        allowed=True,
        reason=why if rule.when else "rule allows unconditionally",
        detokenize_fields=rule.detokenize,
        matched_rule=rule.tool,
    )


def detokenize(
    decision: PolicyDecision,
    document_id: str,
    vault: Vault,
) -> dict[str, str]:
    """Release real values for exactly the fields the decision permits.

    A field whose token has been revoked resolves to None and is reported as
    unresolved rather than silently omitted.
    """
    if not decision.allowed:
        return {}

    released: dict[str, str] = {}
    tokens = vault.tokens_for(document_id)
    for field_name in decision.detokenize_fields:
        token = tokens.get(field_name)
        if token is None:
            released[field_name] = "[UNAVAILABLE]"
            continue
        value = vault.resolve(token)
        released[field_name] = value if value is not None else "[REVOKED]"
    return released
