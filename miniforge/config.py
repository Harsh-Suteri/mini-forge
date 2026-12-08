"""Configuration loading for Mini-Forge.

Everything the runner is allowed to do comes from config/ on disk:
  agents.yaml   - the pre-approved agent catalogue
  policies.yaml - the deny-by-default action policy

Nothing here reads the documents. Nothing here talks to a model.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "config"


@dataclass(frozen=True)
class AgentSpec:
    """One entry from the pre-approved agent catalogue."""

    name: str
    description: str
    allowed_tools: tuple[str, ...]
    max_steps: int
    max_tokens_per_run: int
    max_cost_usd_per_run: float


@dataclass(frozen=True)
class PolicyRule:
    tool: str
    effect: str
    detokenize: tuple[str, ...] = ()
    when: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicySet:
    default: str
    rules: tuple[PolicyRule, ...]
    work_queues: dict[str, str]

    def rule_for(self, tool: str) -> PolicyRule | None:
        for rule in self.rules:
            if rule.tool == tool:
                return rule
        return None


def load_agents(path: Path | None = None) -> dict[str, AgentSpec]:
    path = path or CONFIG_DIR / "agents.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    agents: dict[str, AgentSpec] = {}
    for name, spec in (raw.get("agents") or {}).items():
        agents[name] = AgentSpec(
            name=name,
            description=spec.get("description", ""),
            allowed_tools=tuple(spec.get("allowed_tools", [])),
            max_steps=int(spec.get("max_steps", 1)),
            max_tokens_per_run=int(spec.get("max_tokens_per_run", 0)),
            max_cost_usd_per_run=float(spec.get("max_cost_usd_per_run", 0.0)),
        )
    return agents


def load_policies(path: Path | None = None) -> PolicySet:
    path = path or CONFIG_DIR / "policies.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rules = tuple(
        PolicyRule(
            tool=r["tool"],
            effect=r["effect"],
            detokenize=tuple(r.get("detokenize", []) or []),
            when=dict(r.get("when", {}) or {}),
        )
        for r in (raw.get("rules") or [])
    )
    return PolicySet(
        default=raw.get("default", "deny"),
        rules=rules,
        work_queues=dict(raw.get("work_queues", {}) or {}),
    )


def get_agent(name: str, agents: dict[str, AgentSpec] | None = None) -> AgentSpec:
    """Return an agent from the catalogue, or refuse.

    The catalogue is the allow-list. An agent that is not listed cannot run,
    even if a caller asks for it by name.
    """
    agents = agents if agents is not None else load_agents()
    if name not in agents:
        raise PermissionError(
            f"agent {name!r} is not in the pre-approved catalogue "
            f"(available: {sorted(agents)})"
        )
    return agents[name]


def env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)
