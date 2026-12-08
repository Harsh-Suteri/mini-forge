"""The single model gateway.

Every LLM call in Mini-Forge goes through `ModelGateway.complete`. Nothing
else in the codebase imports an LLM client. That is what makes budgets,
usage logging and the final PHI assertion enforceable rather than advisory.

Three backends, chosen by MODEL_BACKEND:
  ollama     - a local model (default: llama3.2:3b). Nothing leaves the machine
               and cost is zero, which suits a PHI-bound workload.
  anthropic  - Claude via the public API, if ANTHROPIC_API_KEY is set.
  mock       - deterministic, no network. Used by the tests and by anyone
               running this without model access.

The backend is configuration, not a second code path: all three return the
same `ModelResponse`, so the agent loop never knows which one answered.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .audit import AuditLog
from .phi import assert_no_phi

# USD per 1M tokens. Local models are free; we still count tokens so the
# budget logic is exercised identically on every backend.
PRICING: dict[str, tuple[float, float]] = {
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "llama3.2:3b": (0.0, 0.0),
    "mock": (0.0, 0.0),
}


class BudgetExceeded(RuntimeError):
    """Raised when a run would go past the limits set in agents.yaml."""


class PHILeakBlocked(RuntimeError):
    """Raised when an outbound prompt still contains a real PHI value."""


@dataclass
class ModelResponse:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


@dataclass
class ModelGateway:
    audit: AuditLog
    correlation_id: str
    document_id: str
    phi_values: tuple[str, ...] = ()
    backend: str = field(default_factory=lambda: os.environ.get("MODEL_BACKEND", "mock"))
    model: str = field(default_factory=lambda: os.environ.get("MODEL_NAME", "mock"))
    max_tokens_per_run: int = 20_000
    max_cost_usd_per_run: float = 0.05

    tokens_used: int = 0
    cost_used: float = 0.0
    calls: int = 0
    requests_logged: list[str] = field(default_factory=list)
    """Every outbound prompt, kept for the evaluation leak scan."""

    # -- budgets ---------------------------------------------------------
    def _price(self, prompt_tokens: int, completion_tokens: int) -> float:
        rate_in, rate_out = PRICING.get(self.model, (0.0, 0.0))
        return (prompt_tokens * rate_in + completion_tokens * rate_out) / 1_000_000

    def _check_budget(self, projected_tokens: int) -> None:
        if self.tokens_used + projected_tokens > self.max_tokens_per_run:
            raise BudgetExceeded(
                f"token budget exhausted: {self.tokens_used}+{projected_tokens} "
                f"> {self.max_tokens_per_run}"
            )
        if self.cost_used > self.max_cost_usd_per_run:
            raise BudgetExceeded(
                f"cost budget exhausted: ${self.cost_used:.4f} > ${self.max_cost_usd_per_run}"
            )

    # -- the one entry point ---------------------------------------------
    def complete(self, system: str, user: str, *, step: str = "model_call") -> ModelResponse:
        payload = f"{system}\n{user}"

        # Last line of defence. The tokenizer should already have made this
        # impossible; if it has not, we stop here rather than send PHI.
        leaked = assert_no_phi(payload, list(self.phi_values))
        if leaked:
            self.audit.write(
                correlation_id=self.correlation_id,
                document_id=self.document_id,
                step="phi_leak_blocked",
                fields_leaked=len(leaked),
                backend=self.backend,
            )
            raise PHILeakBlocked(
                f"refusing to send prompt containing {len(leaked)} PHI value(s)"
            )

        approx_prompt_tokens = max(1, len(payload) // 4)
        self._check_budget(approx_prompt_tokens)

        text, prompt_tokens, completion_tokens = self._dispatch(system, user, approx_prompt_tokens)

        cost = self._price(prompt_tokens, completion_tokens)
        self.tokens_used += prompt_tokens + completion_tokens
        self.cost_used += cost
        self.calls += 1
        self.requests_logged.append(payload)

        self.audit.write(
            correlation_id=self.correlation_id,
            document_id=self.document_id,
            step=step,
            backend=self.backend,
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=round(cost, 6),
            cumulative_tokens=self.tokens_used,
            cumulative_cost_usd=round(self.cost_used, 6),
        )
        return ModelResponse(text, self.model, prompt_tokens, completion_tokens, cost)

    # -- backends ---------------------------------------------------------
    def _dispatch(self, system: str, user: str, approx_prompt_tokens: int) -> tuple[str, int, int]:
        if self.backend == "ollama":
            return self._ollama(system, user, approx_prompt_tokens)
        if self.backend == "anthropic":
            return self._anthropic(system, user, approx_prompt_tokens)
        return self._mock(system, user, approx_prompt_tokens)

    def _ollama(self, system: str, user: str, approx: int) -> tuple[str, int, int]:
        host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
        body = json.dumps(
            {
                "model": self.model,
                "system": system,
                "prompt": user,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0},
            }
        ).encode()
        req = urllib.request.Request(
            f"{host}/api/generate", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read())
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"ollama backend unreachable at {host}: {exc}") from exc
        return (
            data.get("response", ""),
            int(data.get("prompt_eval_count", approx)),
            int(data.get("eval_count", 0)),
        )

    def _anthropic(self, system: str, user: str, approx: int) -> tuple[str, int, int]:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("MODEL_BACKEND=anthropic but ANTHROPIC_API_KEY is not set")
        body = json.dumps(
            {
                "model": self.model,
                "max_tokens": 1024,
                "temperature": 0,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            }
        ).encode()
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
            },
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
        text = "".join(b.get("text", "") for b in data.get("content", []))
        usage = data.get("usage", {})
        return text, int(usage.get("input_tokens", approx)), int(usage.get("output_tokens", 0))

    def _mock(self, system: str, user: str, approx: int) -> tuple[str, int, int]:
        """Deterministic stand-in: reads the CARC and the denial wording.

        This is honest about what it is - no model is called. It exists so the
        pipeline, the policy engine and the eval can be demonstrated and tested
        with no API access, exactly as the brief permits.
        """
        # Only the letter counts. The prompt also carries SOP excerpts, and
        # those mention every CARC and every denial phrase - scoring against
        # them would classify DOC-008 from SOP-104's wording rather than from
        # the letter. A real model is told the same thing in the system prompt;
        # the mock has to be given the boundary explicitly.
        letter = user
        marker = "DENIAL LETTER"
        if marker in user:
            letter = user.split(marker, 1)[1]
        text = letter.lower()

        carc = None
        match = re.search(r"adjustment reason code\s*:?\s*(\d+)", text)
        if match:
            carc = match.group(1)

        by_carc = {
            "16": "missing_or_invalid_info",
            "197": "authorization_missing",
            "29": "timely_filing",
            "50": "medical_necessity",
            "18": "duplicate_claim",
            "27": "coverage_terminated",
        }
        category = by_carc.get(carc or "")
        if category is None:
            # Letters that print no reason code describe it in prose instead
            # (DOC-008, DOC-009, DOC-012), so these phrases are drawn from how
            # the letters actually read, not from the SOP titles.
            if "timely" in text or "filing limit" in text or "received after" in text:
                category = "timely_filing"
            elif any(
                p in text
                for p in ("medically necessary", "medical necessity", "necessity of the services",
                          "does not support the need", "not support the necessity")
            ):
                category = "medical_necessity"
            elif "duplicate" in text or "already been processed" in text:
                category = "duplicate_claim"
            elif any(
                p in text
                for p in ("coverage terminated", "coverage had terminated", "not an eligible member",
                          "policy ended", "coverage under this plan ended", "no longer eligible")
            ):
                category = "coverage_terminated"
            elif "authorization" in text or "pre-auth" in text or "precertification" in text:
                category = "authorization_missing"
            elif any(
                p in text
                for p in ("missing", "invalid", "modifier", "lacks information", "incomplete")
            ):
                category = "missing_or_invalid_info"
            else:
                category = "unreadable"

        payload = json.dumps(
            {
                "category": category,
                "carc": carc,
                "sop_id": "",
                "rationale": "mock backend: classified from CARC and denial wording",
                "confident": category != "unreadable",
            }
        )
        return payload, approx, max(1, len(payload) // 4)
