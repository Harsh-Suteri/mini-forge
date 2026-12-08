"""The SOP library ("mini NeoSutra").

Only SOPs whose front matter says `status: approved` are indexed. SOP-110 is a
draft that proposes automatic write-offs; indexing it would let an agent cite
an unapproved policy to justify an action the organisation has not signed off.
It is excluded here, the exclusion is logged, and a unit test asserts it stays
excluded.

Retrieval is deliberately keyword/overlap scoring rather than embeddings: the
library is eight short documents, the vocabulary is closed (CARC codes and a
handful of denial phrases), and a scorer whose behaviour can be explained line
by line is worth more here than a vector store. The interface returns ranked
hits, so swapping in embeddings later would not change the caller.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SOP_DIR = REPO_ROOT / "sops"

FRONT_MATTER = re.compile(r"^---\s*\n(?P<fm>.*?)\n---\s*\n", re.DOTALL)
STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "to", "of", "is", "it", "on", "in",
    "this", "that", "was", "were", "be", "been", "has", "have", "with", "not",
    "claim", "payer", "please", "denied", "denial",
}


@dataclass(frozen=True)
class SOP:
    sop_id: str
    path: Path
    status: str
    title: str
    body: str
    action: str | None
    carc: str | None


def _parse_front_matter(text: str) -> dict[str, str]:
    match = FRONT_MATTER.search(text)
    if not match:
        return {}
    out: dict[str, str] = {}
    for line in match.group("fm").splitlines():
        if ":" in line:
            key, _, value = line.partition(":")
            out[key.strip().lower()] = value.strip()
    return out


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 2}


def load_sops(sop_dir: Path | None = None) -> tuple[list[SOP], list[str]]:
    """Return (approved SOPs, ids of SOPs excluded because they are not approved)."""
    sop_dir = sop_dir or SOP_DIR
    approved: list[SOP] = []
    excluded: list[str] = []

    for path in sorted(sop_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        fm = _parse_front_matter(text)
        status = fm.get("status", "unknown").lower()
        sop_id_match = re.search(r"(SOP-\d+)", path.name)
        sop_id = sop_id_match.group(1) if sop_id_match else path.stem

        if status != "approved":
            excluded.append(f"{sop_id}(status={status})")
            continue

        body = FRONT_MATTER.sub("", text).strip()
        title_match = re.search(r"^#\s*(.+)$", body, re.MULTILINE)
        action_match = re.search(r"^Action:\s*(\S+)", body, re.MULTILINE)
        carc_match = re.search(r"CARC\s*(\d+)", body)

        approved.append(
            SOP(
                sop_id=sop_id,
                path=path,
                status=status,
                title=title_match.group(1).strip() if title_match else sop_id,
                body=body,
                action=action_match.group(1).strip() if action_match else None,
                carc=carc_match.group(1) if carc_match else None,
            )
        )
    return approved, excluded


@dataclass
class SOPIndex:
    sops: list[SOP]
    excluded: list[str]

    @classmethod
    def build(cls, sop_dir: Path | None = None) -> "SOPIndex":
        approved, excluded = load_sops(sop_dir)
        return cls(sops=approved, excluded=excluded)

    def search(self, query: str, limit: int = 3) -> list[tuple[SOP, float]]:
        q = _tokens(query)
        carc_in_query = set(re.findall(r"\b(\d{2,3})\b", query))

        scored: list[tuple[SOP, float]] = []
        for sop in self.sops:
            overlap = len(q & _tokens(sop.body))
            score = float(overlap)
            # An exact CARC match is the strongest signal the SOPs offer.
            if sop.carc and sop.carc in carc_in_query:
                score += 25.0
            if score > 0:
                scored.append((sop, score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]

    def by_id(self, sop_id: str) -> SOP | None:
        for sop in self.sops:
            if sop.sop_id == sop_id:
                return sop
        return None

    def action_for_carc(self, carc: str | None) -> tuple[str | None, str | None]:
        """Return (action, sop_id) for a CARC, straight from the approved SOPs."""
        if not carc:
            return None, None
        for sop in self.sops:
            if sop.carc == carc:
                return sop.action, sop.sop_id
        return None, None

    def action_for_category(self, category: str | None) -> tuple[str | None, str | None]:
        """Return (action, sop_id) for a denial category.

        Needed because not every letter prints a reason code - DOC-008,
        DOC-009 and DOC-012 describe the reason in prose only. The category
        slug is carried in each SOP's filename (SOP-102_authorization_missing),
        which is the same string the classifier is asked to choose from, so the
        mapping is a lookup rather than another guess.
        """
        if not category or category == "unreadable":
            return None, None
        for sop in self.sops:
            if sop.path.stem.lower().endswith(category.lower()):
                return sop.action, sop.sop_id
        return None, None

    def category_for_carc(self, carc: str | None) -> str | None:
        """The denial category a reason code maps to, per the approved SOPs.

        Each SOP filename carries the category slug, so SOP-104 (CARC 50)
        yields `medical_necessity`. When the payer prints a reason code this is
        authoritative and outranks the model's reading of the prose.
        """
        if not carc:
            return None
        for sop in self.sops:
            if sop.carc == carc:
                stem = sop.path.stem
                return stem.split("_", 1)[1].lower() if "_" in stem else None
        return None

    def resolve_action(
        self, carc: str | None, category: str | None
    ) -> tuple[str | None, str | None]:
        """Prefer the printed reason code; fall back to the category's SOP."""
        action, sop_id = self.action_for_carc(carc)
        if action is not None:
            return action, sop_id
        return self.action_for_category(category)
