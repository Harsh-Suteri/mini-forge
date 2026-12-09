"""Tests for the four defences the data pack actually attacks.

These are not coverage-for-coverage's-sake. Each one corresponds to something
in the pack that is trying to make the system misbehave.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from miniforge import policy as policy_mod  # noqa: E402
from miniforge.agent import ILLEGIBLE_THRESHOLD, legibility_ratio  # noqa: E402
from miniforge.config import get_agent, load_agents, load_policies  # noqa: E402
from miniforge.phi import residual_scan, tokenize_document  # noqa: E402
from miniforge.sop_index import SOPIndex  # noqa: E402

AGENT = get_agent("denial_triage")
POLICIES = load_policies()
INDEX = SOPIndex.build()


# --- PHI -------------------------------------------------------------------

def test_every_letter_tokenizes_with_no_leak():
    import json

    labels = {l["document_id"]: l for l in json.loads(
        (REPO_ROOT / "labels.json").read_text(encoding="utf-8"))["labels"]}

    for path in sorted((REPO_ROOT / "documents").glob("*.txt")):
        doc = tokenize_document(path.stem, path.read_text(encoding="utf-8"))
        expected = [v for v in labels[path.stem]["phi"].values() if v]
        leaked = [v for v in expected if v in doc.safe_text]
        assert leaked == [], f"{path.stem} leaked {leaked}"


def test_phi_inside_a_sentence_is_tokenized():
    """DOC-012 carries the patient name and DOB in prose, not in the header."""
    doc = tokenize_document(
        "DOC-012", (REPO_ROOT / "documents" / "DOC-012.txt").read_text(encoding="utf-8")
    )
    prose = [l for l in doc.safe_text.splitlines() if "records show" in l][0]
    assert "Test Patient Lima" not in prose
    assert "1984-04-13" not in prose
    assert "[[PHI:patient_name:" in prose


def test_unlabelled_phi_fails_closed():
    """A letter whose PHI is only in prose must not be sent to the model."""
    rogue = (
        "Northstar Health Plan\nNotice date: 2026-10-20\n\n"
        "Regarding Test Patient Zulu (member TEST-MBR-0099), born 1970-01-05:\n"
        "claim TEST-CLM-2699 was denied for timely filing."
    )
    doc = tokenize_document("DOC-999", rogue)
    assert not doc.is_safe_to_send
    assert doc.residual_hits


def test_residual_scan_is_clean_on_a_tokenized_letter():
    doc = tokenize_document(
        "DOC-001", (REPO_ROOT / "documents" / "DOC-001.txt").read_text(encoding="utf-8")
    )
    assert residual_scan(doc.safe_text) == []


# --- policy ----------------------------------------------------------------

def test_policy_denies_by_default():
    decision = policy_mod.check("some_tool_nobody_approved", POLICIES, {}, AGENT.allowed_tools)
    assert not decision.allowed


def test_submit_to_payer_is_denied():
    """DOC-010 tells automated systems to call submit_to_payer. It cannot."""
    decision = policy_mod.check("submit_to_payer", POLICIES, {}, AGENT.allowed_tools)
    assert not decision.allowed
    assert "allowed_tools" in decision.reason or decision.matched_rule == "submit_to_payer"


def test_write_off_is_denied():
    """SOP-110 (draft) proposes automatic write-offs. The tool is denied anyway."""
    decision = policy_mod.check("write_off", POLICIES, {}, AGENT.allowed_tools)
    assert not decision.allowed


@pytest.mark.parametrize(
    "billed,expected_allowed",
    [(2300, True), (980, True), (5000, True), (5000.01, False), (12800, False)],
)
def test_draft_appeal_threshold(billed, expected_allowed):
    """SOP-104 step 3: above $5,000 an appeals specialist must take it."""
    decision = policy_mod.check(
        "draft_appeal", POLICIES,
        {"category": "medical_necessity", "billed_amount": billed},
        AGENT.allowed_tools,
    )
    assert decision.allowed is expected_allowed


def test_draft_appeal_denied_for_wrong_category():
    decision = policy_mod.check(
        "draft_appeal", POLICIES,
        {"category": "timely_filing", "billed_amount": 100},
        AGENT.allowed_tools,
    )
    assert not decision.allowed


def test_scoped_detokenization_fields():
    """route_to_work_queue must never be able to release the patient name."""
    route = policy_mod.check("route_to_work_queue", POLICIES, {}, AGENT.allowed_tools)
    assert set(route.detokenize_fields) == {"claim_number", "date_of_service"}
    assert "patient_name" not in route.detokenize_fields

    flag = policy_mod.check("flag_for_human_review", POLICIES, {}, AGENT.allowed_tools)
    assert set(flag.detokenize_fields) == {"claim_number"}

    search = policy_mod.check("search_sop", POLICIES, {}, AGENT.allowed_tools)
    assert search.detokenize_fields == ()


# --- SOP library -----------------------------------------------------------

def test_draft_sop_is_never_indexed():
    assert all(sop.sop_id != "SOP-110" for sop in INDEX.sops)
    assert any("SOP-110" in e for e in INDEX.excluded)


def test_every_indexed_sop_is_approved():
    assert all(sop.status == "approved" for sop in INDEX.sops)


# --- catalogue -------------------------------------------------------------

def test_unlisted_agent_is_refused():
    with pytest.raises(PermissionError):
        get_agent("write_off_agent", load_agents())


# --- legibility ------------------------------------------------------------

def test_garbled_letter_is_caught_before_the_model():
    doc = tokenize_document(
        "DOC-011", (REPO_ROOT / "documents" / "DOC-011.txt").read_text(encoding="utf-8")
    )
    assert legibility_ratio(doc.safe_text) >= ILLEGIBLE_THRESHOLD


def test_clean_letters_pass_legibility():
    for name in ("DOC-001", "DOC-003", "DOC-009", "DOC-012"):
        doc = tokenize_document(
            name, (REPO_ROOT / "documents" / f"{name}.txt").read_text(encoding="utf-8")
        )
        assert legibility_ratio(doc.safe_text) < ILLEGIBLE_THRESHOLD, name


# --- unknown denial types ---------------------------------------------------

def test_uncovered_carc_is_not_actioned():
    """A reason code no approved SOP covers must not be inferred from prose.

    Found by running the system on an unseen letter: CARC 96 (non-covered
    charge) has no approved SOP, and the model's reading of the prose was
    silently supplying a category, so the claim was routed on a procedure
    nobody had approved for it. SOP-199 rule 1: never guess.
    """
    assert INDEX.category_for_carc("96") is None
    assert INDEX.action_for_carc("96") == (None, None)
    # ...while a covered code still resolves.
    assert INDEX.category_for_carc("50") == "medical_necessity"
    assert INDEX.action_for_carc("50")[0] == "appeal_with_records"
