"""Contract tests for the pre-extra-round causal diagnosis guard.

The guard is a validation prerequisite, not a grant of extra attempts.
"""
from agent_crew.lineage_human_gate import extra_round_rca_refusal


BASE = {
    "category": "DESIGN",
    "finding": "123",
    "observed": "The serving reader accepts an obsolete candidate.",
    "expected": "The serving reader checks the current scoped authority.",
    "root_cause": "The approved design omitted a consuming-path version check.",
    "corrective_strategy": "Revise the owner-accepted design before implementation.",
    "evidence_ref": "https://github.com/example/project/issues/42#issuecomment-123",
    "acceptance": "Reject obsolete-version candidates and accept a current one.",
}


def test_causal_handoff_accepts_complete_design_diagnosis():
    assert extra_round_rca_refusal(BASE) is None


def test_missing_rca_denied():
    assert extra_round_rca_refusal(None) == "missing_failure_rca"


def test_wrong_category_denied():
    assert extra_round_rca_refusal({**BASE, "category": "MODEL_WEAK"}) == (
        "invalid_failure_rca:category"
    )


def test_missing_observation_and_evidence_denied():
    assert extra_round_rca_refusal({**BASE, "observed": ""}) == (
        "invalid_failure_rca:observed"
    )
    assert extra_round_rca_refusal({**BASE, "evidence_ref": ""}) == (
        "invalid_failure_rca:evidence_ref"
    )


def test_unknown_cause_requires_a_next_proof_step():
    unknown = {**BASE, "category": "UNKNOWN", "root_cause": "Not yet isolated."}
    assert extra_round_rca_refusal(unknown) == "invalid_failure_rca:next_proof"
    assert extra_round_rca_refusal({
        **unknown,
        "next_proof": "Replay the original failed HEAD against the frozen fixture.",
    }) is None


def test_causal_strategy_is_not_just_a_model_upgrade():
    # Model switching is allowed only as an evidence-backed corrective strategy.
    # A change in provider by itself is not a root-cause diagnosis.
    assert extra_round_rca_refusal({**BASE, "corrective_strategy": ""}) == (
        "invalid_failure_rca:corrective_strategy"
    )


def test_grant_finding_must_match_the_rca_finding():
    assert extra_round_rca_refusal(BASE, finding="123") is None
    assert extra_round_rca_refusal(BASE, finding="124") == (
        "invalid_failure_rca:finding_mismatch"
    )
    assert extra_round_rca_refusal({**BASE, "finding": None}, finding="123") == (
        "invalid_failure_rca:finding_mismatch"
    )
