import pytest
from rl_triage import grounded_recovery as G
from rl_triage import probe_loop


def fixture():
    facts = {
        "host:case_count": 3,
        "receipt:baseline:collision_count": 3,
        "candidate:no_intervention:mechanics.change": False,
        "candidate:phase_25:mechanics.phase": 25,
    }
    candidate_facts = {
        "no_intervention": ["candidate:no_intervention:mechanics.change"],
        "phase_25": ["candidate:phase_25:mechanics.phase"],
    }
    return facts, candidate_facts


def proposal(candidate_id, claims):
    return {
        "candidate_id": candidate_id,
        "ranking": list(probe_loop.MECHANISMS),
        "claim_ids": claims,
        "reason": "bounded source-grounded proposal",
    }


def test_schema_branch_excludes_other_candidate_mechanics():
    facts, candidate_facts = fixture()
    schema = G.proposal_schema(list(candidate_facts), facts, candidate_facts)
    phase_branch = schema["oneOf"][1]
    allowed = phase_branch["properties"]["claim_ids"]["items"]["enum"]
    assert "candidate:phase_25:mechanics.phase" in allowed
    assert "candidate:no_intervention:mechanics.change" not in allowed
    assert "receipt:baseline:collision_count" in allowed


def test_host_binds_exact_values_and_runs_original_hold_validation():
    facts, candidate_facts = fixture()
    raw = proposal(
        "phase_25",
        ["candidate:phase_25:mechanics.phase", "receipt:baseline:collision_count"],
    )
    bound = G.bind_fact_ids(raw, facts, list(candidate_facts), candidate_facts)
    assert bound["claims"] == [
        {"id": "candidate:phase_25:mechanics.phase", "value": 25},
        {"id": "receipt:baseline:collision_count", "value": 3},
    ]
    assert bound["native_decision"]["action"] == "hold"


def test_binding_rejects_other_candidate_fact_and_missing_receipt():
    facts, candidate_facts = fixture()
    with pytest.raises(ValueError, match="selected candidate mechanics"):
        G.bind_fact_ids(
            proposal(
                "phase_25",
                [
                    "candidate:no_intervention:mechanics.change",
                    "receipt:baseline:collision_count",
                ],
            ),
            facts,
            list(candidate_facts),
            candidate_facts,
        )
    with pytest.raises(ValueError, match="runtime receipt"):
        G.bind_fact_ids(
            proposal("phase_25", ["candidate:phase_25:mechanics.phase", "host:case_count"]),
            facts,
            list(candidate_facts),
            candidate_facts,
        )


def test_bounded_state_prevents_repeats_and_preserves_hold_option():
    catalog = ["no_intervention", "phase_25", "contact_feedback"]
    assert G.bounded_candidate_ids(catalog, ["phase_25"], "no_intervention", 3) == [
        "no_intervention",
        "contact_feedback",
    ]
    state = G.advance(
        ["phase_25"],
        "contact_feedback",
        no_intervention_id="no_intervention",
        max_attempts=3,
        adoption_threshold_met=True,
    )
    assert state == {
        "attempted": ["phase_25", "contact_feedback"],
        "status": "adopted",
        "adopted": "contact_feedback",
    }
    with pytest.raises(ValueError, match="already attempted"):
        G.advance(
            ["phase_25"],
            "phase_25",
            no_intervention_id="no_intervention",
            max_attempts=3,
            adoption_threshold_met=False,
        )
