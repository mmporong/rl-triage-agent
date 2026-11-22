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


def test_typed_schema_and_binding_keep_candidate_and_observation_roles_disjoint():
    facts, candidate_facts = fixture()
    observations = ["receipt:baseline:collision_count"]
    schema = G.typed_proposal_schema(
        list(candidate_facts), facts, candidate_facts, observations
    )
    phase = schema["oneOf"][1]["properties"]
    assert phase["mechanics_fact_id"]["enum"] == [
        "candidate:phase_25:mechanics.phase"
    ]
    assert phase["observation_fact_id"]["enum"] == observations
    raw = {
        "candidate_id": "phase_25",
        "mechanics_fact_id": "candidate:phase_25:mechanics.phase",
        "observation_fact_id": observations[0],
        "reason": "typed",
    }
    bound = G.bind_typed_proposal(
        raw, facts, list(candidate_facts), candidate_facts, observations
    )
    assert bound["citations"] == [
        {"id": "candidate:phase_25:mechanics.phase", "value": 25, "role": "mechanics"},
        {"id": observations[0], "value": 3, "role": "observation"},
    ]
    assert bound["native_diagnosis"]["synthetic_ranking_created"] is False


def test_typed_no_observation_requires_null_and_wrong_candidate_fact_is_rejected():
    facts, candidate_facts = fixture()
    raw = {
        "candidate_id": "phase_25",
        "mechanics_fact_id": "candidate:phase_25:mechanics.phase",
        "observation_fact_id": None,
        "reason": "no observation",
    }
    bound = G.bind_typed_proposal(raw, facts, list(candidate_facts), candidate_facts, [])
    assert bound["observation_fact_id"] is None
    raw["mechanics_fact_id"] = "candidate:no_intervention:mechanics.change"
    with pytest.raises(ValueError, match="not authorized"):
        G.bind_typed_proposal(raw, facts, list(candidate_facts), candidate_facts, [])


def test_eligible_recovery_excludes_failed_controller_and_attempted_repairs_in_order():
    catalog = ["failed", "repair-b", "repair-a", "repair-c"]
    assert G.eligible_recovery_candidates(catalog, ["failed"], ["repair-b"], 3) == [
        "repair-a",
        "repair-c",
    ]
    assert G.eligible_recovery_candidates(catalog, ["failed"], ["repair-b"], 1) == []
    with pytest.raises(ValueError, match="roles must be disjoint"):
        G.eligible_recovery_candidates(catalog, ["failed"], ["failed"], 3)


def test_validated_recovery_requires_all_strict_cases_and_zero_collisions():
    state = G.advance_validated_recovery(
        [],
        "repair-a",
        ["repair-a", "repair-b"],
        max_attempts=3,
        development_case_count=3,
        strict_success_count=2,
        body_collision_count=0,
    )
    assert state == {
        "attempted": ["repair-a"],
        "status": "continue",
        "adopted": None,
        "strict_development_gate_met": False,
    }
    adopted = G.advance_validated_recovery(
        ["repair-a"],
        "repair-b",
        ["repair-b"],
        max_attempts=3,
        development_case_count=3,
        strict_success_count=3,
        body_collision_count=0,
    )
    assert adopted["status"] == "adopted"
    assert adopted["adopted"] == "repair-b"
    assert adopted["strict_development_gate_met"] is True
    collision = G.advance_validated_recovery(
        [],
        "repair-a",
        ["repair-a"],
        max_attempts=1,
        development_case_count=3,
        strict_success_count=3,
        body_collision_count=1,
    )
    assert collision["status"] == "budget_exhausted"
    assert collision["adopted"] is None
