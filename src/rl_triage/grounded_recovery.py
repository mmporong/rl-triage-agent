"""동일 동결 정책의 3-arm 고정 평가 결과를 엄격히 검증하고 회복을 판정한다.

GPU 실행과 결과 파일의 출처·프로세스 소유권 검증은 실행 부모가 맡는다. 이 모듈은
``fixed_eval_v1``이 기록한 JSON 본문만 검증하며 모델·네트워크·GPU를 사용하지 않는다.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from rl_triage import active_diagnosis as AD
from rl_triage import probe_loop as PL
from rl_triage import recovery as RC

PROTOCOL = "fixed_eval_v1"
TASK = "Isaac-Velocity-Flat-Unitree-Go2-v0"
EVAL_SEED = 2026
ENVS_PER_CONDITION = 40
HORIZON_STEPS = 1000
STEP_DT = 0.02
NUM_ENVS = 1040
WALK_FRACTION = 0.5
REF_FALL_MAX = 0.05
REL_TOL = 3.0e-6
ABS_TOL = 1.0e-6

ARMS = ("fault_before", "fault_sham", "callback_fixed")
GRID = tuple(
    (float(vx), float(vy), float(yaw))
    for vx in (-1, 0, 1)
    for vy in (-1, 0, 1)
    for yaw in (-1, 0, 1)
    if (vx, vy, yaw) != (0, 0, 0)
)
STANDSTILL = {
    "lin_vel_rmse_mps": math.sqrt(sum(vx * vx + vy * vy for vx, vy, _ in GRID) / len(GRID)),
    "yaw_rate_rmse_radps": math.sqrt(sum(yaw * yaw for _, _, yaw in GRID) / len(GRID)),
}

TOP_KEYS = {
    "protocol", "protocol_sha256_lf", "task", "eval_seed", "num_envs", "horizon_steps", "step_dt",
    "action_scale", "standstill", "versions", "name", "checkpoint", "metrics", "by_condition", "elapsed_s",
    "started_at", "finished_at",
}
METRIC_KEYS = {"fall_rate", "mean_survival_s", "lin_vel_rmse_mps", "yaw_rate_rmse_radps"}
ROW_KEYS = {
    "command", "fall_rate", "lin_vel_rmse_mps", "yaw_rate_rmse_radps", "num_envs", "fall_count",
    "alive_steps_sum", "lin_error_sq_sum", "yaw_error_sq_sum",
}
VERSION_KEYS = {"torch", "gpu", "isaaclab", "isaaclab_tasks", "isaaclab_rl", "rsl-rl-lib", "isaacsim"}
CLAIMS = {
    "policy_weights_repaired": False,
    "cause_confirmed": False,
    "model_selected_intervention": False,
    "superiority_proven": False,
    "generalization_proven": False,
    "statistical_significance_proven": False,
}
SCOPE = "동일 동결 정책·한 고정 task/seed/grid의 등록 콜백 교정 후 행동 회복"


def _mapping(value: Any, label: str, keys: set[str]) -> dict:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{label} 필드가 고정 스키마와 다르다")
    return value


def _number(value: Any, label: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label}은 유한한 숫자여야 한다")
    result = float(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{label}은 {minimum} 이상이어야 한다")
    return result


def _integer(value: Any, label: str, *, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label}은 정수여야 한다")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{label} 범위가 잘못됐다")
    return value


def _close(actual: Any, expected: float, label: str) -> float:
    value = _number(actual, label)
    if not math.isclose(value, expected, rel_tol=REL_TOL, abs_tol=ABS_TOL):
        raise ValueError(f"{label} 재집계 값이 다르다")
    return value


def _utc(value: Any, label: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{label}은 UTC ISO-8601 문자열이어야 한다")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{label}은 UTC ISO-8601 문자열이어야 한다") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError(f"{label}은 UTC 시각이어야 한다")
    return parsed


def _strict_equal(actual: Any, expected: Any, label: str) -> None:
    if isinstance(actual, bool) or isinstance(expected, bool) or actual != expected or type(actual) is not type(expected):
        raise ValueError(f"{label}이 기대값과 다르다")


def validate_fixed_report(report: dict, expected: dict) -> dict:
    """``fixed_eval_v1`` 결과 본문과 호출자가 고정한 실행 결합값을 검증한다."""
    r = _mapping(report, "report", TOP_KEYS)
    required = {"name", "checkpoint_file", "checkpoint_sha256", "action_scale", "protocol_sha256_lf"}
    if not isinstance(expected, dict) or not required.issubset(expected):
        raise ValueError("expected 필수 결합값이 없다")

    fixed = {
        "protocol": PROTOCOL, "task": TASK, "eval_seed": EVAL_SEED, "num_envs": NUM_ENVS,
        "horizon_steps": HORIZON_STEPS, "step_dt": STEP_DT,
    }
    for key, value in fixed.items():
        _strict_equal(r[key], value, key)
    for key in ("name", "protocol_sha256_lf", "action_scale"):
        _strict_equal(r[key], expected[key], key)
    _number(r["action_scale"], "action_scale")
    for key in ("protocol_sha256_lf",):
        if not isinstance(r[key], str) or len(r[key]) != 64 or any(c not in "0123456789abcdef" for c in r[key]):
            raise ValueError(f"{key}은 소문자 SHA-256이어야 한다")

    checkpoint = _mapping(r["checkpoint"], "checkpoint", {"file", "sha256"})
    _strict_equal(checkpoint["file"], expected["checkpoint_file"], "checkpoint.file")
    _strict_equal(checkpoint["sha256"], expected["checkpoint_sha256"], "checkpoint.sha256")
    if not isinstance(checkpoint["file"], str) or not checkpoint["file"] or "/" in checkpoint["file"] or "\\" in checkpoint["file"]:
        raise ValueError("checkpoint.file은 파일 이름이어야 한다")
    if not isinstance(checkpoint["sha256"], str) or len(checkpoint["sha256"]) != 64 \
            or any(c not in "0123456789abcdef" for c in checkpoint["sha256"]):
        raise ValueError("checkpoint.sha256은 소문자 SHA-256이어야 한다")

    standstill = _mapping(r["standstill"], "standstill", set(STANDSTILL))
    for key, value in STANDSTILL.items():
        _close(standstill[key], value, f"standstill.{key}")

    versions = _mapping(r["versions"], "versions", VERSION_KEYS)
    for key, value in versions.items():
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(f"versions.{key}은 문자열 또는 null이어야 한다")
    if not isinstance(versions["torch"], str) or not isinstance(versions["gpu"], str):
        raise ValueError("torch와 gpu 버전 결합값이 없다")

    rows = r["by_condition"]
    if not isinstance(rows, list) or len(rows) != len(GRID):
        raise ValueError("by_condition은 순서가 고정된 26개 행이어야 한다")
    total_falls = 0
    total_alive = 0
    total_lin_sq = 0.0
    total_yaw_sq = 0.0
    for index, (row_value, command) in enumerate(zip(rows, GRID, strict=True)):
        row = _mapping(row_value, f"by_condition[{index}]", ROW_KEYS)
        if not isinstance(row["command"], list) or len(row["command"]) != 3:
            raise ValueError(f"by_condition[{index}].command 형식이 잘못됐다")
        for axis, (actual, wanted) in enumerate(zip(row["command"], command, strict=True)):
            _strict_equal(actual, wanted, f"by_condition[{index}].command[{axis}]")
        count = _integer(row["num_envs"], f"by_condition[{index}].num_envs", minimum=40, maximum=40)
        falls = _integer(row["fall_count"], f"by_condition[{index}].fall_count", minimum=0, maximum=count)
        alive = _integer(row["alive_steps_sum"], f"by_condition[{index}].alive_steps_sum",
                         minimum=1, maximum=ENVS_PER_CONDITION * HORIZON_STEPS)
        lin_sq = _number(row["lin_error_sq_sum"], f"by_condition[{index}].lin_error_sq_sum", minimum=0.0)
        yaw_sq = _number(row["yaw_error_sq_sum"], f"by_condition[{index}].yaw_error_sq_sum", minimum=0.0)
        _close(row["fall_rate"], falls / count, f"by_condition[{index}].fall_rate")
        _close(row["lin_vel_rmse_mps"], math.sqrt(lin_sq / alive), f"by_condition[{index}].lin_vel_rmse_mps")
        _close(row["yaw_rate_rmse_radps"], math.sqrt(yaw_sq / alive), f"by_condition[{index}].yaw_rate_rmse_radps")
        total_falls += falls
        total_alive += alive
        total_lin_sq += lin_sq
        total_yaw_sq += yaw_sq

    metrics = _mapping(r["metrics"], "metrics", METRIC_KEYS)
    recomputed = {
        "fall_rate": total_falls / NUM_ENVS,
        "mean_survival_s": total_alive / NUM_ENVS * STEP_DT,
        "lin_vel_rmse_mps": math.sqrt(total_lin_sq / total_alive),
        "yaw_rate_rmse_radps": math.sqrt(total_yaw_sq / total_alive),
    }
    for key, value in recomputed.items():
        _close(metrics[key], value, f"metrics.{key}")

    elapsed = _number(r["elapsed_s"], "elapsed_s", minimum=0.0)
    started = _utc(r["started_at"], "started_at")
    finished = _utc(r["finished_at"], "finished_at")
    duration = (finished - started).total_seconds()
    if duration < 0 or abs(duration - elapsed) > 1.1:
        raise ValueError("시작·종료 시각과 elapsed_s가 결합되지 않는다")
    return copy.deepcopy(r)


def _behavior(report: dict) -> dict:
    metrics = report["metrics"]
    return {
        "survival_s": metrics["mean_survival_s"],
        "horizon_s": report["horizon_steps"] * report["step_dt"],
        "fall_frac": metrics["fall_rate"],
        "err_xy": metrics["lin_vel_rmse_mps"],
        "err_yaw": metrics["yaw_rate_rmse_radps"],
    }


def summarize_triplet(reports: dict) -> dict:
    """세 본문의 수치 조건을 비교한다. 실행 출처와 회복 증명은 부모가 결합한다."""
    if not isinstance(reports, dict) or set(reports) != set(ARMS):
        raise ValueError("reports는 fault_before, fault_sham, callback_fixed 세 arm이어야 한다")
    checked = {}
    for arm in ARMS:
        report = reports[arm]
        if not isinstance(report, dict):
            raise ValueError("검증되지 않은 report 스키마가 섞여 있다")
        try:
            checkpoint = report["checkpoint"]
            expected = {"name": arm, "checkpoint_file": checkpoint["file"],
                        "checkpoint_sha256": checkpoint["sha256"], "action_scale": report["action_scale"],
                        "protocol_sha256_lf": report["protocol_sha256_lf"]}
        except (KeyError, TypeError) as exc:
            raise ValueError("검증되지 않은 report 스키마가 섞여 있다") from exc
        checked[arm] = validate_fixed_report(report, expected)
    reports = checked
    common_keys = (
        "protocol", "protocol_sha256_lf", "task", "eval_seed", "num_envs", "horizon_steps", "step_dt",
        "action_scale", "standstill", "versions", "checkpoint",
    )
    reference = reports[ARMS[0]]
    for arm in ARMS[1:]:
        for key in common_keys:
            if reports[arm][key] != reference[key]:
                raise ValueError(f"3-arm 공통값 {key}이 다르다")

    behavior = {arm: _behavior(reports[arm]) for arm in ARMS}
    corrected = behavior["callback_fixed"]
    bands = RC.derive_bands([RC.compare(corrected, corrected)])
    relative = {
        arm: RC.verdict(RC.compare(behavior[arm], corrected), bands)
        for arm in ("fault_before", "fault_sham")
    }
    failed_before = relative["fault_before"]["failed"]
    failed_sham = relative["fault_sham"]["failed"]
    same_nonempty_failure = bool(failed_before) and set(failed_before) == set(failed_sham)
    both_unhealthy = all(relative[arm]["label"] == "unhealthy" for arm in relative)

    sham_checks = {
        "sham_vs_before": RC.verdict(
            RC.compare(behavior["fault_sham"], behavior["fault_before"]),
            RC.derive_bands([RC.compare(behavior["fault_before"], behavior["fault_before"])]),
        ),
        "before_vs_sham": RC.verdict(
            RC.compare(behavior["fault_before"], behavior["fault_sham"]),
            RC.derive_bands([RC.compare(behavior["fault_sham"], behavior["fault_sham"])]),
        ),
    }
    sham_equivalent = all(item["label"] == "healthy" for item in sham_checks.values())
    corrected_walks = (
        corrected["err_xy"] < WALK_FRACTION * reports["callback_fixed"]["standstill"]["lin_vel_rmse_mps"]
        and corrected["fall_frac"] <= REF_FALL_MAX
    )
    conditions_met = corrected_walks and both_unhealthy and same_nonempty_failure and sham_equivalent
    control_valid = sham_equivalent and set(failed_before) == set(failed_sham)
    if not control_valid:
        status = "control_invalid"
    elif not corrected_walks:
        status = "no_recovery"
    elif not both_unhealthy or not same_nonempty_failure:
        status = "no_failure_observed"
    else:
        status = "recovery_conditions_met"
    return {
        "status": status,
        "recovery_conditions_met": conditions_met,
        "execution_provenance_verified": False,
        "control_valid": control_valid,
        "corrected_walks": corrected_walks,
        "faults_both_unhealthy": both_unhealthy,
        "same_nonempty_failed_metrics": same_nonempty_failure,
        "sham_equivalent": sham_equivalent,
        "failed_metrics": {arm: relative[arm]["failed"] for arm in relative},
        "relative_to_corrected": relative,
        "sham_equivalence_checks": sham_checks,
        "behavior": behavior,
        "bands": bands,
        "claims": dict(CLAIMS),
        "scope": SCOPE,
    }


def _source_scalar(value: object) -> bool:
    return isinstance(value, (str, bool, int, float)) and not (
        isinstance(value, float) and not math.isfinite(value)
    )


def _source_facts(facts: Mapping[str, object]) -> dict[str, object]:
    if not isinstance(facts, Mapping):
        raise ValueError("facts must be an object")
    clean = {}
    for fact_id, value in facts.items():
        if not isinstance(fact_id, str) or not fact_id or not _source_scalar(value):
            raise ValueError("facts need non-empty string IDs and finite JSON scalar values")
        clean[fact_id] = value
    return clean


def proposal_schema(
    available_candidates: Sequence[str],
    public_facts: Mapping[str, object],
    candidate_fact_ids: Mapping[str, Sequence[str]],
) -> dict:
    """후보별 branch로 다른 후보의 mechanics fact 인용을 문법에서 제외한다."""
    facts = _source_facts(public_facts)
    available = list(available_candidates)
    if (
        not available
        or any(not isinstance(item, str) or not item for item in available)
        or len(set(available)) != len(available)
    ):
        raise ValueError("available candidates must be unique non-empty strings")
    if set(candidate_fact_ids) != set(available):
        raise ValueError("candidate fact map must exactly cover available candidates")
    all_candidate_facts = {
        fact_id for values in candidate_fact_ids.values() for fact_id in values
    }
    shared = sorted(set(facts) - all_candidate_facts)
    branches = []
    for candidate_id in available:
        own = list(candidate_fact_ids[candidate_id])
        if not own or any(fact_id not in facts for fact_id in own):
            raise ValueError("candidate facts must be non-empty known fact IDs")
        branches.append(
            {
                "type": "object",
                "required": ["candidate_id", "ranking", "claim_ids", "reason"],
                "properties": {
                    "candidate_id": {"const": candidate_id},
                    "ranking": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(PL.MECHANISMS)},
                        "minItems": len(PL.MECHANISMS),
                        "maxItems": len(PL.MECHANISMS),
                        "uniqueItems": True,
                    },
                    "claim_ids": {
                        "type": "array",
                        "items": {"type": "string", "enum": sorted({*shared, *own})},
                        "minItems": 2,
                        "uniqueItems": True,
                    },
                    "reason": {"type": "string", "minLength": 1},
                },
                "additionalProperties": False,
            }
        )
    return {"oneOf": branches}


def bind_fact_ids(
    raw: object,
    public_facts: Mapping[str, object],
    available_candidates: Sequence[str],
    candidate_fact_ids: Mapping[str, Sequence[str]],
    *,
    receipt_prefix: str = "receipt:",
) -> dict:
    """모델이 고른 ID를 host 값과 결합해 원본 native HOLD 계약으로 검증한다."""
    facts = _source_facts(public_facts)
    available = list(available_candidates)
    expected = {"candidate_id", "ranking", "claim_ids", "reason"}
    if not isinstance(raw, Mapping) or set(raw) != expected:
        raise ValueError("proposal fields do not match the ID citation contract")
    candidate_id = raw["candidate_id"]
    if candidate_id not in available:
        raise ValueError("candidate is outside the available bounded catalog")
    if set(candidate_fact_ids) != set(available):
        raise ValueError("candidate fact map must exactly cover available candidates")
    own = set(candidate_fact_ids[candidate_id])
    claim_ids = raw["claim_ids"]
    if (
        not isinstance(claim_ids, list)
        or len(claim_ids) < 2
        or len(claim_ids) != len(set(claim_ids))
        or any(not isinstance(fact_id, str) or fact_id not in facts for fact_id in claim_ids)
    ):
        raise ValueError("claim IDs are unknown, duplicated, or incomplete")
    if not own.intersection(claim_ids):
        raise ValueError("proposal must cite the selected candidate mechanics")
    receipt_ids = [fact_id for fact_id in facts if fact_id.startswith(receipt_prefix)]
    if receipt_ids and not any(fact_id.startswith(receipt_prefix) for fact_id in claim_ids):
        raise ValueError("proposal must cite an available runtime receipt")
    claims = [{"id": fact_id, "value": facts[fact_id]} for fact_id in claim_ids]
    native = AD.validate_decision(
        {
            "ranking": raw["ranking"],
            "probe": None,
            "action": "hold",
            "reason": raw["reason"],
            "claims": claims,
            "expected_outcomes": {},
        },
        {"facts": facts, "observed": [], "budget_left": 0},
    )
    return {
        "candidate_id": candidate_id,
        "claim_ids": list(claim_ids),
        "claims": claims,
        "reason": raw["reason"].strip(),
        "native_decision": native,
        "citation_mode": "model_selects_public_fact_ids_host_binds_exact_values",
    }


def bounded_candidate_ids(
    catalog: Sequence[str], attempted: Sequence[str], no_intervention_id: str, max_attempts: int
) -> list[str]:
    """미시도 후보와 예산을 소비하지 않는 HOLD 선택을 반환한다."""
    if max_attempts < 0:
        raise ValueError("max_attempts must be non-negative")
    candidates, used = list(catalog), list(attempted)
    if len(set(candidates)) != len(candidates) or len(set(used)) != len(used):
        raise ValueError("catalog and attempted IDs must not contain duplicates")
    if no_intervention_id not in candidates or any(item not in candidates for item in used):
        raise ValueError("catalog does not cover the recovery state")
    if len(used) >= max_attempts:
        return [no_intervention_id]
    return [item for item in candidates if item == no_intervention_id or item not in used]


def advance(
    attempted: Sequence[str],
    candidate_id: str,
    *,
    no_intervention_id: str,
    max_attempts: int,
    adoption_threshold_met: bool | None,
) -> dict:
    """도메인 receipt 의미를 해석하지 않고 bounded loop 상태만 전이한다."""
    used = list(attempted)
    if candidate_id == no_intervention_id:
        return {"attempted": used, "status": "hold_no_intervention", "adopted": None}
    if candidate_id in used:
        raise ValueError("candidate intervention was already attempted")
    if len(used) >= max_attempts:
        raise ValueError("candidate attempt budget is exhausted")
    if not isinstance(adoption_threshold_met, bool):
        raise ValueError("an intervention proposal needs a host adoption verdict")
    used.append(candidate_id)
    if adoption_threshold_met:
        return {"attempted": used, "status": "adopted", "adopted": candidate_id}
    status = "budget_exhausted" if len(used) >= max_attempts else "continue"
    return {"attempted": used, "status": status, "adopted": None}


def source_fact_sha256(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def typed_proposal_schema(
    available_candidates: Sequence[str],
    public_facts: Mapping[str, object],
    candidate_fact_ids: Mapping[str, Sequence[str]],
    observation_fact_ids: Sequence[str],
) -> dict:
    """후보·mechanics·observation 역할을 별도 typed 필드로 고정한다."""
    facts = _source_facts(public_facts)
    available = list(available_candidates)
    observations = list(observation_fact_ids)
    if set(candidate_fact_ids) != set(available):
        raise ValueError("candidate fact map must exactly cover available candidates")
    if len(set(observations)) != len(observations) or any(item not in facts for item in observations):
        raise ValueError("observation fact IDs must be unique known facts")
    candidate_values = {item for values in candidate_fact_ids.values() for item in values}
    if candidate_values.intersection(observations):
        raise ValueError("candidate mechanics and observation fact roles must be disjoint")
    branches = []
    for candidate_id in available:
        mechanics = list(candidate_fact_ids[candidate_id])
        if not mechanics or any(item not in facts for item in mechanics):
            raise ValueError("candidate mechanics facts must be non-empty known facts")
        observation_schema = (
            {"type": "string", "enum": observations}
            if observations
            else {"type": "null", "enum": [None]}
        )
        branches.append(
            {
                "type": "object",
                "required": [
                    "candidate_id",
                    "mechanics_fact_id",
                    "observation_fact_id",
                    "reason",
                ],
                "properties": {
                    "candidate_id": {"const": candidate_id},
                    "mechanics_fact_id": {"type": "string", "enum": mechanics},
                    "observation_fact_id": observation_schema,
                    "reason": {"type": "string", "minLength": 1},
                },
                "additionalProperties": False,
            }
        )
    return {"oneOf": branches}


def bind_typed_proposal(
    raw: object,
    public_facts: Mapping[str, object],
    available_candidates: Sequence[str],
    candidate_fact_ids: Mapping[str, Sequence[str]],
    observation_fact_ids: Sequence[str],
) -> dict:
    """typed ID의 권한·역할을 검증하고 host 원본 값과 결합한다."""
    facts = _source_facts(public_facts)
    available = list(available_candidates)
    observations = list(observation_fact_ids)
    expected = {"candidate_id", "mechanics_fact_id", "observation_fact_id", "reason"}
    if not isinstance(raw, Mapping) or set(raw) != expected:
        raise ValueError("proposal fields do not match the typed citation contract")
    candidate_id = raw["candidate_id"]
    if candidate_id not in available or set(candidate_fact_ids) != set(available):
        raise ValueError("candidate is outside the available bounded catalog")
    mechanics_id = raw["mechanics_fact_id"]
    if mechanics_id not in candidate_fact_ids[candidate_id] or mechanics_id not in facts:
        raise ValueError("mechanics fact is not authorized for the selected candidate")
    observation_id = raw["observation_fact_id"]
    if observations:
        if observation_id not in observations or observation_id not in facts:
            raise ValueError("observation fact is not an authorized runtime observation")
    elif observation_id is not None:
        raise ValueError("observation fact must be null when no observation is available")
    if observation_id == mechanics_id:
        raise ValueError("mechanics and observation fact roles must be disjoint")
    reason = raw["reason"]
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("proposal reason must be non-empty")
    citations = [{"id": mechanics_id, "value": facts[mechanics_id], "role": "mechanics"}]
    if observation_id is not None:
        citations.append(
            {"id": observation_id, "value": facts[observation_id], "role": "observation"}
        )
    return {
        "candidate_id": candidate_id,
        "mechanics_fact_id": mechanics_id,
        "observation_fact_id": observation_id,
        "citations": citations,
        "reason": reason.strip(),
        "citation_mode": "typed_fact_ids_host_binds_exact_values",
        "native_diagnosis": {
            "action": "hold",
            "reason": "domain_not_registered_for_native_six_mechanism_diagnosis",
            "synthetic_ranking_created": False,
        },
    }


def eligible_recovery_candidates(
    catalog: Sequence[str],
    completed_inadequate: Sequence[str],
    attempted: Sequence[str],
    max_attempts: int,
) -> list[str]:
    """Return ordered, untried repairs after excluding known-inadequate controls.

    ``completed_inadequate`` is host evidence, not a model preference.  It lets a
    caller mark the controller that produced the observed failure as ineligible
    before requesting a recovery proposal.
    """
    candidates = list(catalog)
    inadequate = list(completed_inadequate)
    used = list(attempted)
    if (
        not candidates
        or any(not isinstance(item, str) or not item for item in candidates)
        or len(set(candidates)) != len(candidates)
    ):
        raise ValueError("catalog must contain unique non-empty candidate IDs")
    if len(set(inadequate)) != len(inadequate) or len(set(used)) != len(used):
        raise ValueError("completed-inadequate and attempted IDs must be unique")
    if any(item not in candidates for item in inadequate + used):
        raise ValueError("recovery state contains an ID outside the catalog")
    if set(inadequate).intersection(used):
        raise ValueError("completed-inadequate and attempted roles must be disjoint")
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 0:
        raise ValueError("max_attempts must be a non-negative integer")
    if len(used) >= max_attempts:
        return []
    excluded = set(inadequate + used)
    return [item for item in candidates if item not in excluded]


def advance_validated_recovery(
    attempted: Sequence[str],
    candidate_id: str,
    eligible_candidates: Sequence[str],
    *,
    max_attempts: int,
    development_case_count: int,
    strict_success_count: int,
    body_collision_count: int,
) -> dict:
    """Advance one repair only when every development case passes strict safety."""
    used = list(attempted)
    eligible = list(eligible_candidates)
    if candidate_id not in eligible:
        raise ValueError("candidate is not eligible for this recovery step")
    if candidate_id in used:
        raise ValueError("candidate intervention was already attempted")
    if len(set(eligible)) != len(eligible):
        raise ValueError("eligible candidate IDs must be unique")
    counts = (max_attempts, development_case_count, strict_success_count, body_collision_count)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in counts):
        raise ValueError("recovery counts must be integers")
    if max_attempts < 0 or development_case_count <= 0:
        raise ValueError("recovery budget and development case count are invalid")
    if not 0 <= strict_success_count <= development_case_count or body_collision_count < 0:
        raise ValueError("development receipt counts are outside their valid range")
    if len(used) >= max_attempts:
        raise ValueError("candidate attempt budget is exhausted")
    used.append(candidate_id)
    gate = strict_success_count == development_case_count and body_collision_count == 0
    if gate:
        status = "adopted"
        adopted = candidate_id
    else:
        status = "budget_exhausted" if len(used) >= max_attempts else "continue"
        adopted = None
    return {
        "attempted": used,
        "status": status,
        "adopted": adopted,
        "strict_development_gate_met": gate,
    }
