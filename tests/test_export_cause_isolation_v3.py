"""원인 분리 v3 공개 내보내기: 등록한 해석 규칙의 적용, 옮겨 심기 유효 기준 재계산, 공개 결과 재계산을 본다."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
NAME = "export_cause_isolation_v3"
CLONE, RESET = "fresh_actor_clone", "actor_last_layer_reset"
ZERO, SUM = "actor_last_layer_zero", "actor_last_layer_sum"
BANDS = {"survival_ratio_min": 0.9, "err_xy_ratio_max": 1.1513, "err_yaw_ratio_max": 1.1719,
         "fall_frac_max": 0.05}
FRAME = {"horizon_s": 20.0}


@pytest.fixture(scope="module")
def exporter():
    spec = importlib.util.spec_from_file_location(NAME, ROOT / f"evals/{NAME}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[NAME] = module
    spec.loader.exec_module(module)
    return module


def counts(exporter, **recovered):
    """arm=(회복 수, 판정한 seed 수). 적지 않은 arm은 0/4다."""
    rows = {arm: {"recovered": 0, "evaluated": 4, "invalid": 0, "tracking_checks_passed": 0}
            for arm in exporter.ARMS}
    for arm, (hit, evaluated) in recovered.items():
        rows[arm].update(recovered=hit, evaluated=evaluated, invalid=4 - evaluated)
    return rows


@pytest.mark.parametrize("clone, reset, side", [
    ((0, 4), (3, 4), "behavior_side"),
    ((1, 4), (4, 4), "behavior_side"),
    ((0, 3), (3, 4), "behavior_side"),      # 옮겨 심기는 유효 seed만 분모로 센다
    ((3, 4), (0, 4), "weight_side"),
    ((3, 3), (4, 4), "weight_side"),
    ((2, 4), (4, 4), "undetermined"),
    ((0, 4), (2, 4), "undetermined"),
    ((1, 3), (4, 4), "undetermined"),       # 1/3은 1/4보다 크다
    ((0, 0), (4, 4), "undetermined"),       # 유효한 옮겨 심기가 없으면 판정하지 않는다
])
def test_side_follows_the_registered_thresholds(exporter, clone, reset, side):
    out = exporter.interpret(counts(exporter, **{CLONE: clone, RESET: reset}), 4)
    assert out["applied"] is True and out["side"] == side
    assert (exporter.STATEMENTS.get(side) in out["statements"]) == (side != "undetermined")


@pytest.mark.parametrize("zero, added, expected", [
    ((3, 4), (1, 4), "erase"),
    ((3, 4), (2, 4), "erase"),
    ((1, 4), (3, 4), "noise"),
    ((4, 4), (3, 4), "counts_only"),
    ((1, 4), (0, 4), "counts_only"),
    ((2, 4), (1, 4), "undetermined"),
    ((2, 4), (2, 4), "undetermined"),
])
def test_erase_or_noise_follows_the_registered_thresholds(exporter, zero, added, expected):
    out = exporter.interpret(counts(exporter, **{ZERO: zero, SUM: added}), 4)
    assert out["erase_or_noise"] == expected
    assert (expected in exporter.STATEMENTS and exporter.STATEMENTS[expected] in out["statements"]) == (
        expected in {"erase", "noise"})


def test_fewer_than_three_complete_seeds_reports_counts_only(exporter):
    rows = counts(exporter, **{CLONE: (0, 2), RESET: (2, 2), ZERO: (2, 2), SUM: (0, 2)})
    assert exporter.interpret(rows, 2) == {"applied": False, "side": None, "erase_or_noise": None, "statements": []}
    three = counts(exporter, **{CLONE: (0, 3), RESET: (3, 3)})
    assert exporter.interpret(three, 3)["side"] == "behavior_side"
    assert exporter.interpret(counts(exporter, **{CLONE: (0, 3), RESET: (2, 3)}), 3)["side"] == "undetermined"


def test_clone_gates_need_both_fit_and_start_behavior(exporter):
    none = {"mean_survival_s": 20.0, "fall_rate": 0.0, "lin_vel_rmse_mps": 0.15, "yaw_rate_rmse_radps": 0.30}
    fault = {"mean_survival_s": 20.0, "fall_rate": 0.0, "lin_vel_rmse_mps": 1.19, "yaw_rate_rmse_radps": 0.51}
    like_fault = {**fault, "yaw_rate_rmse_radps": 0.48}

    def gates(r2, step0):
        return exporter.clone_gates({"holdout_r2": r2}, step0, none, fault, FRAME, BANDS, 0.99)

    assert gates(0.998, like_fault) == {"valid": True, "fit_gate": True, "behavior_gate": True,
                                        "step0_against_fault_source": "healthy",
                                        "step0_against_none_source": "unhealthy"}
    assert gates(0.98, like_fault)["valid"] is False and gates(0.98, like_fault)["behavior_gate"] is True
    worse = gates(0.998, {**fault, "yaw_rate_rmse_radps": 0.70})   # 결함 정책보다 회전 오차가 1.17배 넘게 큼
    assert worse["valid"] is False and worse["step0_against_fault_source"] == "unhealthy"
    walks = gates(0.998, none)                                    # 시작부터 정상처럼 걸으면 옮겨 심기가 아니다
    assert walks["valid"] is False and walks["step0_against_none_source"] == "healthy"


@pytest.fixture()
def payloads(exporter):
    folder = exporter.OUTPUT
    return {path.relative_to(folder).as_posix(): json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(folder.rglob("*.json"))}


def rehash(exporter, payloads):
    payloads["provenance.json"]["public_artifact_sha256"] = {
        name: hashlib.sha256(exporter.E._body(body)).hexdigest()
        for name, body in payloads.items() if name != "provenance.json"}
    return payloads


def test_public_result_replays_from_public_metrics(exporter, payloads):
    assert exporter.verify_payloads(payloads) == {
        "status": "valid", "files": 6, "complete_seeds": [8301, 8302, 8303, 8304],
        "recovered": {CLONE: "0/2", "actor_last_layer_half": "3/4", SUM: "0/4", ZERO: "2/4", RESET: "3/4",
                      "continuation": "1/4"},
        "interpretation": {"applied": True, "side": "behavior_side", "erase_or_noise": "undetermined"}}
    summary = payloads["summary.json"]
    assert [row["status"] for row in summary["batches"].values()] == ["complete"] * 4
    assert summary["interpretation"]["statements"] == [exporter.STATEMENTS["behavior_side"]]
    assert summary["counts"][CLONE]["invalid"] == 2 and summary["counts"][ZERO]["tracking_checks_passed"] == 3


def test_edit_without_matching_hash_is_rejected(exporter, payloads):
    payloads["summary.json"]["interpretation"]["side"] = "weight_side"
    with pytest.raises(ValueError, match="해시"):
        exporter.verify_payloads(payloads)


def test_label_that_public_metrics_do_not_support_is_rejected(exporter, payloads):
    row = payloads["seeds/seed_8302.json"]["arms"][ZERO]
    assert row["label"] == "not_recovered" and row["verdict"]["failed"] == ["err_yaw_ratio"]
    row["label"] = "recovered"
    with pytest.raises(ValueError, match="다시 계산한 판정"):
        exporter.verify_payloads(rehash(exporter, payloads))


def test_invalid_clone_cannot_enter_the_tally(exporter, payloads):
    row = payloads["seeds/seed_8303.json"]["arms"][CLONE]
    assert row["label"] == "invalid_clone" and row["clone_validity"]["fit_gate"] is True
    row["label"] = "not_recovered"                       # 유효 기준을 넘지 못한 seed를 회복 수 분모에 넣으려는 편집
    with pytest.raises(ValueError, match="다시 계산한 판정"):
        exporter.verify_payloads(rehash(exporter, payloads))
    row["clone_validity"]["valid"] = row["clone_validity"]["behavior_gate"] = True
    with pytest.raises(ValueError, match="옮겨 심기 유효 판정"):
        exporter.verify_payloads(rehash(exporter, payloads))


def test_statement_beyond_the_registered_rule_is_rejected(exporter, payloads):
    payloads["summary.json"]["interpretation"]["statements"].append(exporter.STATEMENTS["erase"])
    with pytest.raises(ValueError, match="요약 집계나 해석"):
        exporter.verify_payloads(rehash(exporter, payloads))
