"""원인 확인 v4 공개 내보내기: 옮겨 심기 유효 기준(낙상률 차)과 민감도 재집계, 공개 결과 재계산을 본다."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
NAME = "export_cause_isolation_v4"
CLONE, RESET, CONTINUATION = "fresh_actor_clone", "actor_last_layer_reset", "continuation"
BANDS = {"survival_ratio_min": 0.9, "err_xy_ratio_max": 1.1513, "err_yaw_ratio_max": 1.1719,
         "fall_frac_max": 0.05}
FRAME = {"protocol": "fixed_eval_v1", "protocol_sha256_lf": "0" * 64, "horizon_s": 20.0,
         "standstill_lin_vel_rmse_mps": 1.18, "walk_fraction": 0.5, "reference_fall_max": 0.05}
NONE = {"mean_survival_s": 20.0, "fall_rate": 0.0, "lin_vel_rmse_mps": 0.15, "yaw_rate_rmse_radps": 0.30}
FAULT = {"mean_survival_s": 19.0, "fall_rate": 0.12, "lin_vel_rmse_mps": 1.19, "yaw_rate_rmse_radps": 0.51}
WALKING = {"mean_survival_s": 20.0, "fall_rate": 0.0, "lin_vel_rmse_mps": 0.16, "yaw_rate_rmse_radps": 0.31}


@pytest.fixture(scope="module")
def exporter():
    spec = importlib.util.spec_from_file_location(NAME, ROOT / f"evals/{NAME}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[NAME] = module
    spec.loader.exec_module(module)
    return module


def gates(exporter, step0, r2=0.998):
    return exporter.clone_gates({"holdout_r2": r2}, step0, NONE, FAULT, FRAME, BANDS, 0.99)


def test_fall_check_against_the_fault_source_uses_the_difference(exporter):
    """결함 정책의 낙상률(0.12)이 대역(0.05)보다 높아도, 그만큼만 넘어지면 유효다. v3 방식으로는 무효였다."""
    same = gates(exporter, {**FAULT, "fall_rate": 0.14})
    assert same["valid"] is True and same["fall_frac_difference"] == pytest.approx(0.02)
    assert same["step0_against_fault_source"] == "healthy" and same["step0_against_none_source"] == "unhealthy"
    assert same["sensitivity"] == {"absolute_fall": {"valid": False, "step0_against_fault_source": "unhealthy"},
                                   "two_sided_fall": {"valid": True}}
    more = gates(exporter, {**FAULT, "fall_rate": 0.18})          # 결함 정책보다 0.06 더 넘어진다
    assert more["valid"] is False and more["step0_against_fault_source"] == "unhealthy"
    assert more["sensitivity"]["two_sided_fall"]["valid"] is False


def test_falling_less_than_the_fault_source_passes_only_the_registered_check(exporter):
    less = gates(exporter, {**FAULT, "fall_rate": 0.02})          # 차 -0.10: 등록 기준은 통과, 양쪽 검사는 탈락
    assert less["valid"] is True
    assert less["sensitivity"] == {"absolute_fall": {"valid": True, "step0_against_fault_source": "healthy"},
                                   "two_sided_fall": {"valid": False}}


def test_fit_and_unlike_normal_are_still_required(exporter):
    like_fault = {**FAULT, "fall_rate": 0.13}
    poor_fit = gates(exporter, like_fault, r2=0.98)
    assert poor_fit["valid"] is False and poor_fit["behavior_gate"] is True
    assert all(row["valid"] is False for row in poor_fit["sensitivity"].values())
    walks = gates(exporter, NONE)                                 # 시작부터 정상처럼 걸으면 옮겨 심기가 아니다
    assert walks["valid"] is False and walks["step0_against_none_source"] == "healthy"
    slower = gates(exporter, {**FAULT, "yaw_rate_rmse_radps": 0.70})
    assert slower["valid"] is False and slower["step0_against_fault_source"] == "unhealthy"


def test_excluded_batch_reason_keeps_the_type_and_drops_private_paths(exporter):
    assert exporter.public_batch(8401, {"status": "complete"}) == {"seed": 8401, "status": "complete"}
    hidden = exporter.public_batch(8402, {"status": "excluded", "reason": {
        "type": "RuntimeError", "message": "C:\\Users\\someone\\bench\\private\\x 에서 멈췄다"}})
    assert hidden == {"seed": 8402, "status": "excluded", "reason": {"type": "RuntimeError", "message": None}}
    kept = exporter.public_batch(8403, {"status": "excluded", "reason": {"type": "TimeoutError", "message": "GPU 대기"}})
    assert kept["reason"] == {"type": "TimeoutError", "message": "GPU 대기"}


def document(exporter, seed, key, *, reset, continuation, clone_final, step0_fall, r2=0.998):
    """합성 seed 문서. 지표에서 판정을 계산해 넣으므로 verify_payloads의 재계산과 맞는다."""
    prediction = exporter.E.read(exporter.H.PROTOCOL)["prediction"]
    arms = {}
    for arm, metrics in ((CLONE, clone_final), (RESET, reset), (CONTINUATION, continuation)):
        label, verdict = exporter.E.replay_label(metrics, NONE, FRAME, BANDS)
        row = {"label": label, "metrics": metrics, "prediction": prediction[arm], "verdict": verdict}
        if arm == CLONE:
            step0 = {**FAULT, "fall_rate": step0_fall}
            checked = exporter.clone_gates({"holdout_r2": r2}, step0, NONE, FAULT, FRAME, BANDS, 0.99)
            row["clone_validity"] = {**checked, "fit": {"holdout_r2": r2}, "step0_metrics": step0,
                                     "final_label": label}
            if not checked["valid"]:
                row["label"] = "invalid_clone"
        row["tracking_checks_passed"] = all(verdict["checks"][name] is True for name in exporter.H.TRACKING_CHECKS)
        row["prediction_match"] = None if row["label"] == "invalid_clone" else row["label"] == prediction[arm]
        arms[arm] = row
    return {"schema": "public_cause_isolation_v4_seed_v1", "seed": seed, "batch": key, "evaluation": FRAME,
            "source_precondition": {"NONE": {"metrics": NONE}, "F1": {"metrics": FAULT}}, "arms": arms}


def package(exporter, documents, excluded=()):
    protocol = exporter.E.read(exporter.H.PROTOCOL)
    done = {row["seed"] for row in documents}
    batches = {key: {"seed": seed, "status": "complete" if seed in done else
                     ("excluded" if seed in excluded else "not_run")}
               for key, seed in exporter.H.BATCHES.items()}
    payloads = {"summary.json": exporter.summarize(documents, batches, protocol, "c" * 40, "p" * 64, {}),
                **{f"seeds/seed_{row['seed']}.json": row for row in documents}}
    payloads["provenance.json"] = {"public_artifact_sha256": {}}
    return rehash(exporter, payloads)


def rehash(exporter, payloads):
    payloads["provenance.json"]["public_artifact_sha256"] = {
        name: hashlib.sha256(exporter.E._body(body)).hexdigest()
        for name, body in payloads.items() if name != "provenance.json"}
    return payloads


def eight(exporter):
    """재설정 7/8, 이어 학습 1/8. 옮겨 심기는 여섯 seed가 유효하고 그 가운데 하나만 회복한다."""
    rows = []
    for index, (key, seed) in enumerate(exporter.H.BATCHES.items()):
        rows.append(document(
            exporter, seed, key,
            reset=FAULT if index == 0 else WALKING,
            continuation=WALKING if index == 1 else FAULT,
            clone_final=WALKING if index in (2, 7) else FAULT,
            step0_fall=0.30 if index >= 6 else (0.02 if index == 5 else 0.14)))   # 6·7번은 무효, 5번은 덜 넘어진다
    return rows


def test_synthetic_package_replays_and_applies_the_registered_rule(exporter):
    payloads = package(exporter, eight(exporter))
    assert exporter.verify_payloads(payloads) == {
        "status": "valid", "files": 10, "complete_seeds": list(exporter.H.BATCHES.values()),
        "recovered": {CLONE: "1/6", RESET: "7/8", CONTINUATION: "1/8"},
        "clone_sensitivity": {"absolute_fall": "0/1", "two_sided_fall": "1/5"},
        "interpretation": {"applied": True, "side": "behavior_side"}}
    summary = payloads["summary.json"]
    assert summary["status"] == "complete" and summary["counts"][CLONE]["invalid"] == 2
    assert summary["interpretation"]["statements"] == ["가중치를 새로 바꿔도 같은 행동에서 출발하면 회복하지 못했다"]
    assert summary["labels_by_seed"]["8408"][CLONE] == "invalid_clone"    # 회복했어도 무효면 회복 수에 넣지 않는다


def test_too_few_complete_or_valid_seeds_report_counts_only(exporter):
    five = package(exporter, eight(exporter)[:5], excluded=(8406,))
    assert five["summary.json"]["status"] == "complete_batches_only"
    assert exporter.verify_payloads(five)["interpretation"] == {"applied": False, "side": None}
    assert five["summary.json"]["interpretation"]["statements"] == []
    rows = eight(exporter)
    for row in rows[:3]:                                       # 유효한 옮겨 심기를 셋만 남긴다
        row.update(document(exporter, row["seed"], row["batch"], reset=WALKING, continuation=FAULT,
                            clone_final=FAULT, step0_fall=0.30))
    few_valid = package(exporter, rows)
    assert few_valid["summary.json"]["counts"][CLONE]["evaluated"] == 3
    assert exporter.verify_payloads(few_valid)["interpretation"] == {"applied": False, "side": None}


def test_edits_that_public_metrics_do_not_support_are_rejected(exporter):
    base = package(exporter, eight(exporter))
    edited = copy.deepcopy(base)
    edited["summary.json"]["interpretation"]["side"] = "weight_side"
    with pytest.raises(ValueError, match="해시"):
        exporter.verify_payloads(edited)
    edited = copy.deepcopy(base)
    edited["seeds/seed_8401.json"]["arms"][RESET]["label"] = "recovered"
    with pytest.raises(ValueError, match="다시 계산한 판정"):
        exporter.verify_payloads(rehash(exporter, edited))
    edited = copy.deepcopy(base)
    row = edited["seeds/seed_8408.json"]["arms"][CLONE]
    row["clone_validity"]["valid"] = row["clone_validity"]["behavior_gate"] = True   # 무효 seed를 유효로 바꾸는 편집
    with pytest.raises(ValueError, match="옮겨 심기 유효 판정"):
        exporter.verify_payloads(rehash(exporter, edited))
    edited = copy.deepcopy(base)
    edited["summary.json"]["clone_sensitivity"]["absolute_fall"]["recovered"] = 1
    with pytest.raises(ValueError, match="요약 집계나 해석"):
        exporter.verify_payloads(rehash(exporter, edited))
    edited = copy.deepcopy(base)
    edited["summary.json"]["interpretation"]["statements"].append("같은 행동에서 출발해도 가중치를 새로 바꾸면 회복했다")
    with pytest.raises(ValueError, match="요약 집계나 해석"):
        exporter.verify_payloads(rehash(exporter, edited))


@pytest.fixture()
def payloads(exporter):
    """저장한 공개 결과. 아래 검사는 등록 실행의 실측 값을 공개 지표만으로 다시 계산한다."""
    folder = exporter.OUTPUT
    return {path.relative_to(folder).as_posix(): json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(folder.rglob("*.json"))}


def test_public_result_replays_from_public_metrics(exporter, payloads):
    assert exporter.verify_payloads(payloads) == {
        "status": "valid", "files": 10, "complete_seeds": list(range(8401, 8409)),
        "recovered": {CLONE: "0/5", RESET: "5/8", CONTINUATION: "0/8"},
        "clone_sensitivity": {"absolute_fall": "0/4", "two_sided_fall": "0/5"},
        "interpretation": {"applied": True, "side": "undetermined"}}
    summary = payloads["summary.json"]
    assert [row["status"] for row in summary["batches"].values()] == ["complete"] * 8
    assert summary["interpretation"]["statements"] == []      # 재설정 5/8은 3/4에 못 미쳐 어느 문장도 쓰지 않는다
    assert summary["counts"][CLONE]["invalid"] == 3 and summary["counts"][RESET]["tracking_checks_passed"] == 5
    assert summary["prediction_match"] == {CLONE: {"matched": 5, "compared": 5},
                                           RESET: {"matched": 5, "compared": 8},
                                           CONTINUATION: {"matched": 8, "compared": 8}}


def test_public_clone_validity_follows_the_registered_fall_difference(exporter, payloads):
    """seed 8406은 결함 정책도 많이 넘어져(0.222) 차로 보면 유효, v3의 절대값 검사로는 무효다."""
    row = payloads["seeds/seed_8406.json"]
    validity = row["arms"][CLONE]["clone_validity"]
    assert row["source_precondition"]["F1"]["metrics"]["fall_rate"] > BANDS["fall_frac_max"]
    assert validity["valid"] is True and 0 < validity["fall_frac_difference"] <= BANDS["fall_frac_max"]
    assert validity["sensitivity"] == {"absolute_fall": {"valid": False, "step0_against_fault_source": "unhealthy"},
                                       "two_sided_fall": {"valid": True}}
    for seed in (8403, 8405, 8407):                            # 회귀는 맞았지만 시작 행동이 결함 정책과 달랐다
        invalid = payloads[f"seeds/seed_{seed}.json"]["arms"][CLONE]
        assert invalid["label"] == "invalid_clone" and invalid["clone_validity"]["fit_gate"] is True
        assert invalid["clone_validity"]["step0_against_fault_source"] == "unhealthy"
        assert invalid["clone_validity"]["fall_frac_difference"] == 0.0


def test_invalid_public_clone_cannot_enter_the_tally(exporter, payloads):
    row = payloads["seeds/seed_8403.json"]["arms"][CLONE]
    row["label"] = "not_recovered"                             # 무효 seed를 회복 수 분모에 넣으려는 편집
    with pytest.raises(ValueError, match="다시 계산한 판정"):
        exporter.verify_payloads(rehash(exporter, payloads))
    row["clone_validity"]["valid"] = row["clone_validity"]["behavior_gate"] = True
    with pytest.raises(ValueError, match="옮겨 심기 유효 판정"):
        exporter.verify_payloads(rehash(exporter, payloads))


def test_controls_pooled_with_earlier_registrations_of_the_same_contract(exporter, payloads):
    """등록의 pooled_reporting.controls가 허용한 합산. 문서의 1/14·9/14를 공개 요약에서 다시 센다."""
    results = ROOT / "evals/results"
    expansion = json.loads((results / "novel_actor_reset_expansion_v2_20261127/summary.json").read_text(encoding="utf-8"))
    earlier = json.loads((results / "cause_isolation_v3_20261127/summary.json").read_text(encoding="utf-8"))
    pooled = {}
    for arm in (CONTINUATION, RESET):
        rows = (expansion["arm_results"][arm], earlier["counts"][arm], payloads["summary.json"]["counts"][arm])
        pooled[arm] = (sum(row["recovered"] for row in rows), sum(row["evaluated"] for row in rows))
    assert pooled == {CONTINUATION: (1, 14), RESET: (9, 14)}


def test_earlier_clone_seeds_rejudged_with_this_rule_are_all_valid_and_none_recovered(exporter, payloads):
    """등록의 pooled_reporting.earlier_clone_seeds. v3의 네 seed를 이 유효 기준으로 다시 본 사후 재판정이다."""
    summary = payloads["summary.json"]
    rejudged = {}
    for path in sorted((ROOT / "evals/results/cause_isolation_v3_20261127/seeds").glob("seed_*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        clone = row["arms"][CLONE]
        none, fault = (row["source_precondition"][name]["metrics"] for name in ("NONE", "F1"))
        checked = exporter.clone_gates(clone["clone_validity"]["fit"], clone["clone_validity"]["step0_metrics"],
                                       none, fault, row["evaluation"], summary["bands"], summary["min_holdout_r2"])
        label, _ = exporter.E.replay_label(clone["metrics"], none, row["evaluation"], summary["bands"])
        rejudged[row["seed"]] = (clone["label"], checked["valid"], label)
    assert rejudged == {8301: ("invalid_clone", True, "not_recovered"), 8302: ("not_recovered", True, "not_recovered"),
                        8303: ("invalid_clone", True, "not_recovered"), 8304: ("not_recovered", True, "not_recovered")}


def test_statement_beyond_the_registered_rule_is_rejected_on_the_public_result(exporter, payloads):
    interpretation = payloads["summary.json"]["interpretation"]
    interpretation["side"] = "behavior_side"                   # 옮겨 심기 0/5만 보고 문장을 쓰려는 편집
    interpretation["statements"].append("가중치를 새로 바꿔도 같은 행동에서 출발하면 회복하지 못했다")
    with pytest.raises(ValueError, match="요약 집계나 해석"):
        exporter.verify_payloads(rehash(exporter, payloads))
