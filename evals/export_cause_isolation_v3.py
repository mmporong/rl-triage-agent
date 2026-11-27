"""원인 분리 실험 v3의 완결 묶음 결과를 공개 JSON으로 내보낸다."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "src", ROOT / "bench", ROOT / "evals"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import cause_isolation_v3 as H  # noqa: E402
import export_novel_actor_reset_expansion_v2 as E  # noqa: E402
from rl_triage import recovery as RC  # noqa: E402

OUTPUT = ROOT / "evals/results/cause_isolation_v3_20261127"
ARMS = H.ARMS
ZERO, SUM = "actor_last_layer_zero", "actor_last_layer_sum"
VERDICT_KEYS = ("label", "failed", "short_horizon", "checks")
# 등록한 interpretation 규칙이 허용하는 문장. 이 밖의 문장은 쓰지 않는다.
STATEMENTS = {
    "behavior_side": "가중치를 새로 바꿔도 같은 행동에서 출발하면 회복하지 못했다",
    "weight_side": "같은 행동에서 출발해도 가중치를 새로 바꾸면 회복했다",
    "erase": "기존 출력 가중치를 지우는 쪽이 회복과 함께 나타났다",
    "noise": "무작위 성분을 더하는 쪽이 회복과 함께 나타났다",
}


def interpret(counts: dict[str, dict[str, int]], complete_seeds: int) -> dict[str, Any]:
    """등록한 interpretation 규칙을 회복 수에 그대로 적용한다. 비율의 분모는 판정한(유효) seed 수다."""
    def share(arm: str) -> float | None:
        row = counts[arm]
        return None if row["evaluated"] == 0 else row["recovered"] / row["evaluated"]

    def high(arm: str) -> bool:
        return share(arm) is not None and share(arm) >= 0.75

    def low(arm: str) -> bool:
        return share(arm) is not None and share(arm) <= 0.25

    if complete_seeds < 3:
        return {"applied": False, "side": None, "erase_or_noise": None, "statements": []}
    if low(H.CLONE_ARM) and high(H.RESET_ARM):
        side = "behavior_side"
    elif high(H.CLONE_ARM):
        side = "weight_side"
    else:
        side = "undetermined"
    if high(ZERO) and high(SUM):
        erase = "counts_only"
    elif high(ZERO):
        erase = "erase"
    elif high(SUM):
        erase = "noise"
    elif low(ZERO) and low(SUM):
        erase = "counts_only"
    else:
        erase = "undetermined"
    return {"applied": True, "side": side, "erase_or_noise": erase,
            "statements": [STATEMENTS[key] for key in (side, erase) if key in STATEMENTS]}


def _behavior(metrics: dict[str, float], frame: dict[str, Any]) -> dict[str, float]:
    return {"survival_s": metrics["mean_survival_s"], "horizon_s": frame["horizon_s"],
            "fall_frac": metrics["fall_rate"], "err_xy": metrics["lin_vel_rmse_mps"],
            "err_yaw": metrics["yaw_rate_rmse_radps"]}


def clone_gates(fit: dict[str, float], step0: dict[str, float], none: dict[str, float], fault: dict[str, float],
                frame: dict[str, Any], bands: dict[str, float], min_r2: float) -> dict[str, Any]:
    """공개 지표만으로 옮겨 심기의 등록 유효 기준을 다시 계산한다."""
    against_fault = RC.verdict(RC.compare(_behavior(step0, frame), _behavior(fault, frame)), bands)["label"]
    against_none = RC.verdict(RC.compare(_behavior(step0, frame), _behavior(none, frame)), bands)["label"]
    fit_gate = fit["holdout_r2"] >= min_r2
    behavior_gate = against_fault == "healthy" and against_none == "unhealthy"
    return {"valid": bool(fit_gate and behavior_gate), "fit_gate": bool(fit_gate),
            "behavior_gate": bool(behavior_gate), "step0_against_fault_source": against_fault,
            "step0_against_none_source": against_none}


def expected_arm_label(arm: str, row: dict[str, Any], none: dict[str, float], fault: dict[str, float],
                       frame: dict[str, Any], bands: dict[str, float], min_r2: float) -> tuple[str, dict[str, Any]]:
    label, verdict = E.replay_label(row["metrics"], none, frame, bands)
    if arm == H.CLONE_ARM:
        validity = row["clone_validity"]
        gates = clone_gates(validity["fit"], validity["step0_metrics"], none, fault, frame, bands, min_r2)
        if any(validity[key] != value for key, value in gates.items()):
            raise ValueError("옮겨 심기 유효 판정이 공개 지표 재계산과 다르다")
        if not gates["valid"]:
            label = "invalid_clone"
    return label, verdict


def _intervention(row: dict[str, Any]) -> dict[str, Any]:
    public = {"name": row["intervention"], "reset_seed": row["reset_seed"],
              "target_modules": row["target_modules"], "target_parameter_count": row["target_parameter_count"],
              "optimizer_moments_present_after": row["optimizer_moments_present_after"],
              "critic_preserved": row["critic_state_before"] == row["critic_state_after"],
              "policy_std_preserved": row["std_state_before"] == row["std_state_after"]}
    public.update({key: row[key] for key in ("keep", "fresh", "norms", "config", "rollout", "fit") if key in row})
    return public


def _seed_document(key: str, folder: Path, result: dict[str, Any], protocol: dict[str, Any], seed: int,
                   roles: dict[str, str]) -> dict[str, Any]:
    bands, min_r2 = protocol["bands"], protocol["clone_validity"]["min_holdout_r2"]
    base = folder / "source" / f"s{seed}"
    evidence = E.read(base / "source_evidence.json")
    none, fault = E.read(base / "none/eval/report.json"), E.read(base / "f1/eval/report.json")
    frame = E._evaluation_frame(none)
    roles[f"{key}.source_evidence"] = E.sha_lf(base / "source_evidence.json")
    roles[f"{key}.precondition"] = E.sha_lf(base / "precondition.json")
    source = {}
    for name, report in (("NONE", none), (H.FAULT, fault)):
        digest = E.sha_lf(base / name.lower() / "eval/report.json")
        roles[f"{key}.source_{name.lower()}_evaluation"] = digest
        source[name] = {"metrics": E._metrics(report), "checkpoint_sha256": evidence[name]["checkpoint_sha256"],
                        "source_evaluation_sha256_lf": digest}
    arms = {}
    for arm in ARMS:
        stage = folder / "continuation" / f"s{seed}" / arm
        report, receipt = E.read(stage / "eval/report.json"), E.read(stage / "train/receipt.json")
        if receipt["resume_checkpoint"]["sha256"] != evidence[H.FAULT]["checkpoint_sha256"]:
            raise ValueError("arm이 같은 seed의 결함 체크포인트에서 시작하지 않았다")
        artifacts = {"manifest": stage / "train/manifest.json", "intervention": stage / "train/intervention.json",
                     "training_receipt": stage / "train/receipt.json", "fixed_evaluation": stage / "eval/report.json"}
        row: dict[str, Any] = {
            "label": result["labels"][arm][str(seed)], "metrics": E._metrics(report),
            "prediction": protocol["prediction"][arm],
            "prediction_match": result["prediction_match"][arm][str(seed)],
            "checkpoint_sha256": report["checkpoint"]["sha256"],
            "budget": {"training_updates": receipt["budget"]["max_iterations"],
                       "num_envs": receipt["budget"]["num_envs"],
                       "control_steps": receipt["actual_control_steps"],
                       "aggregate_env_steps": receipt["aggregate_env_steps"]},
            "intervention": _intervention(E.read(stage / "train/intervention.json")),
        }
        if arm == H.CLONE_ARM:
            step0 = E.read(stage / "eval_step0/report.json")
            artifacts["step0_evaluation"] = stage / "eval_step0/report.json"
            stored = result["clone"][str(seed)]
            row["clone_validity"] = {
                **clone_gates(stored["fit"], E._metrics(step0), E._metrics(none), E._metrics(fault), frame, bands,
                              min_r2),
                "fit": stored["fit"], "step0_metrics": E._metrics(step0),
                "step0_checkpoint_sha256": step0["checkpoint"]["sha256"]}
            if any(row["clone_validity"][name] != stored[name] for name in ("valid", "fit_gate", "behavior_gate")):
                raise ValueError("옮겨 심기 유효 판정이 저장 result와 다르다")
        label, verdict = expected_arm_label(arm, row, E._metrics(none), E._metrics(fault), frame, bands, min_r2)
        if label != row["label"] or verdict != {name: result["verdicts"][arm][str(seed)][name]
                                                for name in VERDICT_KEYS}:
            raise ValueError("seed 판정이 저장 result와 다르다")
        digests = {name: E.sha_lf(path) for name, path in artifacts.items()}
        roles.update({f"{key}.{arm}.{name}": value for name, value in digests.items()})
        arms[arm] = {**row, "verdict": verdict,
                     "tracking_checks_passed": all(verdict["checks"][name] is True for name in H.TRACKING_CHECKS),
                     "source_artifact_sha256_lf": digests}
    return {"schema": "public_cause_isolation_v3_seed_v1", "seed": seed, "batch": key, "evaluation": frame,
            "source_precondition": {**source, "none_walks": True, "f1_label": "unhealthy"},
            "paired_source_checkpoint_sha256": evidence[H.FAULT]["checkpoint_sha256"], "arms": arms}


def tally(documents: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts = {arm: {"recovered": 0, "evaluated": 0, "invalid": 0, "tracking_checks_passed": 0} for arm in ARMS}
    for document in documents:
        for arm in ARMS:
            row = document["arms"][arm]
            if row["label"] == "invalid_clone":
                counts[arm]["invalid"] += 1
                continue
            counts[arm]["evaluated"] += 1
            counts[arm]["recovered"] += int(row["label"] == "recovered")
            counts[arm]["tracking_checks_passed"] += int(row["tracking_checks_passed"])
    return counts


def _prediction_counts(documents: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    return {arm: {"matched": sum(document["arms"][arm]["prediction_match"] is True for document in documents),
                  "compared": sum(document["arms"][arm]["prediction_match"] is not None for document in documents)}
            for arm in ARMS}


def build(isaaclab: Path) -> dict[str, dict[str, Any]]:
    isaaclab = isaaclab.resolve()
    pooled = H.pool(isaaclab)
    protocol = E.read(H.PROTOCOL)
    roles: dict[str, str] = {}
    batches, documents, results, commits = {}, {}, {}, set()
    for (key, seed), tag in zip(H.BATCHES.items(), H.TAGS):
        status = pooled["batches"][key]
        batches[key] = {"seed": seed, **status}
        if status["status"] != "complete":
            continue
        folder = H.folder_for(tag)
        result = E.read(folder / "result.json")
        roles[f"{key}.request"], roles[f"{key}.result"] = (E.sha_lf(folder / "request.json"),
                                                          E.sha_lf(folder / "result.json"))
        results[key] = roles[f"{key}.result"]
        commits.add(result["source_commit_sha"])
        documents[f"seeds/seed_{seed}.json"] = _seed_document(key, folder, result, protocol, seed, roles)
    if not documents or len(commits) != 1:
        raise ValueError("완결 묶음이 없거나 source commit이 하나가 아니다")
    counts = tally(list(documents.values()))
    if counts != pooled["counts"]:
        raise ValueError("공개 집계가 등록 실행기의 pool과 다르다")
    summary = {
        "schema": "public_cause_isolation_v3_summary_v1", "status": "complete",
        "measurement_kind": "preregistered_cause_isolation_after_prior_results",
        "registered_seeds": list(H.BATCHES.values()),
        "complete_seeds": sorted(document["seed"] for document in documents.values()),
        "bands": protocol["bands"], "min_holdout_r2": protocol["clone_validity"]["min_holdout_r2"],
        "arm_order": list(ARMS), "batches": batches, "counts": counts,
        "labels_by_seed": {str(document["seed"]): {arm: document["arms"][arm]["label"] for arm in ARMS}
                           for document in documents.values()},
        "prediction": protocol["prediction"], "prediction_match": _prediction_counts(list(documents.values())),
        "interpretation": {"rule": protocol["interpretation"], **interpret(counts, len(documents))},
        "automatic_global_change": False,
        "claim_limit": "Go2 평지 과제와 보상 좌표계 결함 한 종류, 새 seed 네 개 이하의 확인이다. 회복 규칙의 자동 변경, "
                       "다른 결함·로봇으로의 일반화, 계산 절감 또는 모델 우월의 근거가 아니다.",
        "source_commit_sha": next(iter(commits)), "protocol_sha256_lf": pooled["protocol_sha256_lf"],
        "source_result_sha256_lf": results,
    }
    payloads: dict[str, dict[str, Any]] = {"summary.json": summary, **documents}
    payloads["provenance.json"] = {
        "schema": "public_cause_isolation_v3_provenance_v1", "source_commit_sha": next(iter(commits)),
        "source_artifact_sha256_lf": dict(sorted(roles.items())),
        "public_artifact_sha256": {name: hashlib.sha256(E._body(body)).hexdigest()
                                   for name, body in sorted(payloads.items())},
        "source_verification": "registered CPU replay passed before export", "private_paths_disclosed": False,
    }
    verify_payloads(payloads)
    return payloads


def verify_payloads(payloads: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if E.FORBIDDEN.search(json.dumps(payloads, ensure_ascii=False, allow_nan=False)):
        raise ValueError("공개 산출물에 비공개 경로나 절대 경로가 있다")
    summary, provenance = payloads["summary.json"], payloads["provenance.json"]
    seed_files = {f"seeds/seed_{seed}.json" for seed in summary["complete_seeds"]}
    if set(payloads) != {"summary.json", "provenance.json"} | seed_files:
        raise ValueError("공개 산출물 목록이 다르다")
    hashes = provenance["public_artifact_sha256"]
    if set(hashes) != set(payloads) - {"provenance.json"} or any(
            hashlib.sha256(E._body(payloads[name])).hexdigest() != digest for name, digest in hashes.items()):
        raise ValueError("공개 산출물 해시가 다르다")
    documents = [payloads[name] for name in sorted(seed_files)]
    for document in documents:
        none = document["source_precondition"]["NONE"]["metrics"]
        fault = document["source_precondition"][H.FAULT]["metrics"]
        for arm in ARMS:
            row = document["arms"][arm]
            label, verdict = expected_arm_label(arm, row, none, fault, document["evaluation"], summary["bands"],
                                                summary["min_holdout_r2"])
            tracking = all(verdict["checks"][name] is True for name in H.TRACKING_CHECKS)
            match = None if label == "invalid_clone" else label == summary["prediction"][arm]
            if (label, verdict, tracking, match) != (row["label"], row["verdict"], row["tracking_checks_passed"],
                                                     row["prediction_match"]):
                raise ValueError("공개 지표로 다시 계산한 판정이 다르다")
    counts = tally(documents)
    complete = sorted(row["seed"] for row in summary["batches"].values() if row["status"] == "complete")
    expected_interpretation = {"rule": summary["interpretation"]["rule"], **interpret(counts, len(documents))}
    if (summary["counts"] != counts or complete != summary["complete_seeds"]
            or summary["prediction_match"] != _prediction_counts(documents)
            or summary["interpretation"] != expected_interpretation
            or summary["automatic_global_change"] is not False):
        raise ValueError("요약 집계나 해석이 seed 문서와 다르다")
    return {"status": "valid", "files": len(payloads), "complete_seeds": complete,
            "recovered": {arm: f"{counts[arm]['recovered']}/{counts[arm]['evaluated']}" for arm in ARMS},
            "interpretation": {key: summary["interpretation"][key] for key in ("applied", "side", "erase_or_noise")}}


def verify_public(folder: Path = OUTPUT) -> dict[str, Any]:
    if not folder.is_dir():
        raise ValueError("공개 결과 폴더가 없다")
    return verify_payloads({path.relative_to(folder).as_posix(): E.read(path)
                            for path in sorted(folder.rglob("*.json"))})


def export(isaaclab: Path) -> dict[str, Any]:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT.relative_to(ROOT).as_posix())
    payloads = build(isaaclab)
    for relative, body in payloads.items():
        path = OUTPUT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(E._body(body))
    return {**verify_public(OUTPUT), "status": "exported", "output": OUTPUT.relative_to(ROOT).as_posix()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "export", "verify"))
    parser.add_argument("--isaaclab", type=Path, default=Path.home() / "IsaacLab")
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            result = {"status": "ready", "files": sorted(build(args.isaaclab))}
        elif args.command == "export":
            result = export(args.isaaclab)
        else:
            result = verify_public()
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, FileNotFoundError, FileExistsError, KeyError) as error:
        print(f"거부: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
