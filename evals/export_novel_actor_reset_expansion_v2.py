"""새 seed 확대 실험 v2의 완결 묶음 결과와 제외 묶음 기록을 공개 JSON으로 내보낸다."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "src", ROOT / "bench", ROOT / "evals"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from rl_triage import grounded_recovery as C  # noqa: E402
from rl_triage import recovery as RC  # noqa: E402

EXPANSION = ROOT / "bench/protocols/novel_actor_reset_expansion_v2.json"
OUTPUT = ROOT / "evals/results/novel_actor_reset_expansion_v2_20261127"
ARMS = ("continuation", "actor_last_layer_reset")
METRICS = ("fall_rate", "mean_survival_s", "lin_vel_rmse_mps", "yaw_rate_rmse_radps")
# 완결되지 않은 묶음의 중단 사유. 실행기의 실패 기록과 진행 기록에서 옮겼다.
STOP_REASON = {
    "v2a": "실행 도중 호스트 세션이 끝나 실행기 프로세스가 중단됐다. 실행기가 남긴 실패 기록은 없다.",
    "v2b": "단계 사이 GPU 입장 검사가 다른 GPU 프로세스를 잡아 실행기가 멈췄다.",
    "v2c": "단계 사이 GPU 입장 검사가 다른 GPU 프로세스를 잡아 실행기가 멈췄다.",
}
REGISTERED_POOLED = {"continuation": "회복 1/8 이하", "actor_last_layer_reset": "회복 6/8 이상"}
RESET_POOLED_MIN = 6
FORBIDDEN = re.compile(r"[A-Za-z]:[\\/]|/(?:home|Users|mnt)/|bench[\\/]private|kroc_2026", re.IGNORECASE)


def read(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {Path(path).name}")
    return value


def sha_lf(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _body(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def runner(batch: str):
    return importlib.import_module(f"novel_actor_reset_confirmation_{batch}")


def _metrics(report: dict[str, Any]) -> dict[str, float]:
    return {key: report["metrics"][key] for key in METRICS}


def _evaluation_frame(report: dict[str, Any]) -> dict[str, Any]:
    return {"protocol": report["protocol"], "protocol_sha256_lf": report["protocol_sha256_lf"],
            "horizon_s": report["horizon_steps"] * report["step_dt"],
            "standstill_lin_vel_rmse_mps": report["standstill"]["lin_vel_rmse_mps"],
            "walk_fraction": C.WALK_FRACTION, "reference_fall_max": C.REF_FALL_MAX}


def replay_label(metrics: dict[str, float], none: dict[str, float], frame: dict[str, Any],
                 bands: dict[str, float]) -> tuple[str, dict[str, Any]]:
    """공개 지표만으로 등록 판정을 다시 계산한다."""
    def behavior(row: dict[str, float]) -> dict[str, float]:
        return {"survival_s": row["mean_survival_s"], "horizon_s": frame["horizon_s"],
                "fall_frac": row["fall_rate"], "err_xy": row["lin_vel_rmse_mps"],
                "err_yaw": row["yaw_rate_rmse_radps"]}
    verdict = RC.verdict(RC.compare(behavior(metrics), behavior(none)), bands)
    if verdict["label"] not in {"healthy", "unhealthy"}:
        raise ValueError("고정 행동 판정이 완결되지 않았다")
    walks = (metrics["lin_vel_rmse_mps"] < frame["walk_fraction"] * frame["standstill_lin_vel_rmse_mps"]
             and metrics["fall_rate"] <= frame["reference_fall_max"])
    public = {key: verdict[key] for key in ("label", "failed", "short_horizon", "checks")}
    return ("recovered" if verdict["label"] == "healthy" and walks else "not_recovered"), public


def _arm_row(module, report: dict, none: dict, bands: dict) -> dict[str, Any]:
    label, verdict = module._label(report, none, bands)
    public = {key: verdict[key] for key in ("label", "failed", "short_horizon", "checks")}
    replayed = replay_label(_metrics(report), _metrics(none), _evaluation_frame(none), bands)
    if replayed != (label, public):
        raise ValueError("공개 지표 재계산이 실행기 판정과 다르다")
    return {"label": label, "verdict": public, "metrics": _metrics(report)}


def _complete_seed(batch: str, module, folder: Path, result: dict, bands: dict, seed: int,
                   roles: dict[str, str]) -> dict[str, Any]:
    base = folder / "source" / f"s{seed}"
    evidence, precondition = read(base / "source_evidence.json"), read(base / "precondition.json")
    none, fault = read(base / "none/eval/report.json"), read(base / "f1/eval/report.json")
    roles[f"s{seed}.precondition"] = sha_lf(base / "precondition.json")
    roles[f"s{seed}.source_evidence"] = sha_lf(base / "source_evidence.json")
    source = {}
    for name, report in (("NONE", none), (module.FAULT, fault)):
        digest = sha_lf(base / name.lower() / "eval/report.json")
        roles[f"s{seed}.source_{name.lower()}_evaluation"] = digest
        source[name] = {"metrics": _metrics(report), "checkpoint_sha256": evidence[name]["checkpoint_sha256"],
                        "source_evaluation_sha256_lf": digest}
    arms = {}
    for arm in ARMS:
        stage = folder / "continuation" / f"s{seed}" / arm
        report, receipt = read(stage / "eval/report.json"), read(stage / "train/receipt.json")
        intervention = read(stage / "train/intervention.json")
        row = _arm_row(module, report, none, bands)
        if row["label"] != result["labels"][arm][str(seed)] or row["verdict"] != result["verdicts"][arm][str(seed)]:
            raise ValueError("seed 판정이 저장 result와 다르다")
        if receipt["resume_checkpoint"]["sha256"] != evidence[module.FAULT]["checkpoint_sha256"]:
            raise ValueError("arm이 같은 seed의 결함 체크포인트에서 시작하지 않았다")
        artifacts = {"manifest": stage / "train/manifest.json", "intervention": stage / "train/intervention.json",
                     "training_receipt": stage / "train/receipt.json",
                     "training_execution": stage / "train/execution.json",
                     "fixed_evaluation": stage / "eval/report.json",
                     "evaluation_execution": stage / "eval/execution.json"}
        digests = {key: sha_lf(path) for key, path in artifacts.items()}
        roles.update({f"s{seed}.{arm}.{key}": value for key, value in digests.items()})
        arms[arm] = {
            **row, "checkpoint_sha256": report["checkpoint"]["sha256"],
            "budget": {"training_updates": receipt["budget"]["max_iterations"],
                       "num_envs": receipt["budget"]["num_envs"],
                       "control_steps": receipt["actual_control_steps"],
                       "aggregate_env_steps": receipt["aggregate_env_steps"]},
            "intervention": {
                "name": intervention["intervention"], "reset_seed": intervention["reset_seed"],
                "target_modules": intervention["target_modules"],
                "target_parameter_count": intervention["target_parameter_count"],
                "optimizer_moments_present_after": intervention["optimizer_moments_present_after"],
                "critic_preserved": intervention["critic_state_before"] == intervention["critic_state_after"],
                "policy_std_preserved": intervention["std_state_before"] == intervention["std_state_after"]},
            "source_artifact_sha256_lf": {key: digests[key] for key in
                                          ("manifest", "intervention", "training_receipt", "fixed_evaluation")},
        }
    return {"schema": "public_novel_actor_reset_expansion_v2_seed_v1", "seed": seed, "batch": batch,
            "evaluation": _evaluation_frame(none),
            "source_precondition": {**source, "none_walks": precondition["none_walks"],
                                    "f1_label": precondition["fault_label"]},
            "paired_source_checkpoint_sha256": evidence[module.FAULT]["checkpoint_sha256"], "arms": arms}


def _excluded_batch(batch: str, module, bands: dict, roles: dict[str, str]) -> dict[str, Any]:
    folder = module.folder_for(module.TAG)
    if (folder / "result.json").exists():
        raise ValueError(f"{batch}에 result가 있어 제외 묶음이 아니다")
    roles[f"{batch}.request"] = sha_lf(folder / "request.json")
    failure = None
    if (folder / "failure.json").is_file():
        failure = read(folder / "failure.json")
        roles[f"{batch}.failure"] = sha_lf(folder / "failure.json")
    progress = {}
    for seed in module.SEEDS:
        base = folder / "source" / f"s{seed}"
        none_path, fault_path = base / "none/eval/report.json", base / "f1/eval/report.json"
        row: dict[str, Any] = {"source_none_evaluated": none_path.is_file(),
                               "source_f1_evaluated": fault_path.is_file(), "arms": {}}
        for arm in ARMS:
            stage = folder / "continuation" / f"s{seed}" / arm
            entry: dict[str, Any] = {"trained": (stage / "train/receipt.json").is_file(),
                                     "evaluated": (stage / "eval/report.json").is_file()}
            if entry["evaluated"]:
                none = read(none_path)
                row["evaluation"], row["none_metrics"] = _evaluation_frame(none), _metrics(none)
                roles[f"{batch}.s{seed}.source_none_evaluation"] = sha_lf(none_path)
                roles[f"{batch}.s{seed}.{arm}.fixed_evaluation"] = sha_lf(stage / "eval/report.json")
                entry["uncounted_observation"] = _arm_row(module, read(stage / "eval/report.json"), none, bands)
            row["arms"][arm] = entry
        progress[str(seed)] = row
    return {"seeds": list(module.SEEDS), "status": "excluded", "reason": STOP_REASON[batch],
            "failure_record": failure, "seeds_reusable": False, "progress": progress}


def _tally(labels: dict[str, dict[str, str]]) -> dict[str, Any]:
    return {arm: {"recovered": sum(value == "recovered" for value in labels[arm].values()),
                  "evaluated": len(labels[arm]), "labels_by_seed": labels[arm]} for arm in ARMS}


def build(isaaclab: Path) -> dict[str, dict[str, Any]]:
    expansion = read(EXPANSION)
    if expansion["pooled_prediction"] != REGISTERED_POOLED or expansion["semantic_retries"] != 0:
        raise ValueError("등록한 합산 예측이 다르다")
    roles: dict[str, str] = {}
    batches, seed_documents, excluded, complete_labels = {}, {}, {}, {arm: {} for arm in ARMS}
    uncounted = {arm: {} for arm in ARMS}
    batch_protocols, result_digests, commits, bundles, bands = {}, {}, set(), set(), None
    for batch in expansion["execution_order"]:
        module = runner(batch)
        if tuple(expansion["batches"][batch]["seeds"]) != module.SEEDS:
            raise ValueError("묶음 seed가 등록과 다르다")
        folder = module.folder_for(module.TAG)
        protocol = read(module.PROTOCOL)
        bands = bands or protocol["bands"]
        if protocol["bands"] != bands:
            raise ValueError("묶음 사이 판정 대역이 다르다")
        if not (folder / "result.json").is_file():
            excluded[batch] = _excluded_batch(batch, module, bands, roles)
            batches[batch] = {key: excluded[batch][key] for key in ("seeds", "status", "reason")}
            for seed, row in excluded[batch]["progress"].items():
                for arm, entry in row["arms"].items():
                    if "uncounted_observation" in entry:
                        uncounted[arm][seed] = entry["uncounted_observation"]["label"]
            continue
        result = module.verify(isaaclab.resolve(), module.TAG)["result"]
        if result != read(folder / "result.json") or result["status"] != "complete":
            raise ValueError("저장 result가 등록 검증기 재계산과 다르다")
        for name in ("request", "result", "source_selection"):
            roles[f"{batch}.{name}"] = sha_lf(folder / f"{name}.json")
        batch_protocols[batch], result_digests[batch] = result["protocol_sha256_lf"], roles[f"{batch}.result"]
        commits.add(result["source_commit_sha"])
        bundles.add(result["source_anchor"]["bundle_sha256"])
        batches[batch] = {"seeds": list(module.SEEDS), "status": "complete", "decision": result["decision"],
                          "prediction_match": result["prediction_match"], "wording": result["wording"]}
        for seed in module.SEEDS:
            seed_documents[f"seeds/seed_{seed}.json"] = _complete_seed(batch, module, folder, result, bands, seed, roles)
            for arm in ARMS:
                complete_labels[arm][str(seed)] = result["labels"][arm][str(seed)]
    if not seed_documents or len(commits) != 1:
        raise ValueError("완결 묶음이 없거나 source commit이 하나가 아니다")
    arm_results = _tally(complete_labels)
    complete_seeds = sorted(int(seed) for seed in complete_labels["continuation"])
    candidate = (arm_results["actor_last_layer_reset"]["recovered"] == len(complete_seeds)
                 and arm_results["continuation"]["recovered"] == 0)
    registered = [seed for batch in expansion["execution_order"] for seed in expansion["batches"][batch]["seeds"]]
    summary = {
        "schema": "public_novel_actor_reset_expansion_v2_summary_v1", "status": "complete",
        "measurement_kind": "preregistered_novel_seed_expansion_after_prior_results",
        "registered_seeds": registered, "complete_seeds": complete_seeds,
        "bands": bands, "batches": batches, "arm_results": arm_results,
        "restart_reference": {
            "none_source_walks": sum(document["source_precondition"]["none_walks"] is True
                                     for document in seed_documents.values()),
            "evaluated": len(seed_documents)},
        "pooled_prediction": {
            "registered": REGISTERED_POOLED,
            "met": {"continuation": None,
                    "actor_last_layer_reset": False if arm_results["actor_last_layer_reset"]["recovered"]
                    < RESET_POOLED_MIN else None},
            "note": "등록 예측은 seed 여덟 개 기준이다. 완결 seed가 두 개라 이어 학습 예측은 판정하지 않는다. "
                    "제외한 seed는 다시 쓰지 않으므로 출력층 재설정은 6/8에 이를 수 없어 충족하지 못한 것으로 적는다."},
        "uncounted_observations": {
            "counted": False, "verified_by_registered_runner": False,
            "note": "제외 묶음에서 중단 전에 끝난 평가다. 같은 판정식으로 계산했지만 등록 실행이 완결되지 않아 집계에 넣지 않는다.",
            **{arm: {"recovered": sum(value == "recovered" for value in uncounted[arm].values()),
                     "evaluated": len(uncounted[arm]), "labels_by_seed": uncounted[arm]} for arm in ARMS}},
        "decision": "conditional_candidate" if candidate else "keep_current_rule",
        "automatic_global_change": False, "mechanism_status": "unresolved",
        "claim_limit": "기존 결과를 본 뒤 등록한 새 seed 개발 확인이며 완결 seed는 두 개다. 회복 규칙의 자동 변경, "
                       "원인 확정, 일반화, 비용 절감 또는 모델 우월의 근거가 아니다.",
        "source_commit_sha": next(iter(commits)), "expansion_protocol_sha256_lf": sha_lf(EXPANSION),
        "batch_protocol_sha256_lf": batch_protocols, "source_result_sha256_lf": result_digests,
    }
    excluded_document = {"schema": "public_novel_actor_reset_expansion_v2_excluded_v1",
                         "rule": expansion["pooled_reporting"]["rule"], "batches": excluded}
    payloads: dict[str, dict[str, Any]] = {"summary.json": summary, "excluded_batches.json": excluded_document,
                                           **seed_documents}
    payloads["provenance.json"] = {
        "schema": "public_novel_actor_reset_expansion_v2_provenance_v1",
        "source_commit_sha": next(iter(commits)), "source_bundle_sha256": sorted(bundles),
        "source_artifact_sha256_lf": dict(sorted(roles.items())),
        "public_artifact_sha256": {name: hashlib.sha256(_body(body)).hexdigest()
                                   for name, body in sorted(payloads.items())},
        "source_verification": "registered CPU replay passed before export", "private_paths_disclosed": False,
    }
    verify_payloads(payloads)
    return payloads


def verify_payloads(payloads: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if FORBIDDEN.search(json.dumps(payloads, ensure_ascii=False, allow_nan=False)):
        raise ValueError("공개 산출물에 비공개 경로나 절대 경로가 있다")
    summary, excluded, provenance = (payloads[name] for name in
                                     ("summary.json", "excluded_batches.json", "provenance.json"))
    seed_files = {f"seeds/seed_{seed}.json" for seed in summary["complete_seeds"]}
    if set(payloads) != {"summary.json", "excluded_batches.json", "provenance.json"} | seed_files:
        raise ValueError("공개 산출물 목록이 다르다")
    hashes = provenance["public_artifact_sha256"]
    if set(hashes) != set(payloads) - {"provenance.json"} or any(
            hashlib.sha256(_body(payloads[name])).hexdigest() != digest for name, digest in hashes.items()):
        raise ValueError("공개 산출물 해시가 다르다")
    bands, labels = summary["bands"], {arm: {} for arm in ARMS}
    for name in sorted(seed_files):
        document = payloads[name]
        none = document["source_precondition"]["NONE"]["metrics"]
        for arm in ARMS:
            row = document["arms"][arm]
            if replay_label(row["metrics"], none, document["evaluation"], bands) != (row["label"], row["verdict"]):
                raise ValueError("공개 지표로 다시 계산한 판정이 다르다")
            labels[arm][str(document["seed"])] = row["label"]
    if summary["arm_results"] != _tally(labels):
        raise ValueError("요약 집계가 seed 문서와 다르다")
    uncounted = {arm: {} for arm in ARMS}
    for batch, body in excluded["batches"].items():
        if summary["batches"][batch]["status"] != "excluded" or body["seeds_reusable"] is not False:
            raise ValueError("제외 묶음 기록이 다르다")
        for seed, row in body["progress"].items():
            for arm, entry in row["arms"].items():
                if "uncounted_observation" in entry:
                    observed = entry["uncounted_observation"]
                    if replay_label(observed["metrics"], row["none_metrics"], row["evaluation"], bands) != (
                            observed["label"], observed["verdict"]):
                        raise ValueError("집계 밖 관측의 판정이 다르다")
                    uncounted[arm][seed] = observed["label"]
    stored = summary["uncounted_observations"]
    if stored["counted"] is not False or any(stored[arm]["labels_by_seed"] != uncounted[arm] for arm in ARMS):
        raise ValueError("집계 밖 관측 요약이 다르다")
    complete = [seed for batch in summary["batches"].values() if batch["status"] == "complete"
                for seed in batch["seeds"]]
    candidate = (summary["arm_results"]["actor_last_layer_reset"]["recovered"] == len(complete)
                 and summary["arm_results"]["continuation"]["recovered"] == 0)
    if (sorted(complete) != summary["complete_seeds"] or summary["automatic_global_change"] is not False
            or summary["decision"] != ("conditional_candidate" if candidate else "keep_current_rule")):
        raise ValueError("요약 판정이 다르다")
    return {"status": "valid", "files": len(payloads), "complete_seeds": summary["complete_seeds"],
            "arm_results": {arm: f"{row['recovered']}/{row['evaluated']}"
                            for arm, row in summary["arm_results"].items()}}


def verify_public(folder: Path = OUTPUT) -> dict[str, Any]:
    if not folder.is_dir():
        raise ValueError("공개 결과 폴더가 없다")
    return verify_payloads({path.relative_to(folder).as_posix(): read(path)
                            for path in sorted(folder.rglob("*.json"))})


def export(isaaclab: Path) -> dict[str, Any]:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT.relative_to(ROOT).as_posix())
    payloads = build(isaaclab)
    for relative, body in payloads.items():
        path = OUTPUT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_body(body))
    return {"status": "exported", "output": OUTPUT.relative_to(ROOT).as_posix(), **verify_public(OUTPUT)}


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
