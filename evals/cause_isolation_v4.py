"""원인 분리 v3의 옮겨 심기 비교를 새 seed 여덟 개에서 다시 재는 실험(v4).

seed마다 같은 F1 model_299 체크포인트에서 세 조건(이어 학습, actor 마지막 층 재설정, 옮겨 심기)을
시작한다. 실행 단위는 seed 하나짜리 묶음이다. source 학습·고정 평가·판정 대역·소유 실행·출처 결합·
입장 규칙·개입 구현은 원인 분리 v3와 같다. 달라진 것은 arm 구성(출력층 조합 세 개를 뺐다),
옮겨 심기 유효 기준의 낙상 검사(F1 source와의 차로 본다), 등록 해석 규칙을 적용하는 interpret다.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "src", ROOT / "bench", ROOT / "evals"):
    sys.path.insert(0, str(directory))

import cause_isolation_interventions as X  # noqa: E402
import preregistered_seed_guard as SEED_GUARD  # noqa: E402
import record_evidence_media as GPU  # noqa: E402
import run_runtime_readback_smoke as OWNED  # noqa: E402
import run_recovery_reset_v2 as ANCHOR  # noqa: E402
import run_training_correction as V3  # noqa: E402
import run_training_correction_v4 as V4  # noqa: E402
import train_with_recovery_mode as R  # noqa: E402
from rl_triage import grounded_recovery as C  # noqa: E402
from rl_triage import recovery as RC  # noqa: E402

PROTOCOL = ROOT / "bench/protocols/cause_isolation_v4.json"
FIXED_EVAL = ROOT / "bench/protocols/fixed_eval_v1.json"
PRIVATE = ROOT / "bench/private/cause_isolation_v4"
RESULTS = PRIVATE / "runs"
BATCHES = {key: 8401 + index for index, key in enumerate("abcdefgh")}
TAGS = {f"cause_isolation_v4{key}_20261201": seed for key, seed in BATCHES.items()}
CLONE_ARM = "fresh_actor_clone"
RESET_ARM = "actor_last_layer_reset"
# 실행 순서다. 옮겨 심기를 앞에 두어 개입이나 시작 시점 평가가 어긋나면 일찍 멈추게 한다.
ARMS = (CLONE_ARM, RESET_ARM, "continuation")
# 회귀 설정은 원인 분리 v3와 같다.
CLONE = {"rollout_steps": 480, "fit_steps": 12000, "batch_size": 8192, "learning_rate": 0.001,
         "lr_drop_steps": [8000, 11000], "lr_drop_factor": 0.3, "holdout_fraction": 0.1}
# interpret가 문장을 쓰는 데 필요한 최소 seed 수.
MIN_COMPLETE_SEEDS, MIN_VALID_CLONES = 6, 4
STEP0_FILE = "clone_model_299.pt"
# 집계의 보조 수치가 보는 검사. 회전속도 대역(err_yaw_ratio)만 뺀 나머지다.
TRACKING_CHECKS = ("survival_ratio", "fall_frac", "err_xy_ratio")
FAULT = "F1"
CORRECTION = "restore_body_frame_reward"
TASK = C.TASK
NUM_ENVS, MAX_ITERATIONS, NUM_STEPS = 4096, 300, 24
ACTION_SCALE = 0.25
FINAL_SOURCE, FINAL_CONTINUATION = 299, 598
# 허용 화면 앱은 새 seed 확대 v2·원인 분리 v3의 목록에 창 없이 상주하는 Windows 앱 셋
# (snippingtool, copilotapp, copilotapphost)을 더한 것이다. 사용 중일 때의 처리(_admit)는 v3와 같다.
GPU_EXTRA_DISPLAY_NAMES = ("applicationframehost.exe", "chxsmartscreen.exe", "claude.exe",
                           "copilotapp.exe", "copilotapphost.exe", "cursor.exe", "msedge.exe",
                           "snippingtool.exe", "systemsettings.exe")
GPU_PROFILE = "kroc_desktop_shared_v2"
GPU.GPU_ADMISSION_PROFILES.setdefault(GPU_PROFILE, {
    **GPU.BASE_COM_RESET_GPU_ADMISSION, "policy": GPU_PROFILE,
    "allowed_display_process_names": sorted(
        set(GPU.BASE_COM_RESET_GPU_ADMISSION["allowed_display_process_names"]) | set(GPU_EXTRA_DISPLAY_NAMES)),
})
CODE = {
    "evals/cause_isolation_v4.py", "bench/train_cause_isolation_v4.py",
    "bench/cause_isolation_interventions.py",
    "bench/train_with_fault.py", "bench/hidden_faults.py", "bench/train_with_recovery_mode.py",
    "bench/train_with_correction.py", "bench/recovery_reset_interventions.py",
    "bench/correction_adapter.py", "evals/preregistered_seed_guard.py", "evals/fixed_eval.py",
    "evals/run_recovery_reset_v2.py", "evals/run_training_correction.py",
    "evals/run_training_correction_v4.py", "bench/record_evidence_media.py",
    "bench/run_runtime_readback_smoke.py", "bench/runtime_readback_smoke.py",
    "src/rl_triage/grounded_recovery.py", "src/rl_triage/recovery.py",
}
BOUND = tuple(sorted(CODE | {PROTOCOL.relative_to(ROOT).as_posix(), FIXED_EVAL.relative_to(ROOT).as_posix()}))
read, write_new, sha = V3.read, V3.write_new, V3.sha
validate_readback = V3.validate_readback


FIXED = {
    "schema": "cause_isolation_protocol_v4",
    "registered_on": "2026-12-01",
    "measurement_kind": "post_result_cause_isolation_on_novel_seeds",
    "design_disclosure": "기존 F1 결과(그대로 이어 학습 회복 0/5, actor 마지막 층 재설정 3/4, 행동 노이즈 표준편차·optimizer·critic 재설정 각 0/2, 단축 예산 0/2), 새 seed 확대 v2d 결과(이어 학습 0/2, 재설정 1/2), 원인 분리 v3 결과(이어 학습 1/4, 재설정 3/4, 출력층 0은 2/4·합 0/4·절반 3/4, 옮겨 심기는 유효 seed 2개 가운데 0개 회복·2개 무효)를 본 뒤 등록한다. v3에서 무효가 된 두 seed(8301, 8303)는 회귀 일치 기준을 넘었고 회귀 직후 낙상률(76/1040, 154/1040)이 절대값 대역 0.05를 넘었다. 같은 seed의 F1 source 낙상률은 26/1040과 219/1040이었다. 유효 기준의 낙상 검사를 F1 source와의 차로 바꾼 것은 이 관측을 본 뒤의 결정이다. 새 기준을 v3의 네 seed에 적용하면 네 개 모두 유효가 되고(차 +50/1040, 0, -65/1040, 0) 네 개 모두 회복 판정은 not_recovered다. 이 네 seed는 이 등록의 해석 문장에 쓰지 않는다. 옮겨 심기 구현과 회귀 설정, 재설정 seed 식, 학습·평가 계약, 판정 대역, 해석 문장과 1/4·3/4 기준은 v3에서 바꾸지 않았다. arm은 v3의 여섯 개에서 출력층 조합 세 개를 빼 세 개만 남겼다",
    "registration_amendments": [{
        "date": "2026-12-01", "before_any_execution": True, "first_registration_commit": "9cbc0ff",
        "change": "첫 등록 커밋 뒤, 어떤 묶음도 실행하기 전에 GPU 입장 규칙의 허용 화면 앱에 snippingtool.exe·copilotapp.exe·copilotapphost.exe를 더하고 규칙 이름을 kroc_desktop_shared_v2로 바꿨다. 세 프로세스는 창 없이 상주하면서 GPU 프로세스 목록에 남아, 첫 등록의 규칙으로는 입장 검사가 계속 사용 중으로 판정했다. seed·arm·옮겨 심기 유효 기준·해석 규칙·학습과 평가 계약·메모리 여유 기준은 바꾸지 않았다",
    }],
    "question": "보상 결함을 고친 뒤 이어 학습이 회복하지 못하는 까닭이 actor 가중치 쪽에 있는가, 정책이 내는 행동 쪽에 있는가. 원인 분리 v3가 유효 seed 두 개로 낸 답을 새 seed 여덟 개에서 다시 잰다",
    "batches": {key: {"seed": seed, "tag": tag} for (key, seed), tag in zip(BATCHES.items(), TAGS)},
    "execution_order": list(BATCHES),
    "task": TASK, "fault": FAULT, "correction": CORRECTION,
    "num_envs": NUM_ENVS, "max_iterations": MAX_ITERATIONS, "num_steps_per_env": NUM_STEPS,
    "source_final_iteration": FINAL_SOURCE, "continuation_final_iteration": FINAL_CONTINUATION,
    "action_scale": ACTION_SCALE, "arms": list(ARMS),
    "paired_source": "seed마다 같은 F1 model_299 checkpoint SHA에서 세 arm을 시작한다. 고친 보상·환경 수·학습 300회는 모든 arm이 같다",
    "preconditions": ["동일 seed NONE source가 healthy이고 walks=true", "동일 seed F1 source가 NONE 대비 unhealthy"],
    "intervention_contract": {
        "continuation": "개입 없음. 새 seed 확대 v2·원인 분리 v3의 continuation과 같은 계약",
        "actor_last_layer_reset": "actor 마지막 Linear만 재초기화하고 그 파라미터 Adam 상태만 제거한다. 새 seed 확대 v2·원인 분리 v3와 같은 계약",
        "fresh_actor_clone": "불러온 정책이 확률적 행동으로 환경을 굴린 관측에서, 새로 초기화한 actor 전 층이 불러온 정책의 평균 행동을 내도록 회귀한다. actor 파라미터 Adam 상태만 제거한다. 가중치는 새것이고 행동은 기존과 같게 만드는 조건이다. 구현과 회귀 설정은 원인 분리 v3와 같다",
        "all": "critic과 policy std는 모든 arm에서 유지한다",
    },
    "clone": deepcopy(CLONE),
    "clone_disclosure": f"옮겨 심기 arm만 학습 전에 환경을 {CLONE['rollout_steps']} step 더 굴린다. 이 step은 학습 예산 7200 step에 넣지 않는다",
    "clone_validity": {
        "min_holdout_r2": 0.99,
        "step0_rule": "회귀 직후 정책(학습 전)의 고정 평가가 F1 source 대비 healthy이고 NONE source 대비 unhealthy여야 한다. 판정 대역은 회복 판정과 같다. F1 source 대비 판정의 낙상 검사만 절대값 대신 차로 본다: 회귀 직후 낙상률에서 F1 source 낙상률을 뺀 값이 fall_frac_max 이하여야 한다",
        "changed_from_v3": "원인 분리 v3는 F1 source 대비 판정에서도 낙상률 절대값이 fall_frac_max 이하일 것을 요구했다. F1 source의 낙상률이 그 대역보다 높은 seed에서는 결함 정책과 똑같이 행동해도 유효가 될 수 없었다. NONE source 대비 판정과 회복 판정은 바꾸지 않았다",
        "invalid": "두 조건 가운데 하나라도 어긋나면 그 seed의 옮겨 심기 판정은 invalid_clone으로 적고 회복 수에 넣지 않는다",
        "sensitivity": "옮겨 심기의 유효 seed 수와 회복 수를 두 가지 다른 낙상 검사로 다시 센 값을 함께 적는다. absolute_fall은 v3와 같은 절대값 검사, two_sided_fall은 낙상률 차의 절댓값이 fall_frac_max 이하인 검사다. 해석 문장은 step0_rule로만 정한다",
    },
    "prediction": {"continuation": "not_recovered", "actor_last_layer_reset": "recovered",
                   "fresh_actor_clone": "not_recovered"},
    "pooled_reporting": {
        "rule": "result.json이 complete인 묶음의 seed를 모두 합쳐 arm별 회복 수와 평가 수를 보고한다. 완결되지 않은 묶음은 사유와 함께 제외로 적고 그 seed를 다시 쓰지 않는다. 묶음이나 seed를 결과를 보고 고르지 않는다",
        "also_report": ["seed별 선속도·회전속도 RMSE와 낙상률", "같은 seed NONE source의 고정 평가",
                        "옮겨 심기의 회귀 일치도와 시작 시점 평가", "옮겨 심기 시작 시점 낙상률과 F1 source 낙상률의 차",
                        "arm별 등록 예측 일치 여부", "clone_validity.sensitivity의 두 가지 재집계"],
        "controls": "continuation과 actor_last_layer_reset은 새 seed 확대 v2·원인 분리 v3와 계약이 같으므로 그 결과와 합쳐 seed 수를 함께 적을 수 있다",
        "earlier_clone_seeds": "원인 분리 v3의 옮겨 심기 네 seed를 이 등록의 유효 기준으로 다시 판정한 수는 사후 재판정으로 표시해 따로 적을 수 있다. 해석 문장은 이 등록의 seed만으로 정한다",
        "secondary": "arm별로 생존·낙상·선속도 세 검사를 모두 통과한 seed 수를 회복 수 옆에 함께 적는다. 회전속도 대역 하나로 not_recovered가 된 seed를 구분해 읽기 위한 보조 수치이며 주 판정과 interpretation 규칙은 바꾸지 않는다",
    },
    "interpretation": {
        "minimum_seeds": f"완결 seed가 {MIN_COMPLETE_SEEDS}개 미만이거나 옮겨 심기 유효 seed가 {MIN_VALID_CLONES}개 미만이면 회복 수만 적고 아래 문장을 쓰지 않는다",
        "min_complete_seeds": MIN_COMPLETE_SEEDS, "min_valid_clones": MIN_VALID_CLONES,
        "behavior_side": "옮겨 심기가 유효 seed의 1/4 이하에서 회복하고 actor_last_layer_reset이 완결 seed의 3/4 이상에서 회복하면 '가중치를 새로 바꿔도 같은 행동에서 출발하면 회복하지 못했다'고 적는다",
        "weight_side": "옮겨 심기가 유효 seed의 3/4 이상에서 회복하면 '같은 행동에서 출발해도 가중치를 새로 바꾸면 회복했다'고 적는다",
        "otherwise": "그 밖의 결과는 미확정으로 적는다",
        "same_as_v3": "두 문장과 1/4·3/4 기준은 원인 분리 v3와 같다. 최소 seed 수만 등록 seed 수에 맞춰 올렸다",
        "automatic_global_change": False,
    },
    "source_selection_rule": "fresh guard를 통과한 등록 seed의 등록 이름과 checkpoint model_299를 결과와 무관하게 사용한다",
    "result_wording": {
        "complete": "새 seed 한 개의 원인 분리 확인이다. 묶음 전체 집계와 해석은 등록한 pooled_reporting·interpretation 규칙을 따른다.",
        "invalid": "source·개입·평가·출처 계약이 불완전해 판정하지 않는다.",
    },
    "semantic_retries": 0, "model_calls": 0, "gpu_admission_profile": GPU_PROFILE,
    "gpu_admission_extra_display_process_names": list(GPU_EXTRA_DISPLAY_NAMES),
    "gpu_admission_wait": {
        "poll_s": 30, "limit_s": 14400,
        "rule": "단계를 시작하기 전에 GPU가 사용 중이면 실패로 끝내지 않고 한도까지 기다린 뒤 다시 검사한다. 기다린 횟수와 사유는 단계 폴더에 남긴다. 시작한 단계의 결과를 버리고 다시 실행하지 않는다",
    },
    "train_watchdog_s": 2700, "eval_watchdog_s": 600,
    "isaaclab_commit": V4.FIXED["isaaclab_commit"], "rsl_rl_version": V4.FIXED["rsl_rl_version"],
    "limits": ["Go2 평지 과제와 보상 좌표계 결함 한 종류, 새 seed 여덟 개의 확인이다",
               "다른 결함·다른 로봇으로의 일반화, 계산 절감, LLM 우월을 주장하지 않는다",
               "옮겨 심기는 굴린 관측 분포에서의 평균 행동 일치이며 모든 상태에서의 함수 일치를 뜻하지 않는다"],
}
DYNAMIC = {"source_files", "sdk_sources", "rsl_sources", "correction_source_contract",
           "fixed_eval_sha256_lf", "bands"}


def seeds_for(tag: Any) -> tuple[int, ...]:
    if tag not in TAGS:
        raise ValueError("등록 tag가 아니다")
    return (TAGS[tag],)


def _registered(seed: Any) -> int:
    if type(seed) is not int or seed not in BATCHES.values():
        raise ValueError("등록되지 않은 seed")
    return seed


def reset_seed(seed: int) -> int:
    """actor_last_layer_reset과 출력층 조합 arm이 같이 쓰는 새 초기값 seed. 식은 새 seed 확대 v2와 같다."""
    return 120000 + _registered(seed)


def clone_seed(seed: int) -> int:
    return 140000 + _registered(seed)


def source_maps(isaaclab: Path) -> dict[str, Any]:
    maps = V4.source_maps(isaaclab)
    maps["source_files"] = {name: sha(ROOT / name, True) for name in sorted(CODE)}
    return maps


def prepare(isaaclab: Path) -> dict[str, Any]:
    base = read(V4.PROTOCOL)
    document = {**deepcopy(FIXED), **source_maps(isaaclab),
                "correction_source_contract": base["correction_source_contract"],
                "fixed_eval_sha256_lf": sha(FIXED_EVAL, True),
                "bands": base["resume_inputs"]["bands"]}
    ANCHOR._reject_public_absolute_paths(document)
    write_new(PROTOCOL, document)
    return {"status": "prepared_commit_before_execution", "path": PROTOCOL.relative_to(ROOT).as_posix(),
            "sha256_lf": sha(PROTOCOL, True)}


def verify_protocol(isaaclab: Path) -> tuple[dict[str, Any], str]:
    protocol = read(PROTOCOL)
    if set(protocol) != set(FIXED) | DYNAMIC or any(protocol.get(k) != v for k, v in FIXED.items()):
        raise ValueError("고정 cause isolation protocol이 바뀌었다")
    V3.check_contract(protocol["correction_source_contract"], isaaclab)
    if any(protocol.get(k) != v for k, v in source_maps(isaaclab).items()):
        raise ValueError("결합 source hash가 바뀌었다")
    if protocol.get("fixed_eval_sha256_lf") != sha(FIXED_EVAL, True):
        raise ValueError("고정 평가 protocol이 바뀌었다")
    if V3.S._git_head(isaaclab) != FIXED["isaaclab_commit"] or not V3.S._git_tracked_clean(isaaclab):
        raise ValueError("Isaac Lab checkout이 다르다")
    return protocol, ANCHOR.verify_bound_at_head(ROOT, BOUND)


def folder_for(tag: Any) -> Path:
    seeds_for(tag)
    folder = RESULTS / tag
    if folder.is_symlink() or folder.resolve().parent != RESULTS.resolve():
        raise ValueError("결과 경로가 private root 밖이다")
    return folder


def _find_run(isaaclab: Path, run_name: str) -> list[Path]:
    root = isaaclab / "logs/rsl_rl/unitree_go2_flat"
    return [] if not root.is_dir() else sorted(p for p in root.iterdir() if p.is_dir() and p.name.endswith("_" + run_name))


def _finished(row: dict[str, Any]) -> bool:
    return all((row.get("job_assigned_before_release") is True, row.get("natural_exit") is True,
                row.get("timed_out") is False, row.get("error_type") is None,
                row.get("exit_code") == 0, row.get("cleanup_verified") is True,
                isinstance(row.get("owned_process_identities"), dict)))


def _gpu(value: Any, idle: bool) -> dict[str, Any]:
    if (not isinstance(value, dict) or value.get("admission_policy") != GPU_PROFILE
            or type(value.get("busy")) is not bool or not isinstance(value.get("processes"), list)):
        raise ValueError("GPU receipt 형식/profile이 다르다")
    if idle and value["busy"]:
        raise RuntimeError("GPU가 사용 중이다")
    return value


def _admit() -> tuple[dict[str, Any], dict[str, Any] | None]:
    """단계 시작 전 입장 검사. 사용 중이거나 조회가 실패하면 등록 한도까지 기다린 뒤 다시 본다."""
    rule = FIXED["gpu_admission_wait"]
    started, polls, reasons = time.monotonic(), 0, set()
    while True:
        try:
            value = GPU.query_gpu(GPU_PROFILE)
            seen = value["busy_reasons"] if value["busy"] else []
        except (GPU.PreflightError, subprocess.SubprocessError, json.JSONDecodeError, OSError) as error:
            value, seen = None, [f"inventory_unavailable:{type(error).__name__}"]
        if value is not None and not value["busy"]:
            break
        polls += 1
        reasons.update(re.sub(r":\d+", ":<pid>", str(reason)) for reason in seen)
        if time.monotonic() - started >= rule["limit_s"]:
            raise RuntimeError("GPU가 등록 대기 한도까지 사용 중이다")
        time.sleep(rule["poll_s"])
    wait = None if not polls else {"schema": "cause_isolation_gpu_wait_v1", "polls": polls,
                                   "waited_s": round(time.monotonic() - started, 1),
                                   "busy_reasons_seen": sorted(reasons)}
    return _gpu(value, True), wait


def _admit_into(admission_path: Path, wait_path: Path) -> dict[str, Any]:
    admission, wait = _admit()
    if wait is not None:
        write_new(wait_path, wait)
    write_new(admission_path, admission)
    return admission


def _validate_wait(path: Path) -> None:
    if not path.exists():
        return
    row, rule = read(path), FIXED["gpu_admission_wait"]
    if (not isinstance(row, dict) or set(row) != {"schema", "polls", "waited_s", "busy_reasons_seen"}
            or row["schema"] != "cause_isolation_gpu_wait_v1" or type(row["polls"]) is not int or row["polls"] < 1
            or isinstance(row["waited_s"], bool) or not isinstance(row["waited_s"], (int, float))
            or not 0 <= row["waited_s"] <= rule["limit_s"] + 2 * rule["poll_s"] + 60
            or not isinstance(row["busy_reasons_seen"], list)):
        raise ValueError("GPU 대기 기록 형식이 다르다")


def _source_command(isaaclab: Path, seed: int, fault: str) -> tuple[str, list[str]]:
    run_name = f"cause_v4_source_{fault.lower()}_s{seed}"
    return run_name, [str(isaaclab / "_isaac_sim/python.bat"), "-B", str(ROOT / "bench/train_with_fault.py"),
                      "--task", TASK, "--num_envs", str(NUM_ENVS), "--max_iterations", str(MAX_ITERATIONS),
                      "--seed", str(seed), "--headless", "--run_name", run_name]


def _fixed_eval_command(isaaclab: Path, stage: Path) -> list[str]:
    return [str(isaaclab / "_isaac_sim/python.bat"), "-B", str(ROOT / "evals/fixed_eval.py"),
            "--protocol", str(FIXED_EVAL), "--jobs", str(stage / "jobs.json"), "--headless"]


def _fixed_eval(isaaclab: Path, stage: Path, name: str, checkpoint: Path) -> tuple[dict, dict]:
    stage.mkdir(parents=True, exist_ok=False)
    _admit_into(stage / "gpu_before.json", stage / "gpu_wait.json")
    output = stage / "report.json"
    write_new(stage / "jobs.json", {"action_scale": ACTION_SCALE, "jobs": [{
        "name": name, "checkpoint": str(checkpoint), "output": str(output)}]})
    argv = _fixed_eval_command(isaaclab, stage)
    execution = OWNED.run_owned(stage, argv, isaaclab, FIXED["eval_watchdog_s"])
    write_new(stage / "execution.json", execution)
    if not _finished(execution) or not output.is_file():
        raise RuntimeError("고정 평가가 완결되지 않았다")
    report = read(output)
    C.validate_fixed_report(report, {"name": name, "checkpoint_file": checkpoint.name,
                                     "checkpoint_sha256": sha(checkpoint), "action_scale": ACTION_SCALE,
                                     "protocol_sha256_lf": sha(FIXED_EVAL, True)})
    return report, execution


def _source_train(isaaclab: Path, stage: Path, seed: int, fault: str) -> dict[str, Any]:
    run_name, argv = _source_command(isaaclab, seed, fault)
    if _find_run(isaaclab, run_name):
        raise FileExistsError("등록 source SDK run이 이미 있다")
    stage.mkdir(parents=True, exist_ok=False)
    _admit_into(stage / "gpu_before.json", stage / "gpu_wait.json")
    old = os.environ.get("TRIAGE_FAULT")
    os.environ["TRIAGE_FAULT"] = fault
    try:
        execution = OWNED.run_owned(stage, argv, isaaclab, FIXED["train_watchdog_s"])
    finally:
        if old is None: os.environ.pop("TRIAGE_FAULT", None)
        else: os.environ["TRIAGE_FAULT"] = old
    write_new(stage / "execution.json", execution)
    if not _finished(execution):
        raise RuntimeError("source 학습이 완결되지 않았다")
    _source_readback(stage, fault)
    runs = _find_run(isaaclab, run_name)
    if len(runs) != 1 or not (runs[0] / "model_299.pt").is_file():
        raise ValueError("source checkpoint가 유일하지 않다")
    checkpoint = runs[0] / "model_299.pt"
    environment, agent = runs[0] / "params/env.yaml", runs[0] / "params/agent.yaml"
    env_cfg, agent_cfg = V3.load_config(environment), V3.load_config(agent)
    if (env_cfg.get("seed") != seed or env_cfg.get("scene", {}).get("num_envs") != NUM_ENVS
            or agent_cfg.get("seed") != seed or agent_cfg.get("max_iterations") != MAX_ITERATIONS
            or agent_cfg.get("num_steps_per_env") != NUM_STEPS):
        raise ValueError("source params seed/env/update 설정이 다르다")
    return {"run_name": run_name, "run_dir": str(runs[0]), "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha(checkpoint),
            "environment": {"path": str(environment), "sha256": sha(environment)},
            "agent": {"path": str(agent), "sha256": sha(agent)},
            "execution_sha256": sha(stage / "execution.json")}


def validate_source_evidence(isaaclab: Path, stage: Path, seed: int, fault: str,
                             row: dict[str, Any]) -> dict[str, Any]:
    run_name, command = _source_command(isaaclab, seed, fault)
    execution_path = stage / "execution.json"
    execution = read(execution_path)
    if not _finished(execution) or row.get("execution_sha256") != sha(execution_path):
        raise ValueError("source execution receipt/hash가 다르다")
    if read(stage / "launch.json") != {"args": command, "cwd": str(isaaclab)}:
        raise ValueError("source train launch argv/cwd가 다르다")
    _gpu(read(stage / "gpu_before.json"), True)
    _validate_wait(stage / "gpu_wait.json")
    _source_readback(stage, fault)
    run_dir = Path(row.get("run_dir", ""))
    log_root = (isaaclab / "logs/rsl_rl/unitree_go2_flat").resolve()
    checkpoint = Path(row.get("checkpoint", ""))
    if (row.get("run_name") != run_name or run_dir.resolve().parent != log_root
            or not run_dir.name.endswith("_" + run_name) or checkpoint.resolve() != (run_dir / "model_299.pt").resolve()
            or not checkpoint.is_file() or sha(checkpoint) != row.get("checkpoint_sha256")):
        raise ValueError("source run/checkpoint binding이 다르다")
    environment, agent = run_dir / "params/env.yaml", run_dir / "params/agent.yaml"
    for key, path in (("environment", environment), ("agent", agent)):
        if row.get(key) != {"path": str(path), "sha256": sha(path)}:
            raise ValueError("source config artifact binding이 다르다")
    env_cfg, agent_cfg = V3.load_config(environment), V3.load_config(agent)
    if (env_cfg.get("seed") != seed or env_cfg.get("scene", {}).get("num_envs") != NUM_ENVS
            or agent_cfg.get("seed") != seed or agent_cfg.get("max_iterations") != MAX_ITERATIONS
            or agent_cfg.get("num_steps_per_env") != NUM_STEPS):
        raise ValueError("source config seed/env/update semantics가 다르다")
    return row


def validate_fixed_eval_launch(isaaclab: Path, stage: Path, name: str, checkpoint: Path) -> dict[str, Any]:
    _gpu(read(stage / "gpu_before.json"), True)
    _validate_wait(stage / "gpu_wait.json")
    expected_jobs = {"action_scale": ACTION_SCALE, "jobs": [{
        "name": name, "checkpoint": str(checkpoint), "output": str(stage / "report.json")}]}
    if read(stage / "jobs.json") != expected_jobs:
        raise ValueError("fixed evaluation jobs binding이 다르다")
    command = _fixed_eval_command(isaaclab, stage)
    if read(stage / "launch.json") != {"args": command, "cwd": str(isaaclab)}:
        raise ValueError("fixed evaluation launch argv/cwd가 다르다")
    execution = read(stage / "execution.json")
    if not _finished(execution):
        raise ValueError("fixed evaluation owned execution이 실패했다")
    return execution


def manifest_for(folder: Path, request: dict, seed: int, arm: str) -> dict[str, Any]:
    if seed not in seeds_for(folder.name) or arm not in ARMS:
        raise ValueError("등록 seed/arm이 아니다")
    source = read(folder / "source" / f"s{seed}" / "source_evidence.json")[FAULT]
    selection = read(folder / "source_selection.json")
    expected_selection = {"source_evidence_sha256": sha(folder / "source" / f"s{seed}" / "source_evidence.json"),
                          "checkpoint_sha256": source["checkpoint_sha256"]}
    if selection.get("seeds", {}).get(str(seed)) != expected_selection:
        raise ValueError("등록 source selection binding이 다르다")
    checkpoint = Path(source["checkpoint"])
    return {
        "schema": "training_correction_manifest_v2", "tag": folder.name, "seed": seed, "arm": arm,
        "recovery_mode": "resume", "source_commit_sha": request["source_commit_sha"],
        "protocol_sha256_lf": request["protocol_sha256_lf"], "isaaclab_root": request["isaaclab_root"],
        "protocol_path": str(PROTOCOL.resolve()), "fault": FAULT, "correction_id": CORRECTION,
        "num_envs": NUM_ENVS, "max_iterations": MAX_ITERATIONS, "task": TASK,
        "run_name": f"{folder.name}_s{seed}_{arm}",
        "output_dir": str((folder / "continuation" / f"s{seed}" / arm / "train").resolve()),
        "final_iteration": FINAL_CONTINUATION, "resume_checkpoint_path": str(checkpoint.resolve()),
        "resume_checkpoint_sha256": source["checkpoint_sha256"], "resume_iteration": FINAL_SOURCE,
        "load_run_regex": "^" + re.escape(checkpoint.parent.name) + "$", "checkpoint_regex": "^model_299\\.pt$",
        "source_env_config_path": source["environment"]["path"],
        "source_agent_config_path": source["agent"]["path"], "config_source_fault": FAULT,
        "init_noise_std": None,
    }


def validate_manifest(path: Path) -> tuple[dict, dict]:
    manifest = read(path)
    if set(manifest) != R.MANIFEST_FIELDS or R.validate_manifest_mode(manifest) != "resume":
        raise ValueError("continuation manifest schema/mode가 다르다")
    folder = folder_for(manifest.get("tag"))
    request = read(folder / "request.json")
    anchor = ANCHOR.verify_source_anchor(request.get("source_anchor"), ROOT, BOUND)
    protocol, _ = verify_protocol(Path(request["isaaclab_root"]))
    if manifest != manifest_for(folder, request, manifest["seed"], manifest["arm"]):
        raise ValueError("continuation manifest가 등록 입력과 다르다")
    if manifest["source_commit_sha"] != anchor["commit"] or manifest["protocol_sha256_lf"] != sha(PROTOCOL, True):
        raise ValueError("continuation source anchor가 다르다")
    return manifest, protocol


def validate_training_configuration(log_dir: Path, manifest: dict) -> None:
    source_env, source_agent = Path(manifest["source_env_config_path"]), Path(manifest["source_agent_config_path"])
    original_env, original_agent = V3.load_config(source_env), V3.load_config(source_agent)
    current_env, current_agent = V3.load_config(log_dir / "params/env.yaml"), V3.load_config(log_dir / "params/agent.yaml")
    if current_env != original_env:
        raise ValueError("continuation environment config가 source와 다르다")
    allowed = {"run_name", "resume", "load_run", "load_checkpoint", "max_iterations"}
    if ({k: v for k, v in original_agent.items() if k not in allowed}
            != {k: v for k, v in current_agent.items() if k not in allowed}):
        raise ValueError("continuation agent config가 허용 범위 밖에서 바뀌었다")
    expected = {"run_name": manifest["run_name"], "resume": True, "load_run": manifest["load_run_regex"],
                "load_checkpoint": manifest["checkpoint_regex"], "max_iterations": MAX_ITERATIONS}
    if any(current_agent.get(k) != v for k, v in expected.items()):
        raise ValueError("continuation resume arguments가 다르다")


def _finite(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _hex(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def validate_intervention(row: dict, manifest: dict, source_state: dict) -> None:
    required_extra = {"arm", "critic_state_before", "critic_state_after", "std_state_before", "std_state_after",
                      "actor_linear_states_before", "actor_linear_states_after"}
    if not isinstance(row, dict) or row.get("schema") != "cause_isolation_intervention_v4" or not required_extra <= set(row):
        raise ValueError("개입 readback schema가 다르다")
    arm, seed = manifest["arm"], manifest["seed"]
    actor_before, actor_after = row["actor_linear_states_before"], row["actor_linear_states_after"]
    if (row["arm"] != arm or row["policy_state_before"] != source_state["policy_state_sha256"]
            or row["optimizer_state_before"] != source_state["optimizer_state_sha256"]
            or row["critic_state_before"] != row["critic_state_after"]
            or row["std_state_before"] != row["std_state_after"]
            or not isinstance(actor_before, dict) or set(actor_before) != set(actor_after) or not actor_before
            or row["optimizer_param_groups_before"] != row["optimizer_param_groups_after"]
            or row["parameter_identity_preserved"] is not True):
        raise ValueError("critic/std/source state 보존 계약이 깨졌다")
    changed = [name for name in actor_before if actor_before[name] != actor_after[name]]
    if arm == "continuation":
        if (row["intervention"] != "none" or row["target_modules"] or row["target_parameter_count"] != 0
                or row["policy_state_after"] != row["policy_state_before"]
                or row["optimizer_state_after"] != row["optimizer_state_before"] or changed
                or row["optimizer_param_indices"] or row["optimizer_moment_indices_present_before"]
                or row["optimizer_moments_present_after"] is not None):
            raise ValueError("continuation no-reset 계약이 깨졌다")
        return
    indices = row["optimizer_param_indices"]
    if (indices != sorted(set(indices)) or len(indices) != row["target_parameter_count"]
            or row["optimizer_moment_indices_present_before"] != indices
            or row["optimizer_moments_present_after"] is not False
            or row["policy_state_after"] == row["policy_state_before"]
            or row["optimizer_state_after"] != row["optimizer_state_expected_after"]
            or changed != row["target_modules"]):
        raise ValueError("개입 대상/Adam 제거 계약이 깨졌다")
    last = [list(actor_before)[-1]]
    if arm == RESET_ARM:
        if (row["intervention"] != arm or row["reset_seed"] != reset_seed(seed)
                or row["target_modules"] != last or row["target_parameter_count"] != 2):
            raise ValueError("actor 마지막 층 재설정 계약이 깨졌다")
    elif arm == CLONE_ARM:
        rollout, fit, step0 = row.get("rollout"), row.get("fit"), row.get("step0_checkpoint")
        if (row["intervention"] != X.CLONE or row["reset_seed"] != clone_seed(seed) or row.get("config") != CLONE
                or row["target_modules"] != list(actor_before)
                or row["target_parameter_count"] != 2 * len(actor_before)
                or not isinstance(rollout, dict)
                or set(rollout) != {"steps", "num_envs", "samples", "observation_dim", "action_dim"}
                or rollout["steps"] != CLONE["rollout_steps"] or rollout["num_envs"] != NUM_ENVS
                or rollout["samples"] != CLONE["rollout_steps"] * NUM_ENVS
                or not isinstance(fit, dict)
                or set(fit) != {"train_samples", "holdout_samples", "final_train_loss", "holdout_r2",
                                "holdout_relative_error"}
                or fit["train_samples"] + fit["holdout_samples"] != rollout["samples"]
                or not all(_finite(fit[key]) for key in ("final_train_loss", "holdout_r2", "holdout_relative_error"))
                or not isinstance(step0, dict) or set(step0) != {"file", "sha256", "policy_state_sha256"}
                or step0["file"] != STEP0_FILE or not _hex(step0["sha256"])
                or step0["policy_state_sha256"] != row["policy_state_after"]):
            raise ValueError("옮겨 심기 계약이 깨졌다")
    else:
        raise ValueError("등록되지 않은 arm")


def _verify_continuation(folder: Path, seed: int, arm: str, execution: dict) -> dict:
    if not _finished(execution):
        raise ValueError("continuation owned execution이 실패했다")
    training = folder / "continuation" / f"s{seed}" / arm / "train"
    isaaclab = Path(read(folder / "request.json")["isaaclab_root"])
    expected_command = [str(isaaclab / "_isaac_sim/python.bat"), "-B",
                        str(ROOT / "bench/train_cause_isolation_v4.py"),
                        "--manifest", str(training / "manifest.json")]
    if read(training / "launch.json") != {"args": expected_command, "cwd": str(isaaclab)}:
        raise ValueError("continuation launch argv/cwd가 다르다")
    manifest, protocol = validate_manifest(training / "manifest.json")
    receipt, initial = read(training / "receipt.json"), read(training / "initial.json")
    intervention = read(training / "intervention.json")
    if (receipt.get("completed") is not True or receipt.get("checkpoint_load_calls") != 1
            or receipt.get("resume_iteration") != FINAL_SOURCE or receipt.get("final_iteration") != FINAL_CONTINUATION
            or receipt.get("actual_control_steps") != MAX_ITERATIONS * NUM_STEPS
            or receipt.get("aggregate_env_steps") != MAX_ITERATIONS * NUM_STEPS * NUM_ENVS
            or receipt.get("source_checkpoint_state") != initial.get("source_checkpoint_state")):
        raise ValueError("continuation budget/checkpoint receipt가 다르다")
    identity = receipt.get("process_identity", {})
    if execution["owned_process_identities"].get(str(identity.get("process_id"))) != identity.get("process_creation_time_filetime"):
        raise ValueError("continuation receipt가 owned process에서 나오지 않았다")
    for name, field in (("manifest.json", "manifest_sha256"), ("initial.json", "initial_sha256"),
                        ("correction.json", "correction_sha256")):
        if receipt.get(field) != sha(training / name):
            raise ValueError("continuation raw artifact hash가 다르다")
    expected_resume = {"path": manifest["resume_checkpoint_path"], "sha256": manifest["resume_checkpoint_sha256"]}
    if receipt.get("resume_checkpoint") != expected_resume or initial.get("resume_checkpoint") != {**expected_resume, "load_optimizer": True}:
        raise ValueError("continuation paired source checkpoint가 다르다")
    validate_intervention(intervention, manifest, receipt["source_checkpoint_state"])
    if (initial.get("policy_state", {}).get("sha256") != intervention["policy_state_after"]
            or initial.get("optimizer_state", {}).get("sha256") != intervention["optimizer_state_after"]):
        raise ValueError("학습 시작 상태가 개입 직후 상태와 다르다")
    if arm == CLONE_ARM and sha(training / STEP0_FILE) != intervention["step0_checkpoint"]["sha256"]:
        raise ValueError("옮겨 심기 시작 시점 checkpoint가 readback과 다르다")
    correction = read(training / "correction.json")
    validate_readback(correction, FAULT, CORRECTION)
    for key, target in protocol["correction_source_contract"]["targets"].items():
        if correction["before_fault"][key] != target["clean_fingerprint"]:
            raise ValueError("continuation clean correction target가 source contract와 다르다")
    checkpoint = Path(receipt["checkpoint"]["path"])
    if checkpoint.name != "model_598.pt" or sha(checkpoint) != receipt["checkpoint"]["sha256"]:
        raise ValueError("continuation final checkpoint가 다르다")
    validate_training_configuration(checkpoint.parent, manifest)
    runtime = protocol["correction_source_contract"]["runtime"]
    versions = receipt["runtime_versions"]
    if (versions.get("rsl_rl_distribution") != protocol["rsl_rl_version"]
            or versions.get("isaaclab_source_commit") != protocol["isaaclab_commit"]
            or versions.get("python") != ".".join(map(str, runtime["version"]))
            or versions.get("python_cache_tag") != runtime["cache_tag"]):
        raise ValueError("continuation runtime version이 다르다")
    expected_observed = {"environment_seed": manifest["seed"], "environment_num_envs": NUM_ENVS,
                         "action_scale": ACTION_SCALE, "agent_seed": manifest["seed"],
                         "agent_max_iterations": MAX_ITERATIONS, "runner_num_steps_per_env": NUM_STEPS}
    if receipt.get("observed") != expected_observed or initial.get("observed") != expected_observed:
        raise ValueError("continuation runtime seed/env/update가 다르다")
    for key, filename in (("environment", "env.yaml"), ("agent", "agent.yaml")):
        artifact = receipt.get("configs", {}).get(key, {})
        if Path(artifact.get("path", "")).resolve() != (checkpoint.parent / "params" / filename).resolve() or sha(Path(artifact["path"])) != artifact.get("sha256"):
            raise ValueError("continuation config artifact가 다르다")
    log_root = (Path(manifest["isaaclab_root"]) / "logs/rsl_rl/unitree_go2_flat").resolve()
    if checkpoint.parent.parent.resolve() != log_root or not checkpoint.parent.name.endswith("_" + manifest["run_name"]):
        raise ValueError("continuation checkpoint가 등록 SDK run 밖이다")
    return receipt


def _source_readback(stage: Path, fault: str) -> None:
    lines = [json.loads(line[len("[hidden_fault] "):]) for line in
             (stage / "stdout.log").read_text(encoding="utf-8", errors="replace").splitlines()
             if line.startswith("[hidden_fault] ")]
    if lines != [{"fault": fault}]:
        raise ValueError("source hidden fault readback이 다르다")


def consumption_path(tag: str) -> Path:
    key = hashlib.sha256((sha(PROTOCOL, True) + tag).encode()).hexdigest()
    return PRIVATE / "consumed" / f"{key}.json"


def validate_freshness(row: Any, seeds: tuple[int, ...]) -> dict[str, Any]:
    expected_keys = {"schema", "status", "seeds", "checked_at_utc", "checked_roots",
                     "checked_file_count", "evidence", "scope"}
    expected_roots = ["<repo>/bench/**/*.telemetry.json", "<repo>/bench/private/execution_records",
                      "<repo>/evals/results", "<repo>/evals/loops", "<isaaclab>/logs"]
    if (not isinstance(row, dict) or set(row) != expected_keys
            or row.get("schema") != "preregistered_seed_freshness_v1"
            or row.get("status") != "fresh" or row.get("seeds") != list(seeds)
            or row.get("checked_roots") != expected_roots
            or type(row.get("checked_file_count")) is not int or row["checked_file_count"] < 0
            or row.get("evidence") != []
            or row.get("scope") != "현재 저장소의 실행 기록과 지정 Isaac Lab 로그에 한정한다"):
        raise ValueError("result fresh-seed receipt가 다르다")
    try:
        checked_at = datetime.fromisoformat(row["checked_at_utc"])
    except (TypeError, ValueError) as error:
        raise ValueError("result fresh-seed receipt 시간이 다르다") from error
    if checked_at.tzinfo is None or checked_at.utcoffset() != timezone.utc.utcoffset(checked_at):
        raise ValueError("result fresh-seed receipt 시간이 UTC가 아니다")
    return row


def validate_run_request(folder: Path, isaaclab: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    request = read(folder / "request.json")
    anchor = ANCHOR.verify_source_anchor(request.get("source_anchor"), ROOT, BOUND)
    expected = {"tag": folder.name, "source_commit_sha": anchor["commit"], "source_anchor": anchor,
                "protocol_sha256_lf": sha(PROTOCOL, True), "isaaclab_root": str(isaaclab.resolve())}
    if request != expected:
        raise ValueError("result request/source anchor가 다르다")
    consumed = read(consumption_path(folder.name))
    if consumed != {"tag": folder.name, "request_sha256": sha(folder / "request.json")}:
        raise ValueError("result consumption receipt가 다르다")
    return request, anchor


def _label(report: dict, reference: dict, bands: dict) -> tuple[str, dict]:
    verdict = RC.verdict(RC.compare(C._behavior(report), C._behavior(reference)), bands)
    if verdict["label"] == "healthy" and V4.walks(report):
        return "recovered", verdict
    if verdict["label"] in {"healthy", "unhealthy"}:
        return "not_recovered", verdict
    raise ValueError("고정 행동 판정이 healthy/unhealthy로 완결되지 않았다")


def clone_summary(intervention: dict, step0: dict, none: dict, fault: dict, bands: dict) -> dict[str, Any]:
    """옮겨 심기가 '가중치는 새것, 행동은 기존과 같음' 조건을 만족했는지 등록 기준으로 판정한다.

    F1 source 대비 판정의 낙상 검사는 F1 source 낙상률과의 차로 본다. 다른 세 검사와 NONE source 대비
    판정은 v3와 같다. 민감도 재집계에 쓸 v3 방식(절대값)과 양쪽 검사 결과도 함께 남긴다.
    """
    start, source = C._behavior(step0), C._behavior(fault)
    compared = RC.compare(start, source)
    difference = start["fall_frac"] - source["fall_frac"]
    against_fault = RC.verdict({**compared, "fall_frac": difference}, bands)
    against_fault_absolute = RC.verdict(compared, bands)
    against_none = RC.verdict(RC.compare(start, C._behavior(none)), bands)
    fit_gate = intervention["fit"]["holdout_r2"] >= FIXED["clone_validity"]["min_holdout_r2"]
    unlike_none = against_none["label"] == "unhealthy"
    behavior_gate = against_fault["label"] == "healthy" and unlike_none
    absolute = against_fault_absolute["label"] == "healthy" and unlike_none
    two_sided = behavior_gate and abs(difference) <= bands["fall_frac_max"]
    return {"valid": bool(fit_gate and behavior_gate), "fit_gate": bool(fit_gate),
            "behavior_gate": bool(behavior_gate), "fit": intervention["fit"],
            "fall_frac_difference": difference,
            "step0_against_fault_source": against_fault, "step0_against_none_source": against_none,
            "sensitivity": {"absolute_fall": {"valid": bool(fit_gate and absolute),
                                              "step0_against_fault_source": against_fault_absolute},
                            "two_sided_fall": {"valid": bool(fit_gate and two_sided)}},
            "step0_metrics": step0["metrics"], "fault_source_metrics": fault["metrics"]}


def evidence_inventory(folder: Path) -> dict[str, str]:
    excluded = {"result.json", "failure.json"}
    return {
        path.relative_to(folder).as_posix(): sha(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file() and path.name not in excluded
    }


def result_document(folder: Path, protocol: dict[str, Any], commit: str, anchor: dict[str, Any],
                    labels: dict[str, dict[str, str]], verdicts: dict[str, dict[str, Any]],
                    clone: dict[str, Any]) -> dict[str, Any]:
    seeds = seeds_for(folder.name)
    return {"schema": "cause_isolation_result_v4", "status": "complete", "tag": folder.name,
            "seeds": list(seeds), "labels": labels, "verdicts": verdicts, "clone": clone,
            "prediction": protocol["prediction"],
            # 무효인 옮겨 심기는 예측과 견주지 않는다(null).
            "prediction_match": {arm: {str(seed): None if labels[arm][str(seed)] == "invalid_clone"
                                       else labels[arm][str(seed)] == protocol["prediction"][arm]
                                       for seed in seeds} for arm in ARMS},
            "wording": protocol["result_wording"]["complete"],
            "source_commit_sha": commit, "source_anchor": anchor,
            "protocol_sha256_lf": sha(PROTOCOL, True), "model_calls": 0,
            "automatic_global_change": False, "limits": protocol["limits"],
            "evidence_sha256": evidence_inventory(folder)}


def validate_result_document(row: Any, expected: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(row, dict) or row != expected:
        raise ValueError("저장 result 전체가 재계산 결과와 다르다")
    return row


def verify_result(isaaclab: Path, folder: Path, protocol: dict[str, Any]) -> dict[str, Any]:
    seeds = seeds_for(folder.name)
    request, anchor = validate_run_request(folder, isaaclab)
    validate_freshness(read(folder / "freshness.json"), seeds)
    _gpu(read(folder / "gpu_before.json"), True)
    _validate_wait(folder / "gpu_wait.json")
    root = Path(request["isaaclab_root"])
    source_reports = {}
    for seed in seeds:
        seed_dir = folder / "source" / f"s{seed}"
        evidence = read(seed_dir / "source_evidence.json")
        if set(evidence) != {"NONE", FAULT}:
            raise ValueError("source evidence arm 집합이 다르다")
        source_reports[str(seed)] = {}
        for fault in ("NONE", FAULT):
            stage = seed_dir / fault.lower()
            row = validate_source_evidence(root, stage / "train", seed, fault, evidence[fault])
            checkpoint = Path(row["checkpoint"])
            validate_fixed_eval_launch(root, stage / "eval", f"source_{fault.lower()}_s{seed}", checkpoint)
            report = read(stage / "eval/report.json")
            C.validate_fixed_report(report, {"name": f"source_{fault.lower()}_s{seed}",
                                             "checkpoint_file": "model_299.pt",
                                             "checkpoint_sha256": row["checkpoint_sha256"],
                                             "action_scale": ACTION_SCALE,
                                             "protocol_sha256_lf": sha(FIXED_EVAL, True)})
            source_reports[str(seed)][fault] = report
        verdict = RC.verdict(RC.compare(C._behavior(source_reports[str(seed)][FAULT]),
                                        C._behavior(source_reports[str(seed)]["NONE"])), protocol["bands"])
        none_verdict = RC.verdict(RC.compare(C._behavior(source_reports[str(seed)]["NONE"]),
                                             C._behavior(source_reports[str(seed)]["NONE"])), protocol["bands"])
        expected_precondition = {"none_walks": True, "none_label": "healthy",
                                 "fault_label": "unhealthy", "fault_verdict": verdict,
                                 "none_verdict": none_verdict}
        if (not V4.walks(source_reports[str(seed)]["NONE"]) or none_verdict["label"] != "healthy"
                or verdict["label"] != "unhealthy" or read(seed_dir / "precondition.json") != expected_precondition):
            raise ValueError("source precondition replay가 다르다")
    selection = read(folder / "source_selection.json")
    expected_selection = {"schema": "cause_isolation_source_selection_v4",
                          "rule": protocol["source_selection_rule"],
                          "seeds": {str(seed): {
                              "source_evidence_sha256": sha(folder / "source" / f"s{seed}/source_evidence.json"),
                              "checkpoint_sha256": read(folder / "source" / f"s{seed}/source_evidence.json")[FAULT]["checkpoint_sha256"],
                          } for seed in seeds}}
    if selection != expected_selection:
        raise ValueError("source selection attestation이 다르다")
    labels, verdicts, clone = {arm: {} for arm in ARMS}, {arm: {} for arm in ARMS}, {}
    for seed in seeds:
        source_sha = read(folder / "source" / f"s{seed}/source_evidence.json")[FAULT]["checkpoint_sha256"]
        none, fault_report = source_reports[str(seed)]["NONE"], source_reports[str(seed)][FAULT]
        for arm in ARMS:
            arm_dir = folder / "continuation" / f"s{seed}" / arm
            execution = read(arm_dir / "train/execution.json")
            _gpu(read(arm_dir / "gpu_before_training.json"), True)
            _validate_wait(arm_dir / "gpu_wait_training.json")
            receipt = _verify_continuation(folder, seed, arm, execution)
            if receipt["resume_checkpoint"]["sha256"] != source_sha:
                raise ValueError("paired continuation source SHA가 다르다")
            validate_fixed_eval_launch(root, arm_dir / "eval", f"{arm}_s{seed}", Path(receipt["checkpoint"]["path"]))
            report = read(arm_dir / "eval/report.json")
            C.validate_fixed_report(report, {"name": f"{arm}_s{seed}", "checkpoint_file": "model_598.pt",
                                             "checkpoint_sha256": receipt["checkpoint"]["sha256"],
                                             "action_scale": ACTION_SCALE,
                                             "protocol_sha256_lf": sha(FIXED_EVAL, True)})
            label, verdict = _label(report, none, protocol["bands"])
            if arm == CLONE_ARM:
                step0_checkpoint = arm_dir / "train" / STEP0_FILE
                validate_fixed_eval_launch(root, arm_dir / "eval_step0", f"{arm}_step0_s{seed}", step0_checkpoint)
                step0 = read(arm_dir / "eval_step0/report.json")
                C.validate_fixed_report(step0, {"name": f"{arm}_step0_s{seed}", "checkpoint_file": STEP0_FILE,
                                                "checkpoint_sha256": sha(step0_checkpoint),
                                                "action_scale": ACTION_SCALE,
                                                "protocol_sha256_lf": sha(FIXED_EVAL, True)})
                clone[str(seed)] = {**clone_summary(read(arm_dir / "train/intervention.json"), step0, none,
                                                    fault_report, protocol["bands"]), "final_label": label}
                if not clone[str(seed)]["valid"]:
                    label = "invalid_clone"
            labels[arm][str(seed)], verdicts[arm][str(seed)] = label, verdict
    result = read(folder / "result.json")
    validate_result_document(result, result_document(folder, protocol, anchor["commit"], anchor, labels, verdicts, clone))
    after = _gpu(read(folder / "gpu_after.json"), False)
    owned = {pid for path in folder.rglob("execution.json") for pid in read(path).get("owned_process_identities", {})}
    if any(str(row.get("pid")) in owned for row in after["processes"]):
        raise ValueError("result gpu_after에 owned PID가 남았다")
    return result


def execute(isaaclab: Path, tag: str) -> dict[str, Any]:
    seeds = seeds_for(tag)
    protocol, commit = verify_protocol(isaaclab)
    folder = folder_for(tag)
    consumption = consumption_path(tag)
    if folder.exists() or consumption.exists():
        raise FileExistsError("등록 tag/protocol은 한 번만 실행한다")
    freshness = SEED_GUARD.assert_fresh_seeds(seeds, isaaclab, repo=ROOT)
    admission, wait = _admit()
    anchor = ANCHOR.make_source_anchor(commit, ROOT, BOUND)
    ANCHOR.verify_source_anchor(anchor, ROOT, BOUND)
    request = {"tag": tag, "source_commit_sha": commit, "source_anchor": anchor,
               "protocol_sha256_lf": sha(PROTOCOL, True), "isaaclab_root": str(isaaclab.resolve())}
    write_new(folder / "freshness.json", freshness)
    if wait is not None:
        write_new(folder / "gpu_wait.json", wait)
    write_new(folder / "gpu_before.json", admission)
    write_new(folder / "request.json", request)
    write_new(consumption, {"tag": tag, "request_sha256": sha(folder / "request.json")})
    try:
        source_reports, source_evidence = {}, {}
        for seed in seeds:
            source_evidence[str(seed)], source_reports[str(seed)] = {}, {}
            seed_dir = folder / "source" / f"s{seed}"
            for fault in ("NONE", FAULT):
                ANCHOR.verify_source_anchor(anchor, ROOT, BOUND)
                evidence = _source_train(isaaclab, seed_dir / fault.lower() / "train", seed, fault)
                report, _ = _fixed_eval(isaaclab, seed_dir / fault.lower() / "eval", f"source_{fault.lower()}_s{seed}", Path(evidence["checkpoint"]))
                source_evidence[str(seed)][fault] = evidence
                source_reports[str(seed)][fault] = report
            write_new(seed_dir / "source_evidence.json", source_evidence[str(seed)])
            none, fault_report = source_reports[str(seed)]["NONE"], source_reports[str(seed)][FAULT]
            source_verdict = RC.verdict(RC.compare(C._behavior(fault_report), C._behavior(none)), protocol["bands"])
            none_verdict = RC.verdict(RC.compare(C._behavior(none), C._behavior(none)), protocol["bands"])
            if not V4.walks(none) or none_verdict["label"] != "healthy" or source_verdict["label"] != "unhealthy":
                raise RuntimeError("source precondition(NONE healthy walk/F1 unhealthy)이 실패했다")
            write_new(seed_dir / "precondition.json", {"none_walks": True, "none_label": "healthy",
                                                         "fault_label": "unhealthy", "fault_verdict": source_verdict,
                                                         "none_verdict": none_verdict})
        write_new(folder / "source_selection.json", {
            "schema": "cause_isolation_source_selection_v4", "rule": protocol["source_selection_rule"],
            "seeds": {str(seed): {
                "source_evidence_sha256": sha(folder / "source" / f"s{seed}/source_evidence.json"),
                "checkpoint_sha256": source_evidence[str(seed)][FAULT]["checkpoint_sha256"],
            } for seed in seeds},
        })
        labels, verdicts, clone = {arm: {} for arm in ARMS}, {arm: {} for arm in ARMS}, {}
        for seed in seeds:
            none, fault_report = source_reports[str(seed)]["NONE"], source_reports[str(seed)][FAULT]
            for arm in ARMS:
                ANCHOR.verify_source_anchor(anchor, ROOT, BOUND)
                arm_dir = folder / "continuation" / f"s{seed}" / arm
                training = arm_dir / "train"
                _admit_into(arm_dir / "gpu_before_training.json", arm_dir / "gpu_wait_training.json")
                write_new(training / "manifest.json", manifest_for(folder, request, seed, arm))
                argv = [str(isaaclab / "_isaac_sim/python.bat"), "-B", str(ROOT / "bench/train_cause_isolation_v4.py"),
                        "--manifest", str(training / "manifest.json")]
                execution = OWNED.run_owned(training, argv, isaaclab, FIXED["train_watchdog_s"])
                write_new(training / "execution.json", execution)
                receipt = _verify_continuation(folder, seed, arm, execution)
                report, _ = _fixed_eval(isaaclab, arm_dir / "eval", f"{arm}_s{seed}", Path(receipt["checkpoint"]["path"]))
                label, verdict = _label(report, none, protocol["bands"])
                if arm == CLONE_ARM:
                    step0, _ = _fixed_eval(isaaclab, arm_dir / "eval_step0", f"{arm}_step0_s{seed}", training / STEP0_FILE)
                    clone[str(seed)] = {**clone_summary(read(training / "intervention.json"), step0, none,
                                                        fault_report, protocol["bands"]), "final_label": label}
                    if not clone[str(seed)]["valid"]:
                        label = "invalid_clone"
                labels[arm][str(seed)], verdicts[arm][str(seed)] = label, verdict
        after = _gpu(GPU.query_gpu(GPU_PROFILE), False)
        owned_pids = {pid for path in folder.rglob("execution.json")
                      for pid in read(path).get("owned_process_identities", {})}
        if any(str(row.get("pid")) in owned_pids for row in after["processes"]):
            raise RuntimeError("종료 뒤 owned GPU PID가 남았다")
        write_new(folder / "gpu_after.json", after)
        result = result_document(folder, protocol, commit, anchor, labels, verdicts, clone)
        write_new(folder / "result.json", result)
        return result
    except BaseException as error:
        write_new(folder / "failure.json", {"type": type(error).__name__, "message": str(error)})
        raise


def verify(isaaclab: Path, tag: str | None = None) -> dict[str, Any]:
    protocol, commit = verify_protocol(isaaclab)
    out = {"status": "ready", "source_commit_sha": commit, "protocol_sha256_lf": sha(PROTOCOL, True)}
    if tag:
        folder = folder_for(tag)
        result = verify_result(isaaclab, folder, protocol)
        if result.get("status") != "complete" or result.get("protocol_sha256_lf") != sha(PROTOCOL, True):
            raise ValueError("저장 result가 완결되지 않았다")
        out["result"] = result
    return out


def interpret(counts: dict[str, Any], complete_seeds: int) -> dict[str, Any]:
    """등록한 interpretation 규칙을 회복 수에 적용한다. 비는 정수 곱으로 견준다."""
    rule = FIXED["interpretation"]
    clone, reset = counts[CLONE_ARM], counts[RESET_ARM]
    used = {"complete_seeds": complete_seeds, "clone_recovered": clone["recovered"],
            "clone_valid": clone["evaluated"], "reset_recovered": reset["recovered"],
            "reset_evaluated": reset["evaluated"]}
    if complete_seeds < rule["min_complete_seeds"] or clone["evaluated"] < rule["min_valid_clones"]:
        return {"applied": False, "side": None, "statements": [], "used": used}
    clone_low = 4 * clone["recovered"] <= clone["evaluated"]
    clone_high = 4 * clone["recovered"] >= 3 * clone["evaluated"]
    reset_high = 4 * reset["recovered"] >= 3 * reset["evaluated"]
    if clone_high:
        side, statements = "weight_side", ["같은 행동에서 출발해도 가중치를 새로 바꾸면 회복했다"]
    elif clone_low and reset_high:
        side, statements = "behavior_side", ["가중치를 새로 바꿔도 같은 행동에서 출발하면 회복하지 못했다"]
    else:
        side, statements = "undetermined", []
    return {"applied": True, "side": side, "statements": statements, "used": used}


def pool(isaaclab: Path) -> dict[str, Any]:
    """완결 묶음만 합산한다. 완결되지 않은 묶음은 사유와 함께 제외로 적는다."""
    protocol, _ = verify_protocol(isaaclab)
    counts = {arm: {"recovered": 0, "evaluated": 0, "invalid": 0, "tracking_checks_passed": 0} for arm in ARMS}
    sensitivity = {name: {"recovered": 0, "evaluated": 0, "invalid": 0} for name in ("absolute_fall", "two_sided_fall")}
    batches, per_seed = {}, {}
    for key, tag in zip(BATCHES, TAGS):
        folder = folder_for(tag)
        if not folder.exists():
            batches[key] = {"status": "not_run"}
            continue
        if not (folder / "result.json").is_file():
            failure = folder / "failure.json"
            batches[key] = {"status": "excluded", "reason": read(failure) if failure.is_file() else "result와 failure가 모두 없다"}
            continue
        result = verify_result(isaaclab, folder, protocol)
        batches[key] = {"status": "complete"}
        for seed in result["seeds"]:
            per_seed[str(seed)] = {arm: result["labels"][arm][str(seed)] for arm in ARMS}
            cloned = result["clone"][str(seed)]
            for name, row in sensitivity.items():
                if not cloned["sensitivity"][name]["valid"]:
                    row["invalid"] += 1
                    continue
                row["evaluated"] += 1
                row["recovered"] += int(cloned["final_label"] == "recovered")
            for arm in ARMS:
                label = result["labels"][arm][str(seed)]
                if label == "invalid_clone":
                    counts[arm]["invalid"] += 1
                    continue
                counts[arm]["evaluated"] += 1
                counts[arm]["recovered"] += int(label == "recovered")
                checks = result["verdicts"][arm][str(seed)]["checks"]
                counts[arm]["tracking_checks_passed"] += int(all(checks[name] is True for name in TRACKING_CHECKS))
    return {"schema": "cause_isolation_pool_v4", "protocol_sha256_lf": sha(PROTOCOL, True),
            "batches": batches, "labels": per_seed, "counts": counts,
            "clone_sensitivity": sensitivity, "complete_seeds": len(per_seed),
            "interpretation": interpret(counts, len(per_seed)),
            "interpretation_rule": protocol["interpretation"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "verify", "execute", "pool"))
    parser.add_argument("--isaaclab", required=True, type=Path)
    parser.add_argument("--tag")
    args = parser.parse_args(argv)
    try:
        isaaclab = args.isaaclab.resolve()
        if args.command == "prepare": result = prepare(isaaclab)
        elif args.command == "verify": result = verify(isaaclab, args.tag)
        elif args.command == "pool": result = pool(isaaclab)
        else: result = execute(isaaclab, args.tag)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError, subprocess.CalledProcessError) as error:
        print(f"거부: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
