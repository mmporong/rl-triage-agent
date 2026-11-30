from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "src", ROOT / "bench", ROOT / "evals"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import cause_isolation_v4 as H  # noqa: E402

SEED = 8401
TAG = "cause_isolation_v4a_20261201"
SHARED_WITH_V2 = ("task", "fault", "correction", "num_envs", "max_iterations", "num_steps_per_env",
                  "source_final_iteration", "continuation_final_iteration", "action_scale", "preconditions",
                  "semantic_retries", "model_calls", "gpu_admission_profile",
                  "gpu_admission_extra_display_process_names", "train_watchdog_s", "eval_watchdog_s",
                  "isaaclab_commit", "rsl_rl_version")
SMALL_CLONE = {"rollout_steps": 40, "fit_steps": 800, "batch_size": 256, "learning_rate": 3e-3,
               "lr_drop_steps": [500, 700], "lr_drop_factor": 0.3, "holdout_fraction": 0.1}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_registers_eight_single_seed_batches_and_three_arms():
    assert H.TAGS == {f"cause_isolation_v4{key}_20261201": 8401 + index for index, key in enumerate("abcdefgh")}
    assert H.FIXED["batches"] == {key: {"seed": seed, "tag": f"cause_isolation_v4{key}_20261201"}
                                  for key, seed in H.BATCHES.items()}
    assert H.FIXED["execution_order"] == list("abcdefgh")
    assert H.seeds_for(TAG) == (SEED,)
    assert H.ARMS == (H.CLONE_ARM, H.RESET_ARM, "continuation")
    assert set(H.ARMS) == set(H.FIXED["prediction"]) == set(H.FIXED["intervention_contract"]) - {"all"}
    assert H.FIXED["arms"] == list(H.ARMS)
    assert H.reset_seed(SEED) == 120000 + SEED and H.clone_seed(SEED) == 140000 + SEED
    for unregistered in (8301, 8207, 2063, True, "8401"):
        with pytest.raises(ValueError):
            H.reset_seed(unregistered)
        with pytest.raises(ValueError):
            H.clone_seed(unregistered)
    for tag in ("cause_isolation_v3a_20261127", "cause_isolation_v4i_20261201", "cause_isolation_v4a_20261127", None):
        with pytest.raises(ValueError):
            H.folder_for(tag)
    assert H.folder_for(TAG).parent == H.RESULTS


def test_shares_training_evaluation_and_intervention_contract_with_v3():
    previous = _load(ROOT / "evals/cause_isolation_v3.py", "cause_isolation_v3_for_v4_test")
    admission = ("gpu_admission_profile", "gpu_admission_extra_display_process_names")
    shared = tuple(key for key in SHARED_WITH_V2 if key not in admission) + (
        "clone", "clone_disclosure", "gpu_admission_wait", "source_selection_rule", "result_wording",
        "measurement_kind")
    assert {key: H.FIXED[key] for key in shared} == {key: previous.FIXED[key] for key in shared}
    # 입장 규칙은 허용 화면 앱 셋만 늘렸다. 메모리 여유와 엔진 조건은 v3와 같다.
    ours, theirs = H.GPU.GPU_ADMISSION_PROFILES[H.GPU_PROFILE], H.GPU.GPU_ADMISSION_PROFILES[previous.GPU_PROFILE]
    assert H.GPU_PROFILE == "kroc_desktop_shared_v2" != previous.GPU_PROFILE
    assert set(ours["allowed_display_process_names"]) - set(theirs["allowed_display_process_names"]) == {
        "snippingtool.exe", "copilotapp.exe", "copilotapphost.exe"}
    assert set(theirs["allowed_display_process_names"]) < set(ours["allowed_display_process_names"])
    assert {key: value for key, value in ours.items() if key not in ("policy", "allowed_display_process_names")} == {
        key: value for key, value in theirs.items() if key not in ("policy", "allowed_display_process_names")}
    assert H.FIXED["registration_amendments"][0]["before_any_execution"] is True
    assert H.CLONE == previous.CLONE and H.STEP0_FILE == previous.STEP0_FILE
    assert H.TRACKING_CHECKS == previous.TRACKING_CHECKS
    assert H.reset_seed(SEED) - SEED == previous.reset_seed(8301) - 8301
    assert H.clone_seed(SEED) - SEED == previous.clone_seed(8301) - 8301
    assert H.FIXED["clone_validity"]["min_holdout_r2"] == previous.FIXED["clone_validity"]["min_holdout_r2"]
    for name in ("behavior_side", "weight_side"):
        ours, theirs = H.FIXED["interpretation"][name], previous.FIXED["interpretation"][name]
        assert ours.split("'")[1] == theirs.split("'")[1]
    used = set(range(8201, 8209)) | set(previous.BATCHES.values())
    assert not set(H.BATCHES.values()) & used
    assert H.PRIVATE != previous.PRIVATE and H.PROTOCOL != previous.PROTOCOL
    assert not set(H.TAGS) & set(previous.TAGS)
    assert H.CODE - {"evals/cause_isolation_v4.py", "bench/train_cause_isolation_v4.py"} == (
        previous.CODE - {"evals/cause_isolation_v3.py", "bench/train_cause_isolation_v3.py"})


def test_bound_files_exist_and_cover_the_new_code():
    for name in ("evals/cause_isolation_v4.py", "bench/train_cause_isolation_v4.py",
                 "bench/cause_isolation_interventions.py", "bench/recovery_reset_interventions.py",
                 "evals/fixed_eval.py"):
        assert name in H.CODE
    assert all((ROOT / name).is_file() for name in H.CODE)
    assert set(H.BOUND) == H.CODE | {"bench/protocols/cause_isolation_v4.json", "bench/protocols/fixed_eval_v1.json"}


def test_registered_protocol_file_matches_the_fixed_contract():
    protocol = json.loads(H.PROTOCOL.read_text(encoding="utf-8"))
    assert set(protocol) == set(H.FIXED) | H.DYNAMIC
    assert {key: protocol[key] for key in H.FIXED} == H.FIXED
    previous = json.loads((ROOT / "bench/protocols/novel_actor_reset_confirmation_v2d.json").read_text(encoding="utf-8"))
    for name in ("bands", "correction_source_contract", "fixed_eval_sha256_lf"):
        assert protocol[name] == previous[name]
    assert protocol["source_files"] == {name: H.sha(ROOT / name, True) for name in sorted(H.CODE)}


def _idle():
    return {"admission_policy": H.GPU_PROFILE, "busy": False, "busy_reasons": [], "processes": []}


def _busy(*reasons):
    return {"admission_policy": H.GPU_PROFILE, "busy": True, "busy_reasons": list(reasons), "processes": []}


def _clock(monkeypatch):
    now = {"t": 0.0, "sleeps": []}
    monkeypatch.setattr(H.time, "monotonic", lambda: now["t"])

    def sleep(seconds):
        now["sleeps"].append(seconds)
        now["t"] += seconds

    monkeypatch.setattr(H.time, "sleep", sleep)
    return now


def test_admission_passes_immediately_without_a_wait_record(monkeypatch, tmp_path):
    clock = _clock(monkeypatch)
    monkeypatch.setattr(H.GPU, "query_gpu", lambda profile: _idle())
    admission = H._admit_into(tmp_path / "gpu_before.json", tmp_path / "gpu_wait.json")
    assert admission["busy"] is False and not clock["sleeps"]
    assert (tmp_path / "gpu_before.json").is_file() and not (tmp_path / "gpu_wait.json").exists()
    H._validate_wait(tmp_path / "gpu_wait.json")


def test_admission_waits_while_busy_or_unreadable_and_records_the_wait(monkeypatch, tmp_path):
    clock = _clock(monkeypatch)
    answers = [_busy("unapproved_gpu_process:4321", "memory_headroom_insufficient"),
               H.GPU.PreflightError("GPU process inventory malformed"),
               _busy("unapproved_gpu_process:99"), _idle()]

    def query(profile):
        assert profile == H.GPU_PROFILE
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(H.GPU, "query_gpu", query)
    admission = H._admit_into(tmp_path / "gpu_before.json", tmp_path / "gpu_wait.json")
    assert admission["busy"] is False and clock["sleeps"] == [30, 30, 30]
    wait = json.loads((tmp_path / "gpu_wait.json").read_text(encoding="utf-8"))
    assert wait == {"schema": "cause_isolation_gpu_wait_v1", "polls": 3, "waited_s": 90.0,
                    "busy_reasons_seen": ["inventory_unavailable:PreflightError", "memory_headroom_insufficient",
                                          "unapproved_gpu_process:<pid>"]}
    H._validate_wait(tmp_path / "gpu_wait.json")
    assert json.loads((tmp_path / "gpu_before.json").read_text(encoding="utf-8"))["busy"] is False


def test_admission_stops_at_the_registered_limit(monkeypatch):
    clock = _clock(monkeypatch)
    monkeypatch.setattr(H.GPU, "query_gpu", lambda profile: _busy("unapproved_gpu_process:7"))
    with pytest.raises(RuntimeError, match="한도"):
        H._admit()
    assert sum(clock["sleeps"]) == H.FIXED["gpu_admission_wait"]["limit_s"] == 14400


@pytest.mark.parametrize("row", [
    {"schema": "cause_isolation_gpu_wait_v1", "polls": 0, "waited_s": 0.0, "busy_reasons_seen": []},
    {"schema": "cause_isolation_gpu_wait_v1", "polls": 2, "waited_s": 20000.0, "busy_reasons_seen": []},
    {"schema": "other", "polls": 2, "waited_s": 60.0, "busy_reasons_seen": []},
    {"schema": "cause_isolation_gpu_wait_v1", "polls": 2, "waited_s": 60.0},
])
def test_wait_record_with_an_unregistered_shape_is_rejected(tmp_path, row):
    (tmp_path / "gpu_wait.json").write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError):
        H._validate_wait(tmp_path / "gpu_wait.json")


def _report(lin: float, yaw: float, fall: float = 0.0, survival: float = 20.0) -> dict:
    return {"metrics": {"fall_rate": fall, "mean_survival_s": survival, "lin_vel_rmse_mps": lin,
                        "yaw_rate_rmse_radps": yaw},
            "horizon_steps": 1000, "step_dt": 0.02,
            "standstill": {"lin_vel_rmse_mps": 1.1767, "yaw_rate_rmse_radps": 0.8321}}


def _bands() -> dict:
    return json.loads((ROOT / "bench/protocols/novel_actor_reset_confirmation_v2d.json").read_text(encoding="utf-8"))["bands"]


FIT = {"train_samples": 9, "holdout_samples": 1, "final_train_loss": 1e-4, "holdout_r2": 0.995,
       "holdout_relative_error": 0.05}


def test_clone_is_valid_only_when_it_fits_and_still_behaves_like_the_fault_source():
    none, fault = _report(0.15, 0.12), _report(1.19, 0.51)
    same = H.clone_summary({"fit": FIT}, _report(1.18, 0.52), none, fault, _bands())
    assert same["valid"] and same["fit_gate"] and same["behavior_gate"]
    assert same["step0_against_fault_source"]["label"] == "healthy"
    assert same["step0_against_none_source"]["label"] == "unhealthy"
    assert same["fall_frac_difference"] == 0.0
    assert same["sensitivity"]["absolute_fall"]["valid"] and same["sensitivity"]["two_sided_fall"]["valid"]
    loose = H.clone_summary({"fit": {**FIT, "holdout_r2": 0.98}}, _report(1.18, 0.52), none, fault, _bands())
    assert not loose["valid"] and not loose["fit_gate"] and loose["behavior_gate"]
    assert not loose["sensitivity"]["absolute_fall"]["valid"] and not loose["sensitivity"]["two_sided_fall"]["valid"]
    walking = H.clone_summary({"fit": FIT}, _report(0.16, 0.12), none, fault, _bands())
    assert not walking["valid"] and walking["fit_gate"] and not walking["behavior_gate"]
    assert H._label(_report(0.16, 0.12), none, _bands())[0] == "recovered"
    assert H._label(_report(1.18, 0.52), none, _bands())[0] == "not_recovered"


def test_clone_fall_check_is_relative_to_the_fault_source():
    bands, none = _bands(), _report(0.15, 0.12)
    assert bands["fall_frac_max"] == 0.05
    falling = _report(1.19, 0.51, fall=0.21, survival=16.4)
    # 결함 정책 자신이 대역보다 많이 넘어지는 seed: v3의 절대값 검사로는 똑같이 행동해도 무효였다.
    same = H.clone_summary({"fit": FIT}, falling, none, falling, bands)
    assert same["valid"] and same["step0_against_fault_source"]["label"] == "healthy"
    assert not same["sensitivity"]["absolute_fall"]["valid"]
    assert same["sensitivity"]["absolute_fall"]["step0_against_fault_source"]["failed"] == ["fall_frac"]
    assert same["sensitivity"]["two_sided_fall"]["valid"]
    # 결함 정책보다 대역 넘게 더 넘어지면 무효다.
    worse = H.clone_summary({"fit": FIT}, _report(1.19, 0.51, fall=0.27, survival=16.4), none, falling, bands)
    assert not worse["valid"] and worse["step0_against_fault_source"]["failed"] == ["fall_frac"]
    assert worse["fall_frac_difference"] == pytest.approx(0.06)
    edge = H.clone_summary({"fit": FIT}, _report(1.19, 0.51, fall=0.25, survival=16.4), none, falling, bands)
    assert edge["valid"] and edge["fall_frac_difference"] == pytest.approx(0.04)
    # 결함 정책보다 대역 넘게 덜 넘어지면 등록 기준으로는 유효, 양쪽 검사로는 무효다.
    better = H.clone_summary({"fit": FIT}, _report(1.19, 0.51, fall=0.15, survival=17.5), none, falling, bands)
    assert better["valid"] and not better["sensitivity"]["two_sided_fall"]["valid"]
    assert not better["sensitivity"]["absolute_fall"]["valid"]
    # 다른 세 검사는 바뀌지 않았다: 생존 시간이 결함 정책의 0.9배에 못 미치면 무효다.
    short = H.clone_summary({"fit": FIT}, _report(1.19, 0.51, fall=0.21, survival=14.0), none, falling, bands)
    assert not short["valid"] and short["step0_against_fault_source"]["failed"] == ["survival_ratio"]


def test_disclosed_reapplication_to_the_v3_seeds_matches_the_public_results():
    """design_disclosure가 적은 '새 기준이면 v3 네 seed가 모두 유효하고 모두 not_recovered'를 공개 결과로 다시 센다."""
    folder = ROOT / "evals/results/cause_isolation_v3_20261127"
    bands = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["bands"]
    assert bands == _bands()
    differences, valid, labels = {}, {}, {}
    for seed in (8301, 8302, 8303, 8304):
        row = json.loads((folder / "seeds" / f"seed_{seed}.json").read_text(encoding="utf-8"))
        arm = row["arms"]["fresh_actor_clone"]
        shape = {"horizon_steps": 1000, "step_dt": 0.02}
        step0 = {"metrics": arm["clone_validity"]["step0_metrics"], **shape}
        fault = {"metrics": row["source_precondition"]["F1"]["metrics"], **shape}
        none = {"metrics": row["source_precondition"]["NONE"]["metrics"], **shape}
        summary = H.clone_summary({"fit": arm["clone_validity"]["fit"]}, step0, none, fault, bands)
        assert summary["sensitivity"]["absolute_fall"]["valid"] == arm["clone_validity"]["valid"]
        differences[seed] = round(summary["fall_frac_difference"] * 1040)
        valid[seed] = summary["valid"]
        labels[seed] = "recovered" if not arm["verdict"]["failed"] else "not_recovered"
        assert round(step0["metrics"]["fall_rate"] * 1040) == {8301: 76, 8302: 0, 8303: 154, 8304: 0}[seed]
        assert round(fault["metrics"]["fall_rate"] * 1040) == {8301: 26, 8302: 0, 8303: 219, 8304: 0}[seed]
    assert differences == {8301: 50, 8302: 0, 8303: -65, 8304: 0}
    assert all(valid.values()) and set(labels.values()) == {"not_recovered"}
    for text in ("76/1040, 154/1040", "26/1040과 219/1040", "+50/1040, 0, -65/1040, 0"):
        assert text in H.FIXED["design_disclosure"]


def _counts(clone: tuple[int, int], reset: tuple[int, int]) -> dict:
    return {H.CLONE_ARM: {"recovered": clone[0], "evaluated": clone[1]},
            H.RESET_ARM: {"recovered": reset[0], "evaluated": reset[1]},
            "continuation": {"recovered": 0, "evaluated": reset[1]}}


@pytest.mark.parametrize("clone, reset, complete, side", [
    ((0, 8), (6, 8), 8, "behavior_side"), ((2, 8), (8, 8), 8, "behavior_side"), ((1, 4), (5, 6), 6, "behavior_side"),
    ((0, 8), (5, 8), 8, "undetermined"), ((3, 8), (8, 8), 8, "undetermined"), ((2, 7), (7, 7), 7, "undetermined"),
    ((5, 8), (8, 8), 8, "undetermined"), ((2, 5), (6, 6), 6, "undetermined"),
    ((6, 8), (0, 8), 8, "weight_side"), ((8, 8), (8, 8), 8, "weight_side"), ((3, 4), (2, 8), 8, "weight_side"),
])
def test_interpret_applies_the_registered_quarter_thresholds(clone, reset, complete, side):
    result = H.interpret(_counts(clone, reset), complete)
    assert result["applied"] is True and result["side"] == side
    expected = {"behavior_side": ["가중치를 새로 바꿔도 같은 행동에서 출발하면 회복하지 못했다"],
                "weight_side": ["같은 행동에서 출발해도 가중치를 새로 바꾸면 회복했다"], "undetermined": []}[side]
    assert result["statements"] == expected
    assert all(text in H.FIXED["interpretation"][side] for text in expected)
    assert result["used"] == {"complete_seeds": complete, "clone_recovered": clone[0], "clone_valid": clone[1],
                              "reset_recovered": reset[0], "reset_evaluated": reset[1]}


@pytest.mark.parametrize("clone, reset, complete", [((0, 3), (8, 8), 8), ((0, 5), (5, 5), 5), ((4, 4), (5, 5), 5),
                                                    ((0, 0), (8, 8), 8)])
def test_interpret_writes_no_statement_below_the_registered_minimum(clone, reset, complete):
    assert (H.MIN_COMPLETE_SEEDS, H.MIN_VALID_CLONES) == (6, 4)
    assert H.FIXED["interpretation"]["min_complete_seeds"] == 6 and H.FIXED["interpretation"]["min_valid_clones"] == 4
    result = H.interpret(_counts(clone, reset), complete)
    assert result["applied"] is False and result["side"] is None and result["statements"] == []


def test_result_document_does_not_score_an_invalid_clone_against_the_prediction(tmp_path):
    folder = tmp_path / TAG
    folder.mkdir()
    (folder / "request.json").write_text("{}", encoding="utf-8")
    (folder / "result.json").write_text("{}", encoding="utf-8")
    protocol = json.loads(H.PROTOCOL.read_text(encoding="utf-8"))
    labels = {arm: {str(SEED): protocol["prediction"][arm]} for arm in H.ARMS}
    labels[H.CLONE_ARM][str(SEED)] = "invalid_clone"
    labels[H.RESET_ARM][str(SEED)] = "not_recovered"
    document = H.result_document(folder, protocol, "c" * 40, {"commit": "c" * 40}, labels,
                                 {arm: {str(SEED): {}} for arm in H.ARMS}, {str(SEED): {"valid": False}})
    match = {arm: document["prediction_match"][arm][str(SEED)] for arm in H.ARMS}
    assert match == {H.CLONE_ARM: None, H.RESET_ARM: False, "continuation": True}
    assert document["seeds"] == [SEED] and document["status"] == "complete"
    assert document["schema"] == "cause_isolation_result_v4"
    assert set(document["evidence_sha256"]) == {"request.json"}
    H.validate_result_document(json.loads(json.dumps(document)), document)
    with pytest.raises(ValueError):
        H.validate_result_document({**document, "labels": {}}, document)


def test_pool_counts_only_complete_batches_and_applies_the_registered_rules(tmp_path, monkeypatch):
    protocol = json.loads(H.PROTOCOL.read_text(encoding="utf-8"))
    monkeypatch.setattr(H, "RESULTS", tmp_path)
    monkeypatch.setattr(H, "verify_protocol", lambda isaaclab: (protocol, "c" * 40))
    passed = {"survival_ratio": True, "fall_frac": True, "err_xy_ratio": True, "err_yaw_ratio": True}
    yaw_only = {**passed, "err_yaw_ratio": False}
    failed = {**passed, "err_xy_ratio": False}

    def clone_row(valid, absolute, two_sided, final="not_recovered"):
        return {"valid": valid, "final_label": final,
                "sensitivity": {"absolute_fall": {"valid": absolute}, "two_sided_fall": {"valid": two_sided}}}

    # seed -> (옮겨 심기 판정, 옮겨 심기 요약, 재설정 판정, 재설정 검사, 이어 학습 판정)
    rows = {8401: ("not_recovered", clone_row(True, True, True), "recovered", passed, "not_recovered"),
            8402: ("not_recovered", clone_row(True, False, True), "recovered", passed, "not_recovered"),
            8403: ("not_recovered", clone_row(True, False, False), "not_recovered", yaw_only, "not_recovered"),
            8404: ("invalid_clone", clone_row(False, False, False, "recovered"), "recovered", passed, "recovered"),
            8405: ("recovered", clone_row(True, True, True, "recovered"), "recovered", passed, "not_recovered"),
            8406: ("not_recovered", clone_row(True, True, True), "recovered", passed, "not_recovered"),
            8407: ("not_recovered", clone_row(True, True, True), "recovered", passed, "not_recovered")}
    by_tag = {tag: seed for tag, seed in H.TAGS.items() if seed in rows}

    def verified(isaaclab, folder, registered):
        assert registered is protocol
        seed = by_tag[folder.name]
        clone_label, clone, reset_label, reset_checks, continuation_label = rows[seed]
        labels = {H.CLONE_ARM: clone_label, H.RESET_ARM: reset_label, "continuation": continuation_label}
        checks = {H.CLONE_ARM: passed if clone_label == "recovered" else failed, H.RESET_ARM: reset_checks,
                  "continuation": passed if continuation_label == "recovered" else failed}
        return {"seeds": [seed], "labels": {arm: {str(seed): labels[arm]} for arm in H.ARMS},
                "verdicts": {arm: {str(seed): {"checks": checks[arm]}} for arm in H.ARMS},
                "clone": {str(seed): clone}}

    monkeypatch.setattr(H, "verify_result", verified)
    for tag in by_tag:
        (tmp_path / tag).mkdir()
        (tmp_path / tag / "result.json").write_text("{}", encoding="utf-8")
    excluded = tmp_path / "cause_isolation_v4h_20261201"
    excluded.mkdir()
    (excluded / "failure.json").write_text(json.dumps({"type": "RuntimeError", "message": "중단"}), encoding="utf-8")

    pooled = H.pool(tmp_path)

    assert pooled["schema"] == "cause_isolation_pool_v4"
    assert pooled["batches"] == {**{key: {"status": "complete"} for key in "abcdefg"},
                                 "h": {"status": "excluded", "reason": {"type": "RuntimeError", "message": "중단"}}}
    assert pooled["complete_seeds"] == 7 and set(pooled["labels"]) == {str(seed) for seed in rows}
    assert pooled["counts"][H.CLONE_ARM] == {"recovered": 1, "evaluated": 6, "invalid": 1, "tracking_checks_passed": 1}
    assert pooled["counts"][H.RESET_ARM] == {"recovered": 6, "evaluated": 7, "invalid": 0, "tracking_checks_passed": 7}
    assert pooled["counts"]["continuation"] == {"recovered": 1, "evaluated": 7, "invalid": 0, "tracking_checks_passed": 1}
    assert pooled["clone_sensitivity"] == {"absolute_fall": {"recovered": 1, "evaluated": 4, "invalid": 3},
                                           "two_sided_fall": {"recovered": 1, "evaluated": 5, "invalid": 2}}
    assert pooled["interpretation"] == {
        "applied": True, "side": "behavior_side",
        "statements": ["가중치를 새로 바꿔도 같은 행동에서 출발하면 회복하지 못했다"],
        "used": {"complete_seeds": 7, "clone_recovered": 1, "clone_valid": 6, "reset_recovered": 6, "reset_evaluated": 7}}
    assert pooled["interpretation_rule"] == protocol["interpretation"]
    assert "err_yaw_ratio" not in H.TRACKING_CHECKS and len(H.TRACKING_CHECKS) == 3


# 아래는 torch가 있는 실행 환경에서만 돈다(Isaac Sim python).


@pytest.fixture()
def torch():
    return pytest.importorskip("torch")


def _runner(torch, seed: int = 41, num_envs: int = 64):
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = torch.nn.Sequential(torch.nn.Linear(5, 16), torch.nn.ELU(), torch.nn.Linear(16, 16),
                                             torch.nn.ELU(), torch.nn.Linear(16, 3))
            self.critic = torch.nn.Sequential(torch.nn.Linear(5, 7), torch.nn.Tanh(), torch.nn.Linear(7, 1))
            self.std = torch.nn.Parameter(torch.full((3,), 0.3))

        def act(self, observations):
            mean = self.actor(observations)
            return mean + self.std * torch.randn_like(mean)

        def act_inference(self, observations):
            return self.actor(observations)

    class Env:
        def __init__(self):
            self.observation = torch.randn(num_envs, 5)

        def get_observations(self):
            return self.observation, {}

        def step(self, actions):
            drift = torch.cat([actions, actions[:, :2]], dim=1)
            self.observation = 0.8 * self.observation + 0.1 * drift + 0.3 * torch.randn_like(self.observation)
            return self.observation, torch.zeros(len(actions)), torch.zeros(len(actions)), {}

    torch.manual_seed(seed)
    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    observation = torch.randn(11, 5)
    loss = policy.actor(observation).square().mean() + policy.critic(observation).square().mean() + policy.std.sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return SimpleNamespace(alg=SimpleNamespace(policy=policy, optimizer=optimizer), env=Env(),
                           current_learning_iteration=H.FINAL_SOURCE, empirical_normalization=False)


def _applied(torch, arm: str, tmp_path: Path, monkeypatch):
    import train_cause_isolation_v4 as child
    import train_with_correction as T

    monkeypatch.setattr(H, "CLONE", dict(SMALL_CLONE))
    monkeypatch.setattr(H, "NUM_ENVS", 64)
    runner = _runner(torch)
    source = {"policy_state_sha256": T.state_digest(runner.alg.policy.state_dict())["sha256"],
              "optimizer_state_sha256": T.state_digest(runner.alg.optimizer.state_dict())["sha256"]}
    row = child.apply_arm(runner, arm, SEED, tmp_path, torch)
    stored = json.loads(json.dumps(row, allow_nan=False))
    return runner, source, stored, {"arm": arm, "seed": SEED}


@pytest.mark.parametrize("arm", H.ARMS)
def test_every_arm_produces_a_readback_that_satisfies_its_own_contract(torch, arm, tmp_path, monkeypatch):
    runner, source, row, manifest = _applied(torch, arm, tmp_path, monkeypatch)
    H.validate_intervention(row, manifest, source)
    assert row["critic_state_before"] == row["critic_state_after"]
    assert row["std_state_before"] == row["std_state_after"]
    changed = [name for name in row["actor_linear_states_before"]
               if row["actor_linear_states_before"][name] != row["actor_linear_states_after"][name]]
    expected = {"continuation": [], H.CLONE_ARM: ["actor.0", "actor.2", "actor.4"]}.get(arm, ["actor.4"])
    assert changed == expected
    assert (tmp_path / H.STEP0_FILE).is_file() == (arm == H.CLONE_ARM)
    for other in H.ARMS:
        if other != arm:
            with pytest.raises(ValueError):
                H.validate_intervention(row, {"arm": other, "seed": SEED}, source)
    with pytest.raises(ValueError):
        H.validate_intervention(row, manifest, {**source, "policy_state_sha256": "0" * 64})
    with pytest.raises(ValueError):
        H.validate_intervention({**row, "critic_state_after": "0" * 64}, manifest, source)
    with pytest.raises(ValueError):
        H.validate_intervention({**row, "schema": "novel_actor_reset_intervention_v1"}, manifest, source)


def test_clone_arm_binds_its_step0_checkpoint_and_rejects_drift(torch, tmp_path, monkeypatch):
    import train_cause_isolation_v4 as child
    import train_with_correction as T

    runner, source, row, manifest = _applied(torch, H.CLONE_ARM, tmp_path, monkeypatch)
    stored = T._checkpoint_state(tmp_path / H.STEP0_FILE, H.FINAL_SOURCE, torch)
    assert stored["policy_state_sha256"] == row["policy_state_after"]
    assert row["step0_checkpoint"] == {"file": H.STEP0_FILE, "sha256": H.sha(tmp_path / H.STEP0_FILE),
                                       "policy_state_sha256": row["policy_state_after"]}
    assert T.state_digest(runner.alg.policy.state_dict())["sha256"] == row["policy_state_after"]
    assert row["reset_seed"] == H.clone_seed(SEED) and row["config"] == SMALL_CLONE
    mutations = [("config", {**SMALL_CLONE, "fit_steps": 10}), ("reset_seed", H.reset_seed(SEED)),
                 ("rollout", {**row["rollout"], "num_envs": 32}),
                 ("rollout", {**row["rollout"], "samples": row["rollout"]["samples"] - 1}),
                 ("fit", {key: value for key, value in row["fit"].items() if key != "holdout_r2"}),
                 ("fit", {**row["fit"], "holdout_r2": float("inf")}),
                 ("step0_checkpoint", {**row["step0_checkpoint"], "policy_state_sha256": "0" * 64}),
                 ("step0_checkpoint", {**row["step0_checkpoint"], "file": "model_299.pt"}),
                 ("target_modules", ["actor.4"])]
    for field, value in mutations:
        with pytest.raises(ValueError):
            H.validate_intervention({**copy.deepcopy(row), field: value}, manifest, source)
    with pytest.raises(FileExistsError):
        child.apply_arm(_runner(torch), H.CLONE_ARM, SEED, tmp_path, torch)
    normalized = _runner(torch)
    normalized.empirical_normalization = True
    with pytest.raises(ValueError, match="정규화"):
        child.apply_arm(normalized, H.CLONE_ARM, SEED, tmp_path / "other", torch)
    late = _runner(torch)
    late.current_learning_iteration = 300
    (tmp_path / "late").mkdir()
    with pytest.raises(ValueError, match="iteration"):
        child.apply_arm(late, H.CLONE_ARM, SEED, tmp_path / "late", torch)
    for unregistered in ("actor_last_layer_quarter", "actor_last_layer_zero", "actor_last_layer_sum"):
        with pytest.raises(ValueError):
            child.apply_arm(_runner(torch), unregistered, SEED, tmp_path, torch)
