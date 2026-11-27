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

import cause_isolation_v3 as H  # noqa: E402

SEED = 8301
TAG = "cause_isolation_v3a_20261127"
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


def test_registers_four_single_seed_batches_and_six_arms():
    assert H.TAGS == {f"cause_isolation_v3{key}_20261127": 8301 + index for index, key in enumerate("abcd")}
    assert H.FIXED["batches"] == {key: {"seed": seed, "tag": f"cause_isolation_v3{key}_20261127"}
                                  for key, seed in H.BATCHES.items()}
    assert H.FIXED["execution_order"] == ["a", "b", "c", "d"]
    assert H.seeds_for(TAG) == (SEED,)
    assert len(H.ARMS) == 6 and set(H.ARMS) == set(H.FIXED["prediction"]) == set(H.FIXED["intervention_contract"]) - {"all"}
    assert set(H.COMBINATIONS) < set(H.ARMS) and H.CLONE_ARM in H.ARMS and H.RESET_ARM in H.ARMS
    assert H.reset_seed(SEED) == 120000 + SEED and H.clone_seed(SEED) == 140000 + SEED
    for unregistered in (8207, 2063, True, "8301"):
        with pytest.raises(ValueError):
            H.reset_seed(unregistered)
        with pytest.raises(ValueError):
            H.clone_seed(unregistered)
    for tag in ("novel_actor_reset_v2d_20261126", "cause_isolation_v3e_20261127", None):
        with pytest.raises(ValueError):
            H.folder_for(tag)
    assert H.folder_for(TAG).parent == H.RESULTS


def test_shares_training_and_evaluation_contract_with_the_seed_expansion():
    previous = _load(ROOT / "evals/novel_actor_reset_confirmation_v2d.py", "novel_actor_reset_v2d_for_v3_test")
    assert {key: H.FIXED[key] for key in SHARED_WITH_V2} == {key: previous.FIXED[key] for key in SHARED_WITH_V2}
    assert H.reset_seed(SEED) - SEED == previous.reset_seed(8207) - 8207
    assert H.FIXED["intervention_contract"][H.RESET_ARM].startswith("actor 마지막 Linear만 재초기화")
    assert not set(H.BATCHES.values()) & set(range(8201, 8209))
    assert H.PRIVATE != previous.PRIVATE and H.PROTOCOL != previous.PROTOCOL


def test_bound_files_exist_and_cover_the_new_code():
    for name in ("evals/cause_isolation_v3.py", "bench/train_cause_isolation_v3.py",
                 "bench/cause_isolation_interventions.py", "bench/recovery_reset_interventions.py",
                 "evals/fixed_eval.py"):
        assert name in H.CODE
    assert all((ROOT / name).is_file() for name in H.CODE)
    assert set(H.BOUND) == H.CODE | {"bench/protocols/cause_isolation_v3.json", "bench/protocols/fixed_eval_v1.json"}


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


def test_clone_is_valid_only_when_it_fits_and_still_behaves_like_the_fault_source():
    none, fault = _report(0.15, 0.12), _report(1.19, 0.51)
    fit = {"train_samples": 9, "holdout_samples": 1, "final_train_loss": 1e-4, "holdout_r2": 0.995,
           "holdout_relative_error": 0.05}
    same = H.clone_summary({"fit": fit}, _report(1.18, 0.52), none, fault, _bands())
    assert same["valid"] and same["fit_gate"] and same["behavior_gate"]
    assert same["step0_against_fault_source"]["label"] == "healthy"
    assert same["step0_against_none_source"]["label"] == "unhealthy"
    loose = H.clone_summary({"fit": {**fit, "holdout_r2": 0.98}}, _report(1.18, 0.52), none, fault, _bands())
    assert not loose["valid"] and not loose["fit_gate"] and loose["behavior_gate"]
    walking = H.clone_summary({"fit": fit}, _report(0.16, 0.12), none, fault, _bands())
    assert not walking["valid"] and walking["fit_gate"] and not walking["behavior_gate"]
    assert H._label(_report(0.16, 0.12), none, _bands())[0] == "recovered"
    assert H._label(_report(1.18, 0.52), none, _bands())[0] == "not_recovered"


def test_result_document_does_not_score_an_invalid_clone_against_the_prediction(tmp_path):
    folder = tmp_path / TAG
    folder.mkdir()
    (folder / "request.json").write_text("{}", encoding="utf-8")
    (folder / "result.json").write_text("{}", encoding="utf-8")
    protocol = json.loads(H.PROTOCOL.read_text(encoding="utf-8"))
    labels = {arm: {str(SEED): protocol["prediction"][arm]} for arm in H.ARMS}
    labels[H.CLONE_ARM][str(SEED)] = "invalid_clone"
    labels["actor_last_layer_sum"][str(SEED)] = "recovered"
    document = H.result_document(folder, protocol, "c" * 40, {"commit": "c" * 40}, labels,
                                 {arm: {str(SEED): {}} for arm in H.ARMS}, {str(SEED): {"valid": False}})
    match = {arm: document["prediction_match"][arm][str(SEED)] for arm in H.ARMS}
    assert match[H.CLONE_ARM] is None and match["actor_last_layer_sum"] is False
    assert all(match[arm] is True for arm in H.ARMS if arm not in (H.CLONE_ARM, "actor_last_layer_sum"))
    assert document["seeds"] == [SEED] and document["status"] == "complete"
    assert set(document["evidence_sha256"]) == {"request.json"}
    H.validate_result_document(json.loads(json.dumps(document)), document)
    with pytest.raises(ValueError):
        H.validate_result_document({**document, "labels": {}}, document)


def test_pool_counts_only_complete_batches_and_reports_the_secondary_tracking_count(tmp_path, monkeypatch):
    protocol = json.loads(H.PROTOCOL.read_text(encoding="utf-8"))
    monkeypatch.setattr(H, "RESULTS", tmp_path)
    monkeypatch.setattr(H, "verify_protocol", lambda isaaclab: (protocol, "c" * 40))
    passed = {"survival_ratio": True, "fall_frac": True, "err_xy_ratio": True, "err_yaw_ratio": True}
    yaw_only = {**passed, "err_yaw_ratio": False}
    failed = {**passed, "err_xy_ratio": False}
    labels = {H.CLONE_ARM: "invalid_clone", "actor_last_layer_half": "recovered",
              "actor_last_layer_sum": "not_recovered", "actor_last_layer_zero": "recovered",
              H.RESET_ARM: "not_recovered", "continuation": "not_recovered"}
    checks = {H.CLONE_ARM: failed, "actor_last_layer_half": passed, "actor_last_layer_sum": failed,
              "actor_last_layer_zero": passed, H.RESET_ARM: yaw_only, "continuation": failed}

    def verified(isaaclab, folder, registered):
        assert folder.name == TAG and registered is protocol
        return {"seeds": [SEED], "labels": {arm: {str(SEED): labels[arm]} for arm in H.ARMS},
                "verdicts": {arm: {str(SEED): {"checks": checks[arm]}} for arm in H.ARMS}}

    monkeypatch.setattr(H, "verify_result", verified)
    (tmp_path / TAG).mkdir()
    (tmp_path / TAG / "result.json").write_text("{}", encoding="utf-8")
    excluded = tmp_path / "cause_isolation_v3b_20261127"
    excluded.mkdir()
    (excluded / "failure.json").write_text(json.dumps({"type": "RuntimeError", "message": "중단"}), encoding="utf-8")

    pooled = H.pool(tmp_path)

    assert pooled["batches"] == {"a": {"status": "complete"},
                                 "b": {"status": "excluded", "reason": {"type": "RuntimeError", "message": "중단"}},
                                 "c": {"status": "not_run"}, "d": {"status": "not_run"}}
    assert pooled["complete_seeds"] == 1 and pooled["labels"] == {str(SEED): labels}
    assert pooled["counts"][H.CLONE_ARM] == {"recovered": 0, "evaluated": 0, "invalid": 1, "tracking_checks_passed": 0}
    assert pooled["counts"][H.RESET_ARM] == {"recovered": 0, "evaluated": 1, "invalid": 0, "tracking_checks_passed": 1}
    assert pooled["counts"]["actor_last_layer_zero"] == {"recovered": 1, "evaluated": 1, "invalid": 0,
                                                         "tracking_checks_passed": 1}
    assert pooled["counts"]["continuation"] == {"recovered": 0, "evaluated": 1, "invalid": 0, "tracking_checks_passed": 0}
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
    import train_cause_isolation_v3 as child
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


def test_combination_arms_use_the_reset_arm_seed_and_registered_coefficients(torch, tmp_path, monkeypatch):
    _, reset_source, reset_row, _ = _applied(torch, H.RESET_ARM, tmp_path, monkeypatch)
    for arm, (keep, fresh) in H.COMBINATIONS.items():
        _, source, row, manifest = _applied(torch, arm, tmp_path, monkeypatch)
        assert source == reset_source
        assert (row["keep"], row["fresh"], row["reset_seed"]) == (keep, fresh, H.reset_seed(SEED))
        assert row["fresh_state"] == reset_row["policy_state_after"]
        for field, value in (("keep", 0.25), ("fresh", 0.25), ("reset_seed", H.clone_seed(SEED)),
                             ("target_modules", ["actor.2"]), ("fresh_state", None),
                             ("optimizer_moments_present_after", True)):
            with pytest.raises(ValueError):
                H.validate_intervention({**row, field: value}, manifest, source)
        with pytest.raises(ValueError):
            H.validate_intervention({**row, "norms": {**row["norms"], "after": float("nan")}}, manifest, source)


def test_clone_arm_binds_its_step0_checkpoint_and_rejects_drift(torch, tmp_path, monkeypatch):
    import train_cause_isolation_v3 as child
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
    with pytest.raises(ValueError):
        child.apply_arm(_runner(torch), "actor_last_layer_quarter", SEED, tmp_path, torch)
