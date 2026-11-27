"""F1 checkpoint에서 원인 분리 v3의 여섯 조건 가운데 하나를 실행하는 child."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "bench", ROOT / "evals"):
    sys.path.insert(0, str(directory))

import cause_isolation_interventions as X  # noqa: E402
import recovery_reset_interventions as I  # noqa: E402
import train_with_correction as T  # noqa: E402
import train_with_recovery_mode as R  # noqa: E402
import cause_isolation_v3 as H  # noqa: E402


def _save_step0(runner, output_dir: Path, readback: dict, torch_module) -> dict:
    """옮겨 심은 직후의 정책을 고정 평가가 읽을 수 있는 checkpoint로 남긴다."""
    iteration = runner.current_learning_iteration
    if iteration != H.FINAL_SOURCE:
        raise ValueError("옮겨 심기 시점의 iteration이 등록값과 다르다")
    path = Path(output_dir) / H.STEP0_FILE
    if path.exists():
        raise FileExistsError("옮겨 심기 시작 시점 checkpoint가 이미 있다")
    torch_module.save({"model_state_dict": runner.alg.policy.state_dict(),
                       "optimizer_state_dict": runner.alg.optimizer.state_dict(),
                       "iter": iteration, "infos": None}, str(path))
    stored = T._checkpoint_state(path, iteration, torch_module)
    if (stored["policy_state_sha256"] != readback["policy_state_after"]
            or stored["optimizer_state_sha256"] != readback["optimizer_state_after"]):
        raise RuntimeError("저장한 시작 시점 checkpoint가 개입 직후 상태와 다르다")
    return {"file": H.STEP0_FILE, "sha256": H.sha(path), "policy_state_sha256": stored["policy_state_sha256"]}


def apply_arm(runner, arm: str, seed: int, output_dir: Path, torch_module) -> dict:
    """등록 arm의 개입을 불러온 정책에 적용하고 readback 행을 만든다."""
    if arm not in H.ARMS:
        raise ValueError("등록되지 않은 원인 분리 arm")
    policy, optimizer = runner.alg.policy, runner.alg.optimizer
    before_policy = T.state_digest(policy.state_dict())["sha256"]
    before_optimizer = T.state_digest(optimizer.state_dict())["sha256"]
    critic_before = T.state_digest(policy.critic.state_dict())["sha256"]
    std_before = T.state_digest(policy.std)["sha256"]
    actor_linears = [(f"actor.{name}".rstrip("."), module) for name, module in
                     policy.actor.named_modules() if isinstance(module, torch_module.nn.Linear)]
    actor_before = {name: T.state_digest(module.state_dict())["sha256"] for name, module in actor_linears}
    if arm == "continuation":
        groups = T.state_digest(optimizer.state_dict()["param_groups"])["sha256"]
        base = {
            "intervention": "none", "reset_seed": None, "target_modules": [], "target_parameter_count": 0,
            "optimizer_param_indices": [], "optimizer_moment_indices_present_before": [],
            "optimizer_moments_present_after": None, "parameter_identity_preserved": True,
            "policy_state_before": before_policy, "policy_state_after": before_policy,
            "optimizer_state_before": before_optimizer, "optimizer_state_expected_after": before_optimizer,
            "optimizer_state_after": before_optimizer,
            "optimizer_param_groups_before": groups, "optimizer_param_groups_after": groups,
        }
    elif arm == H.RESET_ARM:
        base = I.apply_intervention(policy, optimizer, arm, H.reset_seed(seed), torch_module)
    elif arm in H.COMBINATIONS:
        keep, fresh = H.COMBINATIONS[arm]
        base = X.combine_last_layer(policy, optimizer, keep, fresh, H.reset_seed(seed), torch_module)
    else:
        if getattr(runner, "empirical_normalization", None) is not False:
            raise ValueError("옮겨 심기는 관측 정규화를 쓰지 않는 설정에서만 등록했다")
        base = X.clone_actor(policy, optimizer, runner.env, H.clone_seed(seed), dict(H.CLONE), torch_module)
        base["step0_checkpoint"] = _save_step0(runner, output_dir, base, torch_module)
    return {**base, "schema": "cause_isolation_intervention_v3", "arm": arm,
            "critic_state_before": critic_before,
            "critic_state_after": T.state_digest(policy.critic.state_dict())["sha256"],
            "std_state_before": std_before,
            "std_state_after": T.state_digest(policy.std)["sha256"],
            "actor_linear_states_before": actor_before,
            "actor_linear_states_after": {name: T.state_digest(module.state_dict())["sha256"]
                                           for name, module in actor_linears}}


def execute(manifest_path: Path):
    manifest = H.read(manifest_path)
    arm = manifest.get("arm")
    if arm not in H.ARMS:
        raise ValueError("등록되지 않은 원인 분리 arm")
    original_install = R._install_runner_hooks

    def install(bound_manifest, helper, runtime, **kwargs):
        originals = original_install(bound_manifest, helper, runtime, **kwargs)
        runner_class = originals[3]
        verified_load = runner_class.load

        def measured_load(self, *args, **load_kwargs):
            result = verified_load(self, *args, **load_kwargs)
            if runtime.get("cause_isolation_intervention_applied"):
                raise RuntimeError("개입이 두 번 적용됐다")
            import torch
            output_dir = Path(bound_manifest["output_dir"])
            row = apply_arm(self, arm, bound_manifest["seed"], output_dir, torch)
            helper.validate_intervention(row, bound_manifest, runtime["source_checkpoint_state"])
            helper.write_new(output_dir / "intervention.json", row)
            runtime["cause_isolation_intervention_applied"] = True
            return result

        runner_class.load = measured_load
        return originals

    R._install_runner_hooks = install
    try:
        receipt = R.execute(manifest_path, H)
    finally:
        R._install_runner_hooks = original_install
    if not H.read(Path(manifest["output_dir"]) / "intervention.json"):
        raise RuntimeError("개입 readback이 없다")
    return receipt


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args(argv)
    execute(args.manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
