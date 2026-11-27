"""원인 분리 실험 v3에서 체크포인트를 불러온 직후 적용하는 개입.

- 출력층 조합: actor 마지막 Linear를 keep * 기존 값 + fresh * 새 초기값으로 바꾼다. 새 초기값은
  actor_last_layer_reset과 같은 재설정 seed에서 나온다.
- 옮겨 심기: actor 전 층을 새로 초기화한 뒤, 불러온 정책이 굴린 관측에서 그 정책의 평균 행동을 내도록 회귀한다.

두 개입 모두 Parameter 객체와 optimizer param_groups를 보존하고 대상 파라미터의 Adam 상태만 지운다.
recovery_reset_interventions.py는 공개 결과가 SHA로 묶고 있어 고치지 않고 불러 쓴다.
"""
from __future__ import annotations

import json
import math
from typing import Any

import recovery_reset_interventions as I
import train_with_correction as T

COMBINATION = "actor_last_layer_combination"
CLONE = "fresh_actor_clone"
CLONE_CONFIG_KEYS = {"rollout_steps", "fit_steps", "batch_size", "learning_rate",
                     "lr_drop_steps", "lr_drop_factor", "holdout_fraction"}
_CHUNK = 65536


def _coefficient(value: Any, name: str) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or not 0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return float(value)


def _tensor_rows(digest: dict) -> dict[str, tuple]:
    return {row["path"]: (row["dtype"], tuple(row["shape"]), row["content_sha256"]) for row in digest["tensors"]}


def _target_paths(modules: list[tuple[str, Any]]) -> set[str]:
    """state_digest가 policy.state_dict()의 대상 tensor에 붙이는 경로."""
    names = [f"{name}.{parameter}" for name, module in modules
             for parameter, _ in module.named_parameters(recurse=False)]
    return {"$[" + json.dumps(name, sort_keys=True, separators=(",", ":")) + "]" for name in names}


def _norm(tensors: list[Any]) -> float:
    return math.sqrt(sum(float(tensor.detach().double().pow(2).sum()) for tensor in tensors))


def combine_last_layer(policy: Any, optimizer: Any, keep: float, fresh: float, reset_seed: int,
                       torch_module) -> dict[str, Any]:
    """actor 마지막 Linear를 keep * 기존 + fresh * 새 초기값으로 바꾸고 그 Adam 상태를 지운다.

    keep=0, fresh=1은 actor_last_layer_reset과 같은 값을 만든다. keep=1, fresh=0은 개입이 아니므로 거부한다.
    """
    keep, fresh = _coefficient(keep, "keep"), _coefficient(fresh, "fresh")
    if (keep, fresh) == (1.0, 0.0):
        raise ValueError("keep=1, fresh=0 is the continuation arm, not an intervention")
    modules, parameters = I._selection(policy, optimizer, "actor_last_layer_reset", torch_module)
    previous = [parameter.detach().clone() for parameter in parameters]
    rows_before = _tensor_rows(T.state_digest(policy.state_dict()))
    base = I.apply_intervention(policy, optimizer, "actor_last_layer_reset", reset_seed, torch_module)
    drawn = [parameter.detach().clone() for parameter in parameters]
    with torch_module.no_grad():
        for parameter, old_value, new_value in zip(parameters, previous, drawn):
            value = torch_module.zeros_like(old_value)
            if keep:
                value = value + old_value * keep
            if fresh:
                value = value + new_value * fresh
            parameter.copy_(value)

    if I._optimizer_indices(optimizer, parameters) != base["optimizer_param_indices"]:
        raise RuntimeError("combination changed optimizer parameter identity or order")
    optimizer_after = T.state_digest(optimizer.state_dict())
    if optimizer_after["sha256"] != base["optimizer_state_after"]:
        raise RuntimeError("combination changed optimizer state after the registered reset")
    policy_after = T.state_digest(policy.state_dict())
    rows_after = _tensor_rows(policy_after)
    if set(rows_after) != set(rows_before):
        raise RuntimeError("combination changed the policy state layout")
    changed = {path for path in rows_after if rows_after[path] != rows_before[path]}
    if not changed or not changed <= _target_paths(modules):
        raise RuntimeError("combination changed a tensor outside the actor last layer")
    previous_norm = _norm(previous)
    if not previous_norm > 0:
        raise ValueError("actor last layer has zero norm before the combination")
    displacement = _norm([parameter.detach() - old_value for parameter, old_value in zip(parameters, previous)])
    return {
        **base,
        "schema": "cause_isolation_last_layer_combination_v1",
        "intervention": COMBINATION,
        "keep": keep, "fresh": fresh,
        "fresh_state": base["policy_state_after"],
        "policy_state_after": policy_after["sha256"],
        "optimizer_state_after": optimizer_after["sha256"],
        "norms": {"before": previous_norm, "fresh": _norm(drawn), "after": _norm(list(parameters)),
                  "relative_displacement": displacement / previous_norm},
    }


def validate_clone_config(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict) or set(config) != CLONE_CONFIG_KEYS:
        raise ValueError("clone config keys differ from the registered set")
    for key in ("rollout_steps", "fit_steps", "batch_size"):
        if isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"clone config {key} must be a positive integer")
    for key in ("learning_rate", "lr_drop_factor", "holdout_fraction"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"clone config {key} must be in (0, 1)")
    drops = config["lr_drop_steps"]
    if (not isinstance(drops, list) or any(isinstance(step, bool) or not isinstance(step, int) for step in drops)
            or drops != sorted(set(drops)) or any(not 0 < step <= config["fit_steps"] for step in drops)):
        raise ValueError("clone config lr_drop_steps must be increasing steps inside the fit")
    return config


def clone_actor(policy: Any, optimizer: Any, env: Any, reset_seed: int, config: dict[str, Any],
                torch_module) -> dict[str, Any]:
    """actor 전 층을 새로 초기화하고, 불러온 정책의 평균 행동을 따라 하도록 회귀한다.

    관측은 불러온 정책이 학습 때와 같은 확률적 행동으로 환경을 굴려 모은다. critic, 행동 표준편차,
    actor 밖의 Adam 상태는 바꾸지 않는다. 회귀에는 별도 optimizer를 쓰고 학습용 optimizer에서는
    actor 파라미터의 Adam 상태만 지운다.
    """
    config = validate_clone_config(config)
    if isinstance(reset_seed, bool) or not isinstance(reset_seed, int) or reset_seed < 0:
        raise ValueError("reset_seed must be a non-negative integer")
    if torch_module.is_inference_mode_enabled():
        raise RuntimeError("actor clone cannot run inside inference mode")
    actor = getattr(policy, "actor", None)
    if actor is None:
        raise ValueError("policy has no actor module")
    linears = I._linear_modules(actor, torch_module)
    if not linears:
        raise ValueError("actor has no Linear module")
    modules = [(f"actor.{name}".rstrip("."), module) for name, module in linears]
    parameters = [parameter for _, module in modules for parameter in module.parameters(recurse=False)]
    actor_parameters = list(actor.parameters())
    if len(actor_parameters) != len(parameters) or any(a is not b for a, b in zip(actor_parameters, parameters)):
        raise ValueError("actor has parameters outside its Linear modules")
    parameter_ids = [id(parameter) for parameter in parameters]
    index_by_parameter = I._parameter_index_map(optimizer, parameters)
    indices = sorted(index_by_parameter.values())
    policy_before = T.state_digest(policy.state_dict())
    rows_before = _tensor_rows(policy_before)
    optimizer_dict = optimizer.state_dict()
    optimizer_before = T.state_digest(optimizer_dict)
    group_before = T.state_digest(optimizer_dict["param_groups"])
    expected_optimizer = T.state_digest(I._state_without(optimizer_dict, set(indices)))
    moments_before = sorted(index_by_parameter[id(parameter)] for parameter in parameters
                            if parameter in optimizer.state and bool(optimizer.state[parameter]))

    collected = []
    with torch_module.no_grad():
        observation, _ = env.get_observations()
        for _ in range(config["rollout_steps"]):
            collected.append(observation.detach().clone())
            observation, _, _, _ = env.step(policy.act(observation))
        inputs = torch_module.cat(collected, dim=0)
        del collected
        targets = torch_module.cat([policy.act_inference(chunk) for chunk in inputs.split(_CHUNK)],
                                   dim=0).detach().clone()
    count = int(inputs.shape[0])
    holdout_count = int(count * config["holdout_fraction"])
    if inputs.dim() != 2 or targets.dim() != 2 or holdout_count < 1 or count - holdout_count < config["batch_size"]:
        raise ValueError("clone rollout produced too few samples for the registered fit")

    with torch_module.random.fork_rng(devices=I._rng_devices(parameters), enabled=True):
        torch_module.manual_seed(reset_seed)
        for _, module in modules:
            module.reset_parameters()
        generator = torch_module.Generator(device=inputs.device)
        generator.manual_seed(reset_seed)
        permutation = torch_module.randperm(count, generator=generator, device=inputs.device)
        held, train = permutation[:holdout_count], permutation[holdout_count:]
        fit_optimizer = torch_module.optim.Adam(parameters, lr=config["learning_rate"])
        drops = set(config["lr_drop_steps"])
        with torch_module.enable_grad():
            for step in range(1, config["fit_steps"] + 1):
                index = train[torch_module.randint(0, int(train.shape[0]), (config["batch_size"],),
                                                   generator=generator, device=inputs.device)]
                loss = torch_module.nn.functional.mse_loss(actor(inputs[index]), targets[index])
                fit_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                fit_optimizer.step()
                if step in drops:
                    for group in fit_optimizer.param_groups:
                        group["lr"] *= config["lr_drop_factor"]
        final_loss = float(loss.detach())
    for parameter in parameters:
        parameter.grad = None
        optimizer.state.pop(parameter, None)

    with torch_module.no_grad():
        reference = targets[held]
        prediction = torch_module.cat([actor(chunk) for chunk in inputs[held].split(_CHUNK)], dim=0)
        residual = float((prediction - reference).double().pow(2).sum())
        total = float((reference - reference.mean(dim=0, keepdim=True)).double().pow(2).sum())
        reference_norm = float(reference.double().norm(dim=1).mean())
        error_norm = float((prediction - reference).double().norm(dim=1).mean())
    if not total > 0 or not reference_norm > 0 or not math.isfinite(final_loss):
        raise ValueError("clone targets are degenerate or the fit diverged")

    if [id(parameter) for parameter in parameters] != parameter_ids:
        raise RuntimeError("clone replaced an actor parameter object")
    if I._optimizer_indices(optimizer, parameters) != indices:
        raise RuntimeError("clone changed optimizer parameter identity or order")
    policy_after = T.state_digest(policy.state_dict())
    rows_after = _tensor_rows(policy_after)
    optimizer_after_dict = optimizer.state_dict()
    optimizer_after = T.state_digest(optimizer_after_dict)
    group_after = T.state_digest(optimizer_after_dict["param_groups"])
    if group_after["sha256"] != group_before["sha256"]:
        raise RuntimeError("clone changed optimizer param_groups")
    if optimizer_after["sha256"] != expected_optimizer["sha256"]:
        raise RuntimeError("clone changed optimizer state outside the actor moments")
    if set(rows_after) != set(rows_before):
        raise RuntimeError("clone changed the policy state layout")
    changed = {path for path in rows_after if rows_after[path] != rows_before[path]}
    if changed != _target_paths(modules):
        raise RuntimeError("clone must change every actor Linear tensor and nothing else")
    return {
        "schema": "cause_isolation_actor_clone_v1",
        "intervention": CLONE,
        "reset_seed": reset_seed,
        "config": config,
        "target_modules": [name for name, _ in modules],
        "target_parameter_count": len(parameters),
        "optimizer_param_indices": indices,
        "optimizer_moment_indices_present_before": moments_before,
        "optimizer_moments_present_after": False,
        "parameter_identity_preserved": True,
        "rollout": {"steps": config["rollout_steps"], "num_envs": count // config["rollout_steps"],
                    "samples": count, "observation_dim": int(inputs.shape[1]), "action_dim": int(targets.shape[1])},
        "fit": {"train_samples": count - holdout_count, "holdout_samples": holdout_count,
                "final_train_loss": final_loss, "holdout_r2": 1.0 - residual / total,
                "holdout_relative_error": error_norm / reference_norm},
        "policy_state_before": policy_before["sha256"],
        "policy_state_after": policy_after["sha256"],
        "optimizer_state_before": optimizer_before["sha256"],
        "optimizer_state_expected_after": expected_optimizer["sha256"],
        "optimizer_state_after": optimizer_after["sha256"],
        "optimizer_param_groups_before": group_before["sha256"],
        "optimizer_param_groups_after": group_after["sha256"],
    }
