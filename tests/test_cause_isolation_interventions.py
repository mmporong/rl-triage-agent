from __future__ import annotations

import copy
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "bench", ROOT / "evals"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

torch = pytest.importorskip("torch")

import cause_isolation_interventions as X  # noqa: E402
import recovery_reset_interventions as I  # noqa: E402

CLONE_CONFIG = {"rollout_steps": 40, "fit_steps": 800, "batch_size": 256, "learning_rate": 3e-3,
                "lr_drop_steps": [500, 700], "lr_drop_factor": 0.3, "holdout_fraction": 0.1}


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
    def __init__(self, num_envs: int = 64):
        self.observation = torch.randn(num_envs, 5)
        self.steps = 0

    def get_observations(self):
        return self.observation, {}

    def step(self, actions):
        self.steps += 1
        drift = torch.cat([actions, actions[:, :2]], dim=1)
        self.observation = 0.8 * self.observation + 0.1 * drift + 0.3 * torch.randn_like(self.observation)
        return self.observation, torch.zeros(len(actions)), torch.zeros(len(actions)), {}


def _fixture(seed: int = 41):
    torch.manual_seed(seed)
    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    observation = torch.randn(11, 5)
    loss = policy.actor(observation).square().mean() + policy.critic(observation).square().mean() + policy.std.sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert len(optimizer.state) == len(list(policy.parameters()))
    return policy, optimizer


def _tensors(module):
    return {name: value.detach().clone() for name, value in module.state_dict().items()}


def _fresh_last_layer(reset_seed: int):
    policy, optimizer = _fixture()
    I.apply_intervention(policy, optimizer, "actor_last_layer_reset", reset_seed, torch)
    return _tensors(policy)


LAST = ("actor.4.weight", "actor.4.bias")


def test_combination_zero_one_equals_registered_reset():
    policy, optimizer = _fixture()
    row = X.combine_last_layer(policy, optimizer, 0.0, 1.0, 130001, torch)
    fresh = _fresh_last_layer(130001)
    after = _tensors(policy)
    assert all(torch.equal(after[name], fresh[name]) for name in after)
    assert row["policy_state_after"] == row["fresh_state"]
    assert row["intervention"] == X.COMBINATION and row["target_modules"] == ["actor.4"]


@pytest.mark.parametrize("keep,fresh", [(0.0, 0.0), (1.0, 1.0), (0.5, 0.5), (0.75, 0.25)])
def test_combination_mixes_only_the_last_layer_and_clears_only_its_adam_state(keep, fresh):
    policy, optimizer = _fixture()
    before = _tensors(policy)
    identities = {name: id(parameter) for name, parameter in policy.named_parameters()}
    targets = set(policy.actor[4].parameters())
    other_states = {parameter: copy.deepcopy(state) for parameter, state in optimizer.state.items()
                    if parameter not in targets}
    rng_before = torch.random.get_rng_state().clone()

    row = X.combine_last_layer(policy, optimizer, keep, fresh, 130001, torch)
    after, drawn = _tensors(policy), _fresh_last_layer(130001)

    assert {name for name in before if not torch.equal(before[name], after[name])} == set(LAST)
    for name in LAST:
        assert torch.equal(after[name], torch.zeros_like(before[name]) + before[name] * keep + drawn[name] * fresh)
    if (keep, fresh) == (0.0, 0.0):
        assert all(not after[name].any() and not torch.signbit(after[name]).any() for name in LAST)
    assert {name: id(parameter) for name, parameter in policy.named_parameters()} == identities
    assert all(parameter not in optimizer.state for parameter in targets)
    for parameter, state in other_states.items():
        assert all(torch.equal(optimizer.state[parameter][key], value) for key, value in state.items())
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert row["keep"] == keep and row["fresh"] == fresh
    assert row["policy_state_after"] != row["policy_state_before"]
    assert row["policy_state_after"] != row["fresh_state"]
    assert row["optimizer_state_after"] == row["optimizer_state_expected_after"]
    assert row["norms"]["relative_displacement"] > 0


@pytest.mark.parametrize("keep,fresh", [(1.0, 0.0), (1.5, 0.0), (-0.1, 1.0), (True, 0.5), (0.5, float("nan"))])
def test_combination_rejects_continuation_and_unregistered_coefficients(keep, fresh):
    policy, optimizer = _fixture()
    before = _tensors(policy)
    with pytest.raises(ValueError):
        X.combine_last_layer(policy, optimizer, keep, fresh, 130001, torch)
    assert all(torch.equal(before[name], value) for name, value in _tensors(policy).items())


def _clone(seed: int = 41):
    policy, optimizer = _fixture(seed)
    env = Env()
    return policy, optimizer, env, X.clone_actor(policy, optimizer, env, 140001, dict(CLONE_CONFIG), torch)


def test_clone_replaces_every_actor_layer_and_keeps_critic_std_and_other_adam_state():
    policy, optimizer = _fixture()
    teacher = copy.deepcopy(policy)
    before = _tensors(policy)
    identities = {name: id(parameter) for name, parameter in policy.named_parameters()}
    actor_parameters = set(policy.actor.parameters())
    other_states = {parameter: copy.deepcopy(state) for parameter, state in optimizer.state.items()
                    if parameter not in actor_parameters}
    env = Env()

    row = X.clone_actor(policy, optimizer, env, 140001, dict(CLONE_CONFIG), torch)
    after = _tensors(policy)

    changed = {name for name in before if not torch.equal(before[name], after[name])}
    assert changed == {name for name in before if name.startswith("actor.")}
    assert {name: id(parameter) for name, parameter in policy.named_parameters()} == identities
    assert all(parameter not in optimizer.state and parameter.grad is None for parameter in actor_parameters)
    for parameter, state in other_states.items():
        assert all(torch.equal(optimizer.state[parameter][key], value) for key, value in state.items())
    assert env.steps == CLONE_CONFIG["rollout_steps"]
    assert row["intervention"] == X.CLONE
    assert row["target_modules"] == ["actor.0", "actor.2", "actor.4"] and row["target_parameter_count"] == 6
    assert row["rollout"] == {"steps": 40, "num_envs": 64, "samples": 2560, "observation_dim": 5, "action_dim": 3}
    assert row["fit"]["train_samples"] + row["fit"]["holdout_samples"] == 2560
    assert row["optimizer_state_after"] == row["optimizer_state_expected_after"]
    assert row["fit"]["holdout_r2"] > 0.9
    probe = torch.randn(256, 5) * 0.5
    with torch.no_grad():
        gap = (policy.act_inference(probe) - teacher.act_inference(probe)).norm(dim=1).mean()
        scale = teacher.act_inference(probe).norm(dim=1).mean()
    assert float(gap / scale) < 0.5


def test_clone_is_deterministic_for_the_same_seeds():
    first, _, _, first_row = _clone()
    second, _, _, second_row = _clone()
    assert all(torch.equal(value, _tensors(second)[name]) for name, value in _tensors(first).items())
    assert first_row["policy_state_after"] == second_row["policy_state_after"]
    assert first_row["fit"] == second_row["fit"]


def test_clone_fails_closed_on_bad_config_inference_mode_and_extra_actor_parameters():
    policy, optimizer = _fixture()
    for bad in ({**CLONE_CONFIG, "extra": 1}, {**CLONE_CONFIG, "fit_steps": 0},
                {**CLONE_CONFIG, "lr_drop_steps": [700, 500]}, {**CLONE_CONFIG, "holdout_fraction": 1.0},
                {**CLONE_CONFIG, "batch_size": 100000}):
        with pytest.raises(ValueError):
            X.clone_actor(policy, optimizer, Env(), 140001, bad, torch)
    with torch.inference_mode():
        with pytest.raises(RuntimeError, match="inference mode"):
            X.clone_actor(policy, optimizer, Env(), 140001, dict(CLONE_CONFIG), torch)
    policy.actor.add_module("norm", torch.nn.LayerNorm(3))
    with pytest.raises(ValueError, match="outside its Linear"):
        X.clone_actor(policy, optimizer, Env(), 140001, dict(CLONE_CONFIG), torch)
