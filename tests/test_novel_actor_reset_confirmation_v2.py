from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
BATCHES = {"a": (8201, 8202), "b": (8203, 8204), "c": (8205, 8206), "d": (8207, 8208)}
DERIVED_KEYS = {"measurement_kind", "design_disclosure", "seeds", "source_selection_rule",
                "gpu_admission_profile", "gpu_admission_extra_display_process_names"}


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def original():
    return load(ROOT / "evals/novel_actor_reset_confirmation.py", "novel_actor_reset_confirmation_v1_ref")


@pytest.mark.parametrize("key", sorted(BATCHES))
def test_batch_changes_only_registered_fields(original, key):
    runner = load(ROOT / f"evals/novel_actor_reset_confirmation_v2{key}.py", f"novel_actor_reset_v2{key}_test")
    assert runner.SEEDS == BATCHES[key]
    assert runner.TAG == f"novel_actor_reset_v2{key}_20261126"
    assert runner.PROTOCOL.name == f"novel_actor_reset_confirmation_v2{key}.json"
    assert runner.PRIVATE != original.PRIVATE
    assert runner.ARMS == original.ARMS
    assert {k: v for k, v in runner.FIXED.items() if k not in DERIVED_KEYS} == {
        k: v for k, v in original.FIXED.items() if k not in DERIVED_KEYS}
    assert f"evals/novel_actor_reset_confirmation_v2{key}.py" in runner.CODE
    assert f"bench/train_novel_actor_reset_v2{key}.py" in runner.CODE
    assert "evals/novel_actor_reset_confirmation.py" not in runner.CODE
    assert runner.reset_seed(BATCHES[key][0]) == 120000 + BATCHES[key][0]
    with pytest.raises(ValueError):
        runner.reset_seed(2063)
    with pytest.raises(ValueError):
        runner.folder_for("novel_actor_reset_20261016")


@pytest.mark.parametrize("key", sorted(BATCHES))
def test_batch_protocol_keeps_bands_and_contract(key):
    base = json.loads((ROOT / "bench/protocols/novel_actor_reset_confirmation_v1.json").read_text(encoding="utf-8"))
    batch = json.loads((ROOT / f"bench/protocols/novel_actor_reset_confirmation_v2{key}.json").read_text(encoding="utf-8"))
    assert batch["seeds"] == list(BATCHES[key])
    for name in ("bands", "correction_source_contract", "fixed_eval_sha256_lf", "prediction", "decision_rule",
                 "num_envs", "max_iterations", "num_steps_per_env", "task", "fault", "correction", "arms"):
        assert batch[name] == base[name]


def test_expansion_registers_all_batches_without_seed_overlap():
    plan = json.loads((ROOT / "bench/protocols/novel_actor_reset_expansion_v2.json").read_text(encoding="utf-8"))
    seeds = [seed for key in plan["execution_order"] for seed in plan["batches"][key]["seeds"]]
    assert seeds == [seed for key in sorted(BATCHES) for seed in BATCHES[key]]
    assert len(set(seeds)) == 8
    assert plan["semantic_retries"] == 0 and plan["model_calls"] == 0
