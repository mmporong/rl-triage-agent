"""새 seed 확대 v2 공개 결과가 공개 지표만으로 다시 계산되는지 본다."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
NAME = "export_novel_actor_reset_expansion_v2"


@pytest.fixture(scope="module")
def exporter():
    spec = importlib.util.spec_from_file_location(NAME, ROOT / f"evals/{NAME}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[NAME] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def payloads(exporter):
    folder = exporter.OUTPUT
    return {path.relative_to(folder).as_posix(): json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(folder.rglob("*.json"))}


def rehash(exporter, payloads):
    payloads["provenance.json"]["public_artifact_sha256"] = {
        name: hashlib.sha256(exporter._body(body)).hexdigest()
        for name, body in payloads.items() if name != "provenance.json"}
    return payloads


def test_public_result_replays_from_public_metrics(exporter, payloads):
    assert exporter.verify_payloads(payloads) == {
        "status": "valid", "files": 5, "complete_seeds": [8207, 8208],
        "arm_results": {"continuation": "0/2", "actor_last_layer_reset": "1/2"}}
    summary = payloads["summary.json"]
    assert [row["status"] for row in summary["batches"].values()] == ["excluded"] * 3 + ["complete"]
    assert summary["decision"] == "keep_current_rule" and summary["pooled_prediction"]["met"] == {
        "continuation": None, "actor_last_layer_reset": False}


def test_edit_without_matching_hash_is_rejected(exporter, payloads):
    payloads["summary.json"]["decision"] = "conditional_candidate"
    with pytest.raises(ValueError, match="해시"):
        exporter.verify_payloads(payloads)


def test_label_that_public_metrics_do_not_support_is_rejected(exporter, payloads):
    row = payloads["seeds/seed_8207.json"]["arms"]["actor_last_layer_reset"]
    assert row["label"] == "not_recovered" and row["verdict"]["failed"] == ["err_yaw_ratio"]
    row["label"] = "recovered"
    with pytest.raises(ValueError, match="다시 계산한 판정"):
        exporter.verify_payloads(rehash(exporter, payloads))


def test_excluded_batch_observation_cannot_enter_the_tally(exporter, payloads):
    results = payloads["summary.json"]["arm_results"]["actor_last_layer_reset"]
    results["labels_by_seed"]["8203"] = "recovered"
    results["recovered"], results["evaluated"] = 2, 3
    with pytest.raises(ValueError, match="요약 집계"):
        exporter.verify_payloads(rehash(exporter, payloads))
