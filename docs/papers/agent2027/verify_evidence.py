"""저장된 논문 근거의 Git 결합과 필드 값을 확인한다. 새 실험은 실행하지 않는다."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout


def resolve_pointer(document: object, pointer: str) -> object:
    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise ValueError(f"JSON Pointer 형식 오류: {pointer}")
    current = document
    for raw_key in pointer[1:].split("/"):
        key = raw_key.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict):
            current = current[key]
        elif isinstance(current, list):
            current = current[int(key)]
        else:
            raise ValueError(f"JSON Pointer 탐색 불가: {pointer}")
    return current


def verify(repo: Path, manifest: dict) -> dict:
    if manifest["schema"] != "rl_triage_paper_evidence_v1":
        raise ValueError("지원하지 않는 논문 근거 형식")
    anchor = manifest["source_anchor"]
    git(repo, "merge-base", "--is-ancestor", anchor, "HEAD")
    loaded = {}
    checks = 0
    for artifact in manifest["artifacts"]:
        relative = PurePosixPath(artifact["path"])
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.parts[:2] != ("evals", "results")
            or relative.suffix != ".json"
        ):
            raise ValueError("공개 결과 JSON만 근거로 읽을 수 있음")
        path = repo.joinpath(*relative.parts)
        path.resolve().relative_to(repo.resolve())
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != artifact["sha256"]:
            raise ValueError(f"근거 SHA 불일치: {relative}")
        if raw != git(repo, "show", f"{anchor}:{relative.as_posix()}"):
            raise ValueError(f"원천 커밋 blob 불일치: {relative}")
        document = json.loads(raw)
        for claim in artifact["claims"]:
            actual = resolve_pointer(document, claim["pointer"])
            expected = claim["value"]
            if type(actual) is not type(expected) or actual != expected:
                raise ValueError(f"주장 값 불일치: {claim['id']}")
            checks += 1
        if artifact["id"] in loaded:
            raise ValueError("중복 artifact ID")
        loaded[artifact["id"]] = document
    return {"documents": loaded, "claims": checks}


def render_tables(documents: dict) -> str:
    lines = [
        "| Training seed | Healthy RMSE, m/s | Faulty RMSE, m/s | Patched RMSE, m/s | Faulty / patched optimizer steps per update |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    recovery = documents["rewrite_recovery"]
    for seed in ("5753", "5754"):
        row = recovery["seeds"][seed]
        metrics = row["fixed_metrics"]
        counts = row["training_counts"]
        ratios = [counts[arm]["optimizer_steps"] / counts[arm]["updates"] for arm in ("fault", "patched")]
        lines.append(
            f"| {seed} | {metrics['healthy']['lin_vel_rmse_mps']:.6f} | "
            f"{metrics['fault']['lin_vel_rmse_mps']:.6f} | {metrics['patched']['lin_vel_rmse_mps']:.6f} | "
            f"{ratios[0]:g} / {ratios[1]:g} |"
        )
    lines.extend([
        "",
        "| Selection method | Full cause confirmation | Diagnostic-stage wall sum, s | SDK launches | Model calls |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for key, label in (
        ("fixed_sequence", "Fixed sequence"),
        ("static_rule", "Explicit rule"),
        ("one_shot_llm", "Single model plan"),
        ("iterative_agent", "Iterative agent"),
    ):
        diagnosis = documents["diagnostic_comparison"]["methods"][key]
        cost = documents["diagnostic_cost"]["methods"][key]
        lines.append(
            f"| {label} | {diagnosis['outcomes']['correct_confirmation']}/{diagnosis['denominator_cases']} | "
            f"{cost['end_to_end_arm_sum_s']:.2f} | {cost['SDK_launches']} | {cost['model_calls']} |"
        )
    return "\n".join(lines)


def main() -> int:
    here = Path(__file__).resolve().parent
    repo = here.parents[2]
    try:
        manifest = json.loads((here / "evidence-manifest.json").read_text(encoding="utf-8"))
        result = verify(repo, manifest)
        tables = render_tables(result["documents"])
        manuscript = (here / "manuscript.md").read_text(encoding="utf-8")
        table_blocks = tables.split("\n\n")
        if not all(block in manuscript for block in table_blocks):
            raise ValueError("재계산한 표와 초안의 표가 일치하지 않음")
    except (KeyError, IndexError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"PASS: {len(result['documents'])} public artifacts; {result['claims']} field bindings; 2 recomputed tables")
    print("Stored-evidence verification only; no model, training, simulator, or GPU execution.")
    print(tables)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
