"""Check the five full splits at rank 0.02 before running the formal M3 matrix."""
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sara.common import atomic_json
from scripts.report import TASKS, read, read_run
from scripts.run_suite import variants


def scored(scope, name):
    result = read_run(ROOT / "results" / scope / name, scope)
    if result is None:
        raise ValueError(f"Missing a complete five-task result for {scope}/{name}")
    return result[1]


def compare(baseline, reference):
    differences = {}
    for task, (ids, a), (other_ids, b) in zip(TASKS, baseline, reference, strict=True):
        if ids != other_ids:
            raise ValueError(f"The G1 runs have different inputs for {task}")
        differences[task] = float(100 * (b - a).mean())
    return dict(difference_pp=differences, pass_all_tasks=max(abs(x) for x in differences.values()) < .1)


def suite(*args):
    subprocess.run([sys.executable, "-u", "scripts/run_suite.py", "--scope", "full", "--backend", "upstream", *args],
                   cwd=ROOT, check=True)


def main():
    path = ROOT / "results/milestones.json"
    checks = read(ROOT / "results/numerical_checks.json")
    report = dict(target=64.7, tolerance_pp=1.5, rank_ratio=.02, seed=2,
                  g0={}, g1_pilot={}, g2_budget_and_text_skip=bool(checks["strict_budget_heterogeneous_costs_all_sweeps"]
                  and checks["text_only_and_rank0_skip_lowrank"]))
    # The release-example settings are the primary reference. The second release
    # comparison uses the paper's modality loss on the prespecified text-image inputs.
    pairs = [("release-example-r0.02", "release-example-reference-r0.02"),
             ("release-cmc-same-input", "G1-w4a8-release-cmc")]
    for name in [pair[0] for pair in pairs] + ["E2-w4a8"]:
        scores = scored("upstream-full", name)
        mean = float(np.mean([a.mean() for _, a in scores]) * 100)
        report["g0"][name] = dict(mean=mean, delta_pp=mean-64.7, within_tolerance=abs(mean-64.7) <= 1.5)
    eligible = []
    for name, reference in pairs:
        g1 = compare(scored("upstream-pilot24", name), scored("upstream-pilot24", reference))
        report["g1_pilot"][name] = g1
        if report["g0"][name]["within_tolerance"] and g1["pass_all_tasks"]:
            eligible.append((name, reference))
    report["formal_full_runs"] = [v[0] for v in variants() if v[0].startswith(tuple(f"E{i}" for i in range(9)))]
    report["g1_full"] = {}
    if report["g2_budget_and_text_skip"]:
        for name, reference in eligible:
            if name == "release-example-r0.02":
                suite("--runs", reference)
            else:
                suite("--unweighted-cmc", "release", "--runs", "G1-w4a8")
            g1 = compare(scored("upstream-full", name), scored("upstream-full", reference))
            report["g1_full"][name] = g1
            if g1["pass_all_tasks"]:
                report["formal_anchor"] = name
                break
    if "formal_anchor" not in report:
        report["status"] = "full_m3_withheld_by_gate"
        atomic_json(path, report)
        print(report["status"], report["g0"], flush=True)
        return
    report["status"] = "full_m3_running"
    report["full_rank_floor_extension"] = ["protected-mlp-w4a8", "protected-mlp-w4a6"]
    atomic_json(path, report)
    suite("--runs", *report["formal_full_runs"], *report["full_rank_floor_extension"])
    report["status"] = "full_m3_complete"
    atomic_json(path, report)


if __name__ == "__main__":
    main()
