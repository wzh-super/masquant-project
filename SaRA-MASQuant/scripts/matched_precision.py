"""Compare quantizers within each activation bit width on the same 500 questions."""
import argparse
import hashlib
import json
import sys
from itertools import islice
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sara.common import atomic_json
from scripts.report import TASKS, boot_delta, canonical_ids, read

RESULTS = ROOT / "results"
GENERATION_KEYS = ("model_revision", "hardware", "torch", "transformers", "dtype", "attention",
                   "seed", "batch", "max_pixels", "max_new_tokens", "task_generation")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def fit_configs():
    configs = {}
    for path in (ROOT / ".cache/fits").glob("*/fit.json"):
        fit = read(path)
        configs[digest(fit)] = (fit,path.parent)
    return configs


def load_sample(folder, bits, configs, full=False, window=(24, 100), selected=None):
    settings = read(folder / "run.json")
    calibration = settings["calibration"]
    fit, fit_dir = configs[calibration["fit"]]
    if not (settings["bits"] == calibration["bits"] == fit["bits"] == bits and
            settings["ratio"] == .02 and calibration["used"] <= calibration["budget"]):
        raise ValueError(f"unexpected precision or rank budget at {folder}")
    rank_file=fit_dir/f"ranks-{settings['method']}-r{settings['ratio']}-floor32-g4.json"
    allocation=read(rank_file)
    modules=allocation["modules"]
    count=sum(item["rank"]*(item["d_in"]+item["d_out"]) for item in modules.values())
    if digest(allocation)!=calibration["hash"] or count!=calibration["used"]:
        raise ValueError(f"actual projection ranks differ from the evaluated checkpoint at {folder}")
    start, count = window
    if not full and (settings.get("sample_offset"), settings.get("sample_count")) != window:
        raise ValueError(f"unexpected holdout slice at {folder}")
    offset = start if full else 0
    scores, batches = [], []
    for task in TASKS:
        with (folder / (task + ".jsonl")).open(encoding="utf8") as stream:
            records = [json.loads(line) for line in islice(stream, offset, offset + count)]
        ids = [row["input_hash"] for row in records]
        if len(ids) != count or ids != canonical_ids(True, task)[start:start + count]:
            raise ValueError(f"holdout questions or annotations changed at {folder}/{task}")
        if selected is not None:
            records = [records[i-start] for i in selected[task]]
            ids = [row["input_hash"] for row in records]
        scores.append((ids, np.asarray([row["points"] for row in records], dtype=float)))
        batches.extend(row["effective_batch"] for row in records)
    common = {key: settings[key] for key in GENERATION_KEYS}
    common.update(calibration_ids_sha256=digest(fit["ids"]), calibration_samples=fit["n"],
                  calibration_epochs=fit["epochs"], rank_ratio=settings["ratio"],
                  cmc_parameter_limit=calibration["budget"], weight_bits=4)
    if fit["n"] != len(fit["ids"]):
        raise ValueError(f"calibration sample count changed at {folder}")
    receipt = dict(source=folder.relative_to(RESULTS).as_posix(), source_offset=offset,
                   method=settings["method"], actual_cmc_parameters=calibration["used"],
                   rank_layout_sha256=digest(modules), projections=len(modules),
                   projections_with_cmc=sum(m["rank"]>0 for m in modules.values()),
                   fit_sha256=calibration["fit"], rank_manifest_sha256=calibration["hash"],
                   per_task_pct={task: float(100 * v.mean()) for task, (_, v) in zip(TASKS, scores, strict=True)},
                   mean_pct=float(100 * np.mean([v.mean() for _, v in scores])))
    return common, scores, np.asarray(batches), receipt


def differences(before, after):
    output = []
    for (left_ids, x), (right_ids, y) in zip(before, after, strict=True):
        if left_ids != right_ids:
            raise ValueError("paired questions differ")
        output.append((left_ids, y - x))
    return output


def mean_difference(values):
    return float(100 * np.mean([scores.mean() for _, scores in values]))


def released_forward_overlap(full, holdout, offset=24):
    totals = dict(questions=0, identical_text=0, identical_score=0, identical_batch=0)
    for task in TASKS:
        with (full / (task + ".jsonl")).open(encoding="utf8") as complete, (holdout / (task + ".jsonl")).open(encoding="utf8") as independent:
            for a, b in zip(islice(complete, offset, offset+100), independent, strict=True):
                x, y = json.loads(a), json.loads(b)
                if x["input_hash"] != y["input_hash"]:
                    raise ValueError("released forward comparison changed questions")
                totals["questions"] += 1
                totals["identical_text"] += x["prediction"] == y["prediction"]
                totals["identical_score"] += x["points"] == y["points"]
                totals["identical_batch"] += x["effective_batch"] == y["effective_batch"]
    return totals


def main(require_complete):
    configs = fit_configs()
    holdout = RESULTS / "upstream-confirm100"
    full = RESULTS / "upstream-full"
    protocol = None
    results, effects = {}, {}
    for bits in (8, 6):
        public_name = "release-example-r0.02" if bits == 8 else "release-example-w4a6-r0.02"
        inputs = {"fixed": (holdout / f"E2-w4a{bits}", False),
                  "release_example": (full / public_name, True),
                  "joint": (holdout / f"E5-w4a{bits}", False),
                  "protected": (holdout / f"protected-mlp-w4a{bits}", False)}
        extra = {"upstream_reference": f"release-quantlinear-w4a{bits}",
                 "salience": f"E3-w4a{bits}", "rank_only": f"E4-w4a{bits}"}
        for label, name in extra.items():
            folder = holdout / name
            if all((folder / (task + ".score.json")).is_file() for task in TASKS):
                inputs[label] = (folder, False)
            elif require_complete:
                raise ValueError(f"the matched {name} holdout run is incomplete")
        values, sizes, summaries = {}, {}, {}
        for label, (folder, from_full) in inputs.items():
            controls, values[label], sizes[label], summaries[label] = load_sample(folder, bits, configs, from_full)
            if protocol is None:
                protocol = controls
            if protocol != controls:
                raise ValueError(f"generation, calibration samples or maximum CMC budget changed at {folder}")
            if not np.array_equal(sizes["fixed"], sizes[label]):
                raise ValueError(f"actual inference batches differ from the fixed control at {folder}")
        pairs = [(before, after) for before in ("fixed", "release_example", "upstream_reference")
                 for after in ("joint", "protected", "salience", "rank_only")
                 if before in values and after in values]
        pairs.append(("joint", "protected"))
        comparisons, effects[bits] = [], {}
        for before, after in pairs:
            delta = differences(values[before], values[after])
            effects[bits][before, after] = delta
            comparison = dict(before=before, after=after, difference_pp=mean_difference(delta),
                              matching_effective_batches=int(np.sum(sizes[before] == sizes[after])),
                              **boot_delta(values[before], values[after]))
            if after in ("salience", "rank_only"):
                # Four prespecified contrasts per baseline: two components at two precisions.
                family = boot_delta(values[before], values[after], replicates=30000, tails=(.00625, .99375))
                comparison.update(component_family_ci_low=family["ci_low"], component_family_ci_high=family["ci_high"])
            comparisons.append(comparison)
        results[f"W4A{bits}"] = dict(methods=summaries, comparisons=comparisons)
    interactions = []
    for before, after in effects[8]:
        if (before, after) not in effects[6]:
            continue
        a8, a6 = effects[8][before, after], effects[6][before, after]
        ci = boot_delta(a8, a6)
        interactions.append(dict(before=before, after=after, difference_of_differences_pp=mean_difference(differences(a8, a6)),
                                 ci_low=ci["ci_low"], ci_high=ci["ci_high"]))
    receipt = dict(protocol=protocol, tasks=TASKS, questions_per_task=100, total_questions=500,
                   bootstrap_replicates=3000, bootstrap_seed=2, bits=results,
                   component_family=dict(comparisons=4, replicates=30000, per_comparison_coverage=.9875),
                   lower_minus_higher_precision_effect=interactions)
    if "upstream_reference" in results["W4A8"]["methods"]:
        receipt["w4a8_source_forward_check"] = released_forward_overlap(
            full / "release-cmc-same-input", holdout / "release-quantlinear-w4a8")
    source_a6 = holdout / "release-cmc-same-input-w4a6"
    if "upstream_reference" in results["W4A6"]["methods"] and all(
            (source_a6/(task+".score.json")).is_file() for task in TASKS):
        receipt["w4a6_source_forward_check"] = released_forward_overlap(
            source_a6, holdout / "release-quantlinear-w4a6", offset=0)
    atomic_json(RESULTS / "matched_precision.json", receipt)
    print("Matched real-question comparisons", [(key, len(value["comparisons"])) for key, value in results.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-complete", "--require-original-forward", dest="require_complete", action="store_true")
    main(parser.parse_args().require_complete)
