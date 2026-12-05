"""Freeze and evaluate an image-disjoint confirmation of salience-only MASQuant."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sara.common import atomic_json
from scripts.matched_precision import differences, digest, fit_configs, load_sample, mean_difference, released_forward_overlap
from scripts.report import TASKS, boot_delta, read
from scripts.validation_batches import align_batches

RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "salience_validation_protocol.json"
OUTPUT = RESULTS / "upstream-salience-validation"


def define_protocol():
    # Read the original question manifests only. No model prediction is used to select examples.
    data = {}
    for task in TASKS:
        with (ROOT / ".cache/bench" / (task + ".jsonl")).open(encoding="utf8") as stream:
            data[task] = [json.loads(line) for line in stream]
    offset, count = 128, 400
    earlier_images = {im for rows in data.values() for row in rows[:offset] for im in row["images"]}
    used = set(earlier_images)
    chosen, hashes = {}, {}
    for task, rows in data.items():
        positions, inputs = [], []
        for i in range(offset, len(rows)):
            row = rows[i]
            images = set(row["images"])
            if not images or images.intersection(used):
                continue
            used.update(images)
            positions.append(i)
            inputs.append(digest(row))
            if len(positions) == count:
                break
        if len(positions) != count:
            raise ValueError(f"cannot find {count} image-disjoint questions in {task}")
        chosen[task], hashes[task] = positions, inputs
    span = max(positions[-1] - offset + 1 for positions in chosen.values())
    span = (span + 7) // 8 * 8
    return dict(offset=offset, span=span, task_order=TASKS, questions_per_task=count, total_questions=count*len(TASKS),
                selected_positions=chosen, selected_input_hashes=hashes, prior_prefix_images=len(earlier_images),
                selected_distinct_images=len(used-earlier_images), repeated_images_within_or_across_cohorts=0,
                seed=2, batch=8, bits=[8,6], weight_bits=4, gamma=.5, beta_ema=.5, rank_ratio=.02, rank_floor=32,
                method="salience only with fixed ranks; reuse the existing fitted models without tuning",
                primary_controls=["fixed","source_equal"], secondary_control="release_example",
                primary_family_comparisons=4, primary_bootstrap_replicates=30000,
                primary_confidence_per_comparison=.9875,
                rationale="The prespecified salience-only ablation gave a positive point estimate against its matched fixed control in the earlier pilot and 500-question sample. The new cohort tests that observation.")


def frozen_protocol():
    protocol = define_protocol()
    if PROTOCOL.is_file():
        if read(PROTOCOL) != protocol:
            raise ValueError("the saved confirmation protocol differs from current canonical inputs or settings")
    else:
        if any(OUTPUT.glob("*/*.jsonl")):
            raise ValueError("confirmation predictions predate the protocol file")
        atomic_json(PROTOCOL, protocol)
    return protocol


def evaluate(protocol):
    confirm = RESULTS / "upstream-confirm100"
    full = RESULTS / "upstream-full"
    source = {8: "release-cmc-same-input", 6: "release-cmc-same-input-w4a6"}
    overlap = {8: released_forward_overlap(full/source[8], confirm/"release-quantlinear-w4a8"),
               6: released_forward_overlap(confirm/source[6], confirm/"release-quantlinear-w4a6", offset=0)}
    runs = ["E3-w4a8", "E3-w4a6"]
    source_paths = {}
    for bits in (8,6):
        check = overlap[bits]
        exact = all(value == 500 for value in check.values())
        if bits == 8 and exact:
            source_paths[bits] = (full/source[bits], True)
        else:
            name = source[bits] if exact else f"release-quantlinear-w4a{bits}"
            runs.append(name)
            source_paths[bits] = (OUTPUT/name, False)
    subprocess.run([sys.executable, "-u", "scripts/run_suite.py", "--scope", "salience-validation",
                    "--backend", "upstream", "--runs", *runs], cwd=ROOT, check=True)
    configs = fit_configs()
    common, methods, comparisons, effects = None, {}, [], {}
    paths, values, batches, summaries = {}, {}, {}, {}
    for bits in (8,6):
        release = "release-example-r0.02" if bits == 8 else "release-example-w4a6-r0.02"
        paths.update({(bits,"salience"): (OUTPUT/f"E3-w4a{bits}",False),
                      (bits,"fixed"): (full/f"E2-w4a{bits}",True), (bits,"source_equal"): source_paths[bits],
                      (bits,"release_example"): (full/release,True)})
    for key, (path, from_full) in paths.items():
        controls, values[key], batches[key], summaries[key] = load_sample(path, key[0], configs, from_full,
            window=(protocol["offset"],protocol["span"]), selected=protocol["selected_positions"])
        if common is None:
            common = controls
        if controls != common:
            raise ValueError(f"unmatched model, calibration, budget or generation settings at {path}")
        for task, (ids, _) in zip(TASKS, values[key], strict=True):
            if ids != protocol["selected_input_hashes"][task]:
                raise ValueError(f"selection does not match frozen protocol at {path}/{task}")
    if len({item["rank_layout_sha256"] for item in summaries.values()})!=1:
        raise ValueError("the eight fixed-rank models have different per-projection CMC ranks")
    batches_receipt = align_batches(protocol,paths,values,batches,summaries,configs)
    for bits in (8,6):
        bit_methods = {label:entry for (b,label),entry in summaries.items() if b==bits}
        if len({entry["actual_cmc_parameters"] for entry in bit_methods.values()}) != 1:
            raise ValueError("the fixed-rank confirmation models use different actual CMC parameter counts")
        methods[f"W4A{bits}"] = bit_methods
        effects[bits] = {}
        for baseline in ("fixed","source_equal","release_example"):
            original, modified = values[bits,baseline], values[bits,"salience"]
            effect = differences(original, modified)
            effects[bits][baseline] = effect
            comparison = dict(bits=bits, baseline=baseline, difference_pp=mean_difference(effect),
                              matching_effective_batches=int(np.sum(batches[bits,baseline]==batches[bits,"salience"])),
                              per_task_pp={task: float(100*d.mean()) for task, (_, d) in zip(TASKS,effect,strict=True)},
                              **boot_delta(original,modified))
            if baseline in protocol["primary_controls"]:
                family = boot_delta(original,modified,replicates=protocol["primary_bootstrap_replicates"],tails=(.00625,.99375))
                comparison.update(primary_family_ci_low=family["ci_low"], primary_family_ci_high=family["ci_high"])
            comparisons.append(comparison)
    interaction = {}
    for baseline, a8 in effects[8].items():
        a6 = effects[6][baseline]
        interval = boot_delta(a8,a6)
        interaction[baseline] = dict(difference_pp=mean_difference(differences(a8,a6)),
                                     ci_low=interval["ci_low"],ci_high=interval["ci_high"])
    atomic_json(RESULTS/"salience_validation.json",dict(protocol_sha256=digest(protocol), controls=common,
                questions=protocol["total_questions"], methods=methods, source_forward_checks=overlap,
                comparisons=comparisons, batch_alignment=batches_receipt, lower_minus_higher_precision_effect=interaction))
    print("Independent salience comparisons", [(row["bits"],row["baseline"],round(row["difference_pp"],3)) for row in comparisons],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--run",action="store_true")
    args = parser.parse_args()
    plan = frozen_protocol()
    print("Frozen independent questions", plan["total_questions"], "parent window", plan["offset"], plan["span"], digest(plan),flush=True)
    if args.run:
        evaluate(plan)
