"""Align the actual inference batches on the frozen salience confirmation questions."""
import json
import os
from pathlib import Path

import numpy as np

from scripts.matched_precision import GENERATION_KEYS, ROOT
from scripts.report import TASKS, canonical_ids, read
from scripts.run_suite import run


def align_batches(protocol, paths, scores, batches, summaries, configs):
    keys = list(paths)
    matrix = np.stack([batches[key] for key in keys])
    mismatch = np.any(matrix != matrix[0], axis=0)
    parents = set()
    task_size, parent_size = protocol["questions_per_task"], protocol["batch"]
    for index in np.flatnonzero(mismatch):
        task_index, local = divmod(int(index), task_size)
        pos = protocol["selected_positions"][TASKS[task_index]][local]
        parents.add((task_index, pos // parent_size * parent_size))

    cache = Path(os.environ.get("MASQUANT_VISION_CACHE",
                 "D:/Work/masquant-vision-cache" if os.name=="nt" else ROOT/".cache/vision"))
    result_root = ROOT/"results"
    receipts = []
    for task_index, start in sorted(parents):
        task = TASKS[task_index]
        offsets = [(i, pos-start) for i,pos in enumerate(protocol["selected_positions"][task])
                   if start <= pos < start+parent_size]
        indices = [task_index*task_size+i for i,_ in offsets]
        canonical = canonical_ids(True,task)[start:start+parent_size]
        receipt = dict(task=task, parent_start=start, selected_questions=len(indices), replays=[])
        sizes = np.stack([batches[key][indices] for key in keys])
        target = sizes.max(axis=0)
        retry = [key for key,row in zip(keys,sizes,strict=True) if np.any(row!=target)]
        batch = parent_size
        while retry:
            for key in retry:
                bits, label = key
                source = read(paths[key][0]/"run.json")
                out = result_root/"salience-batch-replays"/f"{task}-pos{start}"/f"b{batch}"/f"W4A{bits}-{label}"
                score_file = out/(task+".score.json")
                if not score_file.is_file() or read(score_file)["n"] != parent_size:
                    args = ["scripts/eval.py","--method",source["method"],"--fit",configs[source["calibration"]["fit"]][1],
                            "--out",out,"--batch",batch,"--tasks",task,"--offset",start,"--limit",parent_size,
                            "--parent-batch","--task-generation","--ratio",source["ratio"],"--seed",source["seed"],
                            "--floor",protocol["rank_floor"],"--vision-cache",cache]
                    if source["method"] != "reference":
                        args.append("--fast-aq")
                    run(args,f"salience-replay-{task}-{start}-b{batch}-W4A{bits}-{label}")
                replay = read(out/"run.json")
                invariant = (set(GENERATION_KEYS) - {"batch"}) | {"ratio","method","calibration","bits"}
                if any(replay[k]!=source[k] for k in invariant) or (replay["batch"],replay["sample_offset"],
                        replay["sample_count"],replay["keep_complete_parent_batches"]) != (batch,start,parent_size,True):
                    raise ValueError(f"the replay uses different inference settings at {out}")
                with (out/(task+".jsonl")).open(encoding="utf8") as stream:
                    rows = [json.loads(line) for line in stream]
                if [row["input_hash"] for row in rows] != canonical:
                    raise ValueError(f"the eight-question parent differs at {out}")
                old = batches[key][indices].tolist()
                for local, off in offsets:
                    scores[key][task_index][1][local] = rows[off]["points"]
                    batches[key][task_index*task_size+local] = rows[off]["effective_batch"]
                receipt["replays"].append(dict(bits=bits, method=label, requested_batch=batch,
                    effective_before=old, effective_after=batches[key][indices].tolist(),
                    source=out.relative_to(result_root).as_posix()))
            sizes = np.stack([batches[key][indices] for key in keys])
            if np.all(sizes==sizes[0]):
                break
            if batch==1:
                raise ValueError(f"batch-one replays disagree at {task}/{start}")
            # A mixed parent can still hit the local memory ceiling. Regenerate all methods at
            # the same smaller size, preserving each question and its original companions.
            batch = min(batch//2, int(sizes.min()))
            retry = keys
        receipts.append(receipt)
    if not all(np.array_equal(batches[key],batches[keys[0]]) for key in keys):
        raise ValueError("independent comparisons have unequal effective batch sizes")
    for key in keys:
        summary = summaries[key]
        summary["per_task_pct"] = {task:float(100*v.mean()) for task,(_,v) in zip(TASKS,scores[key],strict=True)}
        summary["mean_pct"] = float(np.mean(list(summary["per_task_pct"].values())))
    return dict(questions_with_initial_mismatch=int(mismatch.sum()),
                all_eight_models_matched=int(matrix.shape[1]), parents=receipts)
