"""Check image reuse in the prespecified 500-question comparison of rank rules."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sara.common import atomic_json, json_hash
from scripts.report import TASKS, boot_delta, read_run


def main():
    data = ROOT / ".cache/bench"
    rows = {task: [json.loads(line) for line in (data / (task+".jsonl")).read_text(encoding="utf8").splitlines()[:124]]
            for task in TASKS}
    discovery = {im for items in rows.values() for item in items[:24] for im in item["images"]}
    selected = {im for item in rows["textvqa"][:12] for im in item["images"]}
    held_images = {im for items in rows.values() for item in items[24:] for im in item["images"]}
    receipt = dict(selection="Post-hoc image-overlap sensitivity using image hashes only. In fixed task and seeded question order, retain a question when none of its images appeared in discovery or in an earlier retained question.",
                   distinct_shared_images=sorted(discovery & held_images), selector_images_shared=sorted(selected & held_images),
                   removed=[], retained_per_task={}, comparisons=[])
    kept_images = set()
    masks = {}
    held_ids = {}
    for task in TASKS:
        keep = []
        items = rows[task][24:124]
        held_ids[task] = [json_hash(row) for row in items]
        for row in items:
            pictures = set(row["images"])
            reason = "discovery" if pictures & discovery else "earlier_heldout" if pictures & kept_images else None
            keep.append(reason is None)
            if reason:
                receipt["removed"].append(dict(task=task, id=row["id"], input_sha256=json_hash(row), reason=reason))
            else:
                kept_images.update(pictures)
        masks[task] = np.asarray(keep)
        receipt["retained_per_task"][task] = sum(keep)
    for bits in (8, 6):
        subset = {}
        for name in (f"E2-w4a{bits}", f"E5-w4a{bits}", f"protected-mlp-w4a{bits}"):
            _, scored = read_run(ROOT/"results/upstream-confirm100"/name, "upstream-confirm100")
            subset[name] = []
            for task, (ids, points) in zip(TASKS, scored, strict=True):
                if ids != held_ids[task]:
                    raise ValueError(f"Holdout inputs differ in {name}/{task}")
                mask = masks[task]
                subset[name].append(([i for i, keep in zip(ids, mask, strict=True) if keep], points[mask]))
        fixed, joint, protected = subset
        for before, after in ((fixed,joint), (joint,protected), (fixed,protected)):
            delta = 100 * np.mean([(a.mean()-b.mean()) for (_,a), (_,b) in zip(subset[after],subset[before],strict=True)])
            receipt["comparisons"].append(dict(before=before, after=after, delta_pp=float(delta),
                                               **boot_delta(subset[before],subset[after])))
    atomic_json(ROOT/"results/holdout_image_audit.json",receipt)
    print(receipt["retained_per_task"], receipt["removed"], flush=True)


if __name__ == "__main__":
    main()
