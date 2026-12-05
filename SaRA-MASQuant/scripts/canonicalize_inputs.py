"""Audit old VQA metadata hashes and restore original annotations without changing scores."""
import copy
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sara.common import atomic_json, json_hash
from scripts.eval import TASKS, score


def main():
    res=ROOT/"results"
    files=[]
    for scope in ("full","pilot24","upstream-full","upstream-pilot24","upstream-holdout100","upstream-confirm100","published-protocol-full","upstream-salience-validation","salience-batch-replays"):
        folder=res/scope
        source=ROOT/".cache"/("pilot" if scope.endswith("pilot24") else "bench")
        for task,(module,prefix) in TASKS.items():
            rows=[json.loads(s) for s in (source/(task+".jsonl")).read_text(encoding="utf8").splitlines()]
            if scope=="published-protocol-full":
                rows=[dict(row,images=row["images"][:1]) for row in rows]
            if scope.endswith(("holdout100","confirm100")):
                rows=rows[24:124]
            if scope=="upstream-salience-validation" and folder.is_dir():
                plan=json.loads((res/"salience_validation_protocol.json").read_text(encoding="utf8"))
                rows=rows[plan["offset"]:plan["offset"]+plan["span"]]
            pattern = "*/*/*/" if scope=="salience-batch-replays" else "*/"
            for path in folder.glob(pattern+task+".jsonl"):
                manifest=json.loads((path.parent/"run.json").read_text())
                expected=rows
                if scope=="salience-batch-replays":
                    start=manifest["sample_offset"]
                    expected=rows[start:start+manifest["sample_count"]]
                original=path.read_bytes()
                if original and not original.endswith(b"\n"):
                    raise ValueError(f"partial last prediction {path}")
                entries=[json.loads(s) for s in original.splitlines()]
                edits=0
                for entry,row in zip(entries,expected):
                    seed=manifest["seed"]+row["index"]
                    raw_hash=json_hash(row)
                    raw_ref=row["meta"].get("answers",row["meta"].get("answer"))
                    if (entry["id"]!=row["id"] or entry["index"]!=row["index"] or
                        abs(score(task,row["meta"],entry["prediction"],seed)-entry["points"])>1e-12):
                        raise ValueError(f"unmatched input or score at {path} {entry['id']}")
                    if entry["input_hash"]==raw_hash and entry["reference"]==raw_ref:
                        continue
                    legacy=copy.deepcopy(row)
                    random.seed(seed)
                    getattr(module,prefix+"_process_results")(dict(legacy["meta"]),[entry["prediction"]])
                    legacy_ref=legacy["meta"].get("answers",legacy["meta"].get("answer"))
                    if (json_hash(legacy)!=entry["input_hash"] or legacy_ref!=entry["reference"]):
                        raise ValueError(f"unexplained input hash at {path} {entry['id']}")
                    entry.update(input_hash=raw_hash,reference=raw_ref)
                    edits+=1
                if len(entries)>len(expected) or (scope=="salience-batch-replays" and len(entries)!=len(expected)):
                    raise ValueError(f"excess predictions at {path}")
                before=hashlib.sha256(original).hexdigest()
                if edits:
                    backup=ROOT/".cache/precanonical"/path.relative_to(res).with_suffix(".jsonl.gz")
                    backup.parent.mkdir(parents=True,exist_ok=True)
                    if not backup.is_file():
                        backup.write_bytes(gzip.compress(original,mtime=0))
                    if gzip.decompress(backup.read_bytes())!=original:
                        raise ValueError(f"backup differs at {path}")
                    temp=path.with_suffix(".canonical.tmp")
                    with temp.open("w",encoding="utf8",newline="\n") as f:
                        for e in entries:
                            f.write(json.dumps(e,ensure_ascii=False)+"\n")
                    temp.replace(path)
                files.append(dict(file=path.relative_to(res).as_posix(),rows=len(entries),metadata_restored=edits,
                                  sha256_before=before,sha256_after=hashlib.sha256(path.read_bytes()).hexdigest()))
    total=sum(x["rows"] for x in files)
    changed=sum(x["metadata_restored"] for x in files)
    receipt=res/"annotation_hash_audit.json"
    if changed or not receipt.is_file():
        atomic_json(receipt,dict(predictions_rescored=total,metadata_restored=changed,score_changes=0,files=files))
    atomic_json(res/"prediction_integrity.json",dict(rows_rescored=total,files=len(files),
                model_predictions_changed=0,score_mismatches=0,
                verified_files={r["file"]:r["sha256_after"] for r in files}))
    print("audited",total,"predictions; restored raw VQA metadata on",changed,flush=True)


if __name__=="__main__":
    main()
