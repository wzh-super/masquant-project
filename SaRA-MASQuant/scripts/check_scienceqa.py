"""Verify equivalence of the filtered FULL test and the published IMG test row by row."""
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import requests
from fetch_weights import download

ROOT = Path(__file__).resolve().parents[1]
src = ROOT / ".cache/data/scienceqa"
meta = json.loads((src/"source.json").read_text())
repo, rev = meta["repo"], meta["revision"]
api = requests.get(f"https://huggingface.co/api/datasets/{repo}/revision/{rev}", params={"blobs":"true"}, timeout=30)
api.raise_for_status()
shard = next(s for s in api.json()["siblings"] if s["rfilename"].startswith("ScienceQA-IMG/test-"))
name = shard["rfilename"]
target = src / name
target.parent.mkdir(parents=True, exist_ok=True)
download(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}",target,shard["size"],shard["lfs"]["sha256"],12)


def rows(path):
    for part in pq.ParquetFile(path).iter_batches(batch_size=16):
        for item in part.to_pylist():
            img=item.get("image")
            if img is not None:
                yield (item["question"],item["choices"],item["answer"],item["hint"],hashlib.sha256(img["bytes"]).hexdigest())


count = 0
for i,(a,b) in enumerate(zip(rows(src/meta["files"][0]["rfilename"]),rows(target),strict=True)):
    if a!=b:
        raise ValueError(f"IMG/FULL mismatch at {i}")
    count+=1
assert count==2017
(ROOT/"results/scienceqa_img_parity.json").write_text(json.dumps(dict(rows=count,match=True,
    fields=["question","choices","answer","hint","original image SHA-256"],repo=repo,revision=rev,
    img_sha256=shard["lfs"]["sha256"]),indent=2),encoding="utf8")
print("Matched published IMG test rows",count,flush=True)
