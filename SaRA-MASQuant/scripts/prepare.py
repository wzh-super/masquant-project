"""Materialize the pinned public task prompts, JPEG inputs and scoring metadata once."""
import argparse
import hashlib
import io
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vendor.lmms import mmmu, ocrbench, scienceqa, textvqa, vizwiz_vqa

TASKS = {"mmmu": (mmmu, "mmmu"), "ocrbench": (ocrbench, "ocrbench"),
         "textvqa": (textvqa, "textvqa"), "vizwiz": (vizwiz_vqa, "vizwiz_vqa"),
         "scienceqa": (scienceqa, "sqa")}
SHORT = "\nAnswer the question using a single word or phrase."
LETTER = "Answer with the option's letter from the given choices directly."
OPTS = {"mmmu": dict(prompt_type="format", multiple_choice_prompt=LETTER,
                     open_ended_prompt=SHORT.strip()),
        "ocrbench": {}, "textvqa": dict(ocr=False, post_prompt=SHORT),
        "vizwiz": dict(post_prompt="\nWhen the provided information is insufficient, respond with 'Unanswerable'." + SHORT),
        "scienceqa": dict(format="default", pre_prompt="", post_prompt="\n" + LETTER)}
EXPECTED = {"mmmu": 900, "ocrbench": 1000, "textvqa": 5000, "vizwiz": 4319, "scienceqa": 2017}


def prepare(task, data, output, limit, seed):
    # A per-task seeded permutation gives pilots and full runs the same prefix.
    order = list(range(EXPECTED[task]))
    random.Random(f"{seed}/{task}").shuffle(order)
    wanted = set(order[:limit] if limit else order)
    module, prefix = TASKS[task]
    get_images = getattr(module, prefix + "_doc_to_visual")
    get_prompt = getattr(module, prefix + "_doc_to_text")
    media = output / "media"
    media.mkdir(parents=True, exist_ok=True)
    source = json.loads((data / task / "source.json").read_text(encoding="utf8"))
    selected = {}
    index = 0
    for shard in source["files"]:
        path = data / task / shard["rfilename"]
        if path.stat().st_size != shard["size"]:
            raise IOError(f"incomplete shard {path}")
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
            if digest.hexdigest() != shard["lfs"]["sha256"]:
                raise IOError(f"incorrect digest {path}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
            for doc in batch.to_pylist():
                if task == "scienceqa" and doc.get("image") is None:
                    continue
                idx = index
                index += 1
                if idx not in wanted:
                    continue
                meta = {}
                for key, value in list(doc.items()):
                    if isinstance(value, dict) and "bytes" in value:
                        doc[key] = Image.open(io.BytesIO(value["bytes"])).convert("RGB")
                    elif key not in ("image", "ocr_tokens") and not key.startswith("image_"):
                        meta[key] = value
                images = []
                for im in get_images(doc):
                    buf = io.BytesIO()
                    im.convert("RGB").save(buf, "JPEG")  # upstream LMMClass input encoding
                    raw = buf.getvalue()
                    fname = hashlib.sha256(raw).hexdigest() + ".jpg"
                    if not (media / fname).exists():
                        (media / fname).write_bytes(raw)
                    images.append("media/" + fname)
                selected[idx] = dict(index=idx, id=str(meta.get("question_id", meta.get("id", idx))),
                                     images=images, prompt=get_prompt(doc, OPTS[task]).replace("<image>", ""),
                                     meta=meta)
    if index != EXPECTED[task] or len(selected) != len(wanted):
        raise ValueError((task, index, EXPECTED[task], len(selected), len(wanted)))
    dest = output / (task + ".jsonl")
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        for idx in order:
            if idx in selected:
                f.write(json.dumps(selected[idx], ensure_ascii=False) + "\n")
    tmp.replace(dest)
    print(task, len(selected), "of", index, "revision", source["revision"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / ".cache/data")
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/bench")
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2)
    args = parser.parse_args()
    for task in args.tasks:
        prepare(task, args.data, args.output, args.limit, args.seed)
