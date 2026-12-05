"""Fetch pinned benchmark parquet shards and verify the LFS manifest."""
import json
from pathlib import Path

from fetch_weights import download


if __name__ == "__main__":
    data = Path(__file__).resolve().parents[1] / ".cache/data"
    for task in ("mmmu", "textvqa", "vizwiz", "ocrbench", "scienceqa"):
        root = data / task
        meta = json.loads((root / "source.json").read_text(encoding="utf8"))
        for shard in meta["files"]:
            name = shard["rfilename"]
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{meta['repo']}/resolve/{meta['revision']}/{name}"
            download(url, path, shard["size"], shard["lfs"]["sha256"], 12)
