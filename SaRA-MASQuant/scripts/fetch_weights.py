"""Fetch the two public model shards using the pinned Hub manifest and verify SHA-256."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path

import requests


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, dest, size, digest, workers):
    if dest.is_file() and dest.stat().st_size == size and sha256(dest) == digest:
        return
    cache = dest.with_suffix(".parts")
    cache.mkdir(exist_ok=True)
    chunk = 8 << 20
    offsets = list(range(0, size, chunk))

    def fetch(start):
        end = min(start + chunk, size) - 1
        part = cache / str(start)
        if part.exists() and part.stat().st_size == end - start + 1:
            return
        for attempt in range(6):
            try:
                with requests.get(url + f"?download=true&offset={start}", headers={"Range": f"bytes={start}-{end}"}, timeout=(10, 80), stream=True) as response:
                    response.raise_for_status()
                    if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError("Invalid or missing Content-Range")
                    tmp = part.with_suffix(".tmp")
                    with tmp.open("wb") as sink:
                        for block in response.iter_content(1 << 20):
                            sink.write(block)
                if tmp.stat().st_size != end - start + 1:
                    raise IOError("incomplete range")
                tmp.replace(part)
                return
            except (requests.RequestException, ValueError, OSError):
                if attempt == 5:
                    raise
                time.sleep(attempt + 1)

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(fetch, offsets), 1):
            if i % 32 == 0 or i == len(offsets):
                print(dest.name, i, "/", len(offsets), flush=True)
    assembled = dest.with_suffix(".assembling")
    hasher = hashlib.sha256()
    with assembled.open("wb") as sink:
        for start in offsets:
            block = (cache / str(start)).read_bytes()
            sink.write(block)
            hasher.update(block)
    if hasher.hexdigest() != digest or assembled.stat().st_size != size:
        raise ValueError(f"hash mismatch for {dest.name}")
    os.replace(assembled, dest)
    for start in offsets:
        (cache / str(start)).unlink()
    cache.rmdir()
    print("SHA-256 verified:", dest.name, digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / ".cache" / "models"
    name = "Qwen2.5-VL-3B-Instruct"
    meta = json.loads((root / (name + ".json")).read_text(encoding="utf8"))
    for item in meta["siblings"]:
        file = item["rfilename"]
        if file.endswith(".safetensors"):
            download(f"https://huggingface.co/{meta['id']}/resolve/{meta['sha']}/{file}",
                     root / name / file, item["lfs"]["size"], item["lfs"]["sha256"], args.workers)
