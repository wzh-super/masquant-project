"""Create portable JSONL prompts from the downloaded release data."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiment_data import DATA_ROOT, SYSTEM, read_rows, sharegpt_rows


def example(uid, content, reference):
    return {"id": str(uid), "reference": reference, "prompt": [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": content},
    ]}


def libri(root):
    for transcript in sorted((root / "LibriSpeech/test-other").rglob("*.trans.txt")):
        for line in transcript.read_text().splitlines():
            uid, text = line.split(" ", 1)
            path = transcript.with_name(uid + ".flac")
            if not path.is_file():
                raise FileNotFoundError(path)
            yield example(uid, [{"type": "audio", "audio": str(path.relative_to(root))},
                                {"type": "text", "text": "Transcribe the speech in English."}], text)


def parquet_rows(root, dataset):
    import pyarrow.parquet as pq

    omni = dataset == "omnibench"
    pattern = "OmniBench/data/train-{:05d}-of-00003.parquet" if omni else "WenetSpeech/TEST_NET/test-net-{:08d}.parquet"
    media = root / "media" / dataset
    media.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        shard = root / pattern.format(i)
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=8):
            for row in batch.to_pylist():
                uid = str(row["index"]) if omni else Path(row["audio_path"]).stem
                content = []
                for kind in (("image", "audio") if omni else ("audio",)):
                    suffix = Path(row[kind + "_path"]).suffix
                    path = media / (uid + suffix)
                    path.write_bytes(row[kind]["bytes"])
                    content.append({"type": kind, kind: str(path.relative_to(root))})
                if omni:
                    options = row["options"]
                    choices = [f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)]
                    question = "\n".join([row["question"], *choices, "Answer with the option letter only."])
                    reference = chr(65 + options.index(row["answer"]))
                else:
                    question = "请用中文转写这段语音。"
                    reference = row["text"]
                yield example(uid, [*content, {"type": "text", "text": question}], reference)


def rows(name, root):
    if name == "sharegpt":
        for row in sharegpt_rows():
            image = root / row["prompt"][0]["content"][0]["image"]
            if not image.is_file():
                raise FileNotFoundError(image)
            yield row
    elif name == "libri_test_other":
        yield from libri(root)
    elif name == "mas_mix_dataset":
        # The upstream release omits its sampling recipe. Alternate the three input types.
        streams = [read_rows(root / "jsonls" / (source + ".jsonl"))
                   for source in ("sharegpt", "libri_test_other", "omnibench")]
        for triple in zip(*streams):
            yield from triple
    else:
        yield from parquet_rows(root, name)


def main():
    names = ["sharegpt", "libri_test_other", "omnibench", "wenetspeech_test_net", "mas_mix_dataset"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--only", choices=names)
    args = parser.parse_args()
    out = args.data_root / "jsonls"
    out.mkdir(parents=True, exist_ok=True)
    for name in ([args.only] if args.only else names):
        count = 0
        with NamedTemporaryFile("w", encoding="utf-8", dir=out, delete=False) as f:
            try:
                for count, row in enumerate(rows(name, args.data_root), 1):
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if not count:
                    raise ValueError(f"No source records for {name} under {args.data_root}")
            except BaseException:
                Path(f.name).unlink()
                raise
        Path(f.name).replace(out / (name + ".jsonl"))
        print(name, count)


if __name__ == "__main__":
    main()
