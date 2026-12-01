"""Score JSONL responses written by --eval_omni_task."""

import argparse
import json
import re
import unicodedata


def words(text, chinese):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = re.sub(r"[^\w\s']", " ", text)
    if chinese:
        import jieba
        return [word for word in jieba.cut(text, HMM=False) if word.strip()]
    return text.split()


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, word in enumerate(a, 1):
        previous, row = row, [i]
        for j, other in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j-1] + (word != other)))
    return row[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["omnibench", "libri_test_other", "wenetspeech_test_net"])
    parser.add_argument("responses")
    args = parser.parse_args()
    total = numerator = samples = 0
    choice = args.task == "omnibench"
    with open(args.responses, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            samples += 1
            if choice:
                match = re.match(r"^\s*[(\[]?([A-D])\b", row["response"], re.I)
                numerator += int(bool(match and match[1].upper() == row["reference"]))
                total += 1
            else:
                zh = args.task == "wenetspeech_test_net"
                ref = words(row["reference"], zh)
                numerator += edits(ref, words(row["response"], zh))
                total += len(ref)
    print(json.dumps({"task": args.task, "samples": samples, "numerator": numerator,
                      "denominator": total, "accuracy_pct" if choice else "wer_pct": 100 * numerator / total}))


if __name__ == "__main__":
    main()
