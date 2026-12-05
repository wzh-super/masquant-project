"""Score JSONL responses written by --eval_omni_task."""

import argparse
import json
import re
import unicodedata

from qwen2_audio_eval.cn_tn import TextNorm
from qwen2_audio_eval.whisper_normalizer.basic import BasicTextNormalizer
from qwen2_audio_eval.whisper_normalizer.english import EnglishTextNormalizer

# Normalizers and tokenization of Qwen2-Audio eval_audio/evaluate_asr.py compute_wer.
CHINESE = TextNorm(to_banjiao=False, to_upper=False, to_lower=False, remove_fillers=False,
                   remove_erhua=False, check_chars=False, remove_space=False, cc_mode="")
ENGLISH, BASIC = EnglishTextNormalizer(), BasicTextNormalizer()


def words(text, chinese):
    text = CHINESE(text) if chinese else BASIC(ENGLISH(text))
    kept = " ".join(t for t in text.split(" ") if not all(unicodedata.category(c)[0] == "P" for c in t))
    items = kept.lower().split()
    return list("".join(items)) if chinese else items


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, word in enumerate(a, 1):
        previous, row = row, [i]
        for j, other in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j-1] + (word != other)))
    return row[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["omnibench", "libri_test_other", "wenetspeech_test_net", "wenetspeech_test_net_every12"])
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
                zh = args.task.startswith("wenetspeech")
                ref = words(row["reference"], zh)
                numerator += edits(ref, words(row["response"], zh))
                total += len(ref)
    print(json.dumps({"task": args.task, "samples": samples, "numerator": numerator,
                      "denominator": total, "accuracy_pct" if choice else "wer_pct": 100 * numerator / total}))


if __name__ == "__main__":
    main()
