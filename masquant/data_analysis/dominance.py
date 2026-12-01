"""Figure 4. Compute per-layer channel shares and pairwise activation range ratios."""

import argparse
import csv
from itertools import permutations
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scales", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scales = torch.load(args.scales, map_location="cpu")
    modalities = ["text", "vision"]
    if any(v.any() for k, v in scales.items() if k.endswith(".audio_scale")):
        modalities.append("audio")
    with (args.output / "dominance.csv").open("w") as shares, (args.output / "range_ratios.csv").open("w") as ratios:
        share, ratio = csv.writer(shares), csv.writer(ratios)
        share.writerow(["module", *modalities])
        ratio.writerow(["module", "numerator", "denominator", "channel", "range_ratio"])
        for key in scales:
            if not key.endswith(".all_in_one_scale"):
                continue
            name = key.rsplit(".", 1)[0]
            ranges = torch.stack([scales[f"{name}.{m}_scale"] for m in modalities])
            winners = ranges == ranges.amax(dim=0)
            share.writerow([name, *(100 * (winners / winners.sum(0)).mean(1)).tolist()])
            for i, j in permutations(range(len(modalities)), 2):
                values = ranges[i] / ranges[j]
                ratio.writerows((name, modalities[i], modalities[j], c, v) for c, v in enumerate(values.tolist()))


if __name__ == "__main__":
    main()
