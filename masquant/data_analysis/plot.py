"""Plot measured CSVs. Pass one or more label=path arguments in legend order."""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECTIONS = ("self_attn.q_proj", "self_attn.o_proj", "mlp.up_proj")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["activation", "layers", "dominance", "ranks", "sweep"])
    parser.add_argument("output", type=Path)
    parser.add_argument("series", nargs="+", metavar="LABEL=CSV")
    args = parser.parse_args()
    series = [item.split("=", 1) for item in args.series]
    if args.kind == "activation":
        import torch
        fig, axes = plt.subplots(len(PROJECTIONS), len(series), squeeze=False, figsize=(6*len(series), 7))
        for col, (label, path) in enumerate(series):
            example = torch.load(path, map_location="cpu")
            for row, proj in enumerate(PROJECTIONS):
                ax = axes[row, col]
                for mod in ("text", "vision", "audio"):
                    maxima, = [v for k, v in example.items() if k.endswith(f"{proj}.{mod}_scale")]
                    if maxima.any():
                        ax.plot(maxima.numpy(), label=mod, linewidth=0.6)
                ax.set(title=f"{label} · {proj}", xlabel="Input channel", ylabel="Peak absolute activation")
                ax.legend()
    elif args.kind in ("dominance", "ranks"):
        rows = len(PROJECTIONS) + (args.kind == "dominance")
        fig, axes = plt.subplots(rows, len(series), squeeze=False, figsize=(5*len(series), 2.6*rows))
        for col, (label, path) in enumerate(series):
            frame = pd.read_csv(path)
            for row, projection in enumerate(PROJECTIONS):
                ax = axes[row, col]
                sub = frame[frame.module.str.endswith(projection)].copy()
                sub["layer"] = sub.module.str.extract(r"layers\.(\d+)")[0].astype(int)
                sub = sub.sort_values("layer")
                if args.kind == "dominance":
                    mods = [m for m in ["text", "vision", "audio"] if m in sub]
                    ax.stackplot(sub.layer, *[sub[m] for m in mods], labels=mods)
                    ax.set_ylabel("Channels (%)")
                else:
                    for mod, group in sub.groupby("modality"):
                        for stage in ("before", "after"):
                            ax.plot(group.layer, group[f"effective_rank_{stage}"] / group.dimension,
                                    label=f"{mod}, {stage}")
                    ax.set_ylabel("Effective rank / dimension")
                ax.set(title=f"{label} · {projection}", xlabel="Decoder layer")
                ax.legend()
            if args.kind == "dominance":
                ratios = pd.read_csv(Path(path).with_name("range_ratios.csv"))
                ratios = ratios[(ratios.numerator == "vision") & (ratios.denominator == "text")]
                ax = axes[-1, col]
                for projection in PROJECTIONS:
                    x = ratios.loc[ratios.module.str.endswith(projection), "range_ratio"]
                    ax.hist(x, bins=45, range=(0, 9), density=True, histtype="step", label=projection)
                ax.set(xlabel="Vision / text activation range", ylabel="Density in displayed range")
                ax.legend()
    else:
        fig, ax = plt.subplots(figsize=(7, 4))
        if args.kind == "layers":
            for label, path in series:
                mean = pd.read_csv(path).iloc[-1]
                ax.plot(range(1, len(mean)+1), mean, label=label)
            ax.set(xlabel="Decoder layer", ylabel="Mean token SQNR (dB)")
        else:
            points = []
            for label, path in series:
                frame = pd.read_csv(path)
                if "rank_ratio" in frame:
                    points.append(frame.assign(series=label))
                else:
                    ax.axhline(frame.iloc[-1, -1], linestyle="--", label=label)
            for label, group in pd.concat(points).groupby("series", sort=False):
                group = group.sort_values("rank_ratio")
                ax.plot(group.rank_ratio, group.final_layer_sqnr_db, marker="o", label=label)
            ax.set(xlabel="Rank ratio", ylabel="Final-layer SQNR (dB)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
