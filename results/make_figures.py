"""Presentation figures from the measured W4A8 runs. Run from results/: python make_figures.py"""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

RAW = Path(__file__).parent / "raw"
OUT = Path(__file__).parent / "figures"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"]
RUNS = {"VL-3B": "17744632", "Omni-3B": "17744633"}
MOD = {"vision": "视觉", "audio": "音频"}

plt.rcParams.update({
    "font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 11,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight",
})


def ranks(model):
    """{modality: {projection: {layer: (before ratio, after ratio)}}}"""
    table = defaultdict(lambda: defaultdict(dict))
    with open(RAW / RUNS[model] / "ranks.csv") as f:
        for row in csv.DictReader(f):
            layer = int(re.search(r"layers\.(\d+)\.", row["module"])[1])
            proj = row["module"].rsplit(".", 1)[1]
            dim = float(row["dimension"])
            table[row["modality"]][proj][layer] = (float(row["effective_rank_before"]) / dim,
                                                  float(row["effective_rank_after"]) / dim)
    return table


def panels():
    return [(m, mod, ranks(m)[mod]) for m, mods in (("VL-3B", ["vision"]), ("Omni-3B", ["vision", "audio"]))
            for mod in mods]


def effective_rank_lines():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, (model, mod, table) in zip(axes, panels()):
        layers = sorted(table[PROJ[0]])
        for stage, color, name in ((0, BLUE, "白化前"), (1, ORANGE, "白化后")):
            mean = [sum(table[p][l][stage] for p in PROJ) / len(PROJ) for l in layers]
            ax.plot(layers, mean, color=color, linewidth=2, label=name)
            ax.annotate(f"{name} {sum(mean) / len(mean):.2f}", (layers[-1], mean[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=10)
        ax.set_title(f"{model} · {MOD[mod]}", loc="left", fontsize=12)
        ax.set_xlabel("解码层")
        ax.set_xlim(0, layers[-1])
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("有效秩 / 矩阵维度（6 个投影平均）")
    axes[0].legend(loc="lower left")
    fig.suptitle("白化后 ΔW 的有效秩大幅下降（W4A8，复现结果）", x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.28)
    fig.savefig(OUT / "fig5_effective_rank.png")


def effective_rank_heatmap():
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ)
    fig, axes = plt.subplots(3, 1, figsize=(12, 6.6), sharex=True)
    for ax, (model, mod, table) in zip(axes, panels()):
        layers = sorted(table[PROJ[0]])
        grid = [[table[p][l][1] for l in layers] for p in PROJ]
        image = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.set_yticks(range(len(PROJ)), [p.replace("_proj", "") for p in PROJ])
        ax.set_title(f"{model} · {MOD[mod]}", loc="left", fontsize=12)
        ax.grid(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[-1].set_xlabel("解码层")
    axes[-1].set_xticks(range(0, len(layers), 5))
    bar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    bar.set_label("白化后有效秩 / 矩阵维度")
    bar.outline.set_visible(False)
    fig.suptitle("白化后各层、各投影需要的秩差别很大", x=0.01, ha="left", color=INK, fontsize=13)
    fig.savefig(OUT / "fig_rank_heatmap.png")


def omnibench_accuracy(path, skip):
    correct = total = 0
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row["id"] in skip:
                continue
            match = re.match(r"^\s*[(\[]?([A-D])\b", row["response"], re.I)
            correct += bool(match and match[1].upper() == row["reference"])
            total += 1
    return 100 * correct / total, total


def omnibench_without_calibration(calibration_ids):
    runs = {"Omni-3B 原始模型": "17722847", "Omni-7B 原始模型": "17722851", "Omni-3B MASQuant W4A8": "17744633"}
    lines = ["| 模型 | 全部 1142 条 | 去掉校准用的 128 条 |", "|---|---|---|"]
    for name, job in runs.items():
        full, n_full = omnibench_accuracy(RAW / job / "omnibench.jsonl", set())
        held, n_held = omnibench_accuracy(RAW / job / "omnibench.jsonl", calibration_ids)
        lines.append(f"| {name} | {full:.1f}（{n_full} 条） | {held:.1f}（{n_held} 条） |")
    return "\n".join(lines)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    effective_rank_lines()
    effective_rank_heatmap()
    calibration = {str(i) for i in json.loads((RAW / "omnibench_calibration_ids.json").read_text())}
    (OUT / "omnibench_holdout.md").write_text(omnibench_without_calibration(calibration) + "\n")
    print((OUT / "omnibench_holdout.md").read_text())
