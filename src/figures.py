"""Aggregate paired runs. Run python -m src.figures DIRECTORY to replot."""
import csv
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

from gradient_descent_study import save_csv


def read(path):
    with path.open() as stream:
        return [{k: v if k in ("method", "split") else float(v)
                 for k, v in row.items()} for row in csv.DictReader(stream)]


def summarize(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = "method split clients active k batch bits round".split()
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    summary = []
    rng = np.random.default_rng(21)
    for key, records in groups.items():
        row = dict(zip(keys, key))
        row["runs"] = len(records)
        for metric in "accuracy objective gap certificate work bytes seconds tv".split():
            values = np.array([r[metric] for r in records])
            row[metric] = values.mean()
            if metric in ("accuracy", "gap"):
                means = rng.choice(values, (5000, len(values))).mean(1)
                row[metric+"_lo"], row[metric+"_hi"] = np.quantile(means, [.025,.975])
        summary.append(row)
    save_csv(out/"summary.csv", summary)
    final = max(r["round"] for r in rows)
    save_csv(out/"final.csv", [r for r in summary if r["round"] == final])
    plt.rcParams.update({"font.size":11, "axes.spines.top":False, "axes.spines.right":False,
                         "text.color":"#143148", "axes.labelcolor":"#143148"})
    colors = ["#173653", "#A64B12", "#00756F", "#8F3770"]
    for metric, label, axis, xlabel, name in [
            ("accuracy","Test accuracy (%)","round","Communication rounds","accuracy"),
            ("gap","Training loss above reference","work","Image gradients","work"),
            ("certificate","Upper bound on excess loss","round","Communication rounds","certificate")]:
        fig, ax = plt.subplots(figsize=(7,3.6), layout="constrained")
        for color, (method, split, legend) in zip(colors, [
                ("gd","iid","Full GD"), ("sgd","iid","SGD"),
                ("fed","iid","FedAvg IID"), ("fed","label-skew","FedAvg skew")]):
            curve = [r for r in summary if r["method"]==method and r["split"]==split and
                     r["clients"]==r["active"]==10 and r["bits"]==64 and
                     (method!="fed" or r["k"]==4) and (method!="sgd" or r["batch"]==1200)
                     and r["round"]>0]
            ax.plot([r[axis] for r in curve], [r[metric]*(100 if metric=="accuracy" else 1)
                    for r in curve], ".-", label=legend, color=color, lw=2)
        if metric!="accuracy":
            ax.set_yscale("log")
        if axis=="work":
            ax.set_xscale("log")
        ax.set(xlabel=xlabel, ylabel=label)
        ax.grid(axis="y",alpha=.22)
        ax.legend(frameon=False, ncol=2, fontsize=9)
        fig.savefig(out/f"{name}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    summarize(read(folder/"rounds.csv"), folder)
