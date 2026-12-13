"""Summarise the anchor experiment: dev-selected settings, test metrics, and the quality-vs-bytes plot.

For every (model, arm, dim) the setting (tau, centering) with the best **dev** nDCG@10 is chosen,
and its **test** metrics are reported; test results never select anything. Writes
``OUT/summary.csv`` and ``OUT/ndcg_vs_bytes.png`` (one panel per model: test nDCG@10 against
bytes per document, log scale; the full-dimension vector as a dashed reference line).

Usage: summarize.py [--results OUT/results.csv] [--followups OUT/results_followups.csv] [--mode heldout]
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "anchors"))
from anchor_runs import ANCHORS, MODELS  # noqa: E402

# fixed categorical order (dataviz reference palette, light mode); full is the dashed reference
ARMS = [
    ("trunc", "Truncation (first d dims)", "#257de0", "o"),
    ("pca", "PCA", "#f47230", "s"),
    ("anchor", "Anchors, KL-trained (C)", "#00b894", "D"),
    # slot 4 (anchor-kmeans, B, untrained) is left off the plot: at 0.18-0.40 it squashes the axis
    ("linear-euclid", "Linear control (D)", "#ee7fac", "^"),
    ("int8", "int8, full dim", "#008a17", "P"),
    ("linear-pca", "Linear, PCA start, trained (E2)", "#6a4ce2", "X"),
]
SUMMARY_FIELDS = ("model", "arm", "dim", "bytes_per_doc", "tau", "centered", "init", "lr", "dev_nDCG@10", "test_nDCG@10",
                  "test_MRR@10", "test_R@1", "test_R@10", "test_R@100", "test_overlap@10", "test_overlap@100",
                  "dev_queries", "test_queries", "settings_tried", "selected_epoch")


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(dict)  # (model, arm, dim) -> setting -> {split: row}
    for r in rows:
        setting = (r["tau"], r["centered"], r["init"], r.get("lr") or "")
        groups[(r["model"], r["arm"], int(r["dim"]))].setdefault(setting, {})[r["split"]] = r
    out = []
    for (model, arm, dim), settings in groups.items():
        complete = {s: v for s, v in settings.items() if "dev" in v and "test" in v}
        if not complete:
            continue
        setting, best = max(complete.items(), key=lambda kv: float(kv[1]["dev"]["nDCG@10"]))
        dev, test = best["dev"], best["test"]
        out.append({
            "model": model, "arm": arm, "dim": dim, "bytes_per_doc": int(test["bytes_per_doc"]),
            "tau": setting[0], "centered": setting[1], "init": setting[2], "lr": setting[3],
            "dev_nDCG@10": dev["nDCG@10"], **{f"test_{k}": test[k] for k in
                                              ("nDCG@10", "MRR@10", "R@1", "R@10", "R@100", "overlap@10", "overlap@100")},
            "dev_queries": dev["queries"], "test_queries": test["queries"], "settings_tried": len(complete),
            "selected_epoch": test.get("selected_epoch", ""),
        })
    order = {m: i for i, m in enumerate(MODELS)}
    return sorted(out, key=lambda r: (order.get(r["model"], 99), r["arm"], -r["dim"]))


def plot(summary: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [m for m in MODELS if any(r["model"] == m for r in summary)]
    fig, axes = plt.subplots(1, len(models), figsize=(max(3.6 * len(models), 9), 4.2), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        rows = [r for r in summary if r["model"] == model]
        full = next((r for r in rows if r["arm"] == "full"), None)
        if full:
            ax.axhline(float(full["test_nDCG@10"]), color="#6b6b6b", lw=1.5, ls="--", zorder=1)
            ax.annotate(f"full {full['dim']}d", (1, float(full["test_nDCG@10"])), xycoords=("axes fraction", "data"),
                        xytext=(-2, 3), textcoords="offset points", ha="right", va="bottom", fontsize=8, color="#3d3d3d")
        for arm, label, color, marker in ARMS:
            pts = sorted((r["bytes_per_doc"], float(r["test_nDCG@10"])) for r in rows if r["arm"] == arm)
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=6, mec="white", mew=1.2, label=label, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_title(model, fontsize=11, color="#1f1f1f")
        ax.set_xlabel("bytes per document (fp16; int8: 1 B/dim)", fontsize=8, color="#3d3d3d")
        ax.grid(True, color="#e6e6e6", lw=0.8)
        ax.tick_params(labelsize=8, colors="#3d3d3d")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bdbdbd")
    axes[0][0].set_ylabel("test nDCG@10 (MLDR-en, 4,000 docs, 800 queries)", fontsize=8, color="#3d3d3d")
    handles, labels = {}, {}
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(len(handles), 6 if len(models) > 2 else 3), frameon=False, fontsize=8)
    fig.suptitle("Compressed document vectors: quality against storage (settings chosen on dev)", fontsize=11, y=0.99)
    fig.tight_layout(rect=(0, 0.06 if len(models) > 2 else 0.12, 1, 0.95))
    fig.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ANCHORS / "results.csv")
    parser.add_argument("--mode", default="heldout")
    parser.add_argument("--followups", type=Path, default=ANCHORS / "results_followups.csv",
                        help="merged in if it exists (E2/E3 arms)")
    parser.add_argument("--out", type=Path, default=ANCHORS)
    args = parser.parse_args()
    with args.results.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["mode"] == args.mode]
    if args.followups and args.followups.is_file():
        with args.followups.open(newline="") as stream:
            rows += [r for r in csv.DictReader(stream) if r["mode"] == args.mode]
    summary = summarize(rows)
    with (args.out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary)
    plot(summary, args.out / "ndcg_vs_bytes.png")
    for r in summary:
        print(f"{r['model']:8s} {r['arm']:14s} {r['dim']:5d} {r['bytes_per_doc']:5d}B  tau={r['tau']:6s} c={r['centered']:1s} "
              f"dev {float(r['dev_nDCG@10']):.4f}  test nDCG@10 {float(r['test_nDCG@10']):.4f}  R@100 {float(r['test_R@100']):.3f}")


if __name__ == "__main__":
    main()
