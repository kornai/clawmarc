"""E1: paired bootstrap confidence intervals for the anchor experiment (test split).

For every (model, arm, dim) the setting with the best **dev** nDCG@10 is taken from ``results.csv``
and, if present, ``results_followups.csv`` (as in ``summarize.py``; for the follow-ups the learning
rate is part of the setting). The arm is rebuilt (saved transforms; PCA and int8 refitted on the
training pool, which is deterministic), per-query test nDCG@10 is recomputed and checked against
the stored mean, and the 800 test queries are resampled with replacement. Every resample uses the
same queries for all arms of a model, so differences between arms are paired.

The intervals cover the test-query sampling only: the noise of choosing a setting on 142 dev
queries is not in them.

Writes ``OUT/perquery_test.csv`` (model, arm, dim, setting, qid, nDCG@10) and ``OUT/bootstrap.csv``
(one row per comparison: means, difference, 95% percentile interval, share of resamples <= 0).

Usage: bootstrap.py [--models ...] [--resamples 10000] [--no-followups]
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "anchors"))
from anchor_runs import ANCHORS, MODELS  # noqa: E402
from run_anchors import load_data, rank  # noqa: E402
from run_followups import load_linear  # noqa: E402

from mintkit.anchors import AnchorTransform  # noqa: E402
from mintkit.compress import PCA, Anchor, Full, Int8, Linear, Truncate  # noqa: E402
from mintkit.retrieve.metrics import ir_metrics  # noqa: E402

# (a, b): report a - b at every dim where both exist
PAIRS = [
    ("linear-euclid", "pca"), ("linear-euclid", "trunc"),
    ("anchor", "pca"), ("anchor", "trunc"), ("anchor", "linear-euclid"), ("anchor", "anchor-rand"),
    ("linear-pca", "pca"), ("linear-pca", "trunc"), ("linear-pca", "linear-euclid"), ("linear-pca", "anchor"),
    ("anchor-e200", "anchor"), ("linear-euclid-e200", "linear-euclid"), ("anchor-e200", "pca"),
    ("trunc", "pca"), ("int8", "full"),
]


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}", flush=True)


def read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def selected(rows: list[dict]) -> dict[tuple, dict]:
    """(model, arm, dim) -> the test row of the dev-best setting (with the dev value attached)."""
    groups = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r.get("mode", "heldout") != "heldout":
            continue
        setting = (r["tau"], r["centered"], r["init"], r.get("lr") or "")
        groups[(r["model"], r["arm"], int(r["dim"]))][setting][r["split"]] = r
    out = {}
    for key, settings in groups.items():
        complete = {s: v for s, v in settings.items() if "dev" in v and "test" in v}
        if complete:
            best = max(complete.values(), key=lambda v: float(v["dev"]["nDCG@10"]))
            out[key] = {**best["test"], "dev_nDCG@10": best["dev"]["nDCG@10"]}
    return out


def build(row: dict, pool: np.ndarray, kmeans_path) -> object:
    arm, dim = row["arm"], int(row["dim"])
    base = arm.removesuffix("-e200")
    tpath = ANCHORS / "transforms" / row["transform"] if row.get("transform") else None
    if arm == "full":
        return Full("full", n=dim)
    if arm == "int8":
        return Int8.fit(pool)
    if arm == "trunc":
        return Truncate("trunc", d=dim)
    if arm == "pca":
        return PCA.fit(pool, dim)
    if arm == "linear-pca":
        return load_linear(tpath)
    mu = pool.mean(axis=0).astype(np.float32) if row["centered"] in ("1", "1.0") else None
    if arm == "anchor-kmeans":
        tau = 0.1 if row["tau"] == "learn" else float(row["tau"])
        return Anchor(arm, transform=AnchorTransform(np.load(kmeans_path(dim)), tau, mu))
    transform = AnchorTransform.load(tpath)
    if base in ("anchor", "anchor-rand"):
        return Anchor(arm, transform=transform)
    if base in ("linear-euclid", "linear-cos"):
        return Linear(arm, B=transform.B, mu=mu, metric=base.split("-")[1].replace("euclid", "euclidean").replace("cos", "cosine"))
    raise ValueError(f"unknown arm {arm}")


def per_query(ranking: np.ndarray, split) -> tuple[list[str], np.ndarray]:
    qids, values = [], []
    for r, q in zip(ranking, split.qids):
        m = ir_metrics([r], [q], split.qrels, split.doc_ids)
        if m.get("queries"):
            qids.append(q)
            values.append(m["nDCG@10"])
    return qids, np.array(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--no-followups", action="store_true")
    args = parser.parse_args()

    rows = read(ANCHORS / "results.csv") + ([] if args.no_followups else read(ANCHORS / "results_followups.csv"))
    chosen = selected(rows)
    perq_rows, boot_rows = [], []
    for model in args.models:
        arms = {k: v for k, v in chosen.items() if k[0] == model}
        if not arms:
            continue
        t0 = time.perf_counter()
        pool, _, _, _, test, _ = load_data(model, "train", 42)
        tag = pool.digest()[:8]
        kmeans_path = lambda m: ANCHORS / "cache" / f"kmeans_{model}_m{m}_s42_{tag}.npy"  # noqa: E731
        scores, qids_ref = {}, None
        for (_, arm, dim), row in sorted(arms.items()):
            a = build(row, pool.vectors, kmeans_path)
            qids, v = per_query(rank(a.queries(test.queries), a.docs(test.docs)), test)
            if qids_ref is None:
                qids_ref = qids
            assert qids == qids_ref, (arm, dim)
            stored = float(row["nDCG@10"])
            if abs(v.mean() - stored) > 2e-6:
                raise AssertionError(f"{model} {arm} {dim}: recomputed {v.mean():.6f} vs stored {stored:.6f}")
            scores[(arm, dim)] = v
            setting = "|".join(x for x in (row["tau"], row["centered"], row["init"], row.get("lr") or "") if x)
            perq_rows += [{"model": model, "arm": arm, "dim": dim, "setting": setting, "qid": q, "nDCG@10": f"{x:.6f}"}
                          for q, x in zip(qids, v)]
        rng = np.random.default_rng(args.seed)
        idx = rng.integers(0, len(qids_ref), size=(args.resamples, len(qids_ref)))
        n_full = max(d for (a, d) in scores if a == "full")
        for a, b in PAIRS:
            for dim in sorted({d for (x, d) in scores if x == a}):
                db = n_full if (a, b) == ("int8", "full") else dim
                if (b, db) not in scores:
                    continue
                diff = scores[(a, dim)] - scores[(b, db)]
                boots = diff[idx].mean(axis=1)
                lo, hi = np.percentile(boots, [2.5, 97.5])
                boot_rows.append({
                    "model": model, "dim": dim, "a": a, "b": b, "mean_a": f"{scores[(a, dim)].mean():.4f}",
                    "mean_b": f"{scores[(b, db)].mean():.4f}", "diff": f"{diff.mean():+.4f}", "ci_lo": f"{lo:+.4f}",
                    "ci_hi": f"{hi:+.4f}", "share_le_0": f"{(boots <= 0).mean():.4f}",
                    "significant": int(lo > 0 or hi < 0), "queries": len(diff),
                })
        log(f"{model}: {len(scores)} arms, {time.perf_counter() - t0:.0f}s")

    for name, data in (("perquery_test.csv", perq_rows), ("bootstrap.csv", boot_rows)):
        with (ANCHORS / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for r in boot_rows:
        print(f"{r['model']:8s} {r['dim']:5d} {r['a']:>19s} - {r['b']:<14s} {r['diff']} [{r['ci_lo']}, {r['ci_hi']}]"
              + (" *" if r["significant"] else ""))


if __name__ == "__main__":
    main()
