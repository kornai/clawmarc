"""Follow-up experiments E2 and E3 (Blackboard/dim_red/CLAUDE_anchor_followups_plan_20261213.md).

* **E2** ``linear-pca``: a linear projection ``v(z) = W (z - mu)`` scored by cosine, initialised at
  the top-m PCA components (epoch 0 is exactly the PCA arm, asserted on dev) and trained with the
  anchors' distillation objective (:func:`mintkit.anchor_train.train_linear`). Grid: m × lr.
* **E3** longer training of the anchors (C, k-means init) at the ``--top`` best dev settings
  (tau, centering) of the main grid, with ``--epochs`` / ``--patience`` (default 200 / 20, the
  main grid had 60 / 10). Arms ``anchor-e200`` and the linear read-outs ``linear-euclid-e200``,
  ``linear-cos-e200`` from the new B.

Same data, pool, cached candidates and k-means as ``run_anchors.py`` (which must have run for the
model). Results go to ``OUT/results_followups.csv`` (the main ``results.csv`` is untouched), with
the extra columns ``epochs``, ``patience`` and ``lr``; resumable. Waits for a free GPU.

Usage: run_followups.py [--e2-models ...] [--e3-models ...] [--skip-e2] [--skip-e3]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "anchors"))
from anchor_runs import ANCHORS, MODELS  # noqa: E402
from run_anchors import FIELDS, fmt, load_data, metrics, rank  # noqa: E402

from mintkit.anchor_train import Candidates, TrainConfig, pick_device, train_anchors, train_linear  # noqa: E402
from mintkit.anchors import AnchorTransform  # noqa: E402
from mintkit.compress import PCA, Anchor, Full, Linear  # noqa: E402

FOLLOWUP_FIELDS = FIELDS + ("epochs", "patience", "lr")
KEY = ("model", "arm", "dim", "tau", "centered", "init", "split", "mode", "epochs", "lr")


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line, flush=True)
    with (ANCHORS / "logs" / "run_followups.log").open("a") as stream:
        stream.write(line + "\n")


class Results:
    def __init__(self, path: Path):
        self.path, self.done = path, set()
        if path.is_file():
            with path.open(newline="") as stream:
                self.done = {tuple(r[k] for k in KEY) for r in csv.DictReader(stream)}

    def has(self, row: dict) -> bool:
        return tuple(str(row.get(k, "")) for k in KEY) in self.done

    def add(self, row: dict) -> None:
        new = not self.path.is_file()
        with self.path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, FOLLOWUP_FIELDS, extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in row.items()})
        self.done.add(tuple(str(row.get(k, "")) for k in KEY))


def wait_gpu(min_free_mb: int) -> str:
    waited = 0
    while (device := pick_device(min_free_mb)) != "cuda":
        if waited % 600 == 0:
            log(f"  waiting for {min_free_mb} MB of free GPU memory")
        time.sleep(30)
        waited += 30
    return device


def top_settings(model: str, m: int, k: int) -> list[tuple[str, str]]:
    """The k best (tau, centered) of the main grid's trained anchors on dev."""
    with (ANCHORS / "results.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["model"] == model and r["arm"] == "anchor" and r["dim"] == str(m)
                and r["split"] == "dev" and r["mode"] == "heldout" and r["init"] == "kmeans"]
    rows.sort(key=lambda r: -float(r["nDCG@10"]))
    return [(r["tau"], r["centered"]) for r in rows[:k]]


def save_linear(arm: PCA, hist: list, path: Path) -> None:
    np.savez(path.with_name(path.name + ".npz"), W=arm.components, mu=arm.mean)
    path.with_name(path.name + ".json").write_text(json.dumps(arm.params, indent=1, default=str) + "\n")
    path.with_name(path.name + ".history.json").write_text(json.dumps(hist, indent=1) + "\n")


def load_linear(path: Path) -> PCA:
    with np.load(path.with_name(path.name + ".npz")) as data:
        W, mu = data["W"], data["mu"]
    params = json.loads(path.with_name(path.name + ".json").read_text())
    return PCA("linear-pca", params, mean=mu, components=W)


def run_model(model: str, args, results: Results, do_e2: bool, do_e3: bool) -> None:
    t0 = time.perf_counter()
    pool, Q, qids, dev, test, info = load_data(model, "train", args.seed)
    mode = "heldout"
    n = pool.vectors.shape[1]
    tag = pool.digest()[:8]
    cand_path = ANCHORS / "cache" / f"candidates_{model}_{mode}_{tag}.npz"
    if not cand_path.is_file():
        raise SystemExit(f"{cand_path} missing: run run_anchors.py for {model} first")
    cands = Candidates.load(cand_path)
    assert len(cands.rows) == len(Q)
    pool.check(cands.rows)
    mu = pool.vectors.mean(axis=0).astype(np.float32)
    log(f"{model}: n={n} pool={len(pool)} train queries={len(Q)} ({time.perf_counter() - t0:.0f}s)")
    splits = (dev, test)
    full = Full("full", n=n)
    reference = {s.name: rank(full.queries(s.queries), full.docs(s.docs)) for s in splits}
    base = {"model": model, "mode": mode, "train_queries": len(qids), "epochs": args.epochs, "patience": args.patience}

    def evaluate(arm, *, tau="", centered="", init="", lr="", extra=None):
        dim = arm.dim - (isinstance(arm, Linear) and arm.metric == "euclidean")
        for split in splits:
            row = {**base, "arm": arm.name, "dim": dim, "tau": fmt(tau), "centered": fmt(centered), "init": init,
                   "trained": 1, "split": split.name, "lr": fmt(lr)}
            if results.has(row):
                continue
            m = metrics(rank(arm.queries(split.queries), arm.docs(split.docs)), split, reference[split.name])
            results.add({**row, "bytes_per_doc": arm.bytes_per_doc, **m, **(extra or {})})
            if split.name == "test":
                log(f"  {arm.name:18s} dim {dim:4d} tau {row['tau']:>6s} c={row['centered']:1s} lr={row['lr']:6s} "
                    f"test nDCG@10 {m['nDCG@10']:.4f} R@100 {m['R@100']:.3f} ov@10 {m['overlap@10']:.3f}")

    def dev_ndcg(arm) -> float:
        return metrics(rank(arm.queries(dev.queries), arm.docs(dev.docs)), dev, None)["nDCG@10"]

    # ---------------------------------------------------------------- E2: linear-pca
    if do_e2:
        for m in args.m:
            if m >= n:
                continue
            pca = PCA.fit(pool.vectors, m)
            pca_dev = dev_ndcg(pca)
            for lr in args.lrs:
                name = f"{model}_{mode}_m{m}_linear-pca_lr{lr:g}_e{args.epochs}"
                tpath = ANCHORS / "transforms" / name
                if not tpath.with_name(name + ".json").is_file():
                    cfg = TrainConfig(lr=lr, epochs=args.epochs, patience=args.patience, seed=args.seed)
                    device = wait_gpu(args.min_free_mb)
                    log(f"  train {name} on {device}")
                    t = time.perf_counter()
                    arm, hist = train_linear(pca.components, pca.mean, Q, pool, cands, cfg, dev_score=dev_ndcg,
                                             device=device, log=log if args.verbose else None,
                                             meta={"model": model, "mode": mode, "init": "pca"})
                    if abs(hist[0]["dev"] - pca_dev) > 1e-6:
                        raise AssertionError(f"epoch 0 is not PCA: dev {hist[0]['dev']} vs {pca_dev}")
                    arm.params["train_seconds"] = time.perf_counter() - t
                    arm.params["epochs_run"] = len(hist) - 1
                    save_linear(arm, hist, tpath)
                arm = load_linear(tpath)
                evaluate(arm, init="pca", lr=lr,
                         extra={"selected_epoch": arm.params.get("selected_epoch"),
                                "train_seconds": round(arm.params.get("train_seconds", 0), 1), "transform": name})

    # ---------------------------------------------------------------- E3: longer anchor training
    if do_e3:
        suffix = f"-e{args.epochs}"
        for m in args.m:
            B0 = np.load(ANCHORS / "cache" / f"kmeans_{model}_m{m}_s{args.seed}_{tag}.npy")
            for tau, centered in top_settings(model, m, args.top):
                tau0 = 0.1 if tau == "learn" else float(tau)
                name = f"{model}_{mode}_m{m}_tau{tau}_c{centered}_kmeans_e{args.epochs}"
                tpath = ANCHORS / "transforms" / name
                if not tpath.with_name(name + ".json").is_file():
                    cfg = TrainConfig(tau=tau0, learn_tau=tau == "learn", centered=bool(int(centered)), seed=args.seed,
                                      epochs=args.epochs, patience=args.patience)
                    device = wait_gpu(args.min_free_mb)
                    log(f"  train {name} on {device}")
                    t = time.perf_counter()
                    trained, hist = train_anchors(B0, Q, pool, cands, cfg, mu=mu,
                                                  dev_score=lambda tr: dev_ndcg(Anchor("anchor", transform=tr)),
                                                  device=device, log=log if args.verbose else None,
                                                  meta={"model": model, "mode": mode, "init": "kmeans", "tau_setting": tau})
                    trained.meta["train_seconds"] = time.perf_counter() - t
                    trained.meta["epochs_run"] = len(hist) - 1
                    trained.save(tpath)
                    tpath.with_name(name + ".history.json").write_text(json.dumps(hist, indent=1) + "\n")
                trained = AnchorTransform.load(tpath)
                extra = {"selected_epoch": trained.meta.get("selected_epoch"),
                         "train_seconds": round(trained.meta.get("train_seconds", 0), 1), "transform": name}
                mu_d = mu if int(centered) else None
                for arm in (Anchor("anchor" + suffix, transform=trained),
                            Linear("linear-euclid" + suffix, B=trained.B, mu=mu_d, metric="euclidean"),
                            Linear("linear-cos" + suffix, B=trained.B, mu=mu_d, metric="cosine")):
                    evaluate(arm, tau=tau, centered=centered, init="kmeans", extra=extra)
    log(f"{model}: done in {time.perf_counter() - t0:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--e2-models", nargs="+", default=list(MODELS))
    parser.add_argument("--e3-models", nargs="+", default=["bge-m3", "jina-v3", "qwen3"])
    parser.add_argument("--skip-e2", action="store_true")
    parser.add_argument("--skip-e3", action="store_true")
    parser.add_argument("--m", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--lrs", nargs="+", type=float, default=[1e-4, 1e-3])
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-free-mb", type=int, default=4000)
    parser.add_argument("--results", type=Path, default=ANCHORS / "results_followups.csv")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    (ANCHORS / "logs").mkdir(parents=True, exist_ok=True)
    results = Results(args.results)
    e2 = set() if args.skip_e2 else set(args.e2_models)
    e3 = set() if args.skip_e3 else set(args.e3_models)
    for model in [m for m in MODELS if m in e2 | e3]:
        run_model(model, args, results, model in e2, model in e3)


if __name__ == "__main__":
    main()
