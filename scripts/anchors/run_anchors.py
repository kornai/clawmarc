"""Anchor (Fisher–Rao) compression experiment on MLDR-en, held-out mode.

For each model (fixed 512-token chunks, no overlap, mean_tokw):

* Training pool: the training-article run (train positives, mostly out of corpus) plus every already
  embedded MLDR-en document that is not a test or dev positive (``anchor_data.py``).
* Training queries: the train queries of the training-article run (``--queries train``), or pool
  documents as surrogate queries (``--queries surrogate``, a smoke test that needs no train run).
* Dev (selection): sweep sample (4,000) plus the embedded dev positives; the dev queries whose
  positive is embedded. Test: the sweep sample and its 800 test queries. Test is never used for
  selection.

Arms (all stored as fp16 unless noted; bytes per document in the results):
``full`` (A), ``trunc-d`` (1,024-dim models: d in 768/512/256/128), ``pca-m``, ``int8``,
``anchor-kmeans`` (B, untrained), ``anchor`` (C, KL-trained), ``anchor-rand`` (C from random
anchors, at C's dev-best setting), ``linear-euclid`` / ``linear-cos`` (D, with C's trained B).

Writes ``OUT/results.csv`` (one row per arm × setting × split), ``OUT/transforms/`` (every trained
B with its training history) and ``OUT/logs/run_anchors.log``. Rows already in results.csv are
skipped, so the script can be rerun after an interruption.

Usage: run_anchors.py [--models e5 ...] [--m 128 256] [--quick]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "anchors"))
from anchor_runs import ANCHORS, MODELS, TRUNCATABLE, embedded_runs, sweep_run, topic_runs, train_run  # noqa: E402

from mintkit.anchor_train import (  # noqa: E402
    Candidates, TrainConfig, TrainPool, build_candidates, diagnostics, pick_device, random_anchors,
    spherical_kmeans, train_anchors,
)
from mintkit.anchors import AnchorTransform  # noqa: E402
from mintkit.compress import PCA, Anchor, Full, Int8, Linear, Truncate  # noqa: E402
from mintkit.retrieve.metrics import ir_metrics  # noqa: E402

FIELDS = (
    "model", "arm", "dim", "bytes_per_doc", "tau", "centered", "init", "trained", "split", "queries",
    "nDCG@10", "MRR@10", "R@1", "R@10", "R@100", "overlap@10", "overlap@100",
    "selected_epoch", "train_seconds", "transform", "mode", "train_queries",
)
TAUS = (0.025, 0.05, 0.1, 0.2, 0.5)


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line, flush=True)
    with (ANCHORS / "logs" / "run_anchors.log").open("a") as stream:
        stream.write(line + "\n")


# ---------------------------------------------------------------------------------------- data


@dataclass
class Split:
    """An evaluation index and its queries."""
    name: str
    docs: np.ndarray
    doc_ids: list[str]
    queries: np.ndarray
    qids: list[str]
    qrels: dict[str, dict[str, int]]


def read_ids(name: str) -> list[str]:
    return (ANCHORS / "sets" / name).read_text().split()


def load_data(model: str, queries_mode: str, seed: int):
    excluded = frozenset(read_ids("excluded.txt"))
    # pool: training-article run first, then the embedded runs; first copy of an id wins
    vectors, ids, seen = [], [], set()
    train = train_run(model)
    sources = ([train] if train else []) + embedded_runs(model)
    dup_cos = []
    first = {}
    for run in sources:
        Z, run_ids = run.docs()
        keep = []
        for row, doc in enumerate(run_ids):
            if doc in excluded:
                continue
            if doc in seen:
                if doc in first:
                    dup_cos.append(float(first[doc] @ Z[row]))
                continue
            seen.add(doc)
            keep.append(row)
            if run.name == "train":
                first[doc] = Z[row]
        vectors.append(Z[keep])
        ids.extend(run_ids[i] for i in keep)
    pool = TrainPool(np.vstack(vectors), ids, excluded)
    info = {"pool": len(pool), "pool_from_train_run": len(first), "duplicates_cos_min": min(dup_cos) if dup_cos else None}

    # train queries
    if queries_mode == "train":
        if train is None:
            raise SystemExit(f"no training-article run for {model}: run scripts/anchors/mint_train.sh")
        Q, qids, _ = train.queries()
    else:  # surrogate: random pool documents as queries (excluded from nothing else; smoke test only)
        rng = np.random.default_rng(seed)
        rows = rng.choice(len(pool), size=min(5000, len(pool) // 4), replace=False)
        Q, qids = pool.vectors[rows], [f"sur:{pool.ids[r]}" for r in rows]
    info["train_queries"] = len(qids)

    # test: sweep sample
    sweep = sweep_run(model)
    D, D_ids = sweep.docs()
    Qt, Qt_ids, _ = sweep.queries()
    test = Split("test", D, D_ids, Qt, Qt_ids, {q: {d: 1 for d in ds} for q, ds in sweep.qrels().items()})

    # dev: sweep sample + embedded dev positives; dev queries from the topic runs
    dev_set = set(read_ids("dev_qids.txt"))
    dev_docs, dev_doc_ids = [D], list(D_ids)
    have = set(D_ids)
    dq, dq_ids, dqrels = [], [], {}
    for run in topic_runs(model):
        rels = run.qrels()
        Qr, Qr_ids, _ = run.queries()
        Zr, Zr_ids = run.docs()
        wanted = {d for q, ds in rels.items() if q in dev_set for d in ds}
        rows = [i for i, d in enumerate(Zr_ids) if d in wanted and d not in have]
        dev_docs.append(Zr[rows])
        dev_doc_ids.extend(Zr_ids[i] for i in rows)
        have.update(Zr_ids[i] for i in rows)
        for i, q in enumerate(Qr_ids):
            if q in dev_set and q not in dqrels:
                dq.append(Qr[i])
                dq_ids.append(q)
                dqrels[q] = {d: 1 for d in rels[q]}
    dev = Split("dev", np.vstack(dev_docs), dev_doc_ids, np.vstack(dq), dq_ids, dqrels)
    info.update(dev_docs=len(dev_doc_ids), dev_queries=len(dq_ids), test_docs=len(D_ids), test_queries=len(Qt_ids))
    return pool, Q, qids, dev, test, info


# ---------------------------------------------------------------------------------- evaluation


def rank(Qv: np.ndarray, Dv: np.ndarray, k: int = 100) -> np.ndarray:
    S = Qv @ Dv.T
    k = min(k, S.shape[1])
    part = np.argpartition(-S, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(S, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def metrics(ranking: np.ndarray, split: Split, reference: np.ndarray | None) -> dict[str, float]:
    out = ir_metrics(ranking, split.qids, split.qrels, split.doc_ids)
    gold = [{d for d in split.qrels.get(q, {})} for q in split.qids]
    hits1 = [split.doc_ids[r[0]] in g for r, g in zip(ranking, gold) if g]
    out["R@1"] = float(np.mean(hits1))
    if reference is not None:
        for k in (10, 100):
            out[f"overlap@{k}"] = float(np.mean([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(ranking, reference)]))
    return out


class Results:
    def __init__(self, path: Path):
        self.path = path
        self.done = set()
        if path.is_file():
            with path.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    self.done.add(self.key(row))

    @staticmethod
    def key(row) -> tuple:
        return tuple(str(row.get(k, "")) for k in ("model", "arm", "dim", "tau", "centered", "init", "trained", "split", "mode"))

    def has(self, **row) -> bool:
        return self.key({k: v for k, v in row.items()}) in self.done

    def add(self, row: dict) -> None:
        new = not self.path.is_file()
        with self.path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in row.items()})
        self.done.add(self.key({k: str(v) for k, v in row.items()}))


def fmt(v) -> str:
    return "" if v is None else (f"{v:g}" if isinstance(v, float) else str(v))


# ---------------------------------------------------------------------------------------- main


def run_model(model: str, args, results: Results) -> None:
    t0 = time.perf_counter()
    pool, Q, qids, dev, test, info = load_data(model, args.queries, args.seed)
    mode = "heldout" if args.queries == "train" else "heldout-surrogate"
    n = pool.vectors.shape[1]
    log(f"{model}: n={n} {json.dumps(info)} ({time.perf_counter() - t0:.0f}s)")
    device = pick_device()
    splits = (dev, test)
    full = Full("full", n=n)
    reference = {s.name: rank(full.queries(s.queries), full.docs(s.docs)) for s in splits}
    base = {"model": model, "mode": mode, "train_queries": len(qids)}

    def evaluate(arm, *, tau=None, centered=None, init=None, trained=False, extra=None):
        for split in splits:
            row = {**base, "arm": arm.name, "dim": arm.dim - (arm.name == "linear-euclid"), "tau": fmt(tau),
                   "centered": fmt(centered), "init": fmt(init), "trained": int(trained), "split": split.name}
            if results.has(**{k: str(v) for k, v in row.items()}):
                continue
            ranking = rank(arm.queries(split.queries), arm.docs(split.docs))
            m = metrics(ranking, split, reference[split.name])
            results.add({**row, "bytes_per_doc": arm.bytes_per_doc, **m, **(extra or {})})
            if split.name == "test":
                log(f"  {arm.name:14s} dim {row['dim']:4d} tau {row['tau']:>6s} c={row['centered']:1s} init={row['init']:6s} "
                    f"test nDCG@10 {m['nDCG@10']:.4f} R@100 {m['R@100']:.3f} ov@10 {m['overlap@10']:.3f}")

    # --- baselines
    evaluate(full)
    evaluate(Int8.fit(pool.vectors))
    dims = [d for d in (768, 512, 256, 128) if d < n]
    if model in TRUNCATABLE:
        for d in dims:
            evaluate(Truncate("trunc", d=d))
    for d in dims:
        evaluate(PCA.fit(pool.vectors, d))

    # --- anchors
    tag = pool.digest()[:8]
    cand_path = ANCHORS / "cache" / f"candidates_{model}_{mode}_{tag}.npz"
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    if cand_path.is_file():
        cands = Candidates.load(cand_path)
        assert len(cands.rows) == len(Q)
    else:
        t = time.perf_counter()
        cands = build_candidates(Q, pool, seed=args.seed, device=device)
        cands.save(cand_path)
        log(f"  candidates {cands.rows.shape} in {time.perf_counter() - t:.0f}s")
    pool.check(cands.rows)
    mu = pool.vectors.mean(axis=0).astype(np.float32)
    rng = np.random.default_rng(args.seed)
    diag_rows = rng.choice(len(pool), size=min(4000, len(pool)), replace=False)

    def dev_score(transform):
        arm = Anchor("anchor", transform=transform)
        return metrics(rank(arm.queries(dev.queries), arm.docs(dev.docs)), dev, None)["nDCG@10"]

    taus = list(args.taus) + (["learn"] if args.learn_tau else [])
    for m in args.m:
        kpath = ANCHORS / "cache" / f"kmeans_{model}_m{m}_s{args.seed}_{tag}.npy"
        if kpath.is_file():
            B0 = np.load(kpath)
        else:
            t = time.perf_counter()
            B0, kinfo = spherical_kmeans(pool.vectors, m, seed=args.seed, device=device)
            np.save(kpath, B0)
            log(f"  kmeans m={m}: {kinfo} in {time.perf_counter() - t:.0f}s")
        for centered in args.centered:
            for tau in taus:
                tau0 = 0.1 if tau == "learn" else tau
                untrained = AnchorTransform(B0, tau0, mu if centered else None)
                if tau != "learn":
                    evaluate(Anchor("anchor-kmeans", transform=untrained), tau=tau, centered=centered, init="kmeans",
                             extra={"transform": ""})
                name = f"{model}_{mode}_m{m}_tau{tau}_c{centered}_kmeans"
                tpath = ANCHORS / "transforms" / name
                if not tpath.with_name(tpath.name + ".json").is_file():
                    cfg = TrainConfig(tau=tau0, learn_tau=tau == "learn", centered=bool(centered), seed=args.seed,
                                      epochs=args.epochs, patience=args.patience)
                    log(f"  train {name} on {device}")
                    t = time.perf_counter()
                    trained, hist = train_anchors(B0, Q, pool, cands, cfg, mu=mu, dev_score=dev_score,
                                                  diag_rows=diag_rows, device=device, log=log if args.verbose else None,
                                                  meta={"model": model, "mode": mode, "init": "kmeans", "tau_setting": str(tau)})
                    trained.meta["train_seconds"] = time.perf_counter() - t
                    trained.meta["diagnostics"] = diagnostics(trained, pool.vectors[diag_rows])
                    trained.save(tpath)
                    tpath.with_name(tpath.name + ".history.json").write_text(json.dumps(hist, indent=1) + "\n")
                trained = AnchorTransform.load(tpath)
                extra = {"selected_epoch": trained.meta.get("selected_epoch"),
                         "train_seconds": round(trained.meta.get("train_seconds", 0), 1), "transform": tpath.name}
                evaluate(Anchor("anchor", transform=trained), tau=tau, centered=centered, init="kmeans", trained=True, extra=extra)
                mu_d = mu if centered else None
                evaluate(Linear("linear-euclid", B=trained.B, mu=mu_d, metric="euclidean"), tau=tau, centered=centered,
                         init="kmeans", trained=True, extra=extra)
                evaluate(Linear("linear-cos", B=trained.B, mu=mu_d, metric="cosine"), tau=tau, centered=centered,
                         init="kmeans", trained=True, extra=extra)
        # C-rand at C's dev-best setting
        best = best_dev(results.path, model, m, mode)
        if best:
            tau, centered = best
            tau0 = 0.1 if tau == "learn" else float(tau)
            name = f"{model}_{mode}_m{m}_tau{tau}_c{centered}_random"
            tpath = ANCHORS / "transforms" / name
            if not tpath.with_name(tpath.name + ".json").is_file():
                cfg = TrainConfig(tau=tau0, learn_tau=tau == "learn", centered=bool(int(centered)), seed=args.seed,
                                  epochs=args.epochs, patience=args.patience)
                log(f"  train {name} on {device}")
                t = time.perf_counter()
                trained, hist = train_anchors(random_anchors(m, n, args.seed), Q, pool, cands, cfg, mu=mu,
                                              dev_score=dev_score, device=device,
                                              meta={"model": model, "mode": mode, "init": "random", "tau_setting": tau})
                trained.meta["train_seconds"] = time.perf_counter() - t
                trained.save(tpath)
                tpath.with_name(tpath.name + ".history.json").write_text(json.dumps(hist, indent=1) + "\n")
            trained = AnchorTransform.load(tpath)
            evaluate(Anchor("anchor-rand", transform=trained), tau=tau, centered=centered, init="random", trained=True,
                     extra={"selected_epoch": trained.meta.get("selected_epoch"),
                            "train_seconds": round(trained.meta.get("train_seconds", 0), 1), "transform": tpath.name})
    log(f"{model}: done in {time.perf_counter() - t0:.0f}s")


def best_dev(path: Path, model: str, m: int, mode: str):
    """(tau, centered) of the trained anchor arm with the best dev nDCG@10."""
    with path.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["model"] == model and r["arm"] == "anchor"
                and r["dim"] == str(m) and r["split"] == "dev" and r["mode"] == mode]
    if not rows:
        return None
    r = max(rows, key=lambda r: float(r["nDCG@10"]))
    return r["tau"], r["centered"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--m", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--taus", nargs="+", type=float, default=list(TAUS))
    parser.add_argument("--no-learn-tau", dest="learn_tau", action="store_false")
    parser.add_argument("--centered", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--queries", choices=["train", "surrogate"], default="train")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results", type=Path, default=ANCHORS / "results.csv")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    (ANCHORS / "logs").mkdir(parents=True, exist_ok=True)
    results = Results(args.results)
    for model in args.models:
        run_model(model, args, results)


if __name__ == "__main__":
    main()
