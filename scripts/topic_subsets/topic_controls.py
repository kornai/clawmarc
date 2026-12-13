"""Random-distractor controls for the same-topic MLDR-en sweep (scripts/topic_subsets/sweep_topics.sh controls).

A topic's control has the same queries and relevant articles as the topic collection and the same
size, but its other documents are random corpus articles instead of same-topic ones. Nothing is
embedded: the relevant articles' vectors come from the topic run, the distractors' vectors from the
chunking sweep's mldr-en run of the same model and group (REFERENCE/runs/mldr-en/<model>/<group>).

The distractor pool is the reference sample's random documents (its ids.txt minus the relevant
articles of its test queries: 3,200 of 4,000), with any article that is also in the topic sample
left out. It is shuffled once with a fixed seed, the same for every topic, and each control takes
the first N - Q of it (N topic documents, Q relevant articles).

Both collections are scored by this script with the same code: dense retrieval with exact cosine
over the float32 vectors, BM25 and TF-IDF (mintkit's implementations) on the runs' full texts, and
mintkit's IR metrics plus Hit@1. The topic numbers are checked against the run's own `mintkit eval`.

Input on stdin: lines "dataset model group run_dir", as printed by sweep_topics.sh complete_runs.
Writes under SWEEP/controls/:

  <dataset>/ids.txt, summary.json   the control's documents (relevant articles first)
  <dataset>/<model>.<group>.tsv     metrics and per-query ranks of one run (all its outputs)
  <dataset>/lexical.tsv             the same for BM25 and TF-IDF (model-independent)
  retrieval.csv                     every metrics row, topic and control side by side
  ranks.tsv                         every query's rank of its relevant article, topic vs control

With --dim N the dense scores use the first N components of the wider models' document and query vectors,
L2-normalised again, written to SWEEP/controls_dN/ (lexical baselines and narrower models are skipped).

A run is skipped when its file exists (FORCE=1 redoes it). retrieval.csv and ranks.tsv are rebuilt
from all per-run files every time.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

from mintkit.retrieve.metrics import ir_metrics, lexical_rankings
from mintkit.sources._io import read_qrels_tsv

POOL_SEED = 20261212
METRICS = ("MRR@10", "nDCG@10", "R@10", "R@100", "Hit@1")
# Recorded config that must agree between a topic run and its reference run for the vectors to mix.
SAME_CONFIG = ("model_revision", "precision", "seed")


def ids_tsv(path: Path) -> list[str]:
    with path.open(encoding="utf-8", newline="") as stream:
        return [row["doc_id"] for row in csv.DictReader(stream, delimiter="\t")]


def lines(path: Path) -> list[str]:
    return [value for line in path.read_text(encoding="utf-8").splitlines() if (value := line.strip())]


def latest_complete(parent: Path) -> Path | None:
    for manifest in sorted(parent.glob("*/manifest.json"), reverse=True):
        if json.loads(manifest.read_text(encoding="utf-8")).get("status") == "complete":
            return manifest.parent
    return None


def output_key(output: dict) -> tuple[str, str]:
    """Identify an output across runs: chunker hash (or default) and reduction hash."""
    return output.get("chunker_sha256") or "default", output["reduction_sha256"]


def vector_outputs(run_dir: Path, model: str) -> dict[tuple[str, str], tuple[str, dict]]:
    """key -> (label, manifest entry) for every output with a full-width float32 matrix."""
    run = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    found = {}
    for label, output in run["outputs"][model]["reductions"].items():
        if (run_dir / "vectors" / model / label / "docs.f32.npy").is_file():
            found[output_key(output)] = label, output
    return found


def check_compatible(topic: Path, reference: Path, model: str) -> None:
    """Refuse to mix vectors of runs whose model or encoding settings differ."""
    a, b = (json.loads((d / "manifest.json").read_text(encoding="utf-8")) for d in (topic, reference))
    ca, cb = a["config"], b["config"]
    differ = [key for key in SAME_CONFIG if ca.get(key) != cb.get(key)]
    if str(ca.get("model_specs", {}).get(model)) != str(cb.get("model_specs", {}).get(model)):
        differ.append("model_specs")
    if ca.get("precisions", {}).get(model) != cb.get("precisions", {}).get(model):
        differ.append("precisions")
    if a["outputs"][model]["model"] != b["outputs"][model]["model"]:
        differ.append("model")
    if differ:
        raise ValueError(f"{topic} and {reference} differ in {', '.join(differ)}; their vectors cannot be mixed")


def full_ranks(scores: np.ndarray, relevant: np.ndarray) -> np.ndarray:
    """1-based rank of each query's relevant row (ties count against it)."""
    own = scores[np.arange(len(scores)), relevant]
    return 1 + (scores > own[:, None]).sum(axis=1)


def score(rankings, ranks: np.ndarray, qids: list[str], qrels, ids: list[str]) -> dict[str, float]:
    metrics = ir_metrics(rankings, qids, qrels, ids)
    return {**{key: metrics[key] for key in METRICS[:4]}, "Hit@1": float(np.mean(ranks == 1))}


def dense(queries: np.ndarray, matrix: np.ndarray, relevant: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Top-100 ordinals and relevant-article ranks for exact cosine retrieval."""
    docs = np.asarray(matrix, dtype=np.float32)
    docs = docs / np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-12)
    scores = queries @ docs.T
    k = min(100, docs.shape[0])
    top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(top, np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1, kind="stable"), axis=1)
    return order, full_ranks(scores, relevant)


class Topic:
    """A topic sample, its control documents and its judgments."""

    def __init__(self, sweep: Path, reference: Path, dataset: str, controls: str = "controls") -> None:
        sample = sweep / "samples" / dataset
        self.dataset = dataset
        self.summary = json.loads((sample / "summary.json").read_text(encoding="utf-8"))
        self.ids = lines(sample / "ids.txt")
        self.split = {row["qid"]: row.get("split", "") for row in map(json.loads, lines(sample / "queries.jsonl"))}
        qrels = read_qrels_tsv(sample / "qrels.tsv")
        self.relevant = {qid: doc for qid, judged in qrels.items() for doc, grade in judged.items() if grade > 0}
        positives = [doc for doc in self.ids if doc in set(self.relevant.values())]

        ref_sample = reference / "samples" / "mldr-en"
        ref_positives = {row.split("\t")[1] for row in lines(ref_sample / "qrels.tsv")}
        pool = [doc for doc in lines(ref_sample / "ids.txt") if doc not in ref_positives]
        random.Random(POOL_SEED).shuffle(pool)  # one order for every topic
        in_topic = set(self.ids)
        kept = [doc for doc in pool if doc not in in_topic]
        need = len(self.ids) - len(positives)
        if need > len(kept):
            raise ValueError(f"{dataset}: the pool has {len(kept)} usable distractors, {need} needed")
        self.distractors = kept[:need]
        self.control_ids = positives + self.distractors

        out = sweep / controls / dataset
        out.mkdir(parents=True, exist_ok=True)
        (out / "ids.txt").write_text("".join(f"{doc}\n" for doc in self.control_ids), encoding="utf-8")
        (out / "summary.json").write_text(json.dumps({
            "dataset": dataset, "topic": self.summary.get("topic"), "documents": len(self.control_ids),
            "positives": len(positives), "distractors": need, "pool": len(pool),
            "pool_in_topic_sample_omitted": len(pool) - len(kept), "pool_seed": POOL_SEED,
            "pool_source": str(ref_sample),
        }, indent=2) + "\n", encoding="utf-8")
        self.out = out


def write_rows(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))  # metric and rank rows share one file
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, delimiter="\t", restval="")
        writer.writeheader()
        writer.writerows(rows)


def evaluate_pair(topic: Topic, qids: list[str], name: tuple[str, str, str, str, str],
                  rank_topic, rank_control, rankings_topic, rankings_control) -> list[dict]:
    """Rows for one (model, output or lexical method): two metric rows and one rank row per query."""
    dataset, model, group, label, method = name
    qrels = {qid: {topic.relevant[qid]: 1} for qid in qids}
    rows = []
    for collection, rankings, ranks, ids in (("topic", rankings_topic, rank_topic, topic.ids),
                                             ("control", rankings_control, rank_control, topic.control_ids)):
        rows.append({"kind": "metrics", "dataset": dataset, "model": model, "group": group, "label": label,
                     "method": method, "collection": collection, "documents": len(ids), "queries": len(qids),
                     **score(rankings, ranks, qids, qrels, ids)})
    for qid, a, b in zip(qids, rank_topic, rank_control, strict=True):
        rows.append({"kind": "rank", "dataset": dataset, "model": model, "group": group, "label": label,
                     "method": method, "qid": qid, "split": topic.split.get(qid, ""),
                     "rank_topic": int(a), "rank_control": int(b)})
    return rows


def run_queries(run_dir: Path, model: str, topic: Topic) -> tuple[list[str], np.ndarray]:
    queries = [json.loads(line) for line in lines(run_dir / "queries.jsonl")]
    qids = [q["qid"] for q in queries]
    path = run_dir / "queries" / f"{model}.f32.npy"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing: run the eval phase first")
    vectors = np.load(path, allow_pickle=False).astype(np.float32)
    if len(vectors) != len(qids):
        raise ValueError(f"{path}: {len(vectors)} vectors for {len(qids)} queries")
    missing = [qid for qid in qids if qid not in topic.relevant]
    if missing or len(qids) != len(topic.relevant):
        raise ValueError(f"{run_dir}: run queries differ from the topic sample's ({len(qids)} vs {len(topic.relevant)})")
    return qids, vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def mintkit_check(run_dir: Path, model: str, label: str, mrr: float) -> str:
    """Compare this script's topic MRR@10 with the run's own `mintkit eval` result."""
    path = run_dir / "eval" / model / label / "results.json"
    if not path.is_file():
        return "no mintkit eval"
    for record in json.loads(path.read_text(encoding="utf-8"))["results"]:
        if record["k"] == 10 and not record["synthetic"]:
            return f"mintkit MRR@10 {record['metrics']['MRR@10']:.4f} (diff {mrr - record['metrics']['MRR@10']:+.4f})"
    return "no mintkit k=10 record"


def truncate(x: np.ndarray, dim: int | None) -> np.ndarray:
    """First DIM components of each row, L2-normalised again (unchanged without DIM)."""
    if dim is None:
        return x
    x = np.array(x[:, :dim], dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def control_run(topic: Topic, model: str, group: str, run_dir: Path, reference: Path, dim: int | None = None) -> list[dict]:
    ref_dir = latest_complete(reference / "runs" / "mldr-en" / model / group)
    if ref_dir is None:
        raise FileNotFoundError(f"no complete reference run in {reference}/runs/mldr-en/{model}/{group}")
    check_compatible(run_dir, ref_dir, model)
    qids, queries = run_queries(run_dir, model, topic)
    if dim is not None and queries.shape[1] <= dim:
        return []
    queries = truncate(queries, dim)
    ours, theirs = vector_outputs(run_dir, model), vector_outputs(ref_dir, model)
    rows = []
    for key, (label, _) in sorted(ours.items(), key=lambda item: item[1][0]):
        if key not in theirs:
            print(f"  {topic.dataset} {model} {group} {label}: no matching output in {ref_dir.name}, skipped", flush=True)
            continue
        ref_label = theirs[key][0]
        t_ids = ids_tsv(run_dir / "vectors" / model / label / "docs.ids.tsv")
        r_ids = ids_tsv(ref_dir / "vectors" / model / ref_label / "docs.ids.tsv")
        t_matrix = np.load(run_dir / "vectors" / model / label / "docs.f32.npy", mmap_mode="r")
        r_matrix = np.load(ref_dir / "vectors" / model / ref_label / "docs.f32.npy", mmap_mode="r")
        t_row, r_row = {d: i for i, d in enumerate(t_ids)}, {d: i for i, d in enumerate(r_ids)}
        if set(t_ids) != set(topic.ids):
            raise ValueError(f"{run_dir} {label}: vectors cover {len(t_ids)} documents, the sample {len(topic.ids)}")
        topic_matrix = truncate(np.asarray(t_matrix[[t_row[d] for d in topic.ids]]), dim)
        n_pos = len(topic.control_ids) - len(topic.distractors)
        control_matrix = truncate(np.concatenate([
            np.asarray(t_matrix[[t_row[d] for d in topic.control_ids[:n_pos]]]),
            np.asarray(r_matrix[[r_row[d] for d in topic.distractors]]),
        ]), dim)
        t_pos, c_pos = {d: i for i, d in enumerate(topic.ids)}, {d: i for i, d in enumerate(topic.control_ids)}
        top_t, rank_t = dense(queries, topic_matrix, np.array([t_pos[topic.relevant[q]] for q in qids]))
        top_c, rank_c = dense(queries, control_matrix, np.array([c_pos[topic.relevant[q]] for q in qids]))
        pair = evaluate_pair(topic, qids, (topic.dataset, model, group, label, "dense"), rank_t, rank_c, top_t, top_c)
        t, c = pair[0], pair[1]
        print(f"  {topic.dataset} {model} {group} {label}: MRR@10 topic {t['MRR@10']:.4f} control {c['MRR@10']:.4f}"
              f" | Hit@1 {t['Hit@1']:.3f} {c['Hit@1']:.3f} | {mintkit_check(run_dir, model, label, t['MRR@10']) if dim is None else f'dim {dim}'}", flush=True)
        rows += pair
    return rows


def texts(run_dir: Path, model: str) -> dict[str, str]:
    path = run_dir / "text" / f"{model}.jsonl"
    with path.open(encoding="utf-8") as stream:
        return {doc["doc_id"]: doc["text"] for doc in map(json.loads, stream)}


def control_lexical(topic: Topic, model: str, group: str, run_dir: Path, reference: Path) -> list[dict]:
    ref_dir = latest_complete(reference / "runs" / "mldr-en" / model / group)
    if ref_dir is None:
        raise FileNotFoundError(f"no complete reference run for {model}/{group}")
    ours, theirs = texts(run_dir, model), texts(ref_dir, model)
    pool_text = {d: theirs[d] for d in topic.distractors}
    queries = [json.loads(line) for line in lines(run_dir / "queries.jsonl")]
    qids, query_texts = [q["qid"] for q in queries], [q["text"] for q in queries]
    collections = []
    for ids in (topic.ids, topic.control_ids):
        docs = [ours.get(d, pool_text.get(d)) for d in ids]
        if any(text is None for text in docs):
            raise ValueError(f"{topic.dataset}: full text missing for some documents")
        rankings = lexical_rankings(docs, query_texts, len(ids))  # full rankings, for the ranks
        position = {d: i for i, d in enumerate(ids)}
        relevant = [position[topic.relevant[q]] for q in qids]
        ranks = {name: np.array([int(np.where(r == rel)[0][0]) + 1 for r, rel in zip(ranked, relevant, strict=True)])
                 for name, ranked in rankings.items()}
        collections.append((rankings, ranks))
    rows = []
    for method in ("bm25", "tfidf"):
        (rt, kt), (rc, kc) = collections
        rows += evaluate_pair(topic, qids, (topic.dataset, "-", "-", f"full text ({model} {group})", method),
                              kt[method], kc[method], [r[:100] for r in rt[method]], [r[:100] for r in rc[method]])
    t, c = rows[0], rows[1]
    print(f"  {topic.dataset} bm25: MRR@10 topic {t['MRR@10']:.4f} control {c['MRR@10']:.4f}", flush=True)
    return rows


def collect(controls: Path) -> None:
    metrics, ranks = [], []
    for path in sorted(controls.glob("*/*.tsv")):
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                (metrics if row["kind"] == "metrics" else ranks).append(row)
    if not metrics:
        return
    keys = ("dataset", "model", "group", "label", "method", "collection", "documents", "queries", *METRICS)
    with (controls / "retrieval.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(metrics)
    keys = ("dataset", "model", "group", "label", "method", "qid", "split", "rank_topic", "rank_control")
    with (controls / "ranks.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, keys, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ranks)
    print(f"wrote {controls}/retrieval.csv ({len(metrics)} rows) and ranks.tsv ({len(ranks)} rows)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--dim", type=int, help="truncate wider vectors to DIM components and re-normalise")
    args = parser.parse_args()
    force = bool(os.environ.get("FORCE"))
    controls = "controls" if args.dim is None else f"controls_d{args.dim}"
    topics: dict[str, Topic] = {}
    failures = 0
    for line in sys.stdin:
        if not line.strip():
            continue
        dataset, model, group, run_dir = line.split()
        run_dir = Path(run_dir)
        try:
            topic = topics.get(dataset) or topics.setdefault(dataset, Topic(args.sweep, args.reference, dataset, controls))
            path = topic.out / f"{model}.{group}.tsv"
            if path.exists() and not force:
                print(f"skip {dataset} {model} {group} (done)")
            else:
                rows = control_run(topic, model, group, run_dir, args.reference, args.dim)
                if rows:
                    write_rows(path, rows)
            lexical = topic.out / "lexical.tsv"
            if args.dim is None and (not lexical.exists() or (force and not getattr(topic, "lexical_done", False))):
                write_rows(lexical, control_lexical(topic, model, group, run_dir, args.reference))
                topic.lexical_done = True
        except Exception as exc:  # one bad run should not stop the others
            failures += 1
            print(f"FAILED {dataset} {model} {group}: {exc}", flush=True)
    collect(args.sweep / controls)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
