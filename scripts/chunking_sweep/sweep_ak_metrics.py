#!/usr/bin/env python3
"""Score the chunking sweep with the metrics of AK's paper experiment (src/run_ir_experiments.py).

cranfield   The run's 225 queries and judgments. MAP, P@10 and R@100 count every
            judged document as relevant; nDCG@10 is reported twice: with AK's
            gains (the raw Cleverdon code, so 1 = complete answer counts least)
            and with mintkit's 5 - code (complete answer counts most).
newreuters  AK's 100 title queries (story ids in samples/newreuters/ak_queries.jsonl,
            headlines from the local RCV1 copy). A document
            is relevant when it shares any topic code with the query document,
            which itself is left out of the ranking. proxy-MAP and proxy-P@10.

The metric functions are imported from AK's script, so the numbers follow his
definitions exactly. Document vectors come from every run's vectors/ folder;
queries are encoded on --device (default cpu, so a running sweep keeps its GPU)
and cached in SWEEP/.ak_queries/. AK's BM25 and TF-IDF on his own document text
are added as lexical rows. Output: SWEEP/ak_metrics.csv.

    myenv/bin/python scripts/chunking_sweep/sweep_ak_metrics.py [--sweep DIR] [--device cpu]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mintkit.models import ModelSpec, resolve_models  # noqa: E402
from mintkit.operations import read_run  # noqa: E402
from mintkit.sources._io import read_qrels_tsv  # noqa: E402

FIELDS = ["dataset", "model", "group", "run_id", "label", "queries",
          "MAP", "P@10", "R@100", "nDCG@10_ak", "nDCG@10", "proxy_MAP", "proxy_P@10"]


def load_ak():
    spec = importlib.util.spec_from_file_location("ak_ir", ROOT / "src/run_ir_experiments.py")
    ak = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ak)
    return ak


def ids_of(path: Path) -> list[str]:
    with path.open(encoding="utf-8", newline="") as stream:
        return [row["doc_id"] for row in csv.DictReader(stream, delimiter="\t")]


def encode(cache: Path, config: dict, alias: str, texts: list[str], device: str) -> np.ndarray:
    """Encode queries the way mintkit eval does (query prefix, query adapter), cached by content digest."""
    model_config = config.get("model_specs", {}).get(alias)
    revision = config.get("model_revision")
    spec = ModelSpec(**model_config) if model_config else resolve_models([alias], allow_remote_code=True, revision=revision)[alias]
    digest = hashlib.sha256(json.dumps([asdict(spec), revision, texts], sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    path = cache / f"{alias}-{digest}.npy"
    if path.is_file():
        return np.load(path)
    model = spec.load(device, query=True, revision=revision)
    vectors = model.encode([spec.query_prefix + t for t in texts], normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False).astype("<f4")
    cache.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", type=Path, default=ROOT / "cards/sweep_chunking_20261208")
    parser.add_argument("--reuters", type=Path, default=ROOT / "data/newreuters/NewReuters")
    parser.add_argument("--cranfield", type=Path, default=Path("/home/vincesz/data/cranfield/cran.tar.gz"))
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    ak = load_ak()
    sweep = args.sweep
    rows = []

    # newreuters: AK's documents (topics) and queries
    nr_docs = ak.parse_newreuters(args.reuters, 5000, args.seed)
    topics = {d["id"]: d["topics"] for d in nr_docs}
    ak_queries = [json.loads(line) for line in (sweep / "samples/newreuters/ak_queries.jsonl").read_text().splitlines()]
    # ak_queries.jsonl holds story ids and topics only; the headlines come from the local RCV1 copy
    title = {d["id"]: d["title"] for d in nr_docs}
    q_texts = [title[q["qid"]] for q in ak_queries]
    proxy_queries = [{"id": q["qid"], "topics": q["topics"]} for q in ak_queries]

    # lexical rows: AK's code on AK's text
    cran_docs, cran_q, cran_qrels = ak.parse_cran(args.cranfield)
    cran_ids = [d["id"] for d in cran_docs]
    cran_text = [d.get("title", "") + " " + d.get("text", "") for d in cran_docs]
    cran_qids = sorted(cran_qrels, key=int)
    cran_qtext = [cran_q[q] for q in cran_qids]
    fixed = {q: {d: (5 - v if v > 0 else v) for d, v in r.items()} for q, r in cran_qrels.items()}
    from sklearn.feature_extraction.text import TfidfVectorizer
    tf = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    dm = tf.fit_transform(cran_text)
    cran_lexical = {"bm25": ak.bm25_matrix(cran_text, cran_qtext), "tfidf": (tf.transform(cran_qtext) @ dm.T).toarray()}
    for name, scores in cran_lexical.items():
        a, b = ak.cran_metrics(scores, cran_qids, cran_qrels, cran_ids), ak.cran_metrics(scores, cran_qids, fixed, cran_ids)
        rows.append({"dataset": "cranfield", "model": name, "group": "lexical", "label": "AK text (title twice + body)",
                     "queries": a["queries"], "MAP": a["MAP"], "P@10": a["P@10"], "R@100": a["Recall@100"],
                     "nDCG@10_ak": a["nDCG@10"], "nDCG@10": b["nDCG@10"]})
    nr_text = [d["text"] for d in nr_docs]
    tf = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)
    dm = tf.fit_transform(nr_text)
    for name, scores in (("bm25", ak.bm25_matrix(nr_text, q_texts)), ("tfidf", (tf.transform(q_texts) @ dm.T).toarray())):
        p = ak.proxy_metrics(scores, proxy_queries, nr_docs)
        rows.append({"dataset": "newreuters", "model": name, "group": "lexical", "label": "AK text (title + body)",
                     "queries": p["queries"], "proxy_MAP": p["proxy_MAP"], "proxy_P@10": p["proxy_P@10"]})
    print("lexical:", [(r["dataset"], r["model"], round(r.get("MAP") or r.get("proxy_MAP"), 4)) for r in rows], flush=True)

    cache = sweep / ".ak_queries"
    for dataset in ("cranfield", "newreuters"):
        for run_dir in sorted((sweep / "runs" / dataset).glob("*/*/*/")):
            try:
                run = read_run(run_dir)
            except (ValueError, FileNotFoundError):
                print(f"skip (incomplete): {run_dir}", flush=True)
                continue
            model, group = run_dir.parent.parent.name, run_dir.parent.name
            config = run["config"]
            if dataset == "cranfield":
                queries = [json.loads(line) for line in (run_dir / "queries.jsonl").read_text().splitlines()]
                qids = [q["qid"] for q in queries]
                graded = read_qrels_tsv(run_dir / "qrels.tsv")
                raw = {q: {d: 5 - g for d, g in r.items()} for q, r in graded.items()}
                qv = encode(cache / dataset, config, model, [q["text"] for q in queries], args.device)
            else:
                qv = encode(cache / dataset, config, model, q_texts, args.device)
            for matrix_path in sorted((run_dir / "vectors" / model).glob("**/docs.f32.npy")):
                label = str(matrix_path.parent.relative_to(run_dir / "vectors" / model))
                ids = ids_of(matrix_path.parent / "docs.ids.tsv")
                matrix = np.load(matrix_path, mmap_mode="r")
                scores = qv @ np.asarray(matrix, dtype=np.float32).T
                row = {"dataset": dataset, "model": model, "group": group, "run_id": run["run_id"], "label": label}
                if dataset == "cranfield":
                    a, b = ak.cran_metrics(scores, qids, raw, ids), ak.cran_metrics(scores, qids, graded, ids)
                    row.update({"queries": a["queries"], "MAP": a["MAP"], "P@10": a["P@10"], "R@100": a["Recall@100"],
                                "nDCG@10_ak": a["nDCG@10"], "nDCG@10": b["nDCG@10"]})
                else:
                    missing = [i for i in ids if i not in topics]
                    if missing:
                        raise ValueError(f"{run_dir}: {len(missing)} documents outside AK's sample")
                    p = ak.proxy_metrics(scores, proxy_queries, [{"id": i, "topics": topics[i]} for i in ids])
                    row.update({"queries": p["queries"], "proxy_MAP": p["proxy_MAP"], "proxy_P@10": p["proxy_P@10"]})
                rows.append(row)
            print(f"{dataset} {model} {group}: {sum(1 for r in rows if r.get('run_id') == run['run_id'])} outputs", flush=True)

    out = sweep / "ak_metrics.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
