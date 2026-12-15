"""Card-text BM25/TF-IDF with the full metric set of scripts/analysis/sweep_metrics.py.

Same card text as card_lex.py's "all" variant (title + abstract + keywords + classification
+ body prefix), but ranks every document so MAP is over the full ranking, and reports
nDCG@10, MAP, P@10, R@100, Hit@1 and MRR@10.

    myenv/bin/python cards/card_text_lexical_20261214/card_lex_full.py ALIAS OUT.csv RUN_DIR...
"""
import csv, json, sys
from pathlib import Path

import numpy as np

ROOT = Path('/home/vincesz/clawmarc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
from mintkit import evaluate as ev  # noqa: E402
from mintkit.retrieve.metrics import lexical_rankings  # noqa: E402
from sweep_metrics import metrics  # noqa: E402

FIELDS = ["dataset", "card", "model", "nDCG@10", "MAP", "P@10", "R@100", "Hit@1", "MRR@10", "queries", "run"]


def run(run_dir: Path, alias: str):
    r = ev.read_run(run_dir)
    queries = [json.loads(l) for l in (run_dir / 'queries.jsonl').read_text(encoding='utf-8').splitlines()]
    qids = [q['qid'] for q in queries]
    qrels = ev.read_qrels_tsv(run_dir / 'qrels.tsv')
    for _a, _label, root, output in ev.variants(run_dir, r, model=alias):
        if output.get('layout') == 'vectors' or not output.get('cards'):
            continue
        rows = [(row['doc_id'], ev._ref.unpack_basic(c)) for row, c in ev.card_rows(root, output)]
        ids = [i for i, _ in rows]
        texts = ['\n'.join([u['title'], u['abstract'], u['keywords'], u['classification'], u['body_prefix']]) for _, u in rows]
        ranked = lexical_rankings(texts, [q['text'] for q in queries], len(ids))
        return {name: metrics(np.stack(order), qids, qrels, ids) for name, order in ranked.items()}


def dataset_of(run_dir: Path) -> str:
    parts = run_dir.parts
    return parts[parts.index('runs') + 1]


if __name__ == '__main__':
    alias, out = sys.argv[1], Path(sys.argv[2])
    with out.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for d in sys.argv[3:]:
            d = Path(d)
            res = run(d, alias)
            for name, m in res.items():
                w.writerow({'dataset': dataset_of(d), 'card': alias, 'model': name, 'run': str(d), **m})
            fh.flush()
            print(dataset_of(d), {k: round(float(v['nDCG@10']), 3) for k, v in res.items()}, flush=True)
