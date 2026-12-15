import sys, json, glob
sys.path.insert(0, '/home/vincesz/clawmarc')
from pathlib import Path
from mintkit import evaluate as ev
from mintkit.retrieve.metrics import lexical_rankings, ir_metrics

def run(run_dir, alias):
    run_dir = Path(run_dir)
    r = ev.read_run(run_dir)
    queries = [json.loads(l) for l in (run_dir/'queries.jsonl').read_text(encoding='utf-8').splitlines()]
    qids = [q['qid'] for q in queries]; qt = [q['text'] for q in queries]
    qrels = ev.read_qrels_tsv(run_dir/'qrels.tsv')
    for a, label, root, output in ev.variants(run_dir, r, model=alias):
        if output.get('layout') == 'vectors' or not output.get('cards'): continue
        rows = [(row['doc_id'], ev._ref.unpack_basic(c)) for row, c in ev.card_rows(root, output)]
        ids = [i for i, _ in rows]
        out = {}
        for name, f in [('body', lambda u: u['body_prefix']),
                        ('abs+body', lambda u: u['abstract'] + '\n' + u['body_prefix']),
                        ('all', lambda u: '\n'.join([u['title'], u['abstract'], u['keywords'], u['classification'], u['body_prefix']]))]:
            rk = lexical_rankings([f(u) for _, u in rows], qt, min(len(ids), 100))
            out[name] = {m: ir_metrics(v, qids, qrels, ids)['nDCG@10'] for m, v in rk.items()}
        return out

for d in sys.argv[2:]:
    o = run(d, sys.argv[1])
    print(json.dumps({'run': d, sys.argv[1]: o}), flush=True)
