"""Choose target documents and source passages for synthetic queries (no LLM, deterministic).

    python scripts/synthetic_queries/synth_targets.py mldr --lang en --n 600
    python scripts/synthetic_queries/synth_targets.py lemur-prep --langs en,de,es,pl,hu,fr,it
    python scripts/synthetic_queries/synth_targets.py lemur --langs en,de --n 300

MLDR (plan sections 2 and 5): targets are documents of the sweep's fixed samples, the passage
is one paragraph (>= 40 words) lying wholly inside a position stratum:
  head  inside the first e5 fixed:508 chunk,
  body  after it, inside the first bge-m3 fixed:8190 chunk,
  tail  beyond the first bge-m3 8k chunk (only documents longer than 8k tokens).
Paragraphs that straddle a stratum boundary are not used, and neither are back matter (everything
from the first "References" / "See also" / "Weblinks" / "مراجع" … heading line on) and list-like
paragraphs (4+ merged short lines, mostly without sentence punctuation: category lists, menus,
tag clouds of web pages). Positions are still measured on the full text, which is what the models
see, so `tail` means "beyond the first 8k chunk, in body text". Strata come first (a third each),
and within a stratum the targets are spread evenly over the length bins that can host it,
so `tail` targets are all long documents. The file is ordered round-robin over strata and
bins, so any prefix (--limit in synth_queries.py) is balanced too.

LEMUR (plan section 8): `lemur-prep` downloads the acts, merges the header (`metadata`) back
into the text and writes BEIR folders (data/lemur/beir/lemur-<lang>/corpus.jsonl);
`lemur` samples acts from `test`, topped up from `validation`, present and cleanly converted
in every language given, stratified by English length; per language it picks one provision
paragraph per act (strata as above, assigned round-robin) for the provision-level set.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_lib import (E5_WINDOW, LENGTH_BINS, M3_WINDOW, MIN_PARA_WORDS, ROOT, SWEEP, chunk_dir, length_bin,  # noqa: E402
                       paragraphs, read_chunks, read_jsonl, read_texts, run_dir, tokens, write_jsonl)

STRATA = ["head", "body", "tail"]

# Back-matter headings of Wikipedia-style articles (a line consisting of nothing else). MLDR-de is
# largely web text without such headings; the list detector covers its menus and tag lists.
# Unambiguous headings cut anywhere; ambiguous ones ("Notes", "Literature", "Bibliography", …) are
# also content sections in some articles (a character's "Literature" tie-ins, an author's
# "Bibliography", a draft table's "Notes"), so they only cut in the last quarter of the document.
BACKMATTER = {
    "en": ["see also", "references", "external links", "notes and references", "works cited", "citations"],
    "de": ["siehe auch", "einzelnachweise", "weblinks", "quellen und einzelnachweise"],
    "ar": ["انظر أيضا", "انظر أيضًا", "انظر أيضاً", "مراجع", "المراجع", "وصلات خارجية", "روابط خارجية", "مصادر",
           "المصادر", "هوامش", "الهوامش", "مراجع وهوامش", "المراجع والهوامش"],
}
BACKMATTER_LATE = {
    "en": ["notes", "further reading", "bibliography", "sources", "footnotes", "literature"],
    "de": ["literatur", "anmerkungen", "quellen", "belege", "fußnoten"],
    "ar": ["ملاحظات", "قراءات إضافية", "قراءات أخرى"],
}
LATE_FROM = 0.75
SENTENCE_END = (".", "!", "?", "。", "؟", ":", ";", "\"", "”", "»")


def backmatter_start(text: str, lang: str) -> int:
    """Character offset of the first back-matter heading line, or len(text)."""
    anywhere = set(BACKMATTER.get(lang, []) + BACKMATTER["en"])
    late = set(BACKMATTER_LATE.get(lang, []) + BACKMATTER_LATE["en"])
    for m in re.finditer(r"^[ \t]*(\S[^\n]{0,40}?)[ \t]*$", text, re.M):
        name = m.group(1).casefold().rstrip(":").strip()
        if name in anywhere or (name in late and m.start() >= LATE_FROM * len(text)):
            return m.start()
    return len(text)


def list_like(passage: str) -> bool:
    """4+ lines of which fewer than half end like a sentence (category lists, menus, tags)."""
    lines = [ln.strip() for ln in passage.splitlines() if ln.strip()]
    return len(lines) >= 4 and sum(ln.endswith(SENTENCE_END) for ln in lines) < len(lines) / 2
LEMUR_ROOT = ROOT / "data/lemur"
LEMUR_OUT = ROOT / "cards/lemur/samples"
ANNEX = re.compile(r"^\s*(ANNEX|ANHANG|ANEXO|ZAŁĄCZNIK|MELLÉKLET|ANNEXE|ALLEGATO|BIJLAGE)\b", re.M)


def tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, local_files_only=True)


def interleave(cells: dict[str, dict[str, list]], n: int, pick) -> list:
    """Round-robin over strata, and within each stratum over its length bins; one target per document."""
    out, used = [], set()
    cursor = {s: 0 for s in STRATA}
    queues = {s: {b: list(v) for b, v in bins.items()} for s, bins in cells.items()}
    while len(out) < n:
        progressed = False
        for s in STRATA:
            bins = [b for b in queues.get(s, {}) if queues[s][b]]
            while bins:
                b = bins[cursor[s] % len(bins)]
                cursor[s] += 1
                q = queues[s][b]
                while q and q[0][0] in used:
                    q.pop(0)
                if not q:
                    bins = [x for x in bins if queues[s][x]]
                    continue
                doc, paras = q.pop(0)
                used.add(doc)
                out.append(pick(doc, s, b, paras))
                progressed = True
                break
            if len(out) >= n:
                break
        if not progressed:
            break
    return out


# ---------------------------------------------------------------------------- MLDR

def mldr(lang: str, n: int, seed: int) -> None:
    ds = f"mldr-{lang}"
    sample = SWEEP / "samples" / ds
    ids = sample.joinpath("ids.txt").read_text().split()
    positives = {line.split("\t")[1] for line in sample.joinpath("qrels.tsv").read_text().splitlines()
                 if line.strip() and int(line.split("\t")[2]) > 0}
    e5run = run_dir(ds, "e5")
    texts = read_texts(e5run / "text" / "e5.jsonl")
    e5c = read_chunks(chunk_dir(e5run, "e5", f"fixed:{E5_WINDOW}"))
    m3c = read_chunks(chunk_dir(run_dir(ds, "bge-m3", "c8k"), "bge-m3", f"fixed:{M3_WINDOW}"))
    tok_e5, tok_m3 = tokenizer("intfloat/multilingual-e5-base"), tokenizer("BAAI/bge-m3")

    cells: dict[str, dict[str, list]] = {s: {b[0]: [] for b in LENGTH_BINS} for s in STRATA}
    info = {}
    rng = random.Random(seed)
    dropped = Counter()
    for d in sorted(ids):
        text = texts[d]
        e5_tokens = sum(c["tokens"] for c in e5c[d])
        m3_tokens = sum(c["tokens"] for c in m3c[d])
        head_end, body_end = e5c[d][0]["char_end"], m3c[d][0]["char_end"]
        back = backmatter_start(text, lang)
        all_paras = paragraphs(text)
        by = {s: [] for s in STRATA}
        for i, (s, e) in enumerate(all_paras):
            if len(text[s:e].split()) < MIN_PARA_WORDS:
                continue
            if s >= back:
                dropped["back matter"] += 1
                continue
            if list_like(text[s:e]):
                dropped["list-like"] += 1
                continue
            if e <= head_end:
                by["head"].append(i)
            elif s >= head_end and e <= body_end:
                by["body"].append(i)
            elif s >= body_end:
                by["tail"].append(i)
        info[d] = (all_paras, e5_tokens, m3_tokens, back)
        for s, idx in by.items():
            if idx:
                cells[s][length_bin(e5_tokens)].append((d, idx))
    for s in cells:
        for b in cells[s]:
            rng.shuffle(cells[s][b])
        cells[s] = {b: v for b, v in cells[s].items() if v}

    def offset(tok, chunks, text, char):
        """Token offset of `char`: start of its chunk plus the tokens of the chunk text before it."""
        c = next((c for c in reversed(chunks) if c["char_start"] <= char), chunks[0])
        if char <= c["char_start"]:      # e.g. a leading BOM or space the chunker skipped
            return c["token_start"]
        return c["token_start"] + len(tok(text[c["char_start"]:char], add_special_tokens=False)["input_ids"])

    def pick(doc, stratum, bin_, idx):
        all_paras, e5_tokens, m3_tokens, back = info[doc]
        i = rng.choice(idx)
        s, e = all_paras[i]
        return {
            "doc_id": doc, "char_start": s, "char_end": e, "stratum": stratum, "length_bin": bin_,
            "para_index": i, "paragraphs": len(all_paras),
            "prev": list(all_paras[i - 1]) if i > 0 else None,
            "next": list(all_paras[i + 1]) if i + 1 < len(all_paras) else None,
            "e5_tokens": e5_tokens, "m3_tokens": m3_tokens,
            "e5_offset": offset(tok_e5, e5c[doc], texts[doc], s),
            "m3_offset": offset(tok_m3, m3c[doc], texts[doc], s),
            "rel_pos": round(s / max(1, len(texts[doc])), 4),
            "backmatter_start": back if back < len(texts[doc]) else None,
            "original_positive": doc in positives, "seed": seed,
        }

    targets = interleave(cells, n, pick)
    for i, t in enumerate(targets):
        t["target_id"] = f"t-{lang}-{i:04d}"
    out = sample / "synthetic" / "targets.jsonl"
    write_jsonl(out, [{"target_id": t.pop("target_id"), **t} for t in targets])
    report(out, targets, {s: {b: len(v) for b, v in bins.items()} for s, bins in cells.items()})
    with_back = sum(1 for d, v in info.items() if v[3] < len(texts[d]))
    print(f"  paragraphs of >= {MIN_PARA_WORDS} words excluded: {dict(dropped)}; "
          f"documents with a back-matter heading: {with_back} of {len(info)}")


def report(path, targets, available):
    print(f"{path}: {len(targets)} targets")
    if available:
        print("  available documents per stratum and bin:", json.dumps(available))
    c = Counter((t["stratum"], t["length_bin"]) for t in targets)
    for s in STRATA:
        print(f"  {s:5s}", "  ".join(f"{b}: {c[(s, b)]:4d}" for b, *_ in LENGTH_BINS))
    if targets and "original_positive" in targets[0]:
        print(f"  original positives among targets: {sum(t['original_positive'] for t in targets)}")


# ---------------------------------------------------------------------------- LEMUR

def lemur_prep(langs: list[str]) -> None:
    from huggingface_hub import hf_hub_download

    for lang in langs:
        rows, split_of = {}, {}
        for split in ("train", "validation", "test", "full"):
            p = hf_hub_download("G4KMU/LEMUR", f"languages/{lang}/{split}.jsonl", repo_type="dataset",
                                local_dir=LEMUR_ROOT)
            for r in read_jsonl(Path(p)):
                if split == "full":
                    rows[r["law_id"]] = r
                else:
                    split_of[r["law_id"]] = split
        vocab = Counter()
        for r in rows.values():
            vocab.update(tokens(r["metadata"] + " " + r["text"]))
        out, joins = [], Counter()
        for law, r in rows.items():
            text, join = merge_header(r["metadata"], r["text"], vocab)
            joins[join] += 1
            nonspace = [c for c in text if not c.isspace()]
            out.append({"_id": law, "title": "", "text": text, "metadata": {
                "year": r["year"], "split": split_of.get(law, "full-only"), "header_chars": len(r["metadata"]),
                "join": join, "pages": r["pdf_total_pages"], "is_table": r["is_table"],
                "chars_per_page": round(len(text) / max(1, r["pdf_total_pages"] or 1)),
                "letter_share": round(sum(c.isalpha() for c in nonspace) / max(1, len(nonspace)), 3)}})
        folder = LEMUR_ROOT / "beir" / f"lemur-{lang}"
        write_jsonl(folder / "corpus.jsonl", out)
        print(f"{folder}: {len(out)} acts; header joins {dict(joins)}; splits {dict(Counter(split_of.values()))}")


def merge_header(meta: str, text: str, vocab: Counter) -> tuple[str, str]:
    """Join header and body: no space when the cut split a word, one space otherwise."""
    a = re.search(r"([^\W\d_]+)$", meta)
    b = re.match(r"([^\W\d_]+)", text)
    if a and b and not meta[-1:].isspace() and not text[:1].isspace():
        left, right = a.group(1).casefold(), b.group(1).casefold()
        whole = vocab[left + right] >= 2
        both = vocab[left] >= 3 and vocab[right] >= 3
        if whole and not both:
            return meta + text, "midword"
    return meta + " " + text, "space"


def clean(m: dict) -> bool:
    return m["letter_share"] >= 0.6 and 300 <= m["chars_per_page"] <= 9000


def lemur(langs: list[str], n: int, seed: int) -> None:
    corpora = {lang: {r["_id"]: r for r in read_jsonl(LEMUR_ROOT / "beir" / f"lemur-{lang}" / "corpus.jsonl")}
               for lang in langs}
    primary = corpora[langs[0]]
    tok_e5, tok_m3 = tokenizer("intfloat/multilingual-e5-base"), tokenizer("BAAI/bge-m3")
    eligible = [law for law, r in primary.items()
                if r["metadata"]["split"] in ("test", "validation")
                and all(law in corpora[l] and clean(corpora[l][law]["metadata"]) for l in langs)]
    rng = random.Random(seed)
    by_bin = {b[0]: [] for b in LENGTH_BINS}
    lengths = {}
    for law in sorted(eligible):
        lengths[law] = len(tok_e5(primary[law]["text"], add_special_tokens=False)["input_ids"])
        by_bin[length_bin(lengths[law])].append(law)
    for b, laws in by_bin.items():
        rng.shuffle(laws)
        laws.sort(key=lambda law: primary[law]["metadata"]["split"] != "test")   # test first, stable
    acts, cursor = [], 0
    while len(acts) < n and any(by_bin.values()):
        b = [x for x in by_bin if by_bin[x]][cursor % len([x for x in by_bin if by_bin[x]])]
        acts.append(by_bin[b].pop(0))
        cursor += 1
    print(f"eligible acts (test+validation, in all of {','.join(langs)}, clean): {len(eligible)}; sampled {len(acts)}")

    for lang in langs:
        rng_l = random.Random(f"{seed}-{lang}")
        targets = []
        for i, law in enumerate(acts):
            text = corpora[lang][law]["text"]
            offs_e5 = tok_e5(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            offs_m3 = tok_m3(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            head_end = offs_e5[E5_WINDOW - 1][1] if len(offs_e5) > E5_WINDOW else len(text)
            body_end = offs_m3[M3_WINDOW - 1][1] if len(offs_m3) > M3_WINDOW else len(text)
            all_paras = paragraphs(text)
            annex_at = min((m.start() for m in ANNEX.finditer(text)), default=len(text))
            by = {s: [] for s in STRATA}
            for j, (s, e) in enumerate(all_paras):
                if len(text[s:e].split()) < MIN_PARA_WORDS:
                    continue
                key = "head" if e <= head_end else "body" if s >= head_end and e <= body_end else \
                      "tail" if s >= body_end else None
                if key:
                    by[key].append(j)
            wanted = STRATA[(i // 3) % 3]   # bins cycle with i % 3, so this covers every bin x stratum
            order = [wanted] + [s for s in ("body", "head", "tail") if s != wanted]
            stratum = next((s for s in order if by[s]), None)
            rec = {"target_id": f"t-{lang}-{i:04d}", "doc_id": law, "split": corpora[lang][law]["metadata"]["split"],
                   "year": corpora[lang][law]["metadata"]["year"], "e5_tokens": lengths[law] if lang == langs[0] else
                   len(offs_e5), "length_bin": length_bin(lengths[law]), "m3_tokens": len(offs_m3),
                   "wanted_stratum": wanted, "stratum": stratum, "seed": seed}
            if stratum:
                j = rng_l.choice(by[stratum])
                s, e = all_paras[j]
                rec |= {"char_start": s, "char_end": e, "para_index": j, "paragraphs": len(all_paras),
                        "prev": list(all_paras[j - 1]) if j > 0 else None,
                        "next": list(all_paras[j + 1]) if j + 1 < len(all_paras) else None,
                        "e5_offset": len([o for o in offs_e5 if o[0] < s]),
                        "m3_offset": len([o for o in offs_m3 if o[0] < s]),
                        "rel_pos": round(s / max(1, len(text)), 4), "annex": s >= annex_at}
            targets.append(rec)
        out = LEMUR_OUT / f"lemur-{lang}" / "synthetic" / "targets.jsonl"
        write_jsonl(out, targets)
        report(out, [t for t in targets if t["stratum"]], {})
        print(f"  acts without a usable paragraph: {sum(1 for t in targets if not t['stratum'])}; "
              f"annex: {sum(1 for t in targets if t.get('annex'))}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mldr")
    m.add_argument("--lang", required=True)
    m.add_argument("--n", type=int, default=600)
    m.add_argument("--seed", type=int, default=20261210)
    p = sub.add_parser("lemur-prep")
    p.add_argument("--langs", default="en,de,es,pl,hu,fr,it")
    t = sub.add_parser("lemur")
    t.add_argument("--langs", default="en,de,es,pl,hu,fr,it", help="first one is used for length bins")
    t.add_argument("--n", type=int, default=300)
    t.add_argument("--seed", type=int, default=20261210)
    a = ap.parse_args()
    if a.cmd == "mldr":
        mldr(a.lang, a.n, a.seed)
    elif a.cmd == "lemur-prep":
        lemur_prep(a.langs.split(","))
    else:
        lemur(a.langs.split(","), a.n, a.seed)


if __name__ == "__main__":
    main()
