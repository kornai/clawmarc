"""Shared code for the synthetic query scripts (synth_targets.py, synth_queries.py).

See Blackboard/CLAUDE_mldr_synthetic_queries_plan_20261210.md for the design.
Contents: paragraph units and tokens (as in notebooks/mldr_query_passage.ipynb),
a BM25 index over documents and paragraphs, overlap measures, chunk-span
helpers for the sweep runs, and a small JSON-output LLM client (Gemini REST or
any OpenAI-compatible endpoint, e.g. vLLM) with an on-disk cache.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[2]
SWEEP = ROOT / "cards/sweep_chunking_20261208"
PROMPTS = Path(__file__).resolve().parent / "synth_prompts"
CACHE = ROOT / "data/synth_cache"

LANG_NAMES = {"en": "English", "de": "German", "ar": "Arabic", "es": "Spanish", "pl": "Polish",
              "hu": "Hungarian", "fr": "French", "it": "Italian"}

# Position strata (plan, section 2): head = inside the first e5 chunk; body = inside the first
# bge-m3 8k chunk; tail = beyond it. Length bins are e5 tokens.
E5_WINDOW, M3_WINDOW = 508, 8190
LENGTH_BINS = [("<2k", 0, 2000), ("2-8k", 2000, 8000), (">8k", 8000, math.inf)]
MIN_PARA_WORDS = 40
RARE_IDF = 2.0
MAX_QUOTE = 5
CONTENT_MAX_DF = 0.2   # content words: rare (above) and in at most 20% of documents, which drops "which", "about"


LANG_ALIASES = {"english": "en", "german": "de", "deutsch": "de", "arabic": "ar", "spanish": "es", "español": "es",
                "polish": "pl", "polski": "pl", "hungarian": "hu", "magyar": "hu", "french": "fr", "français": "fr",
                "italian": "it", "italiano": "it"}


def lang_code(value: str) -> str:
    """ISO 639-1 code from a judge's answer, which may be a code or a language name."""
    v = str(value).strip().casefold()
    return LANG_ALIASES.get(v, v[:2])


def length_bin(tokens: int) -> str:
    return next(name for name, lo, hi in LENGTH_BINS if lo <= tokens < hi)


# ---------------------------------------------------------------------------- text

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def tokens(s: str) -> list[str]:
    return TOKEN.findall(s.casefold())


def paragraphs(doc: str) -> list[tuple[int, int]]:
    """[(char_start, char_end)] of the non-empty lines, short heading-like lines merged forward."""
    blocks = [(m.start(), m.end()) for m in re.finditer(r"[^\n]*\S[^\n]*", doc)]
    blocks = [(s + len(doc[s:e]) - len(doc[s:e].lstrip()), s + len(doc[s:e].rstrip())) for s, e in blocks]
    out, pending = [], None
    for start, end in blocks:
        words = len(doc[start:end].split())
        if pending is not None:
            start, pending = pending, None
        if words < 8 and not doc[start:end].rstrip().endswith((".", "!", "?", "。", "؟")):
            pending = start
            continue
        out.append((start, end))
    if pending is not None:
        out.append((pending, len(doc.rstrip())))
    return out or [(0, len(doc))]


class Collection:
    """Documents with paragraph units, paragraph-level IDF and a document-level BM25 index."""

    def __init__(self, texts: dict[str, str], k1: float = 1.2, b: float = 0.75):
        self.texts = texts
        self.ids = list(texts)
        self.paras = {d: paragraphs(t) for d, t in texts.items()}
        pdf, n_paras = Counter(), 0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len = []
        for i, d in enumerate(self.ids):
            t = texts[d]
            for s, e in self.paras[d]:
                pdf.update(set(tokens(t[s:e])))
                n_paras += 1
            tf = Counter(tokens(t))
            self.doc_len.append(sum(tf.values()))
            for w, c in tf.items():
                self.postings[w].append((i, c))
        # rare-word IDF over paragraphs, as in the notebook
        self.para_idf = {w: math.log(1 + (n_paras - c + 0.5) / (c + 0.5)) for w, c in pdf.items()}
        n = len(self.ids)
        self.doc_idf = {w: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.postings.items()}
        self.avg_len = sum(self.doc_len) / max(1, n)
        self.k1, self.b = k1, b

    def bm25(self, query: str) -> list[float]:
        scores = [0.0] * len(self.ids)
        for w in set(tokens(query)):
            idf = self.doc_idf.get(w)
            if idf is None:
                continue
            for i, tf in self.postings[w]:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return scores

    def bm25_ranking(self, query: str) -> list[str]:
        scores = self.bm25(query)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self.ids[i] for i in order if scores[i] > 0]

    def rare_words(self, query: str) -> list[str]:
        """Plan definition: IDF > 2 over paragraphs (words unseen in the collection count as rare)."""
        return sorted({w for w in tokens(query) if self.para_idf.get(w, math.inf) > RARE_IDF})

    def content_words(self, query: str) -> list[str]:
        """Rare words that also occur in at most CONTENT_MAX_DF of the documents."""
        n = len(self.ids)
        return [w for w in self.rare_words(query) if len(self.postings.get(w, ())) <= CONTENT_MAX_DF * n]

    def best_paragraph(self, doc_id: str, query: str) -> tuple[int, int]:
        """Span of the paragraph of `doc_id` with the highest BM25-like overlap with `query`."""
        text, q = self.texts[doc_id], set(tokens(query))
        best, best_score = self.paras[doc_id][0], -1.0
        for s, e in self.paras[doc_id]:
            tf = Counter(tokens(text[s:e]))
            n = sum(tf.values()) or 1
            score = sum(self.para_idf.get(w, 0) * tf[w] / (tf[w] + 1.2 * (0.25 + 0.75 * n / 60)) for w in q if tf[w])
            if score > best_score:
                best, best_score = (s, e), score
        return best


def overlap_stats(coll: Collection, query: str, doc_id: str, span: tuple[int, int] | None) -> dict:
    """Rare-word share in the source span (or whole document), BM25 rank of the target, longest quote."""
    text = coll.texts[doc_id]
    rare = [w for w in coll.rare_words(query) if w in coll.para_idf]
    content = [w for w in coll.content_words(query) if w in coll.para_idf]
    src_words = set(tokens(text[span[0]:span[1]] if span else text))
    doc_words = set(tokens(text))
    ranking = coll.bm25_ranking(query)
    return {
        "rare_words": rare,
        "rare_in_source": [w for w in rare if w in src_words],
        "rare_overlap": round(sum(w in src_words for w in rare) / len(rare), 3) if rare else 0.0,
        "rare_in_doc": round(sum(w in doc_words for w in rare) / len(rare), 3) if rare else 0.0,
        "content_words": content,
        "content_in_source": [w for w in content if w in src_words],
        "content_overlap": round(sum(w in src_words for w in content) / len(content), 3) if content else 0.0,
        "bm25_rank": ranking.index(doc_id) + 1 if doc_id in ranking else None,
        "max_quote": longest_quote(query, text),
    }


def longest_quote(query: str, doc: str) -> int:
    """Longest run of consecutive query words that also occurs consecutively in the document."""
    q, d = tokens(query), tokens(doc)
    if not q or not d:
        return 0
    best, n = 0, 1
    while n <= len(q):
        grams = {tuple(d[i:i + n]) for i in range(len(d) - n + 1)}
        if any(tuple(q[i:i + n]) in grams for i in range(len(q) - n + 1)):
            best, n = n, n + 1
        else:
            break
    return best


# ---------------------------------------------------------------------------- sweep runs

def labels():
    return list(csv.DictReader(open(SWEEP / "labels.tsv", encoding="utf-8"), delimiter="\t"))


def run_dir(dataset: str, model: str, group: str | None = None) -> Path:
    found = sorted(SWEEP.glob(f"runs/{dataset}/{model}/{group or '*'}/*/"))
    if not found:
        raise FileNotFoundError(f"no run for {dataset}/{model}/{group}")
    return found[0]


def chunk_dir(run: Path, model: str, spec: str) -> Path:
    for row in labels():
        if row["run_id"] == run.name and row["model"] == model and row["chunker"] == spec:
            return run / "chunks" / model / row["label"].split("/")[0] / "independent"
    raise KeyError(f"{model} {spec} not in {run.name}")


def read_chunks(directory: Path) -> dict[str, list[dict]]:
    """Chunks per document id, in order: char_start, char_end, token_start, tokens, row (in chunks.f32.npy)."""
    doc_ids = [json.loads(line)["doc_id"] for line in open(directory / "documents.jsonl", encoding="utf-8")]
    out: dict[str, list[dict]] = {}
    with open(directory / "chunks.index.tsv", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f, delimiter="\t")):
            out.setdefault(doc_ids[int(r["doc_ordinal"])], []).append({
                "char_start": int(r["char_start"]), "char_end": int(r["char_end"]),
                "token_start": int(r["token_start"]), "tokens": int(r["tokens"]), "row": i})
    return out


def read_texts(path: Path) -> dict[str, str]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            out[str(o.get("doc_id", o.get("_id")))] = o["text"]
    return out


class DenseE5:
    """Best-chunk e5 scores from the sweep's stored fixed:508 chunk vectors (queries encoded here)."""

    def __init__(self, dataset: str, device: str = "cpu"):
        import numpy as np
        from sentence_transformers import SentenceTransformer

        run = run_dir(dataset, "e5")
        cdir = chunk_dir(run, "e5", "fixed:508")
        self.chunks = read_chunks(cdir)
        self.V = np.load(cdir / "chunks.f32.npy")
        self.doc_of_row = np.empty(self.V.shape[0], dtype=object)
        for d, cs in self.chunks.items():
            for c in cs:
                self.doc_of_row[c["row"]] = d
        self.model = SentenceTransformer("intfloat/multilingual-e5-base", device=device)
        self.np = np
        self._lock = threading.Lock()
        self._memo: dict[str, tuple] = {}

    def ranking(self, query: str) -> tuple[list[str], dict[str, dict]]:
        """Documents ranked by their best chunk; and the best chunk of each document (memoised)."""
        if query not in self._memo:
            self._memo[query] = self._ranking(query)
        return self._memo[query]

    def _ranking(self, query: str) -> tuple[list[str], dict[str, dict]]:
        np = self.np
        with self._lock:
            q = self.model.encode(["query: " + query], normalize_embeddings=True)[0]
        sims = self.V @ q
        best: dict[str, tuple[float, int]] = {}
        for row in np.argsort(-sims):
            d = self.doc_of_row[row]
            if d not in best:
                best[d] = (float(sims[row]), int(row))
        order = sorted(best, key=lambda d: -best[d][0])
        chunk_of = {}
        for d in order:
            row = best[d][1]
            chunk_of[d] = next(c for c in self.chunks[d] if c["row"] == row) | {"score": best[d][0]}
        return order, chunk_of


# ---------------------------------------------------------------------------- prompts

def prompt(name: str) -> tuple[str, Template]:
    """Prompt id (name@sha8) and template; templates use $placeholders."""
    text = (PROMPTS / f"{name}.txt").read_text(encoding="utf-8")
    return f"{name}@{hashlib.sha256(text.encode()).hexdigest()[:8]}", Template(text)


# ---------------------------------------------------------------------------- LLM

def api_key(name: str = "GOOGLE_API_KEY") -> str:
    if os.environ.get(name):
        return os.environ[name]
    env = ROOT / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            m = re.match(rf"\s*(?:export\s+)?{name}\s*[=\s]\s*['\"]?([^'\"\s]+)", line)
            if m:
                return m.group(1)
    raise RuntimeError(f"{name} not set (environment or .env)")


# Thinking is billed as output. Without a setting, gemini-3.5-flash spent 311 and gemini-3.8-flash 158
# thinking tokens on one candidate-judging call (writing ~210), and `thinkingLevel: low` is a level, not
# a limit (~100 per judge call in the 2026-12-11 run). A budget caps it hard; 0 = no thinking.
THINKING_BUDGET = {"none": 0, "minimal": 128, "low": 512, "medium": 2048}


class LLM:
    """JSON-output chat model. spec: 'gemini:<model>' or 'openai:<model>@<base_url>' (vLLM etc.).

    Every call is cached on disk by (model, prompt, schema, temperature, seed), so reruns cost nothing.
    """

    def __init__(self, spec: str, temperature: float = 0.7, thinking: str = "none"):
        self.spec = spec
        self.backend, rest = spec.split(":", 1)
        self.model, _, self.base_url = rest.partition("@")
        self.temperature = temperature
        self.thinking = thinking if self.backend == "gemini" and self.model.startswith("gemini-") else None
        self.key = api_key() if self.backend == "gemini" else os.environ.get("OPENAI_API_KEY", "none")
        self.usage = Counter()
        self._lock = threading.Lock()
        CACHE.mkdir(parents=True, exist_ok=True)

    def __call__(self, text: str, schema: dict, seed: int = 0) -> dict:
        key = hashlib.sha256(json.dumps([self.spec, text, schema, self.temperature, self.thinking, seed],
                                        sort_keys=True).encode()).hexdigest()
        path = CACHE / key[:2] / f"{key}.json"
        if path.is_file():
            with self._lock:
                self.usage["cached_calls"] += 1
            return json.loads(path.read_text())["output"]
        output, usage = self._call(text, schema, seed)
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"spec": self.spec, "output": output, "usage": usage}, ensure_ascii=False))
        with self._lock:
            self.usage["calls"] += 1
            self.usage.update(usage)
        return output

    def _call(self, text: str, schema: dict, seed: int) -> tuple[dict, dict]:
        if self.backend == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            config = {"temperature": self.temperature, "seed": seed, "responseMimeType": "application/json",
                      "responseSchema": schema}
            if self.thinking is not None:
                config["thinkingConfig"] = {"thinkingBudget": THINKING_BUDGET[self.thinking]}
            body = {"contents": [{"role": "user", "parts": [{"text": text}]}], "generationConfig": config}
            headers = {"x-goog-api-key": self.key, "Content-Type": "application/json"}
        elif self.backend == "openai":
            url = self.base_url.rstrip("/") + "/chat/completions"
            body = {"model": self.model, "temperature": self.temperature, "seed": seed,
                    "messages": [{"role": "user", "content": text}],
                    "response_format": {"type": "json_schema",
                                        "json_schema": {"name": "out", "schema": _openai_schema(schema)}}}
            headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        else:
            raise ValueError(self.spec)
        data = json.dumps(body).encode()
        last, delay = None, None
        for attempt in range(8):
            try:
                req = urllib.request.Request(url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=300) as r:
                    resp = json.load(r)
                if self.backend == "gemini":
                    parts = resp["candidates"][0]["content"]["parts"]
                    out_text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                    u = resp.get("usageMetadata", {})
                    usage = {"input_tokens": u.get("promptTokenCount", 0),
                             "output_tokens": u.get("candidatesTokenCount", 0),
                             "thinking_tokens": u.get("thoughtsTokenCount", 0)}
                else:
                    out_text = resp["choices"][0]["message"]["content"]
                    u = resp.get("usage", {})
                    usage = {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}
                return parse_json(out_text), usage
            except urllib.error.HTTPError as e:
                raw = e.read().decode("utf-8", "replace")
                quota = re.search(r"Quota exceeded for metric: ([^\n]+?)\.(?:\n|\s*$)", raw)
                delay = re.search(r'"retryDelay":\s*"(\d+)', raw)
                last = f"HTTP {e.code}: " + (quota.group(1) if quota else raw[:300])
                if e.code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"{self.spec}: {last}") from e
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as e:
                last = f"{type(e).__name__}: {e}"
            print(f"  {self.spec}: retry {attempt + 1} after {last[:240]}", file=sys.stderr, flush=True)
            wait = min(60, 2 ** attempt)
            if last.startswith("HTTP 429") and delay:
                wait = max(wait, int(delay.group(1)) + 1)
            time.sleep(wait)
        raise RuntimeError(f"{self.spec}: gave up after retries; last error {last}")


def parse_json(text: str) -> dict:
    """The first JSON object in a model's reply (some models add text or a second object after it)."""
    start = text.find("{")
    if start < 0:
        raise json.JSONDecodeError("no JSON object", text, 0)
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


def _openai_schema(schema: dict) -> dict:
    """Gemini's OpenAPI-style schema (upper-case types) to JSON Schema."""
    out = {k: v for k, v in schema.items() if k not in ("type", "properties", "items")}
    out["type"] = schema["type"].lower()
    if "properties" in schema:
        out["properties"] = {k: _openai_schema(v) for k, v in schema["properties"].items()}
        out["additionalProperties"] = False
    if "items" in schema:
        out["items"] = _openai_schema(schema["items"])
    return out


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
