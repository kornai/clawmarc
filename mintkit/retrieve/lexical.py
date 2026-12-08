"""A persistent lexical store: every distinct text is tokenized once, every corpus is ranked once.

Adapted from PR #1 (``reference/at_scale/lexical_index.py``): term frequencies
live in a SQLite dictionary plus a flat little-endian ``uint32`` pair file,
written under a lock, read back and checked before they are committed, and
verifiable later against a per-document TF digest.

Two layers of reuse:

* **Documents.** Each text is keyed by its SHA-256. Its term counts are
  computed once and appended to the store, whatever run, model, chunker or
  reduction it came from. A later corpus of any order or subset is assembled
  from stored counts without tokenizing again.
* **Rankings.** BM25 and TF-IDF depend on whole-corpus statistics, so they are
  cached per (ordered texts, queries, k). Every variant of a run, and every
  run, with the same searchable texts reuses the same rankings.

The tokenizer and the arithmetic reproduce :func:`metrics.lexical_rankings`
exactly (the same float32 rounding, accumulation order and tie-breaking by
evaluation ordinal), so cached and uncached results are identical.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import tempfile
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np

from .backends import topk

FORMAT = "mintkit-lexical-store/1"
POLICY = "casefold+letter-digit-runs/v1"
SCORING = "bm25(k1=1.2,b=0.75)+tfidf(logtf,smooth-idf,cosine)/float32/ordinal-ties/v1"
TOKENS = re.compile(r"[^\W_]+", re.UNICODE)
_CHUNK = 500


def text_digest(text: str) -> bytes:
    """Return the SHA-256 of a text's UTF-8 bytes (lone surrogates passed through)."""
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()


def term_counts(text: str) -> Counter[str]:
    """Count a text's terms in first-occurrence order, as :func:`metrics.lexical_rankings` does."""
    return Counter(TOKENS.findall(text.casefold()))


def tf_digest(counts: Counter[str]) -> bytes:
    """Digest a document's term frequencies independently of term ids and order (as in PR #1)."""
    digest = hashlib.sha256()
    for term, count in sorted((term.encode("utf-8", "surrogatepass"), count) for term, count in counts.items()):
        digest.update(len(term).to_bytes(4, "little") + term + count.to_bytes(4, "little"))
    return digest.digest()


@dataclass
class LexicalStats:
    """What one :func:`cached_lexical_rankings` call reused and computed."""

    documents: int = 0
    distinct_texts: int = 0
    tokenized: int = 0
    rankings_cache_hit: bool = False
    tokenize_seconds: float = 0.0
    rank_seconds: float = 0.0
    total_seconds: float = 0.0
    corpus_sha256: str = ""
    store: str = ""
    extra: dict[str, object] = field(default_factory=dict)

    def record(self) -> dict[str, object]:
        """Return the stats as a JSON-ready dict, with the text and scoring policy."""
        return {
            "format": FORMAT, "policy": POLICY, "scoring": SCORING, "store": self.store,
            "documents": self.documents, "distinct_texts": self.distinct_texts, "tokenized": self.tokenized,
            "rankings_cache_hit": self.rankings_cache_hit, "corpus_sha256": self.corpus_sha256,
            "tokenize_s": self.tokenize_seconds, "rank_s": self.rank_seconds, "total_s": self.total_seconds,
            **self.extra,
        }


class LexicalStore:
    """Term frequencies of distinct texts, shared by every run that points at the same directory.

    Layout of ``root``:

    * ``lexicon.sqlite3``: ``terms(term, id)``, ``docs(digest, off, n, tokens, tf_sha256)`` and ``meta``.
    * ``pairs.u32le``: ``(term id, tf)`` pairs; a document's ``n`` pairs start at pair ``off``,
      in first-occurrence order.
    * ``rankings/``: cached rankings, one ``.npz`` per corpus, queries and k.
    * ``.lock``: an exclusive ``flock`` held while the store grows.
    """

    def __init__(self, root: Path) -> None:
        """Open (and create if needed) the store at ``root``.

        Raises:
            ValueError: If the directory holds a store of another format or text policy.
        """
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        (root / "rankings").mkdir(exist_ok=True)
        self.database = root / "lexicon.sqlite3"
        self.pairs = root / "pairs.u32le"
        with self._lock(), self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS terms(term TEXT PRIMARY KEY, id INTEGER NOT NULL UNIQUE)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS docs(digest BLOB PRIMARY KEY, off INTEGER NOT NULL, n INTEGER NOT NULL,"
                " tokens INTEGER NOT NULL, tf_sha256 BLOB NOT NULL) WITHOUT ROWID"
            )
            db.executemany("INSERT OR IGNORE INTO meta VALUES (?, ?)", (("format", FORMAT), ("policy", POLICY)))
            recorded = dict(db.execute("SELECT key, value FROM meta"))
            if (recorded["format"], recorded["policy"]) != (FORMAT, POLICY):
                raise ValueError(f"Lexical store {root} has {recorded}, expected {FORMAT} with {POLICY}")
            self.pairs.touch()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=600)
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA synchronous=FULL")
        return db

    @contextmanager
    def _lock(self) -> Iterator[None]:
        """Hold the store's exclusive lock, waiting for another process if needed."""
        with (self.root / ".lock").open("a") as stream:
            if os.name == "posix":
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def _rows(self, db: sqlite3.Connection, digests: Sequence[bytes]) -> dict[bytes, tuple[int, int, int]]:
        """Return ``{digest: (off, n, tokens)}`` for the stored ones among ``digests``."""
        found = {}
        for start in range(0, len(digests), _CHUNK):
            chunk = digests[start:start + _CHUNK]
            query = f"SELECT digest, off, n, tokens FROM docs WHERE digest IN ({','.join('?' * len(chunk))})"
            found.update((digest, (off, n, tokens)) for digest, off, n, tokens in db.execute(query, chunk))
        return found

    def add(self, texts: dict[bytes, str]) -> int:
        """Store the term frequencies of the texts that are not stored yet.

        Pairs left by an interrupted add (written but never committed) are
        truncated first. New pairs are flushed, read back and compared before
        the dictionary rows that point at them are committed.

        Args:
            texts: ``{text digest: text}``.

        Returns:
            The number of texts tokenized.

        Raises:
            ValueError: If a document has more than 2**32 - 1 tokens or the readback differs.
        """
        if not texts:
            return 0
        with self._lock(), self._connect() as db:
            stored = self._rows(db, list(texts))
            missing = [digest for digest in texts if digest not in stored]
            if not missing:
                return 0
            committed = db.execute("SELECT COALESCE(MAX(off + n), 0) FROM docs").fetchone()[0]
            next_id = db.execute("SELECT COALESCE(MAX(id) + 1, 0) FROM terms").fetchone()[0]
            vocabulary: dict[str, int] = {}
            new_terms: list[tuple[str, int]] = []
            rows = []
            hasher = hashlib.sha256()
            with self.pairs.open("r+b") as stream:
                stream.truncate(committed * 8)
                stream.seek(committed * 8)
                offset = committed
                for digest in missing:
                    counts = term_counts(texts[digest])
                    tokens = sum(counts.values())
                    if tokens >= 2**32:
                        raise ValueError("A document has more than 2**32 - 1 tokens")
                    ids = []
                    for term in counts:
                        term_id = vocabulary.get(term)
                        if term_id is None:
                            hit = db.execute("SELECT id FROM terms WHERE term = ?", (term,)).fetchone()
                            if hit is None:
                                term_id = next_id
                                next_id += 1
                                new_terms.append((term, term_id))
                            else:
                                term_id = hit[0]
                            vocabulary[term] = term_id
                        ids.append(term_id)
                    block = np.array([ids, list(counts.values())], dtype="<u4").T.tobytes()
                    stream.write(block)
                    hasher.update(block)
                    rows.append((digest, offset, len(counts), tokens, tf_digest(counts)))
                    offset += len(counts)
                stream.flush()
                os.fsync(stream.fileno())
                stream.seek(committed * 8)
                if hashlib.sha256(stream.read()).digest() != hasher.digest():
                    raise ValueError("Lexical store readback differs from the written pairs")
            if next_id >= 2**32:
                raise ValueError("Lexical store vocabulary exceeds 2**32 terms")
            db.executemany("INSERT INTO terms VALUES (?, ?)", new_terms)
            db.executemany("INSERT INTO docs VALUES (?, ?, ?, ?, ?)", rows)
        return len(missing)

    def term_ids(self, terms: Sequence[str]) -> dict[str, int]:
        """Return the ids of the stored terms among ``terms``."""
        unique = list(dict.fromkeys(terms))
        found = {}
        with self._connect() as db:
            for start in range(0, len(unique), _CHUNK):
                chunk = unique[start:start + _CHUNK]
                query = f"SELECT term, id FROM terms WHERE term IN ({','.join('?' * len(chunk))})"
                found.update(db.execute(query, chunk))
        return found

    def postings(self, digests: Sequence[bytes]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Assemble a corpus from stored term frequencies, in the given order.

        Args:
            digests: The text digest of each document, in evaluation order.

        Returns:
            ``(doc, term, tf, lengths)``: for every (document, term) pair in
            document order and first-occurrence order within a document, the
            document ordinal, term id and term frequency (int64); and each
            document's token count (int64).

        Raises:
            ValueError: If a digest is not stored or the pair file is short.
        """
        with self._connect() as db:
            rows = self._rows(db, list(dict.fromkeys(digests)))
        if len(rows) != len(set(digests)):
            raise ValueError("Lexical store is missing documents")
        table = np.array([rows[digest] for digest in digests], dtype=np.int64).reshape(-1, 3)
        offsets, counts, lengths = table.T
        total = int(counts.sum())
        size = self.pairs.stat().st_size // 8
        if len(offsets) and int((offsets + counts).max()) > size:
            raise ValueError("Lexical store pair file is shorter than its dictionary")
        starts = np.cumsum(counts) - counts
        index = np.arange(total, dtype=np.int64) + np.repeat(offsets - starts, counts)
        if total:
            pairs = np.memmap(self.pairs, dtype="<u4", mode="r", shape=(size, 2))
            selected = np.asarray(pairs[index], dtype=np.int64)
        else:
            selected = np.empty((0, 2), dtype=np.int64)
        doc = np.repeat(np.arange(len(digests), dtype=np.int64), counts)
        return doc, selected[:, 0].copy(), selected[:, 1].copy(), np.ascontiguousarray(lengths)

    def verify(self) -> int:
        """Check every stored document's pairs against its TF digest.

        Returns:
            The number of documents verified.

        Raises:
            ValueError: If a document's pairs do not reproduce its digest.
        """
        with self._lock(), self._connect() as db:
            names = dict((term_id, term) for term, term_id in db.execute("SELECT term, id FROM terms"))
            rows = db.execute("SELECT digest, off, n, tokens, tf_sha256 FROM docs ORDER BY off").fetchall()
            data = np.fromfile(self.pairs, dtype="<u4").reshape(-1, 2)
            for digest, offset, count, tokens, expected in rows:
                block = data[offset:offset + count]
                counts = Counter({names[int(term_id)]: int(tf) for term_id, tf in block})
                if len(block) != count or sum(counts.values()) != tokens or tf_digest(counts) != expected:
                    raise ValueError(f"Lexical store document {digest.hex()} does not match its digest")
        return len(rows)


def rank(
    doc: np.ndarray, term: np.ndarray, tf: np.ndarray, lengths: np.ndarray,
    queries: Sequence[Sequence[tuple[int, int]]], k: int,
) -> dict[str, list[np.ndarray]]:
    """Rank a corpus for each query with BM25 and cosine TF-IDF.

    Bit-for-bit the arithmetic of :func:`metrics.lexical_rankings`: per-term
    contributions in float64 accumulated into float32 in query-term order,
    TF-IDF norms accumulated per document in the corpus's first-seen term
    order, and ties broken by ordinal.

    Args:
        doc: Document ordinal of each pair (non-decreasing).
        term: Term id of each pair.
        tf: Term frequency of each pair.
        lengths: Token count of each document.
        queries: For each query, ``(term id, query tf)`` in first-occurrence order.
        k: The number of results per query.

    Returns:
        ``{"bm25": [...], "tfidf": [...]}``, each a list with one array of
        the top-k document ordinals per query.
    """
    n = len(lengths)
    results: dict[str, list[np.ndarray]] = {"bm25": [], "tfidf": []}
    if not n:
        empty = np.empty(0, dtype=np.int64)
        return {name: [empty for _ in queries] for name in results}
    avgdl = max(float(lengths.mean()), 1)
    order = np.argsort(term, kind="stable")
    by_term = term[order]
    terms, first, df = np.unique(by_term, return_index=True, return_counts=True)
    ends = first + df
    p_doc, p_tf = doc[order], tf[order]
    idf_of_df = {int(d): math.log((1 + n) / (1 + d)) + 1 for d in np.unique(df)}
    idf = np.array([idf_of_df[int(d)] for d in df], dtype=np.float64)
    weights = (1 + np.log(p_tf)) * np.repeat(idf, df)

    # Norms: each document sums its squared weights in the order its terms first appear in the corpus.
    seen = np.empty(len(term), dtype=np.int64)
    _, first_seen = np.unique(term, return_index=True)
    seen[order] = np.repeat(first_seen, df)
    within = np.lexsort((seen[order], p_doc))
    doc_start = np.searchsorted(p_doc[within], np.arange(n))
    step = np.arange(len(within)) - doc_start[p_doc[within]]
    by_step = within[np.argsort(step, kind="stable")]
    bounds = np.concatenate(([0], np.cumsum(np.bincount(step, minlength=1))))
    norms = np.zeros(n, dtype=np.float32)
    squared = weights * weights
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        chosen = by_step[lo:hi]
        norms[p_doc[chosen]] += squared[chosen]
    norms = np.sqrt(norms)
    norms[norms == 0] = 1

    position = {int(term_id): index for index, term_id in enumerate(terms)}
    everything = np.arange(n)
    for query in queries:
        bm25 = np.zeros(n, dtype=np.float32)
        tfidf = np.zeros(n, dtype=np.float32)
        for term_id, frequency in query:
            index = position.get(term_id)
            if index is None:
                continue
            ids = p_doc[first[index]:ends[index]]
            counts = p_tf[first[index]:ends[index]]
            term_idf = idf[index]
            bm25[ids] += math.log(1 + (n - len(ids) + .5) / (len(ids) + .5)) * (2.2 * counts) / (
                counts + 1.2 * (.25 + .75 * lengths[ids] / avgdl)
            )
            tfidf[ids] += weights[first[index]:ends[index]] * ((1 + math.log(frequency)) * term_idf)
        for name, scores in (("bm25", bm25), ("tfidf", tfidf / norms)):
            results[name].append(topk(scores[None], everything, k)[1][0])
    return results


def cached_lexical_rankings(
    store: LexicalStore, documents: Sequence[str], queries: Sequence[str], k: int,
) -> tuple[dict[str, list[np.ndarray]], LexicalStats]:
    """Rank like :func:`metrics.lexical_rankings`, tokenizing each new text once and each corpus once.

    Args:
        store: The shared store.
        documents: The document texts, indexed by ordinal.
        queries: The query texts.
        k: The number of results per query.

    Returns:
        ``(rankings, stats)``: rankings as from ``lexical_rankings``, and what
        was reused.
    """
    started = perf_counter()
    digests = [text_digest(text) for text in documents]
    corpus = hashlib.sha256(b"".join(digests)).hexdigest()
    stats = LexicalStats(
        documents=len(digests), distinct_texts=len(set(digests)), corpus_sha256=corpus, store=str(store.root),
    )
    identity = json.dumps(
        [FORMAT, POLICY, SCORING, corpus, list(queries), k], ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8", "surrogatepass")
    cached = store.root / "rankings" / f"{hashlib.sha256(identity).hexdigest()}.npz"
    try:
        with np.load(cached, allow_pickle=False) as saved:
            if saved["bm25"].shape[0] == saved["tfidf"].shape[0] == len(queries):
                stats.rankings_cache_hit = True
                stats.total_seconds = perf_counter() - started
                return {name: list(saved[name]) for name in ("bm25", "tfidf")}, stats
    except (OSError, ValueError, KeyError):
        pass
    tick = perf_counter()
    stats.tokenized = store.add(dict(zip(digests, documents)))
    stats.tokenize_seconds = perf_counter() - tick
    tick = perf_counter()
    doc, term, tf, lengths = store.postings(digests)
    query_counts = [term_counts(query) for query in queries]
    ids = store.term_ids([term for counts in query_counts for term in counts])
    query_terms = [[(ids[term], count) for term, count in counts.items() if term in ids] for counts in query_counts]
    rankings = rank(doc, term, tf, lengths, query_terms, k)
    stats.rank_seconds = perf_counter() - tick
    width = min(k, len(digests))
    arrays = {name: np.array(ranks, dtype=np.int64).reshape(len(queries), width) for name, ranks in rankings.items()}
    with tempfile.NamedTemporaryFile(dir=cached.parent, prefix=".pending-", suffix=".npz", delete=False) as stream:
        np.savez(stream, **arrays)
    Path(stream.name).replace(cached)
    stats.total_seconds = perf_counter() - started
    return rankings, stats
