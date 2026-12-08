"""The persistent lexical store reproduces the in-memory BM25/TF-IDF baselines and reuses work."""

import json
from pathlib import Path

import numpy as np
import pytest

from mintkit.cli import main
from mintkit.models import ModelSpec
from mintkit.retrieve.lexical import LexicalStore, cached_lexical_rankings
from mintkit.retrieve.metrics import lexical_rankings

WORDS = ["alpha", "beta", "gamma", "delta", "x_y", "naïve", "ﬁle", "file", "Ⅻ", "12", "ÉTÉ", "été", "straße", "STRASSE"]


def _corpus(seed, n=300):
    rng = np.random.default_rng(seed)
    vocabulary = WORDS + [f"w{index}" for index in range(400)]
    documents = []
    for _ in range(n):
        size = int(rng.integers(0, 60))
        documents.append(" ".join(rng.choice(vocabulary, size, p=None)))
    documents[3] = ""
    documents[7] = documents[8] = documents[9] = "alpha beta beta"  # exact ties
    documents[10] = "__ _ ,,, ;"  # no tokens
    queries = [" ".join(rng.choice(vocabulary, int(rng.integers(1, 8)))) for _ in range(40)]
    queries += ["", "alpha alpha alpha beta", "unknownterm", "x_y X Y", "ﬁle FILE", "beta"]
    return documents, queries


def _assert_same(expected, actual):
    assert expected.keys() == actual.keys()
    for name in expected:
        assert len(expected[name]) == len(actual[name])
        for left, right in zip(expected[name], actual[name], strict=True):
            assert np.array_equal(left, right), name


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("k", [5, 100, 1000])
def test_cached_rankings_match_reference(tmp_path, seed, k):
    documents, queries = _corpus(seed)
    rankings, stats = cached_lexical_rankings(LexicalStore(tmp_path), documents, queries, k)
    _assert_same(lexical_rankings(documents, queries, k), rankings)
    assert not stats.rankings_cache_hit and stats.tokenized == stats.distinct_texts


def test_each_text_is_tokenized_once_across_orders_and_subsets(tmp_path):
    documents, queries = _corpus(5)
    store = LexicalStore(tmp_path / "store")
    first, stats = cached_lexical_rankings(store, documents, queries, 50)
    assert stats.tokenized == len(set(documents))

    again, stats = cached_lexical_rankings(LexicalStore(tmp_path / "store"), documents, queries, 50)
    assert stats.rankings_cache_hit and stats.tokenized == 0
    _assert_same(first, again)

    order = np.random.default_rng(9).permutation(len(documents))
    shuffled = [documents[index] for index in order]
    subset = shuffled[: len(shuffled) // 2]
    for corpus in (shuffled, subset, subset[::-1]):
        rankings, stats = cached_lexical_rankings(store, corpus, queries, 50)
        assert not stats.rankings_cache_hit and stats.tokenized == 0
        _assert_same(lexical_rankings(corpus, queries, 50), rankings)

    rankings, stats = cached_lexical_rankings(store, [*subset, "a brand new document"], queries, 50)
    assert stats.tokenized == 1
    _assert_same(lexical_rankings([*subset, "a brand new document"], queries, 50), rankings)
    assert store.verify() == len(set(documents)) + 1


def test_store_drops_uncommitted_pairs_and_detects_corruption(tmp_path):
    store = LexicalStore(tmp_path)
    cached_lexical_rankings(store, ["one two", "two three"], ["two"], 2)
    size = store.pairs.stat().st_size
    with store.pairs.open("ab") as stream:
        stream.write(b"\x01\x00\x00\x00\x09")  # an interrupted add
    rankings, _ = cached_lexical_rankings(store, ["one two", "four"], ["four two"], 2)
    _assert_same(lexical_rankings(["one two", "four"], ["four two"], 2), rankings)
    assert store.pairs.stat().st_size == size + 8
    assert store.verify() == 3

    data = bytearray(store.pairs.read_bytes())
    data[4] ^= 1
    store.pairs.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="does not match"):
        store.verify()


def test_eval_reuses_lexical_rankings_across_reductions(tmp_path, capsys, monkeypatch, fake_model):
    monkeypatch.setattr(ModelSpec, "load", lambda self, *_args, **_kwargs: fake_model(dimensions=self.dim))
    source = tmp_path / "corpus"
    source.mkdir()
    words = ["apple", "banana", "cherry", "durian", "elder", "fig"]
    for index in range(12):
        (source / f"{index}.txt").write_text(" ".join(words[(index + j) % 6] for j in range(index + 3)), encoding="utf-8")
    (tmp_path / "queries.tsv").write_text("q1\tapple banana\nq2\tfig\n", encoding="utf-8")
    (tmp_path / "qrels.tsv").write_text("q1\t0.txt\t1\nq1\t6.txt\t1\nq2\t5.txt\t1\n", encoding="utf-8")
    assert main([
        "mint", f"folder:{source}", "--models", "bge", "--issued-unix", "1782071790", "--quiet",
        "--keep-chunk-vectors", "--keep-full-text", "--no-direct-ids", "--runs-dir", str(tmp_path / "runs"),
        "--queries", str(tmp_path / "queries.tsv"), "--qrels", str(tmp_path / "qrels.tsv"),
    ]) == 0
    run = Path(capsys.readouterr().out.strip())
    assert main(["reduce", str(run), "--reductions", "mean", "max"]) == 0

    def lexical(cache):
        assert main(["eval", str(run), "--backends", "numpy", "--lexical-cache", cache,
                     "--output", str(tmp_path / f"{Path(cache).name}.csv")]) == 0
        return {path.parent.name: json.loads(path.read_text(encoding="utf-8"))["lexical"]
                for path in sorted((run / "eval").rglob("results.json"))}

    reference = lexical("off")
    cached = lexical(str(tmp_path / "store"))
    assert len(cached) >= 3
    hits = []
    for label, fields in cached.items():
        assert fields.keys() == reference[label].keys() >= {"card", "full"}
        for name, field in fields.items():
            assert {metric: field[metric] for metric in ("bm25", "tfidf")} == {
                metric: reference[label][name][metric] for metric in ("bm25", "tfidf")
            }
            hits.append(field["lexical_index"]["rankings_cache_hit"])
    # Only the first evaluation of each distinct text field ranks; card and
    # full text coincide here (short documents fit in the body prefix).
    assert hits[0] is False and hits.count(False) <= 2 and all(hits[2:])
    assert sum(field["lexical_index"]["tokenized"] for fields in cached.values() for field in fields.values()) <= 24
