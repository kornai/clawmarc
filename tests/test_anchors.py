"""Anchor (Fisher–Rao) compression: transform, arms and training."""

import numpy as np
import pytest

from mintkit.anchors import AnchorTransform, fisher_rao
from mintkit.compress import PCA, Full, Int8, Linear, Truncate

torch = pytest.importorskip("torch")
from mintkit.anchor_train import (  # noqa: E402
    TrainConfig, TrainPool, build_candidates, random_anchors, spherical_kmeans, train_anchors,
    train_linear,
)


def unit(rng, rows, n):
    x = rng.standard_normal((rows, n)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize("tau", [0.005, 0.1, 1.0])
def test_transform_unit_norm_and_finite(rng, tau):
    t = AnchorTransform(B=unit(rng, 32, 48), tau=tau)
    Z = unit(rng, 100, 48) * 50  # large score scale
    c = t(Z)
    assert c.shape == (100, 32)
    assert np.isfinite(c).all()
    np.testing.assert_allclose(np.linalg.norm(c, axis=1), 1, atol=1e-5)
    np.testing.assert_allclose((c ** 2).sum(axis=1), 1, atol=1e-5)


def test_save_load_roundtrip(tmp_path, rng):
    t = AnchorTransform(B=unit(rng, 16, 24), tau=0.07, mu=rng.standard_normal(24).astype(np.float32), meta={"x": 1})
    t.save(tmp_path / "a")
    u = AnchorTransform.load(tmp_path / "a")
    Z = unit(rng, 10, 24)
    assert np.array_equal(t(Z), u(Z))
    assert u.meta == {"x": 1}


def test_inner_product_ranks_like_fisher_rao(rng):
    t = AnchorTransform(B=unit(rng, 20, 30), tau=0.2)
    Q, Z = unit(rng, 5, 30), unit(rng, 200, 30)
    ip = t(Q.astype(np.float64)) @ t(Z.astype(np.float64)).T
    fr = fisher_rao(np.exp(t.log_probs(Q.astype(np.float64))), np.exp(t.log_probs(Z.astype(np.float64))))
    for row in range(5):
        assert np.array_equal(np.argsort(-ip[row], kind="stable"), np.argsort(fr[row], kind="stable"))


def test_query_and_document_paths_agree(rng):
    from mintkit.compress import Anchor
    t = AnchorTransform(B=unit(rng, 8, 12), tau=0.1)
    arm = Anchor("anchor", transform=t)
    Z = unit(rng, 7, 12)
    assert np.array_equal(arm.docs(Z), arm.queries(Z))


def test_linear_euclidean_augmentation(rng):
    B = unit(rng, 16, 32)
    arm = Linear("linear", B=B)
    Q, Z = unit(rng, 6, 32), unit(rng, 300, 32)
    scores = arm.queries(Q) @ arm.docs(Z).T
    vq, vz = arm._v(Q), arm._v(Z).astype(np.float16).astype(np.float32)
    d2 = ((vq[:, None, :] - vz[None]) ** 2).sum(-1)
    for row in range(6):  # top of the ranking agrees with brute-force Euclidean (fp16 ties aside)
        assert np.argsort(-scores[row])[0] == np.argsort(d2[row])[0]
    assert arm.dim == 17 and arm.bytes_per_doc == 34


def test_other_arms_shapes(rng):
    Z = unit(rng, 500, 64)
    assert Full("full", n=64).docs(Z).shape == (500, 64)
    tr = Truncate("t", d=16)
    np.testing.assert_allclose(np.linalg.norm(tr.docs(Z), axis=1), 1, atol=1e-3)
    pca = PCA.fit(Z, 8)
    assert pca.docs(Z).shape == (500, 8) and pca.bytes_per_doc == 16
    q8 = Int8.fit(Z)
    assert q8.bytes_per_doc == 64 and np.abs(q8.docs(Z) - Z).max() < q8.scale.max()


def test_pool_excludes_and_checks(rng):
    with pytest.raises(ValueError):
        TrainPool(unit(rng, 3, 4), ["a", "b", "c"], frozenset({"b"}))
    pool = TrainPool(unit(rng, 300, 16), [f"d{i}" for i in range(300)], frozenset({"x"}))
    cands = build_candidates(unit(rng, 20, 16), pool, n_top=4, n_hard=6, hard_depth=20, n_random=10)
    assert cands.rows.shape == (20, 20)
    assert cands.rows.max() < 300
    assert all(len(set(r)) == 20 for r in cands.rows.tolist())


def test_kmeans_unit_centroids(rng):
    C, info = spherical_kmeans(unit(rng, 400, 16), 10, seed=1)
    np.testing.assert_allclose(np.linalg.norm(C, axis=1), 1, atol=1e-5)
    assert info["empty"] == 0


def test_training_reduces_loss_and_improves_neighbours(rng):
    n, m = 32, 16
    centers = unit(rng, 40, n)
    docs = centers[rng.integers(0, 40, 2000)] + 0.3 * rng.standard_normal((2000, n)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    queries = docs[:300] + 0.2 * rng.standard_normal((300, n)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    pool = TrainPool(docs, [str(i) for i in range(2000)])
    cands = build_candidates(queries, pool, n_top=4, n_hard=12, hard_depth=50, n_random=16)
    true_top = np.argsort(-(queries @ docs.T), axis=1)[:, :10]

    def recall(t):
        s = t(queries) @ t(docs).T
        got = np.argsort(-s, axis=1)[:, :10]
        return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(got, true_top)])

    B0 = random_anchors(m, n, seed=3)
    t, hist = train_anchors(B0, queries, pool, cands, TrainConfig(tau=0.1, epochs=6, patience=10, lr=1e-2),
                            dev_score=recall)
    assert hist[-1]["loss"] < hist[1]["loss"]
    assert hist[-1]["dev"] > hist[0]["dev"]
    np.testing.assert_allclose(np.linalg.norm(t.B, axis=1), 1, atol=1e-5)


def test_dotted_names_do_not_collide(tmp_path, rng):
    a = AnchorTransform(B=unit(rng, 4, 6), tau=0.1)
    b = AnchorTransform(B=unit(rng, 4, 6), tau=0.1)
    a.save(tmp_path / "m_tau0.1_kmeans")
    b.save(tmp_path / "m_tau0.1_random")
    assert np.array_equal(AnchorTransform.load(tmp_path / "m_tau0.1_kmeans").B, a.B)
    assert np.array_equal(AnchorTransform.load(tmp_path / "m_tau0.1_random").B, b.B)


def test_training_works_at_large_tau(rng):
    """At large tau the student scores bunch up; T_B must go below the old 0.002 floor and training must still help."""
    n, m = 32, 16
    centers = unit(rng, 40, n)
    docs = centers[rng.integers(0, 40, 2000)] + 0.3 * rng.standard_normal((2000, n)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    queries = docs[:300] + 0.2 * rng.standard_normal((300, n)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    pool = TrainPool(docs, [str(i) for i in range(2000)])
    cands = build_candidates(queries, pool, n_top=4, n_hard=12, hard_depth=50, n_random=16)
    true_top = np.argsort(-(queries @ docs.T), axis=1)[:, :10]

    def recall(t):
        got = np.argsort(-(t(queries) @ t(docs).T), axis=1)[:, :10]
        return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(got, true_top)])

    t, hist = train_anchors(random_anchors(m, n, seed=3), queries, pool, cands,
                            TrainConfig(tau=1.0, epochs=6, patience=10, lr=1e-2), dev_score=recall)
    assert t.meta["TB_init"] < 0.002
    assert hist[-1]["loss"] < hist[1]["loss"]
    assert max(h["dev"] for h in hist[1:]) > hist[0]["dev"]


def _clustered(rng, n=32, docs_n=2000, queries_n=300):
    centers = unit(rng, 40, n)
    docs = centers[rng.integers(0, 40, docs_n)] + 0.3 * rng.standard_normal((docs_n, n)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    queries = docs[:queries_n] + 0.2 * rng.standard_normal((queries_n, n)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return docs, queries


def test_linear_starts_at_pca(rng):
    docs, queries = _clustered(rng)
    pool = TrainPool(docs, [str(i) for i in range(len(docs))])
    cands = build_candidates(queries, pool, n_top=4, n_hard=12, hard_depth=50, n_random=16)
    pca = PCA.fit(docs, 8)
    arm, hist = train_linear(pca.components, pca.mean, queries, pool, cands, TrainConfig(epochs=0))
    assert arm.name == "linear-pca" and arm.params["selected_epoch"] == 0 and len(hist) == 1
    np.testing.assert_array_equal(arm.docs(docs), pca.docs(docs))
    np.testing.assert_array_equal(arm.queries(queries), pca.queries(queries))


def test_linear_training_improves_on_pca(rng):
    docs, queries = _clustered(rng)
    pool = TrainPool(docs, [str(i) for i in range(len(docs))])
    cands = build_candidates(queries, pool, n_top=4, n_hard=12, hard_depth=50, n_random=16)
    true_top = np.argsort(-(queries @ docs.T), axis=1)[:, :10]

    def recall(arm):
        got = np.argsort(-(arm.queries(queries) @ arm.docs(docs).T), axis=1)[:, :10]
        return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(got, true_top)])

    pca = PCA.fit(docs, 6)
    arm, hist = train_linear(pca.components, pca.mean, queries, pool, cands,
                             TrainConfig(epochs=15, patience=15, lr=1e-2), dev_score=recall)
    assert hist[0]["dev"] == pytest.approx(recall(pca))
    assert hist[-1]["loss"] < hist[1]["loss"]
    assert recall(arm) > recall(pca)
    assert arm.params["selected_epoch"] > 0
