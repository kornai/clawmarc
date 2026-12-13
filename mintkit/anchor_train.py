"""Training of anchor matrices for :class:`mintkit.anchors.AnchorTransform` (offline, torch).

Pipeline (Áron Világi's proposal, as planned in
``Blackboard/dim_red/CLAUDE_anchor_fisher_rao_plan_20261213.md``):

1. :class:`TrainPool`: the document ids training may touch; test and dev relevant documents
   are excluded, and every stage asserts that it reads only from the pool.
2. :func:`spherical_kmeans`: initial anchors (k-means++ seeding, cosine assignment, renormalised
   centroids). A random-normalised initialisation is kept as a control.
3. :func:`build_candidates`: for each training query, the teacher's top documents, hard negatives
   from the teacher's ranks just below, and random negatives, all from the pool.
4. :func:`train_anchors`: distillation. The loss is ``KL(teacher || student)`` over each query's
   candidates, with teacher logits ``q.z / T0`` and student logits ``<c(q), c(z)> / T_B``.
   Adam; rows of ``B`` renormalised after every step; ``tau`` and ``T_B`` optionally learnable;
   model selection by a caller-supplied dev score (early stopping with patience).
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .anchors import AnchorTransform


# --------------------------------------------------------------------------------------- pool


@dataclass
class TrainPool:
    """The documents training may use: vectors (rows), their ids, and the excluded ids.

    Construction fails if an excluded id is in the pool. :meth:`check` asserts that a set of ids
    (k-means input, candidates, ...) is inside the pool.
    """
    vectors: np.ndarray
    ids: list[str]
    excluded: frozenset[str] = frozenset()
    _index: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.ids) != len(self.vectors):
            raise ValueError("pool ids and vectors differ in length")
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("pool ids repeat")
        leaked = self.excluded.intersection(self.ids)
        if leaked:
            raise ValueError(f"{len(leaked)} excluded ids in the training pool, e.g. {sorted(leaked)[0]}")
        self._index = {doc: row for row, doc in enumerate(self.ids)}

    def __len__(self) -> int:
        return len(self.ids)

    def rows(self, ids: Sequence[str]) -> np.ndarray:
        return np.array([self._index[doc] for doc in ids], dtype=np.int64)

    def check(self, rows: np.ndarray) -> None:
        """Assert that pool row indices are valid and none points at an excluded id."""
        rows = np.asarray(rows)
        if rows.size and (rows.min() < 0 or rows.max() >= len(self.ids)):
            raise AssertionError("row index outside the training pool")
        if self.excluded:
            used = {self.ids[i] for i in np.unique(rows)}
            if used & self.excluded:
                raise AssertionError("excluded id used in training")

    def digest(self) -> str:
        return hashlib.sha256("\n".join(sorted(self.ids)).encode()).hexdigest()


# ------------------------------------------------------------------------------------ helpers


def _torch():
    import torch
    return torch


def pick_device(min_free_mb: int = 3000) -> str:
    """``cuda`` if a GPU with at least ``min_free_mb`` free memory exists, else ``cpu`` (the GPU is shared)."""
    torch = _torch()
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free >= min_free_mb * 2**20:
            return "cuda"
    return "cpu"


# ------------------------------------------------------------------------------------ k-means


def spherical_kmeans(
    X: np.ndarray, k: int, *, iters: int = 50, seed: int = 42, device: str = "cpu", tol: float = 1e-6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Spherical k-means: cosine assignment, centroids renormalised after every update.

    Seeding is k-means++ on the cosine distance ``1 - cos``. Empty clusters are re-seeded with the
    point farthest from its centroid.

    Returns:
        ``(centroids (k, n) float32 unit rows, info)`` with the objective (mean cosine to the
        assigned centroid), iterations and cluster sizes.
    """
    torch = _torch()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.nn.functional.normalize(torch.as_tensor(np.asarray(X, np.float32), device=device), dim=1)
    n = len(x)
    if k > n:
        raise ValueError(f"k={k} > {n} points")
    first = int(torch.randint(n, (1,), generator=gen))
    centers = [x[first]]
    dist = (1 - x @ x[first]).clamp_min(0)
    for _ in range(1, k):
        probs = (dist / dist.sum()).cpu() if float(dist.sum()) > 0 else torch.full((n,), 1 / n)
        nxt = int(torch.multinomial(probs, 1, generator=gen))
        centers.append(x[nxt])
        dist = torch.minimum(dist, (1 - x @ x[nxt]).clamp_min(0))
    C = torch.stack(centers)
    prev = -math.inf
    for it in range(1, iters + 1):
        sims = x @ C.T
        best, assign = sims.max(dim=1)
        objective = float(best.mean())
        sums = torch.zeros_like(C).index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=k)
        for empty in torch.nonzero(counts == 0).flatten().tolist():
            far = int(best.argmin())
            sums[empty] = x[far]
            best[far] = 2.0
        C = torch.nn.functional.normalize(sums, dim=1)
        if objective - prev < tol:
            break
        prev = objective
    sizes = torch.bincount((x @ C.T).argmax(dim=1), minlength=k)
    return C.cpu().numpy(), {
        "objective": objective, "iterations": it, "min_size": int(sizes.min()), "max_size": int(sizes.max()),
        "empty": int((sizes == 0).sum()),
    }


def random_anchors(m: int, n: int, seed: int = 42) -> np.ndarray:
    """Random unit rows: the control for the k-means initialisation."""
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((m, n)).astype(np.float32)
    return B / np.linalg.norm(B, axis=1, keepdims=True)


# --------------------------------------------------------------------------------- candidates


@dataclass
class Candidates:
    """Per training query: candidate pool rows and the teacher scores ``q.z`` for them."""
    rows: np.ndarray    # (queries, c) int64 pool rows
    scores: np.ndarray  # (queries, c) float32 teacher cosine
    kinds: dict[str, int]

    def save(self, path) -> None:
        np.savez(path, rows=self.rows, scores=self.scores, **{f"kind_{k}": v for k, v in self.kinds.items()})

    @classmethod
    def load(cls, path) -> Candidates:
        with np.load(path) as data:
            kinds = {k[5:]: int(data[k]) for k in data.files if k.startswith("kind_")}
            return cls(data["rows"], data["scores"], kinds)


def build_candidates(
    Q: np.ndarray, pool: TrainPool, *, n_top: int = 8, n_hard: int = 24, hard_depth: int = 100,
    n_random: int = 32, seed: int = 42, device: str = "cpu", batch: int = 1024,
) -> Candidates:
    """Teacher candidate sets from the pool: ``n_top`` best, ``n_hard`` sampled from teacher ranks
    ``n_top+1 .. hard_depth``, ``n_random`` sampled uniformly from the rest of the pool."""
    torch = _torch()
    rng = np.random.default_rng(seed)
    D = torch.as_tensor(np.asarray(pool.vectors, np.float32), device=device)
    total = n_top + n_hard + n_random
    rows = np.empty((len(Q), total), dtype=np.int64)
    for start in range(0, len(Q), batch):
        q = torch.as_tensor(np.asarray(Q[start:start + batch], np.float32), device=device)
        ranked = (q @ D.T).topk(hard_depth, dim=1).indices.cpu().numpy()
        for i, order in enumerate(ranked):
            hard = rng.choice(order[n_top:], size=n_hard, replace=False)
            taken = set(order.tolist())
            rand = []
            while len(rand) < n_random:
                draw = rng.integers(0, len(pool), size=2 * n_random)
                rand.extend(int(d) for d in draw if d not in taken and not taken.add(int(d)))
            rows[start + i] = np.concatenate([order[:n_top], hard, np.array(rand[:n_random])])
    pool.check(rows)
    scores = np.einsum("qn,qcn->qc", np.asarray(Q, np.float32), np.asarray(pool.vectors, np.float32)[rows])
    return Candidates(rows, scores.astype(np.float32), {"top": n_top, "hard": n_hard, "random": n_random})


# ----------------------------------------------------------------------------------- training


@dataclass
class TrainConfig:
    tau: float = 0.1
    learn_tau: bool = False
    tau_bounds: tuple[float, float] = (0.01, 1.0)
    centered: bool = False
    T0: float = 0.05          # teacher temperature (cosine scores)
    TB: float | None = None   # student temperature, initial value; None: matched to the data (see train_anchors)
    learn_TB: bool = True
    # Lower bound far below what any tau needs: at large tau the <c(q), c(z)> scores of a query's
    # candidates differ by ~1e-3, so T_B must reach ~1e-4. (Until 2026-12-13 the floor was 0.002,
    # which stopped training at tau >= 0.2.)
    TB_bounds: tuple[float, float] = (1e-6, 1.0)
    lr: float = 1e-3
    batch: int = 64
    epochs: int = 30
    patience: int = 5
    seed: int = 42


def _c(torch, Z, B, mu, tau):
    if mu is not None:
        Z = Z - mu
    return torch.exp(0.5 * torch.log_softmax(Z @ B.T / tau, dim=-1))


def diagnostics(transform: AnchorTransform, Z: np.ndarray) -> dict[str, float]:
    """Entropy of p(z) relative to log m, effective anchors exp(H(mean p)), anchor cosines, NaN check."""
    logp = transform.log_probs(np.asarray(Z, np.float32))
    p = np.exp(logp)
    H = -(p * logp).sum(axis=1) / math.log(transform.m)
    mean_p = p.mean(axis=0)
    B = transform.B.astype(np.float32)
    cos = B @ B.T
    np.fill_diagonal(cos, -1)
    return {
        "entropy_mean": float(H.mean()), "entropy_min": float(H.min()), "entropy_max": float(H.max()),
        "effective_anchors": float(np.exp(-(mean_p * np.log(mean_p + 1e-30)).sum())),
        "max_anchor_cos": float(cos.max()), "finite": bool(np.isfinite(p).all()),
    }


def initial_TB(Qt, D, rows, B0, mu_t, config: TrainConfig, teacher_scores: np.ndarray, sample: int = 2048) -> float:
    """Initial student temperature that gives the student logits the teacher's spread.

    ``T0 * median_q std(student scores) / median_q std(teacher scores)`` over the candidates of up
    to ``sample`` training queries, with the initial anchors. Without it T_B would have to travel
    from a fixed start (log-space steps of about ``lr`` per Adam step) to ~1e-4 at large tau, which
    takes longer than early stopping allows.
    """
    torch = _torch()
    idx = torch.arange(min(sample, len(Qt)), device=Qt.device)
    with torch.no_grad():
        B = torch.as_tensor(np.asarray(B0, np.float32), device=Qt.device)
        cq = _c(torch, Qt[idx], B, mu_t, config.tau)
        cd = _c(torch, D[rows[idx]], B, mu_t, config.tau)
        student = torch.einsum("bm,bcm->bc", cq, cd).std(dim=1).median().item()
    teacher = float(np.median(teacher_scores[: len(idx)].std(axis=1)))
    return config.T0 * student / max(teacher, 1e-12)


def train_anchors(
    B0: np.ndarray, Q: np.ndarray, pool: TrainPool, cands: Candidates, config: TrainConfig, *,
    mu: np.ndarray | None = None, dev_score: Callable[[AnchorTransform], float] | None = None,
    diag_rows: np.ndarray | None = None, device: str = "cpu", log: Callable[[str], None] | None = None,
    meta: dict[str, Any] | None = None,
) -> tuple[AnchorTransform, list[dict[str, Any]]]:
    """Distil the teacher's candidate distributions into anchor matrix ``B``.

    Args:
        B0: Initial anchors ``(m, n)``.
        Q: Training query vectors, aligned with ``cands.rows``.
        pool: The training pool (candidates index into it).
        cands: Candidate rows and teacher scores.
        config: Hyperparameters.
        mu: Centering vector (used when ``config.centered``).
        dev_score: Higher-is-better selection score for a transform (dev nDCG@10); evaluated after
            every epoch and before training. Without it, training loss selects.
        diag_rows: Pool rows for the per-epoch diagnostics.

    Returns:
        ``(best transform, history)``; the history has one entry per epoch (epoch 0: before training).
    """
    torch = _torch()
    pool.check(cands.rows)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    dev = torch.device(device)
    D = torch.as_tensor(np.asarray(pool.vectors, np.float32), device=dev)
    Qt = torch.as_tensor(np.asarray(Q, np.float32), device=dev)
    rows = torch.as_tensor(cands.rows, device=dev)
    teacher = torch.log_softmax(torch.as_tensor(cands.scores, device=dev) / config.T0, dim=1)
    mu_t = torch.as_tensor(mu, device=dev) if (config.centered and mu is not None) else None
    B = torch.nn.Parameter(torch.as_tensor(np.asarray(B0, np.float32), device=dev).clone())
    log_tau = torch.nn.Parameter(torch.tensor(math.log(config.tau), device=dev), requires_grad=config.learn_tau)
    TB0 = config.TB if config.TB is not None else initial_TB(Qt, D, rows, B0, mu_t, config, cands.scores)
    TB0 = min(max(TB0, config.TB_bounds[0]), config.TB_bounds[1])
    log_TB = torch.nn.Parameter(torch.tensor(math.log(TB0), device=dev), requires_grad=config.learn_TB)
    params = [B] + [p for p in (log_tau, log_TB) if p.requires_grad]
    opt = torch.optim.Adam(params, lr=config.lr)
    tau_lo, tau_hi = (math.log(v) for v in config.tau_bounds)
    tb_lo, tb_hi = (math.log(v) for v in config.TB_bounds)
    diag_Z = None if diag_rows is None else np.asarray(pool.vectors, np.float32)[diag_rows]

    def snapshot() -> AnchorTransform:
        return AnchorTransform(
            B=B.detach().cpu().numpy().copy(), tau=float(log_tau.detach().exp()),
            mu=None if mu_t is None else mu_t.cpu().numpy().copy(),
            meta={**(meta or {}), "pool_sha256": pool.digest(), "config": config.__dict__ | {"tau_bounds": list(config.tau_bounds), "TB_bounds": list(config.TB_bounds)}, "TB": float(log_TB.detach().exp()), "TB_init": TB0},
        )

    def record(epoch: int, loss: float, seconds: float) -> dict[str, Any]:
        t = snapshot()
        entry = {"epoch": epoch, "loss": loss, "tau": t.tau, "TB": float(log_TB.detach().exp()), "seconds": seconds}
        if dev_score is not None:
            entry["dev"] = float(dev_score(t))
        if diag_Z is not None:
            entry.update(diagnostics(t, diag_Z))
        if log:
            log("  epoch {epoch:2d} loss {loss:.4f} tau {tau:.4f} TB {TB:.4f}".format(**entry)
                + (f" dev {entry['dev']:.4f}" if "dev" in entry else "")
                + (f" H {entry['entropy_mean']:.3f} eff {entry['effective_anchors']:.1f}" if "entropy_mean" in entry else ""))
        return entry, t

    history = []
    entry, best_t = record(0, float("nan"), 0.0)
    history.append(entry)
    key = "dev" if dev_score is not None else None
    best_val = entry.get("dev", -math.inf)
    best_epoch, stale = 0, 0
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        order = rng.permutation(len(Qt))
        total, count = 0.0, 0
        for s in range(0, len(order), config.batch):
            idx = torch.as_tensor(order[s:s + config.batch], device=dev)
            tau = log_tau.exp()
            cq = _c(torch, Qt[idx], B, mu_t, tau)                      # (b, m)
            cd = _c(torch, D[rows[idx]], B, mu_t, tau)                 # (b, c, m)
            student = torch.log_softmax(torch.einsum("bm,bcm->bc", cq, cd) / log_TB.exp(), dim=1)
            loss = torch.nn.functional.kl_div(student, teacher[idx], log_target=True, reduction="batchmean")
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                B.data = torch.nn.functional.normalize(B.data, dim=1)
                log_tau.data.clamp_(tau_lo, tau_hi)
                log_TB.data.clamp_(tb_lo, tb_hi)
            total += float(loss.detach()) * len(idx)
            count += len(idx)
        entry, t = record(epoch, total / count, time.perf_counter() - started)
        history.append(entry)
        value = entry["dev"] if key else -entry["loss"]
        if value > best_val:
            best_val, best_t, best_epoch, stale = value, t, epoch, 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    best_t.meta["selected_epoch"] = best_epoch
    return best_t, history


# ------------------------------------------------------------------ trained linear projection


def train_linear(
    W0: np.ndarray, mu: np.ndarray, Q: np.ndarray, pool: TrainPool, cands: Candidates, config: TrainConfig, *,
    dev_score: Callable[[Any], float] | None = None, device: str = "cpu", log: Callable[[str], None] | None = None,
    meta: dict[str, Any] | None = None,
):
    """Distil the teacher into a linear projection ``v(z) = W (z - mu)`` scored by cosine.

    The control for the anchor objective that starts where PCA is: with ``W0`` the top PCA
    components and ``mu`` the pool mean, epoch 0 *is* the PCA arm. Same loss as
    :func:`train_anchors` (KL over the cached candidates, teacher logits ``q.z / T0``), student
    logits ``cos(v(q), v(z)) / T_B`` with ``T_B`` learnable and initialised to match the teacher's
    spread. ``W`` is unconstrained (no row normalisation).

    Returns:
        ``(best arm, history)``: a :class:`mintkit.compress.PCA` arm named ``linear-pca`` holding the
        selected ``W`` and ``mu`` (its ``params`` carry the training metadata), and one history
        entry per epoch (epoch 0: before training).
    """
    from .compress import PCA

    torch = _torch()
    pool.check(cands.rows)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    dev = torch.device(device)
    D = torch.as_tensor(np.asarray(pool.vectors, np.float32), device=dev)
    Qt = torch.as_tensor(np.asarray(Q, np.float32), device=dev)
    rows = torch.as_tensor(cands.rows, device=dev)
    teacher = torch.log_softmax(torch.as_tensor(cands.scores, device=dev) / config.T0, dim=1)
    mu_t = torch.as_tensor(np.asarray(mu, np.float32), device=dev)
    W = torch.nn.Parameter(torch.as_tensor(np.asarray(W0, np.float32), device=dev).clone())

    def encode(Z):
        return torch.nn.functional.normalize((Z - mu_t) @ W.T, dim=-1)

    if config.TB is not None:
        TB0 = config.TB
    else:
        with torch.no_grad():
            idx = torch.arange(min(2048, len(Qt)), device=dev)
            spread = torch.einsum("bm,bcm->bc", encode(Qt[idx]), encode(D[rows[idx]])).std(dim=1).median().item()
        TB0 = config.T0 * spread / max(float(np.median(cands.scores[: len(idx)].std(axis=1))), 1e-12)
    TB0 = min(max(TB0, config.TB_bounds[0]), config.TB_bounds[1])
    log_TB = torch.nn.Parameter(torch.tensor(math.log(TB0), device=dev), requires_grad=config.learn_TB)
    opt = torch.optim.Adam([W] + ([log_TB] if config.learn_TB else []), lr=config.lr)
    tb_lo, tb_hi = (math.log(v) for v in config.TB_bounds)

    def snapshot() -> PCA:
        return PCA("linear-pca", {"pool_sha256": pool.digest(), "TB": float(log_TB.detach().exp()), "TB_init": TB0,
                                  "config": config.__dict__ | {"tau_bounds": list(config.tau_bounds),
                                                               "TB_bounds": list(config.TB_bounds)}, **(meta or {})},
                   mean=np.asarray(mu, np.float32).copy(), components=W.detach().cpu().numpy().copy())

    def record(epoch: int, loss: float, seconds: float):
        arm = snapshot()
        entry = {"epoch": epoch, "loss": loss, "TB": arm.params["TB"], "seconds": seconds}
        if dev_score is not None:
            entry["dev"] = float(dev_score(arm))
        if log:
            log(f"  epoch {epoch:3d} loss {loss:.4f} TB {entry['TB']:.5f}" + (f" dev {entry['dev']:.4f}" if "dev" in entry else ""))
        return entry, arm

    entry, best = record(0, float("nan"), 0.0)
    history = [entry]
    best_val = entry.get("dev", -math.inf)
    best_epoch, stale = 0, 0
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        order = rng.permutation(len(Qt))
        total, count = 0.0, 0
        for s in range(0, len(order), config.batch):
            idx = torch.as_tensor(order[s:s + config.batch], device=dev)
            student = torch.log_softmax(
                torch.einsum("bm,bcm->bc", encode(Qt[idx]), encode(D[rows[idx]])) / log_TB.exp(), dim=1)
            loss = torch.nn.functional.kl_div(student, teacher[idx], log_target=True, reduction="batchmean")
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                log_TB.data.clamp_(tb_lo, tb_hi)
            total += float(loss.detach()) * len(idx)
            count += len(idx)
        entry, arm = record(epoch, total / count, time.perf_counter() - started)
        history.append(entry)
        value = entry["dev"] if dev_score is not None else -entry["loss"]
        if value > best_val:
            best_val, best, best_epoch, stale = value, arm, epoch, 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    best.params["selected_epoch"] = best_epoch
    return best, history
