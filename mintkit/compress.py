"""Vector compression arms for the anchor experiment, behind one interface.

Every arm maps document and query embeddings (rows, L2-normalised, width ``n``) to the vectors an
inner-product backend searches. Ranking is by ``queries @ docs.T`` for every arm; arms whose
metric is not the inner product (Euclidean for the linear control) are rewritten so that it is.
Stored vectors are fp16 (``store``), as are the card vectors, unless the arm says otherwise.

Arms:

* ``full``: the original vector (arm A).
* ``truncate``: the first ``d`` dimensions, renormalised (Matryoshka truncation).
* ``pca``: top ``m`` principal components of the training pool, cosine.
* ``anchor``: ``sqrt(softmax(B (z - mu) / tau))`` (:class:`mintkit.anchors.AnchorTransform`).
* ``linear``: the centered linear control ``v(z) = B z - mean(B z)``, Euclidean (documents
  stored as ``[v, -|v|^2/2]``, queries as ``[v, 1]``) or cosine.
* ``int8``: per-dimension symmetric scalar quantisation of the full vector, scales fitted on the pool.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .anchors import AnchorTransform


def _normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def store(x: np.ndarray, dtype: Any = np.float16) -> np.ndarray:
    """Round to the storage precision and come back to float32 for scoring."""
    return np.asarray(x, dtype=dtype).astype(np.float32)


@dataclass
class Arm:
    """Base class. ``docs``/``queries`` return float32 matrices already rounded to storage precision."""
    name: str
    params: dict[str, Any] = field(default_factory=dict)

    def docs(self, Z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def queries(self, Q: np.ndarray) -> np.ndarray:
        return self.docs(Q)

    @property
    def dim(self) -> int:
        raise NotImplementedError

    @property
    def bytes_per_doc(self) -> int:
        return 2 * self.dim  # fp16

    def label(self) -> str:
        extra = ",".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.name}[{extra}]" if extra else self.name


@dataclass
class Full(Arm):
    n: int = 0

    def docs(self, Z: np.ndarray) -> np.ndarray:
        return store(Z)

    @property
    def dim(self) -> int:
        return self.n


@dataclass
class Truncate(Arm):
    d: int = 0

    def docs(self, Z: np.ndarray) -> np.ndarray:
        return store(_normalize(np.asarray(Z, np.float32)[:, :self.d]))

    @property
    def dim(self) -> int:
        return self.d


@dataclass
class PCA(Arm):
    """Top-m principal directions of the pool; projections renormalised (cosine)."""
    mean: np.ndarray | None = None
    components: np.ndarray | None = None  # (m, n)

    @classmethod
    def fit(cls, pool: np.ndarray, m: int) -> PCA:
        pool = np.asarray(pool, np.float64)
        mean = pool.mean(axis=0)
        _, _, vt = np.linalg.svd(pool - mean, full_matrices=False)
        return cls("pca", {"m": m}, mean=mean.astype(np.float32), components=vt[:m].astype(np.float32))

    def docs(self, Z: np.ndarray) -> np.ndarray:
        return store(_normalize((np.asarray(Z, np.float32) - self.mean) @ self.components.T))

    @property
    def dim(self) -> int:
        return int(self.components.shape[0])


@dataclass
class Anchor(Arm):
    transform: AnchorTransform | None = None

    def docs(self, Z: np.ndarray) -> np.ndarray:
        return store(self.transform(np.asarray(Z, np.float32)))

    @property
    def dim(self) -> int:
        return self.transform.m


@dataclass
class Linear(Arm):
    """Arm D: ``v(z) = B (z - mu) - mean(B (z - mu)) 1`` with a trained anchor matrix, no softmax.

    ``metric="euclidean"``: rank by ``-|q - v|^2`` through an inner product, with documents
    ``[v, -|v|^2/2]`` and queries ``[v, 1]`` (the dropped ``-|q|^2/2`` is constant per query).
    ``metric="cosine"``: renormalised ``v``.
    """
    B: np.ndarray | None = None
    mu: np.ndarray | None = None
    metric: str = "euclidean"

    def _v(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, np.float32)
        if self.mu is not None:
            Z = Z - self.mu
        v = Z @ self.B.astype(np.float32).T
        return v - v.mean(axis=1, keepdims=True)

    def docs(self, Z: np.ndarray) -> np.ndarray:
        v = self._v(Z)
        if self.metric == "cosine":
            return store(_normalize(v))
        v = store(v)  # the stored coordinates; the norm column is computed from them
        return np.hstack([v, store(-0.5 * (v * v).sum(axis=1, keepdims=True))])

    def queries(self, Q: np.ndarray) -> np.ndarray:
        v = self._v(Q)
        if self.metric == "cosine":
            return store(_normalize(v))
        return np.hstack([store(v), np.ones((len(v), 1), np.float32)])

    @property
    def dim(self) -> int:
        return int(self.B.shape[0]) + (self.metric == "euclidean")


@dataclass
class Int8(Arm):
    """Symmetric per-dimension int8; queries stay in float (asymmetric distance computation)."""
    scale: np.ndarray | None = None  # (n,)

    @classmethod
    def fit(cls, pool: np.ndarray, quantile: float = 1.0) -> Int8:
        absmax = np.quantile(np.abs(np.asarray(pool, np.float32)), quantile, axis=0)
        return cls("int8", {} if quantile == 1.0 else {"q": quantile}, scale=np.maximum(absmax, 1e-8) / 127.0)

    def codes(self, Z: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(np.asarray(Z, np.float32) / self.scale), -127, 127).astype(np.int8)

    def docs(self, Z: np.ndarray) -> np.ndarray:
        return self.codes(Z).astype(np.float32) * self.scale

    def queries(self, Q: np.ndarray) -> np.ndarray:
        return np.asarray(Q, np.float32)

    @property
    def dim(self) -> int:
        return int(self.scale.shape[0])

    @property
    def bytes_per_doc(self) -> int:
        return self.dim
