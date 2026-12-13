"""Anchor embeddings with Fisher–Rao geometry (Áron Világi's proposal): the deployable part.

A document or query embedding ``z`` (length ``n``) is compressed to ``m`` coordinates::

    p(z) = softmax(B (z - mu) / tau)        # a distribution over m learned anchors
    c(z) = sqrt(p(z))                        # on the unit sphere: ||c|| = 1

Because ``||c|| = 1``, the inner product ``<c(q), c(z)>`` is the Bhattacharyya coefficient of
``p(q)`` and ``p(z)``, and the Fisher–Rao distance is ``2 arccos <c(q), c(z)>``: ranking by inner
product is ranking by Fisher–Rao distance, so the compressed vectors go through the ordinary
inner-product backends unchanged.

Numpy only (no torch at query time). ``B`` is trained offline by :mod:`mintkit.anchor_train`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "mintkit-anchors-1"


def _files(path: str | Path) -> tuple[Path, Path]:
    """``(<path>.npz, <path>.json)``; ``path`` may end in either suffix or none (dots in the stem are kept)."""
    path = Path(path)
    if path.suffix in (".npz", ".json"):
        path = path.with_suffix("")
    return path.with_name(path.name + ".npz"), path.with_name(path.name + ".json")


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log-softmax."""
    shifted = x - x.max(axis=axis, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=axis, keepdims=True))


@dataclass
class AnchorTransform:
    """``c(z) = sqrt(softmax(B (z - mu) / tau))``.

    Attributes:
        B: Anchor matrix, shape ``(m, n)``; rows are unit vectors.
        tau: Softmax temperature.
        mu: Optional centering vector, shape ``(n,)`` (None: no centering).
        meta: Free-form provenance (model, pool hash, config, ...), saved as JSON.
    """
    B: np.ndarray
    tau: float
    mu: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def m(self) -> int:
        return int(self.B.shape[0])

    @property
    def n(self) -> int:
        return int(self.B.shape[1])

    def log_probs(self, Z: np.ndarray) -> np.ndarray:
        """``log softmax(B (z - mu) / tau)`` for each row of ``Z``, in float32 (float64 if ``Z`` is)."""
        Z = np.asarray(Z)
        dtype = np.float64 if Z.dtype == np.float64 else np.float32
        Z = Z.astype(dtype, copy=False)
        if Z.ndim != 2 or Z.shape[1] != self.n:
            raise ValueError(f"expected vectors of width {self.n}, got shape {Z.shape}")
        if self.mu is not None:
            Z = Z - self.mu.astype(dtype)
        return log_softmax(Z @ self.B.astype(dtype).T / dtype(self.tau), axis=1)

    def transform(self, Z: np.ndarray, batch: int = 65536) -> np.ndarray:
        """Compress rows of ``Z`` to ``c(z)`` (shape ``(rows, m)``, unit norm). Same for queries and documents."""
        Z = np.asarray(Z)
        out = np.empty((len(Z), self.m), dtype=np.float64 if Z.dtype == np.float64 else np.float32)
        for start in range(0, len(Z), batch):
            out[start:start + batch] = np.exp(0.5 * self.log_probs(Z[start:start + batch]))
        return out

    __call__ = transform

    def save(self, path: str | Path) -> None:
        """Write ``<path>.npz`` (B, mu) and ``<path>.json`` (tau, shapes, meta, digest of B)."""
        npz, meta = _files(path)
        npz.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"B": self.B}
        if self.mu is not None:
            arrays["mu"] = self.mu
        np.savez(npz, **arrays)
        info = {
            "format": FORMAT, "m": self.m, "n": self.n, "tau": float(self.tau),
            "centered": self.mu is not None, "B_dtype": str(self.B.dtype),
            "B_sha256": hashlib.sha256(np.ascontiguousarray(self.B).tobytes()).hexdigest(),
            "meta": self.meta,
        }
        meta.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> AnchorTransform:
        npz, meta = _files(path)
        info = json.loads(meta.read_text(encoding="utf-8"))
        if info.get("format") != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} file")
        with np.load(npz, allow_pickle=False) as data:
            B = data["B"]
            mu = data["mu"] if "mu" in data else None
        if hashlib.sha256(np.ascontiguousarray(B).tobytes()).hexdigest() != info["B_sha256"]:
            raise ValueError(f"{path}: B does not match its recorded digest")
        return cls(B=B, tau=float(info["tau"]), mu=mu, meta=info.get("meta", {}))

    def as_dtype(self, dtype: Any) -> AnchorTransform:
        """A copy with B (and mu) stored in ``dtype`` (fp16 for deployment)."""
        return AnchorTransform(
            B=self.B.astype(dtype), tau=self.tau,
            mu=None if self.mu is None else self.mu.astype(dtype), meta=dict(self.meta),
        )


def fisher_rao(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Fisher–Rao distance ``2 arccos(sum sqrt(p q))`` between rows of two probability matrices."""
    bc = np.sqrt(np.clip(p, 0, None)) @ np.sqrt(np.clip(q, 0, None)).T
    return 2 * np.arccos(np.clip(bc, -1.0, 1.0))
