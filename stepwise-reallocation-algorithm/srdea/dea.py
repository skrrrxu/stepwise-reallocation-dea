"""CCR model with undesirable outputs on the input side, and the stratification
(lines 1, 8, 12 and 15 of Algorithm 1)."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linprog
from .data import Data


def ccr(x, y, b, X, Y, B) -> tuple[float, np.ndarray]:
    """Input-oriented CCR efficiency of the point (x, y, b) against the units (X, Y, B),
    envelopment form.  Returns the score and the intensities."""
    n = X.shape[0]
    c = np.zeros(n + 1); c[0] = 1.0                                  # variables: theta, lambda
    A = np.vstack([np.hstack([-x[:, None], X.T]),                    # sum lambda X <= theta x
                   np.hstack([-b[:, None], B.T]),                    # sum lambda B <= theta b
                   np.hstack([np.zeros((len(y), 1)), -Y.T])])        # sum lambda Y >= y
    ub = np.concatenate([np.zeros(len(x) + len(b)), -y])
    res = linprog(c, A_ub=A, b_ub=ub, bounds=[(0, None)] * (n + 1), method="highs")
    if res.status != 0:
        raise RuntimeError(f"CCR model: {res.message}")
    return float(res.x[0]), res.x[1:]


def efficiencies(d: Data, ref=None) -> np.ndarray:
    """CCR efficiency of every unit against the units in ``ref`` (all units by default)."""
    ref = np.arange(d.n) if ref is None else np.asarray(ref)
    return np.array([ccr(d.X[j], d.Y[j], d.B[j], d.X[ref], d.Y[ref], d.B[ref])[0] for j in range(d.n)])


def stratify(d: Data, tol: float = 1e-6) -> np.ndarray:
    """Layer of every unit: E^0 is the efficient frontier, E^1 the frontier of the
    units that remain when E^0 is removed, and so on (Seiford and Zhu, 2003)."""
    layer = -np.ones(d.n, dtype=int)
    left = np.arange(d.n); l = 0
    while len(left):
        phi = np.array([ccr(d.X[j], d.Y[j], d.B[j], d.X[left], d.Y[left], d.B[left])[0] for j in left])
        on = phi >= 1.0 - tol
        if not on.any():            # cannot happen under constant returns to scale
            on = phi >= phi.max() - tol
        layer[left[on]] = l
        left = left[~on]; l += 1
    return layer

