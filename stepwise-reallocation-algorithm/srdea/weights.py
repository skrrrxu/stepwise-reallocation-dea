"""Common weights: Stage 0, the closed-form check, and the pre-round yardstick (lines 9 and 10 of Algorithm 1)."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linprog
from .data import Data


def _weight_rows(d: Data):
    """pi_j(w) <= 0 for every unit, and the normalisation, for w = (omega, mu, nu)."""
    A_ub = np.hstack([-d.X, d.Y, -d.B])
    A_eq = np.concatenate([d.X.sum(0), np.zeros(d.r), d.B.sum(0)])[None, :]
    return A_ub, A_eq


def stage0(d: Data) -> float:
    """Largest admissible lower bound of the weights (linear program S0)."""
    A_ub, A_eq = _weight_rows(d)
    nw = A_ub.shape[1]
    A1 = np.hstack([A_ub, np.zeros((d.n, 1))])
    A2 = np.hstack([-np.eye(nw), np.ones((nw, 1))])                 # eps - w <= 0
    c = np.zeros(nw + 1); c[-1] = -1.0
    res = linprog(c, A_ub=np.vstack([A1, A2]), b_ub=np.zeros(d.n + nw),
                  A_eq=np.hstack([A_eq, [[0.0]]]), b_eq=[1.0], bounds=[(0, None)] * (nw + 1), method="highs")
    if res.status != 0:
        raise RuntimeError("Stage 0: " + res.message)
    return float(res.x[-1])


def eps_closed_form(d: Data) -> tuple[float, float, float]:
    """(eps_AT, M, N): closed-form value adapted from Amin and Toloo (2004)."""
    inp = d.X.sum(1) + d.B.sum(1)
    M = 1.0 / inp.sum()
    N = float(np.min(inp / d.Y.sum(1)))
    return min(M, M * N), M, N


def yardstick(d: Data, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Pre-round common weights w0 = (omega0, mu0, nu0) and the scores theta0 of all units."""
    A_ub, A_eq = _weight_rows(d)
    c = -A_ub.sum(0)                                              # max sum_j pi_j = min -sum_j pi_j
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(d.n), A_eq=A_eq, b_eq=[1.0],
                  bounds=[(eps, None)] * A_ub.shape[1], method="highs")
    if res.status != 0:
        raise RuntimeError("yardstick: " + res.message)
    return res.x, scores(d, res.x)


def split(d: Data, w: np.ndarray):
    return w[:d.m], w[d.m:d.m + d.r], w[d.m + d.r:]


def scores(d: Data, w: np.ndarray) -> np.ndarray:
    om, mu, nu = split(d, w)
    return (d.Y @ mu) / (d.X @ om + d.B @ nu)


def surplus(d: Data, w: np.ndarray, units=None) -> float:
    """Aggregate virtual surplus of a set of units under the weights w."""
    om, mu, nu = split(d, w)
    pi = d.Y @ mu - d.X @ om - d.B @ nu
    return float(pi.sum() if units is None else pi[units].sum())
