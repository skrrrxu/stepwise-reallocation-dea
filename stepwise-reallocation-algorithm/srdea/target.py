"""Target selection: the nearest unit of the layer above in the eigenspace (lines 3 and 4 of Algorithm 1)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from .data import Data


@dataclass
class TargetRecord:
    target: int
    candidates: np.ndarray        # units of the layer above
    distances: np.ndarray         # distance of the focal unit to every candidate
    eigenvalues: np.ndarray       # all eigenvalues of the covariance matrix of the layer above
    n_components: int             # d*
    share: float                  # share of the variance explained by the retained components
    eta_bar: float                # threshold equivalent to the rule, i.e. the smallest retained eigenvalue
    dominated: bool               # result of the linear feasibility check of the model
    tie: bool


def dominated_by_layer(d: Data, o: int, above: np.ndarray) -> bool:
    """Is there beta >= 0 with sum beta X <= X_o, sum beta Y >= Y_o, sum beta B <= B_o?"""
    A = np.vstack([d.X[above].T, d.B[above].T, -d.Y[above].T])
    b = np.concatenate([d.X[o], d.B[o], -d.Y[o]])
    res = linprog(np.zeros(len(above)), A_ub=A, b_ub=b + 1e-9, bounds=[(0, None)] * len(above), method="highs")
    return res.status == 0


def select_target(d: Data, o: int, layer: np.ndarray, variance_explained: float = 0.9) -> TargetRecord:
    l = layer[o]
    if l == 0:
        raise ValueError("the focal unit is on the efficient frontier")
    above = np.where(layer == l - 1)[0]
    G = d.stacked()                                                     # data vectors g_j, in the units of the data
    dim = G.shape[1]
    Ga = G[above]
    Sigma = (Ga - Ga.mean(0)).T @ (Ga - Ga.mean(0)) / len(above)       # covariance of the layer above
    eta, V = np.linalg.eigh(Sigma)
    order = np.argsort(eta)[::-1]
    eta, V = np.clip(eta[order], 0.0, None), V[:, order]
    total = eta.sum()
    if variance_explained >= 1.0 or total <= 0.0:
        k = dim                                                         # threshold 0: the whole space
    else:
        k = int(np.searchsorted(np.cumsum(eta) / total, variance_explained - 1e-12) + 1)
    Vs = V[:, :k]
    diff = (Ga - G[o]) @ Vs
    dist = np.sqrt((diff ** 2).sum(1))                                  # Euclidean distance between the projections
    best = int(np.argmin(dist))                                         # ties: first unit in the order of the data
    tie = bool(np.sum(np.isclose(dist, dist[best], rtol=1e-9, atol=1e-12)) > 1)
    return TargetRecord(target=int(above[best]), candidates=above, distances=dist, eigenvalues=eta,
                        n_components=k, share=float(eta[:k].sum() / total) if total > 0 else 1.0,
                        eta_bar=float(eta[k - 1]), dominated=dominated_by_layer(d, o, above), tie=tie)
