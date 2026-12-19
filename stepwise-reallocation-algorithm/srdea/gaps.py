"""Gaps of the focal unit (inverse step, line 6 of Algorithm 1) and the choice of the
receiving group (reinvestment stage, line 7)."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linprog
from .data import Data
from .dea import ccr, efficiencies


def inverse_step(d: Data, x_o: np.ndarray, y_t: np.ndarray, b_t: np.ndarray, theta_t: float,
                 tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Expected output gaps (R_o, D_o) of the original inputs x_o = x_o' + C_o at the target
    efficiency theta_t.  Lexicographic: first max sum R_k / y'_k, then min sum D_p / b'_p."""
    n, r, q = d.n, d.r, d.q
    nv = n + r + q                                      # variables: lambda, R, D
    A = np.zeros((d.m + r + q, nv)); ub = np.zeros(d.m + r + q)
    A[:d.m, :n] = d.X.T; ub[:d.m] = x_o                 # sum lambda x <= x_o' + C_o
    A[d.m:d.m + r, :n] = -d.Y.T                         # sum lambda y >= (y' + R) / theta'
    A[d.m:d.m + r, n:n + r] = np.eye(r) / theta_t; ub[d.m:d.m + r] = -y_t / theta_t
    A[d.m + r:, :n] = d.B.T                             # sum lambda b <= b' + D
    A[d.m + r:, n + r:] = -np.eye(q); ub[d.m + r:] = b_t
    bounds = [(0, None)] * n + [(-y, None) for y in y_t] + [(-b, None) for b in b_t]
    c1 = np.zeros(nv); c1[n:n + r] = -1.0 / y_t
    s1 = linprog(c1, A_ub=A, b_ub=ub, bounds=bounds, method="highs")
    if s1.status != 0:
        raise RuntimeError("inverse step, first objective: " + s1.message)
    if q == 0:
        return s1.x[n:n + r], np.zeros(0)
    c2 = np.zeros(nv); c2[n + r:] = 1.0 / b_t
    A2 = np.vstack([A, c1]); ub2 = np.append(ub, s1.fun + tol * max(1.0, abs(s1.fun)))
    s2 = linprog(c2, A_ub=A2, b_ub=ub2, bounds=bounds, method="highs")
    if s2.status != 0:
        raise RuntimeError("inverse step, second objective: " + s2.message)
    return s2.x[n:n + r], s2.x[n + r:]


def group_gains(d: Data, C_o, R_o, D_o) -> dict:
    """Efficiency of every allocation group, treated as one unit with the totals of the
    group, before and after the gaps are added to it.  d: data with the focal unit at its target."""
    out = {}
    for h in d.group_labels():
        mem = d.members(h)
        Xh, Yh, Bh = d.X[mem].sum(0), d.Y[mem].sum(0), d.B[mem].sum(0)
        before = ccr(Xh, Yh, Bh, d.X, d.Y, d.B)[0]
        Xa, Ya, Ba = Xh + C_o, Yh + R_o, Bh + D_o
        after = ccr(Xa, Ya, Ba, d.X, d.Y, d.B)[0] if min(Xa.min(), Ya.min(), Ba.min(initial=1.0)) > 0 else -np.inf
        out[h] = {"before": before, "after": after, "gain": after - before}
    return out


def choose_receiving_group(d: Data, gains: dict, tol: float = 1e-6):
    """The group with the largest gain; if no group gains or loses, the one with the
    highest average efficiency."""
    labels = list(gains)
    g = np.array([gains[h]["gain"] for h in labels])
    if np.all(np.abs(g) <= tol):
        theta = efficiencies(d)
        avg = [theta[d.members(h)].mean() for h in labels]
        return labels[int(np.argmax(avg))], "average efficiency"
    return labels[int(np.argmax(g))], "largest gain"
