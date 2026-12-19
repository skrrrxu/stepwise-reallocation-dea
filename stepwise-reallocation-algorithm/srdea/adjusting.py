"""Model of the adjusting group (stepwise benchmarking reallocation scheme without excess
resources, line 13 of Algorithm 1): a linear program, followed by the selection stage."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .data import Data
from .prog import Prog, INF
from .weights import split


@dataclass
class AdjustingResult:
    C: np.ndarray; R: np.ndarray; D: np.ndarray
    objective: float
    status: str
    selection_status: str
    seconds: float
    violation: float


def solve_adjusting(d_hat: Data, layer_hat: np.ndarray, Z: np.ndarray, w0: np.ndarray, w_star: np.ndarray,
                    sigma: float = 0.1, tol: float = 1e-6, feastol: float = 1e-9) -> AdjustingResult:
    """d_hat: data after the allocation of the receiving group; layer_hat: layers of these data;
    Z: units of the adjusting group; w0: pre-round weights; w_star: weights of Stage 3."""
    d = d_hat
    m, r, q = d.m, d.r, d.q
    nv = m + r + q
    om0, mu0, nu0 = split(d, w0)
    theta_hat = (d.Y @ mu0) / (d.X @ om0 + d.B @ nu0)        # scores under the pre-round weights, data after the allocation
    full = d.stacked()
    data = full[Z]
    sign = np.concatenate([-np.ones(m), np.ones(r), -np.ones(q)])
    p = Prog()
    a = np.empty((len(Z), nv), dtype=int)
    for zi in range(len(Z)):
        for v in range(nv):
            b = sigma * data[zi, v]                             # bounded change
            a[zi, v] = p.var(f"a[{d.names[Z[zi]]},{v}]", -b, b)
    obj = {}
    for zi, z in enumerate(Z):
        th = theta_hat[z]                                       # equals theta0_z: the data of z have not changed
        yard = lambda theta: ({a[zi, v]: (mu0[v - m] if m <= v < m + r else -theta * (om0[v] if v < m else nu0[v - m - r]))
                               for v in range(nv)}, d.Y[z] @ mu0 - theta * (d.X[z] @ om0 + d.B[z] @ nu0))
        # ratio after the allocation under the inherited weights
        p.add({a[zi, v]: sign[v] * w_star[v] for v in range(nv)}, hi=-float(sign * w_star @ data[zi]), name=f"post:{zi}")
        # ceiling of the layer (theta_hat_0 = 1)
        l = layer_hat[z]
        ceiling = 1.0 if l == 0 else theta_hat[layer_hat == l - 1].max()
        ceiling = max(ceiling, th)       # holds in exact arithmetic; guards against the tolerance of the scores
        co, const = yard(ceiling)
        p.add(co, hi=-const, name=f"ceil:{zi}")
        # envelopment against the new layer above
        if l != 0:
            above = np.where(layer_hat == l - 1)[0]
            lam = [p.var(f"lam[{e},{zi}]", 0.0, INF) for e in above]
            for v in range(nv):
                row = {lam[k]: full[e, v] for k, e in enumerate(above)}
                row[a[zi, v]] = -1.0
                if m <= v < m + r:
                    p.add(row, lo=data[zi, v], name=f"env:{zi},{v}")
                else:
                    p.add(row, hi=data[zi, v], name=f"env:{zi},{v}")
        # no loss, and the term of the unit in the objective
        co, const = yard(th)
        p.add(co, lo=-const, name=f"noloss:{zi}")
        for k, v_ in co.items():
            obj[k] = obj.get(k, 0.0) + v_
    for v in range(nv):                                         # allocations sum to zero
        p.add({a[zi, v]: 1.0 for zi in range(len(Z))}, lo=0.0, hi=0.0, name=f"bal:{v}")
    first = p.solve(obj, "max", tol=feastol)
    if not first.ok:
        raise RuntimeError("adjusting group: " + first.status)
    # selection stage: with the value of the objective held, the smallest sum of squared proportional changes
    p.add(obj, lo=first.obj - tol, name="cap:objective")
    quad = {int(a[zi, v]): 1.0 / data[zi, v] ** 2 for zi in range(len(Z)) for v in range(nv)}
    sel = p.solve({}, "min", quad=quad, tol=feastol)
    x = sel.x if sel.ok else first.x
    A = x[a]
    return AdjustingResult(C=A[:, :m], R=A[:, m:m + r], D=A[:, m + r:], objective=first.obj, status=first.status,
                           selection_status=sel.status if sel.ok else "kept first-stage solution (" + sel.status + ")",
                           seconds=first.seconds + sel.seconds, violation=p.violation(x))
