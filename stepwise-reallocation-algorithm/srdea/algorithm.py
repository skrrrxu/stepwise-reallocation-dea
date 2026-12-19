"""Algorithm 1: stepwise reallocation with endogenous frontier updating.

The comments give the lines of Algorithm 1 of the paper.
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
import numpy as np
from .config import Settings
from .data import Data
from .dea import ccr, stratify
from .target import select_target
from .gaps import inverse_step, group_gains, choose_receiving_group
from .weights import stage0, eps_closed_form, yardstick, scores, surplus
from .receiving import RoundContext, solve_receiving
from .adjusting import solve_adjusting


@dataclass
class Path:
    focal: str
    data: list = field(default_factory=list)       # data at the start of every round, and at the end
    layers: list = field(default_factory=list)     # layers of these data
    rounds: list = field(default_factory=list)     # one record (dictionary) per round
    status: str = ""                               # "frontier" or "round cap"

    @property
    def focal_layers(self) -> list:
        o = self.data[0].idx(self.focal)
        return [int(l[o]) for l in self.layers]


def run_round(d: Data, layer: np.ndarray, o: int, s: Settings, t: int) -> tuple[Data, np.ndarray, dict]:
    """One planning round (lines 3 to 15 of Algorithm 1)."""
    mo = s.model
    t0 = time.time()
    rec = {"round": t + 1, "layer_start": layer.copy(), "focal_layer_start": int(layer[o])}

    # lines 3-4: eigenspace and target
    tr = select_target(d, o, layer, s.target.variance_explained)
    e = tr.target
    rec["target"] = tr

    # line 5: the focal unit takes the data of its target; input gap
    dr = d.copy()
    dr.X[o], dr.Y[o], dr.B[o] = d.X[e], d.Y[e], d.B[e]
    C_o = d.X[o] - dr.X[o]

    # line 6: inverse step at the target efficiency
    theta_t = ccr(dr.X[o], dr.Y[o], dr.B[o], dr.X, dr.Y, dr.B)[0]
    R_o, D_o = inverse_step(d, d.X[o], dr.Y[o], dr.B[o], theta_t, mo.tol)
    rec.update(C_o=C_o, R_o=R_o, D_o=D_o, theta_target=theta_t)

    # line 7: reinvestment stage, the planner chooses the receiving group
    gains = group_gains(dr, C_o, R_o, D_o)
    group, rule = choose_receiving_group(dr, gains, mo.tol)
    N = dr.members(group); Z = np.setdiff1d(np.arange(d.n), N)
    rec.update(gains=gains, receiving_group=group, rule=rule, N=N, Z=Z)

    # line 8: stratify again with the focal unit at its target position
    layer_r = stratify(dr, mo.tol)
    rec["layer_round"] = layer_r

    # lines 9-10: Stage 0 and the pre-round yardstick
    eps_star = stage0(dr)
    eps_at, M, Nn = eps_closed_form(dr)
    eps = mo.eps_fraction * eps_star
    w0, theta0 = yardstick(dr, eps)
    rec.update(eps_star=eps_star, eps_AT=eps_at, eps=eps, M_bar=M, N_bar=Nn, w0=w0, theta0=theta0,
               ceilings={int(l): float(theta0[layer_r == l - 1].max()) for l in range(1, layer_r.max() + 1)})

    # line 11: model of the receiving group, Stages 1 to 4 (with the retirement stage in the budget variant)
    ctx = RoundContext(d=dr, layer=layer_r, N=N, C_o=C_o, R_o=R_o, D_o=D_o, w0=w0, theta0=theta0, eps=eps,
                       eps0=mo.eps0, tol=mo.tol, budget=bool(mo.budget) and d.q > 0, kappa=mo.kappa,
                       b_move=dr.B[o] - d.B[o], B_total=d.B.sum(0),
                       gap=s.solver.gap, time_limit=s.solver.time_limit, feastol=s.solver.feasibility_tol,
                       seed=s.solver.seed)
    rr = solve_receiving(ctx)
    rec["receiving"] = rr

    # line 12: update the receiving group, stratify again, update the scores and ceilings
    dh = dr.copy()
    dh.X[N] += rr.C; dh.Y[N] += rr.R; dh.B[N] += rr.D
    layer_h = stratify(dh, mo.tol)
    rec["layer_hat"] = layer_h

    # line 13: model of the adjusting group and its selection stage
    ar = solve_adjusting(dh, layer_h, Z, w0, rr.w, mo.sigma, mo.tol, s.solver.feasibility_tol)
    rec["adjusting"] = ar

    # lines 14-15: update the adjusting group and stratify
    dn = dh.copy()
    dn.X[Z] += ar.C; dn.Y[Z] += ar.R; dn.B[Z] += ar.D
    layer_n = stratify(dn, mo.tol)
    rec.update(layer_end=layer_n, focal_layer_end=int(layer_n[o]), seconds=time.time() - t0)

    # scores under the pre-round weights before and after the round, and the change of the
    # aggregate virtual surplus of the system
    rec.update(theta0_before=scores(d, w0), theta0_after=scores(dn, w0),
               surplus_change=surplus(dn, w0) - surplus(d, w0))
    return dn, layer_n, rec


def run_path(d0: Data, focal: str, s: Settings, verbose: bool = False) -> Path:
    """Algorithm 1 for one focal unit."""
    o = d0.idx(focal)
    d = d0.copy()
    layer = stratify(d, s.model.tol)                                   # line 1
    path = Path(focal=focal, data=[d], layers=[layer])
    t = 0
    while layer[o] != 0 and t < s.model.max_rounds:                    # line 2
        d, layer, rec = run_round(d, layer, o, s, t)
        path.data.append(d); path.layers.append(layer); path.rounds.append(rec)
        t += 1
        if verbose:
            print(f"  {focal} round {t}: target {d0.names[rec['target'].target]}, receiving group {rec['receiving_group']}, "
                  f"layer {rec['focal_layer_start']} -> {rec['focal_layer_end']}, {rec['seconds']:.1f} s")
    path.status = "frontier" if layer[o] == 0 else "round cap"
    return path
