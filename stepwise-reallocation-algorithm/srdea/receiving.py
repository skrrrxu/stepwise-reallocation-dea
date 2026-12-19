"""Model of the receiving group (stepwise benchmarking reallocation scheme with excess
resources, line 11 of Algorithm 1) and its lexicographic stages.

Stage 1  min sum of the balance slacks                      -> delta*
Stage 2  min sum of the efficiency losses                   -> xi*
(budget variant only: min retirement of the undesirable output -> a*)
Stage 3  max aggregate virtual surplus of the receiving group after the allocation -> Pi*, (omega*, mu*, nu*)
Stage 4  with the weights fixed, min sum of squared proportional changes -> allocation

The products of the model are weight x allocation.  They are written directly; the
virtual allocations of the paper are recovered as C~ = omega C, R~ = mu R, D~ = nu D.

How the bilinear stages are solved.  Every stage has a bound that is available without
branching: 0 for Stages 1 and 2, and the linear relaxation without the bilinear rows
for Stage 3.  A stage is first solved as a linear program with the weights fixed at a
candidate; if the value attains the bound, the candidate is a global optimum and the
optimality gap is zero ("bound attained").  Otherwise the bilinear program is solved by
spatial branch-and-bound, started from the candidate, and the gap of the solver is reported.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .data import Data
from .prog import Prog, Result, INF
from .weights import split


@dataclass
class RoundContext:
    d: Data                      # data of the round with the focal unit at its target position
    layer: np.ndarray            # layers of these data
    N: np.ndarray                # units of the receiving group
    C_o: np.ndarray
    R_o: np.ndarray
    D_o: np.ndarray
    w0: np.ndarray               # pre-round weights (omega0, mu0, nu0)
    theta0: np.ndarray           # pre-round scores
    eps: float
    eps0: float = 1e-4
    tol: float = 1e-6
    budget: bool = False
    kappa: float = 0.0
    b_move: np.ndarray | None = None        # b'_o - b_o
    B_total: np.ndarray | None = None       # total undesirable output at the start of the round
    gap: float = 1e-6
    time_limit: float = 300.0
    feastol: float = 1e-9
    bb_feastol: float = 1e-6                # feasibility tolerance of the branch-and-bound
    seed: int = 0


@dataclass
class ReceivingResult:
    C: np.ndarray; R: np.ndarray; D: np.ndarray        # allocations (|N| x variables), units of the data
    w: np.ndarray                                      # optimal weights of Stage 3
    delta: float; xi: float; Pi: float
    xi_units: np.ndarray
    slack_phys: dict                                   # delta_C, delta_R, delta_D in the units of the data
    retirement: np.ndarray
    stages: list = field(default_factory=list)         # one dictionary per stage
    selection_objective: float = 0.0


class _Model:
    """Builds the program of the receiving group and keeps the positions of its variables."""

    def __init__(self, c: RoundContext):
        self.c = c
        d, N = c.d, c.N
        m, r, q = d.m, d.r, d.q
        self.nv = nv = m + r + q
        p = self.p = Prog()
        om0, mu0, nu0 = split(d, c.w0)
        # weights; the normalisation gives the upper bounds
        tot = np.concatenate([d.X.sum(0), np.full(r, np.nan), d.B.sum(0)])
        self.w = []
        for v in range(nv):
            if v < m or v >= m + r:
                ub = 1.0 / tot[v]
            else:   # mu_k y_kj <= omega x_j + nu b_j <= 1 for every j
                ub = 1.0 / d.Y[:, v - m].max()
            self.w.append(p.var(f"w[{v}]", c.eps, max(ub, c.eps)))
        data = np.hstack([d.X[N], d.Y[N], d.B[N]])                 # |N| x nv
        gapv = np.concatenate([c.C_o, c.R_o, c.D_o])
        self.data, self.gapv = data, gapv
        big = np.abs(gapv) + data.sum(0)
        self.a = np.empty((len(N), nv), dtype=int)                 # allocations
        for si in range(len(N)):
            for v in range(nv):
                lb, ub = c.eps0 - data[si, v], big[v]          # positivity of the data after the allocation
                self.a[si, v] = p.var(f"a[{d.names[N[si]]},{v}]", lb, max(ub, lb))
        self.xi = p.vars("xi", len(N), 0.0, INF)
        # balance slacks in virtual units (at most 1 by the normalisation)
        self.dp = p.vars("dplus", nv, 0.0, np.ones(nv)); self.dm = p.vars("dminus", nv, 0.0, np.ones(nv))
        self.T = p.vars("imbalance", nv, -INF, INF)
        for v in range(nv):
            p.lb[self.T[v]], p.ub[self.T[v]] = -2 * big[v], 2 * big[v]
        self.ret = p.vars("retire", q, 0.0, (big[m + r:] if c.budget else 0.0))
        sign = np.concatenate([-np.ones(m), np.ones(r), -np.ones(q)])   # sign of a variable in the surplus
        self.sign = sign
        # (1) ratio before the allocation, all units; (3) normalisation
        full = d.stacked()
        for j in range(d.n):
            p.add({self.w[v]: sign[v] * full[j, v] for v in range(nv)}, hi=0.0, name=f"pre:{j}")
        p.add({self.w[v]: tot[v] for v in range(nv) if not np.isnan(tot[v])}, lo=1.0, hi=1.0, name="norm")
        # (2) ratio after the allocation, units of the receiving group
        for si, s in enumerate(N):
            lin = {self.w[v]: sign[v] * data[si, v] for v in range(nv)}
            p.add(lin, hi=0.0, bil={(self.w[v], self.a[si, v]): sign[v] for v in range(nv)}, name=f"post:{si}")
        # (4)-(6) balances: imbalance_v = sum_s a_sv - gap_v (+ retirement), weight x imbalance = slack+ - slack-
        for v in range(nv):
            lin = {self.a[si, v]: 1.0 for si in range(len(N))}
            lin[self.T[v]] = -1.0
            if v >= m + r:
                lin[self.ret[v - m - r]] = 1.0
            p.add(lin, lo=gapv[v], hi=gapv[v], name=f"imb:{v}")
            p.add({self.dp[v]: -1.0, self.dm[v]: 1.0}, lo=0.0, hi=0.0, bil={(self.w[v], self.T[v]): 1.0}, name=f"bal:{v}")
        # (16) budget of the undesirable output
        if c.budget:
            for pp in range(q):
                p.add({self.a[si, m + r + pp]: 1.0 for si in range(len(N))},
                      hi=-c.kappa * c.B_total[pp] - c.b_move[pp], name=f"budget:{pp}")
        # (7) ceiling, (8)-(10) envelopment against the layer above, (11) no loss
        w0s = np.concatenate([-om0, mu0, -nu0])                       # signs as in mu y - theta (omega x + nu b)
        self.lam = {}
        for si, s in enumerate(N):
            l = c.layer[s]
            def yard(theta):
                co = {self.a[si, v]: (mu0[v - m] if m <= v < m + r else -theta * abs(w0s[v])) for v in range(nv)}
                const = d.Y[s] @ mu0 - theta * (d.X[s] @ om0 + d.B[s] @ nu0)
                return co, const
            if l != 0:
                above = np.where(c.layer == l - 1)[0]
                co, const = yard(max(c.theta0[above].max(), c.theta0[s]))   # the second term guards against the tolerance of the scores
                p.add(co, hi=-const, name=f"ceil:{si}")
                lam = [p.var(f"lam[{e},{si}]", 0.0, INF) for e in above]
                self.lam[si] = lam
                for v in range(nv):
                    row = {lam[k]: full[e, v] for k, e in enumerate(above)}
                    row[self.a[si, v]] = -1.0
                    if m <= v < m + r:
                        p.add(row, lo=data[si, v], name=f"env:{si},{v}")
                    else:
                        p.add(row, hi=data[si, v], name=f"env:{si},{v}")
            co, const = yard(c.theta0[s])
            co[self.xi[si]] = 1.0
            p.add(co, lo=-const, name=f"noloss:{si}")
        # objectives
        self.obj_slack = {**{i: 1.0 for i in self.dp}, **{i: 1.0 for i in self.dm}}
        self.obj_xi = {i: 1.0 for i in self.xi}
        self.obj_ret = {self.ret[pp]: 1.0 / c.B_total[pp] for pp in range(q)} if c.budget else {}
        # surplus after the allocation: Pi_N(w) + sum_v sign_v (w_v gap_v - w_v ret_v + slack+ - slack-)
        self.frontier = [si for si, s in enumerate(N) if c.layer[s] == 0]

    def obj_pi(self, ret_fixed: np.ndarray) -> dict:
        c, nv = self.c, self.nv
        m, r = c.d.m, c.d.r
        o = {}
        for v in range(nv):
            g = self.gapv[v] - (ret_fixed[v - m - r] if v >= m + r else 0.0)
            o[self.w[v]] = self.sign[v] * (self.data[:, v].sum() + g)
            o[self.dp[v]] = self.sign[v]; o[self.dm[v]] = -self.sign[v]
        return o

    def reduced(self, p: Prog) -> Prog:
        """Program for the branch-and-bound: the ratio rows after the allocation of the units
        outside E^0 are implied by their envelopment rows and are left out."""
        keep = {f"post:{si}" for si in self.frontier}
        q = p.copy()
        q.rows = [r for r in q.rows if not r[4].startswith("post:") or r[4] in keep]
        return q

    def relaxed(self, p: Prog) -> Prog:
        q = p.copy(); q.rows = [r for r in q.rows if not r[1]]
        return q


def _alternate(mod: _Model, p: Prog, obj: dict, sense: str, best: Result, rounds: int = 25) -> Result:
    """Improves a feasible point by alternating linear programs: (a) allocations fixed, the
    weights are optimised; (b) weights fixed, the objective is optimised over the allocations
    and then, at that value, the ratio rows after the allocation are given the largest room.
    The result is a feasible point; it is a global optimum only if it attains the bound."""
    c = mod.c
    better = (lambda a, b: a < b - 1e-10) if sense == "min" else (lambda a, b: a > b + 1e-10)
    avars = [int(i) for i in mod.a.ravel()] + list(mod.T)
    room = {int(mod.a[si, v]): mod.sign[v] for si in mod.frontier for v in range(mod.nv)}   # to be weighted by w
    for _ in range(rounds):
        x = best.x
        # (b) room for the weights at the current value of the objective
        pw = p.fix({mod.w[v]: x[mod.w[v]] for v in range(mod.nv)})
        pw.add(obj, **({"hi": best.obj + 1e-10} if sense == "min" else {"lo": best.obj - 1e-10}))
        rb = pw.solve({i: s_ * x[mod.w[(k % mod.nv)]] for k, (i, s_) in enumerate(room.items())}, "min", tol=c.feastol)
        xa = rb.x if rb.ok else x
        # (a) weights for these allocations
        ra = p.fix({i: xa[i] for i in avars}).solve(obj, sense, tol=c.feastol)
        if not ra.ok or not better(ra.obj, best.obj):
            break
        # back to a point with the weights fixed, so that the linear rows hold to the tolerance of the LP solver
        rc = p.fix({mod.w[v]: ra.x[mod.w[v]] for v in range(mod.nv)}).solve(obj, sense, tol=c.feastol)
        if not rc.ok or not better(rc.obj, best.obj):
            break
        best = rc
    return best


def _stage(mod: _Model, p: Prog, obj: dict, sense: str, bound: float | None, cands: list, name: str,
           info: list) -> tuple[float, np.ndarray, Result]:
    """One lexicographic stage.  Returns the optimal value, a solution and the solver result."""
    c = mod.c
    best = None
    for w in cands:
        res = p.fix({mod.w[v]: w[v] for v in range(mod.nv)}).solve(obj, sense, tol=c.feastol)
        if res.ok and (best is None or (res.obj < best.obj - 1e-12 if sense == "min" else res.obj > best.obj + 1e-12)):
            best = res
    scale = max(1.0, abs(bound)) if bound is not None else 1.0
    attained = lambda r: r is not None and bound is not None and abs(r.obj - bound) <= c.tol * scale
    if best is not None and not attained(best):
        best = _alternate(mod, p, obj, sense, best)
    if attained(best):
        info.append({"stage": name, "value": best.obj, "bound": bound, "gap": 0.0, "status": "optimal",
                     "method": "bound attained (linear program)", "seconds": best.seconds, "nodes": 0})
        return best.obj, best.x, best
    red = mod.reduced(p)
    res = red.solve_global(obj, sense, gap=c.gap, time_limit=c.time_limit,
                           start=None if best is None else best.x, feastol=c.bb_feastol, seed=c.seed)
    # polish: with the weights of the solver fixed, the stage is a linear program
    pol = None
    if res.x is not None:
        pol = p.fix({mod.w[v]: float(np.clip(res.x[mod.w[v]], p.lb[mod.w[v]], p.ub[mod.w[v]])) for v in range(mod.nv)}).solve(obj, sense, tol=c.feastol)
    better = lambda a, b: a < b if sense == "min" else a > b
    if pol is not None and pol.ok and (best is None or not better(best.obj, pol.obj)):
        x, val = pol.x, pol.obj
    elif best is not None:           # the solution of the solver is not better than the candidate
        x, val = best.x, best.obj
    else:
        raise RuntimeError(f"receiving group, {name}: no solution ({res.status})")
    bnd, status = res.bound, res.status
    if bnd is not None and better(val, bnd) and abs(val - bnd) > 1e-6 * max(1.0, abs(val)):
        bnd, status = None, "solver bound inconsistent"       # a feasible point beats the bound of the solver
    if bnd is None or status.startswith("error"):
        bnd = bound
    elif bound is not None:                        # the bound known before branching is also valid
        bnd = max(bnd, bound) if sense == "min" else min(bnd, bound)
    gap = abs(bnd - val) / max(abs(val), 1e-9) if bnd is not None else float("inf")
    if bnd is not None and abs(bnd - val) <= c.tol * max(1.0, abs(bnd)):
        gap, status = 0.0, "optimal"
    elif status == "optimal":
        status = "optimal (solver)"
    info.append({"stage": name, "value": val, "bound": bnd, "gap": gap, "status": status,
                 "method": "spatial branch-and-bound", "seconds": res.seconds, "nodes": res.nodes})
    return val, x, res


def solve_receiving(c: RoundContext) -> ReceivingResult:
    mod = _Model(c)
    p = mod.p
    d, N, nv = c.d, c.N, mod.nv
    m, r, q = d.m, d.r, d.q
    info: list = []
    cands = [c.w0]

    # Stage 1: balance slacks
    delta, x, _ = _stage(mod, p, mod.obj_slack, "min", 0.0, cands, "Stage 1", info)
    cands.append(x[mod.w])
    if delta <= c.tol:              # the gaps are placed exactly: slacks and imbalances are fixed at zero
        for i in mod.dp + mod.dm + mod.T:
            p.lb[i] = p.ub[i] = 0.0
        delta = 0.0
    else:
        p.add(mod.obj_slack, hi=delta + c.tol, name="cap:slack")

    # Stage 2: efficiency losses
    xi, x, _ = _stage(mod, p, mod.obj_xi, "min", 0.0, cands, "Stage 2", info)
    cands.append(x[mod.w])
    if xi <= c.tol:                 # an allocation without a loss exists: the losses are fixed at zero
        for i in mod.xi:
            p.ub[i] = 0.0
        xi = 0.0
    else:
        p.add(mod.obj_xi, hi=xi + c.tol, name="cap:xi")

    # budget variant: retirement of the undesirable output
    ret = np.zeros(q)
    if c.budget:
        lower = max(0.0, float(sum((c.b_move[pp] + c.D_o[pp] + c.kappa * c.B_total[pp]) / c.B_total[pp] for pp in range(q)))) \
            if delta == 0.0 and q == 1 else None
        _, x, _ = _stage(mod, p, mod.obj_ret, "min", lower, cands, "Retirement", info)
        ret = np.maximum(x[mod.ret], 0.0)
        cands.append(x[mod.w])
        for pp in range(q):          # the retirement is fixed at its minimum
            p.lb[mod.ret[pp]] = p.ub[mod.ret[pp]] = float(ret[pp])

    # Stage 3: aggregate virtual surplus of the receiving group after the allocation
    obj = mod.obj_pi(ret)
    # valid inequality: the sum of the ratio rows after the allocation gives Pi <= 0; it is
    # linear in the weights and the slacks and tightens the relaxation
    p.add(obj, hi=0.0, name="cut:pi")
    rel = mod.relaxed(p).solve(obj, "max", tol=c.feastol)
    bound = rel.obj if rel.ok else None
    c3 = ([rel.x[mod.w]] if rel.ok else []) + cands
    Pi, x, _ = _stage(mod, p, obj, "max", bound, c3, "Stage 3", info)
    w = x[mod.w].copy()

    # Stage 4: selection of the allocation with the weights fixed
    p4 = p.fix({mod.w[v]: w[v] for v in range(nv)})
    if delta > 0.0:
        p4.add(obj, lo=Pi - c.tol, name="cap:pi")
    quad = {int(mod.a[si, v]): 1.0 / mod.data[si, v] ** 2 for si in range(len(N)) for v in range(nv)}
    sel = p4.solve({}, "min", quad=quad, tol=c.feastol)
    if not sel.ok:                   # keep the solution of Stage 3 if the quadratic solver fails
        sel_x, sel_obj, st = x, float("nan"), "kept Stage 3 solution (" + sel.status + ")"
    else:
        sel_x, sel_obj, st = sel.x, sel.obj, "optimal"
    info.append({"stage": "Stage 4", "value": sel_obj, "bound": sel_obj, "gap": 0.0, "status": st,
                 "method": "convex quadratic program", "seconds": sel.seconds, "nodes": 0,
                 "violation": p4.violation(sel_x)})
    A = sel_x[mod.a]
    T = A.sum(0) - mod.gapv
    T[m + r:] += ret
    return ReceivingResult(C=A[:, :m], R=A[:, m:m + r], D=A[:, m + r:], w=w, delta=delta, xi=xi, Pi=Pi,
                           xi_units=np.maximum(sel_x[mod.xi], 0.0),
                           slack_phys={"C": T[:m], "R": T[m:m + r], "D": T[m + r:]},
                           retirement=ret, stages=info, selection_objective=sel_obj)

