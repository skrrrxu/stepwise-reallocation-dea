"""A small modelling layer.

A program is a list of variables with bounds and a list of rows

    lo <= sum_i a_i x_i + sum_(i,j) q_ij x_i x_j <= hi .

Rows without products make a linear program; it is solved with HiGHS.  A program
whose objective also has a diagonal quadratic term (convex quadratic program) is
solved with Clarabel.  Rows with products make a bilinear program; it is solved to
global optimality with the spatial branch-and-bound of SCIP.  Fixing variables with
``Prog.fix`` turns products with a fixed factor into linear terms.
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
import numpy as np
import highspy

INF = float("inf")


@dataclass
class Result:
    status: str                 # "optimal", "infeasible", "unbounded", "time_limit", "error"
    x: np.ndarray | None = None
    obj: float | None = None
    gap: float = 0.0            # relative optimality gap (0 for LP/QP)
    bound: float | None = None  # dual bound of the branch-and-bound
    seconds: float = 0.0
    solver: str = ""
    nodes: int = 0

    @property
    def ok(self) -> bool:
        return self.status == "optimal"


@dataclass
class Prog:
    lb: list = field(default_factory=list)
    ub: list = field(default_factory=list)
    names: list = field(default_factory=list)
    rows: list = field(default_factory=list)   # (lin dict, bil dict, lo, hi, name)

    # ------------------------------------------------------------------ build
    def var(self, name: str, lb: float = 0.0, ub: float = INF) -> int:
        self.lb.append(float(lb)); self.ub.append(float(ub)); self.names.append(name)
        return len(self.lb) - 1

    def vars(self, name: str, k: int, lb=0.0, ub=INF) -> list[int]:
        lb = np.broadcast_to(lb, k); ub = np.broadcast_to(ub, k)
        return [self.var(f"{name}[{i}]", lb[i], ub[i]) for i in range(k)]

    def add(self, lin: dict, lo: float = -INF, hi: float = INF, bil: dict | None = None, name: str = ""):
        self.rows.append(({k: float(v) for k, v in lin.items() if v != 0.0},
                          {k: float(v) for k, v in (bil or {}).items() if v != 0.0},
                          float(lo), float(hi), name))

    @property
    def n(self) -> int:
        return len(self.lb)

    @property
    def is_linear(self) -> bool:
        return all(not r[1] for r in self.rows)

    def copy(self) -> "Prog":
        return Prog(list(self.lb), list(self.ub), list(self.names),
                    [(dict(a), dict(b), lo, hi, nm) for a, b, lo, hi, nm in self.rows])

    def fix(self, values: dict) -> "Prog":
        """Fix variables at given values; products with a fixed factor become linear."""
        p = self.copy()
        for i, v in values.items():
            p.lb[i] = p.ub[i] = float(v)
        rows = []
        for lin, bil, lo, hi, nm in p.rows:
            lin = dict(lin); rest = {}; const = 0.0
            for (i, j), c in bil.items():
                if i in values and j in values:
                    const += c * values[i] * values[j]
                elif i in values:
                    lin[j] = lin.get(j, 0.0) + c * values[i]
                elif j in values:
                    lin[i] = lin.get(i, 0.0) + c * values[j]
                else:
                    rest[(i, j)] = c
            rows.append((lin, rest, lo - const, hi - const, nm))
        p.rows = rows
        return p

    # ----------------------------------------------------------------- checks
    def violation(self, x: np.ndarray) -> float:
        """Largest violation of a row or a bound at the point x, relative to the size of the row:
        the violation of a row is divided by max(1, largest absolute term of the row), and that
        of a bound by max(1, |bound|).  With data in their original units the rows differ by
        orders of magnitude, so an absolute violation would not be comparable across rows."""
        lb, ub = np.array(self.lb), np.array(self.ub)
        with np.errstate(invalid="ignore"):
            vb = np.maximum((lb - x) / np.maximum(1.0, np.abs(lb)), (x - ub) / np.maximum(1.0, np.abs(ub)))
        v = max(0.0, float(np.nanmax(np.where(np.isfinite(vb), vb, 0.0))))
        for lin, bil, lo, hi, _ in self.rows:
            terms = [c * x[i] for i, c in lin.items()] + [c * x[i] * x[j] for (i, j), c in bil.items()]
            a = sum(terms)
            size = max(1.0, max((abs(tm) for tm in terms), default=0.0))
            v = max(v, (lo - a) / size, (a - hi) / size)
        return v

    # ------------------------------------------------------------------ HiGHS
    def solve(self, lin: dict, sense: str = "min", quad: dict | None = None,
              tol: float = 1e-9, time_limit: float = 600.0) -> Result:
        """Linear program (HiGHS), or convex quadratic program with objective
        sum_i lin_i x_i + sum_i quad_i x_i^2 (quad_i >= 0, sense 'min'; Clarabel)."""
        if not self.is_linear:
            raise ValueError("the program has products; use solve_global")
        if quad:
            if sense != "min":
                raise ValueError("quadratic objectives are minimised")
            return self._solve_qp(lin, quad, time_limit)
        t0 = time.time()
        sgn = 1.0 if sense == "min" else -1.0
        n, m = self.n, len(self.rows)
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = n, m
        cost = np.zeros(n)
        for i, c in lin.items():
            cost[i] = sgn * c
        lp.col_cost_ = cost
        hinf = highspy.kHighsInf
        clip = lambda a: np.clip(np.array(a, dtype=float), -hinf, hinf)
        lp.col_lower_, lp.col_upper_ = clip(self.lb), clip(self.ub)
        lp.row_lower_ = clip([r[2] for r in self.rows]); lp.row_upper_ = clip([r[3] for r in self.rows])
        start, index, value = [0], [], []
        for a, _, _, _, _ in self.rows:
            index.extend(a.keys()); value.extend(a.values()); start.append(len(index))
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.start_ = np.array(start, dtype=np.int32)
        lp.a_matrix_.index_ = np.array(index, dtype=np.int32)
        lp.a_matrix_.value_ = np.array(value, dtype=float)
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("primal_feasibility_tolerance", tol)
        h.setOptionValue("dual_feasibility_tolerance", tol)
        h.setOptionValue("time_limit", float(time_limit))
        h.passModel(lp)
        h.run()
        ms = h.getModelStatus()
        S = highspy.HighsModelStatus
        status = {S.kOptimal: "optimal", S.kInfeasible: "infeasible", S.kUnbounded: "unbounded",
                  S.kUnboundedOrInfeasible: "infeasible", S.kTimeLimit: "time_limit"}.get(ms, "error: " + str(ms))
        res = Result(status=status, seconds=time.time() - t0, solver="HiGHS")
        if status == "optimal":
            res.x = np.array(h.getSolution().col_value)
            res.obj = sgn * h.getInfo().objective_function_value
            res.bound = res.obj
        return res

    # --------------------------------------------------------------- Clarabel
    def _solve_qp(self, lin: dict, quad: dict, time_limit: float = 600.0) -> Result:
        """Convex quadratic program min sum_i lin_i x_i + sum_i quad_i x_i^2 by the
        interior-point method of Clarabel.  Columns are scaled so that every quadratic
        term is z_i^2 (x_i = s_i z_i, s_i = quad_i^(-1/2))."""
        import clarabel
        from scipy import sparse
        t0 = time.time()
        n = self.n
        lb, ub = np.array(self.lb), np.array(self.ub)
        free = np.where(lb < ub)[0]                       # fixed variables are substituted
        pos = -np.ones(n, dtype=int); pos[free] = np.arange(len(free))
        xfix = np.where(lb < ub, 0.0, lb)
        sc = np.ones(n)
        for i, qv in quad.items():
            if qv > 0.0:
                sc[i] = qv ** -0.5
        nf = len(free)
        Pd = np.zeros(nf); qv_ = np.zeros(nf); const = 0.0
        for i, v in quad.items():
            if pos[i] >= 0:
                Pd[pos[i]] = 2.0 * v * sc[i] ** 2
            else:
                const += v * xfix[i] ** 2
        for i, v in lin.items():
            if pos[i] >= 0:
                qv_[pos[i]] = v * sc[i]
            else:
                const += v * xfix[i]
        eq_r, eq_c, eq_v, eq_b = [], [], [], []
        in_r, in_c, in_v, in_b = [], [], [], []
        ne = ni = 0
        for a, _, lo, hi, _ in self.rows:
            shift = sum(v * xfix[i] for i, v in a.items() if pos[i] < 0)
            cols = [(pos[i], v * sc[i]) for i, v in a.items() if pos[i] >= 0]
            if not cols:
                continue
            nrm = max(abs(v) for _, v in cols)           # row scaling
            if lo == hi:
                for cidx, v in cols:
                    eq_r.append(ne); eq_c.append(cidx); eq_v.append(v / nrm)
                eq_b.append((lo - shift) / nrm); ne += 1
            else:
                if hi < INF:
                    for cidx, v in cols:
                        in_r.append(ni); in_c.append(cidx); in_v.append(v / nrm)
                    in_b.append((hi - shift) / nrm); ni += 1
                if lo > -INF:
                    for cidx, v in cols:
                        in_r.append(ni); in_c.append(cidx); in_v.append(-v / nrm)
                    in_b.append(-(lo - shift) / nrm); ni += 1
        for k, i in enumerate(free):                      # bounds
            if ub[i] < INF:
                in_r.append(ni); in_c.append(k); in_v.append(1.0); in_b.append(ub[i] / sc[i]); ni += 1
            if lb[i] > -INF:
                in_r.append(ni); in_c.append(k); in_v.append(-1.0); in_b.append(-lb[i] / sc[i]); ni += 1
        A = sparse.vstack([sparse.csc_matrix((eq_v, (eq_r, eq_c)), shape=(ne, nf)),
                           sparse.csc_matrix((in_v, (in_r, in_c)), shape=(ni, nf))]).tocsc()
        b = np.array(eq_b + in_b)
        cones = [clarabel.ZeroConeT(ne), clarabel.NonnegativeConeT(ni)]
        st = clarabel.DefaultSettings()
        st.verbose = False; st.time_limit = float(time_limit)
        st.tol_gap_abs = st.tol_gap_rel = 1e-10; st.tol_feas = 1e-10
        sol = clarabel.DefaultSolver(sparse.diags(Pd).tocsc(), qv_, A, b, cones, st).solve()
        name = str(sol.status)
        status = "optimal" if name in ("Solved", "AlmostSolved") else ("infeasible" if "Infeasible" in name else "error: " + name)
        res = Result(status=status, seconds=time.time() - t0, solver="Clarabel")
        if status == "optimal":
            x = xfix.copy(); x[free] = np.array(sol.x) * sc[free]
            x = np.clip(x, lb, ub)
            res.x = x
            res.obj = float(sum(v * x[i] for i, v in lin.items()) + sum(v * x[i] ** 2 for i, v in quad.items()))
            res.bound = res.obj
        return res

    # ------------------------------------------------------------------- SCIP
    def solve_global(self, lin: dict, sense: str = "min", gap: float = 1e-6, time_limit: float = 300.0,
                     start: np.ndarray | None = None, feastol: float = 1e-6, seed: int = 0) -> Result:
        """Bilinear program by the spatial branch-and-bound of SCIP."""
        from pyscipopt import Model, quicksum
        t0 = time.time()
        m = Model()
        m.hideOutput()
        m.setParam("limits/gap", gap)
        m.setParam("limits/time", float(time_limit))
        m.setParam("numerics/feastol", feastol)
        m.setParam("randomization/randomseedshift", int(seed))
        xs = [m.addVar(name=nm, lb=(None if lb == -INF else lb), ub=(None if ub == INF else ub))
              for nm, lb, ub in zip(self.names, self.lb, self.ub)]
        for a, b, lo, hi, nm in self.rows:
            e = quicksum(c * xs[i] for i, c in a.items()) + quicksum(c * xs[i] * xs[j] for (i, j), c in b.items())
            if lo == hi:
                m.addCons(e == lo)
            else:
                if lo > -INF:
                    m.addCons(e >= lo)
                if hi < INF:
                    m.addCons(e <= hi)
        m.setObjective(quicksum(c * xs[i] for i, c in lin.items()), "minimize" if sense == "min" else "maximize")
        if start is not None:
            sol = m.createSol()
            for v, val in zip(xs, start):
                m.setSolVal(sol, v, float(val))
            m.addSol(sol, free=True)
        try:
            m.optimize()
            st = m.getStatus()
        except Exception as err:          # numerical trouble inside the solver: keep the best solution found
            st = "error: " + str(err)[:60]
        status = {"optimal": "optimal", "gaplimit": "optimal", "infeasible": "infeasible",
                  "unbounded": "unbounded", "timelimit": "time_limit"}.get(st, st if st.startswith("error") else "error")
        res = Result(status=status, seconds=time.time() - t0, solver="SCIP")
        try:
            res.nodes = int(m.getNNodes())
            if m.getNSols() > 0:
                best = m.getBestSol()
                res.x = np.array([m.getSolVal(best, v) for v in xs])
                res.obj = float(sum(c * res.x[i] for i, c in lin.items()))
                res.bound = m.getDualbound()
                res.gap = abs(res.bound - res.obj) / max(abs(res.obj), 1e-9)
        except Exception:
            pass
        return res
