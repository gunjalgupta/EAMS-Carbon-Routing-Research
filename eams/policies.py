"""Routing policies.

Every policy returns a plan x[u, s, r] (fraction of service-s traffic from user
region u sent to cloud region r; rows sum to 1) at the start of each epoch.

Policies
--------
latency_only   nearest eligible region first, spill to the next-nearest on capacity
carbon_only    lowest *observed* carbon intensity among SLO-eligible regions, every
               epoch, no smoothing / hysteresis / cost budget
static_best    one hindsight-optimal time-INVARIANT plan over all epochs
eams_greedy    weighted score (alpha*carbon + beta*RTT + gamma*price, each min-max
               normalised) with smoothing and hysteresis (fast path)
eams_lp        per-epoch LP (minimise carbon + switching cost s.t. SLO eligibility,
               capacity headroom, cost budget), smoothing and hysteresis
eams           hybrid: LP every `lp_every` epochs or on a trigger, otherwise keep /
               greedily repair the previous plan; verification + fallback
oracle         per-epoch LP with the TRUE carbon intensity of the epoch, no
               switching cost and no hysteresis (upper bound on savings under the
               same constraints)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .carbon import CarbonEstimator
from .latency import p95_at_utilisation
from .scenario import Scenario


# ---------------------------------------------------------------------------
# shared static structure
# ---------------------------------------------------------------------------
@dataclass
class Static:
    eligible: np.ndarray          # [u, s, r] bool
    no_eligible: np.ndarray       # [u, s] bool - no region meets the SLO even when idle-ish
    cap_work: np.ndarray          # [r] cpu-ms/s allowed (rho_max * cores * 1000)
    cost_req: np.ndarray          # [s, r]
    predicted_p95: np.ndarray     # [u, s, r] at rho_max



def build_static(sc: Scenario) -> Static:
    """Build SLO eligibility without unsafe overrides."""

    shares = np.array(
        [s.share for s in sc.services],
        dtype=float
    )

    cpu_mean = float(np.max(sc.cpu_ms))

    p95 = p95_at_utilisation(
        sc.rtt_ms,
        sc.cpu_ms,
        cpu_mean,
        sc.cores,
        sc.rho_max,
    )

    # Only genuinely SLO-eligible destinations.
    elig = p95 <= sc.slo_ms[None, :, None]

    # Record pairs with no eligible destination.
    # Never override eligibility to force routing.
    none = ~elig.any(axis=2)

    return Static(
        eligible=elig,
        no_eligible=none,
        cap_work=sc.rho_max * sc.capacity_cpu_ms_per_s,
        cost_req=sc.cost_per_req(),
        predicted_p95=p95,
    )

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def work_per_region(x: np.ndarray, lam: np.ndarray, cpu_ms: np.ndarray) -> np.ndarray:
    return np.einsum("usr,us,s->r", x, lam, cpu_ms)


def plan_cost(x, lam, cost_req) -> float:
    return float(np.einsum("usr,us,sr->", x, lam, cost_req))


def plan_carbon_rate(x, lam, e_kwh, pue, c) -> float:
    """grams per second implied by plan x under intensities c."""
    return float(np.einsum("usr,us,s,r,r->", x, lam, e_kwh, pue, c))



def feasible(x, lam, sc: Scenario, st: Static,
             budget: float | None, tol=1e-6) -> bool:
    """Validate a complete routing plan against hard constraints."""

    if x is None:
        return False

    x = np.asarray(x, dtype=float)
    lam = np.asarray(lam, dtype=float)

    if x.shape != st.eligible.shape:
        return False

    if lam.shape != (sc.U, sc.S):
        return False

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(lam)):
        return False

    if np.any(x < -tol) or np.any(x > 1 + tol):
        return False

    if np.any(lam < 0):
        return False

    if np.any(x[~st.eligible] > tol):
        return False

    if not np.allclose(x.sum(axis=2), 1.0, atol=tol, rtol=0):
        return False

    workload = work_per_region(x, lam, sc.cpu_ms)

    if not np.all(np.isfinite(workload)):
        return False

    if np.any(workload > st.cap_work * (1 + tol)):
        return False

    if budget is not None:
        if not np.isfinite(budget) or budget < 0:
            return False

        cost = plan_cost(x, lam, st.cost_req)

        if not np.isfinite(cost) or cost > budget * (1 + tol):
            return False

    return True


class InfeasibleRoutingError(RuntimeError):
    """A full-demand SLO-safe routing plan could not be constructed."""


def greedy_fill(order_score, lam, sc, st):
    """Greedy assignment to SLO-eligible regions within capacity.

    Raises InfeasibleRoutingError if this greedy allocation
    cannot serve all traffic safely. Does not silently overflow.
    """
    U, S, R = order_score.shape
    x = np.zeros((U, S, R), dtype=float)
    left = st.cap_work.copy().astype(float)

    pairs = sorted(
        ((u, s) for u in range(U) for s in range(S)),
        key=lambda p: -lam[p] * sc.cpu_ms[p[1]]
    )

    for u, s in pairs:
        need = float(lam[u, s] * sc.cpu_ms[s])

        eligible = [
            r for r in np.argsort(order_score[u, s])
            if st.eligible[u, s, r]
        ]

        if not eligible:
            raise InfeasibleRoutingError(
            f"No SLO-eligible region for user={u}, service={s}"
        )

        if need <= 0:
            x[u, s, eligible[0]] = 1.0
            continue

        rem = 1.0

        for r in eligible:
            if rem <= 1e-12:
                break

            take = min(rem, max(left[r], 0.0) / need)

            if take > 0:
                x[u, s, r] += take
                left[r] -= take * need
                rem -= take

        if rem > 1e-9:
            raise InfeasibleRoutingError(
                f"Insufficient eligible capacity for user={u}, "
                f"service={s}; unassigned fraction={rem:.6f}"
            )

    return x


def latency_plan(lam, sc, st):
    """Construct a latency-oriented, SLO-safe routing plan.

    Use greedy allocation first. If it cannot find a valid
    allocation, solve an LP with a latency objective.
    """
        # A full-demand plan is impossible if a positive-demand
    # user/service pair has no eligible destination.
    missing = (
        (lam > 0)
        & (~st.eligible.any(axis=2))
    )

    if np.any(missing):
        u, s = np.argwhere(missing)[0]
        raise InfeasibleRoutingError(
            f"No SLO-eligible destination for "
            f"user={u}, service={s}"
        )
    
    score = np.broadcast_to(
        sc.rtt_ms[:, None, :],
        st.eligible.shape
    ).copy()

    try:
        plan = greedy_fill(score, lam, sc, st)

        if feasible(plan, lam, sc, st, None):
            return plan

    except InfeasibleRoutingError:
        pass

    # Greedy allocation failed. Search globally for a
    # feasible, latency-oriented allocation using the LP.
    plan, info = solve_lp(
        lam=lam,
        c_hat=np.zeros(len(sc.cores)),
        x_prev=None,
        sc=sc,
        st=st,
        budget=None,
        switch_penalty=0.0,
        latency_weight=1.0,
    )

    if plan is None or not feasible(plan, lam, sc, st, None):
        raise InfeasibleRoutingError(
            "No feasible routing plan exists under "
            "the current SLO eligibility and capacity constraints."
        )

    return plan


def _minmax(v: np.ndarray) -> np.ndarray:
    lo, hi = v.min(), v.max()
    return np.zeros_like(v) if hi - lo < 1e-12 else (v - lo) / (hi - lo)


# ---------------------------------------------------------------------------
# the LP
# ---------------------------------------------------------------------------
def solve_lp(lam, c_hat, x_prev, sc: Scenario, st: Static, budget: float | None,
             switch_penalty: float, latency_weight: float = 0.0):
    """Minimise  sum lam*x*e*PUE*c_hat  +  eta * sum lam*|x - x_prev|  (+ latency term)
    subject to   sum_r x = 1, x = 0 outside eligibility, capacity headroom, cost budget.

    The switching cost is linearised with y >= +-(x - x_prev).
    Legacy normalization, frozen for reproducibility: the carbon reference is
    sum_{eligible (u,s,r)} lam[u,s] * e[s] * PUE[r] * c_hat[r] divided by
    sum_{eligible (u,s,r)} lam[u,s]. Thus it is the demand-weighted average
    *eligible candidate-route* g/request, NOT actual emitted g/request. The
    penalty is eta * sum_{eligible (u,s,r)} lam[u,s]*abs(x-x_prev): full L1
    (twice total variation when all fractions are represented). eta has units
    g/request and switch_penalty is dimensionless. This scale depends on the
    number/mix of eligible routes; changing it requires rerunning tuning.
    Returns (x, info).
    """
    U, S, R = st.eligible.shape
    idx = np.argwhere(st.eligible)                      # rows: (u, s, r)
    n = len(idx)
    u_i, s_i, r_i = idx[:, 0], idx[:, 1], idx[:, 2]
    lam_v = lam[u_i, s_i]
    carbon_coef = lam_v * sc.energy_kwh_per_req[s_i] * sc.pue[r_i] * c_hat[r_i]
    mean_g_per_req = carbon_coef.sum() / max(lam_v.sum(), 1e-12)
    eta = switch_penalty * mean_g_per_req
    energy_ref = float(np.mean(sc.energy_kwh_per_req))
    carbon_ref = float(np.mean(sc.carbon_true))
    pue_ref = float(np.mean(sc.pue))
    latency_scale = max(energy_ref * carbon_ref * pue_ref, 1e-12)

    lat_coef = (
        latency_weight
        * lam_v
        * sc.rtt_ms[u_i, r_i]
        / max(sc.rtt_ms.mean(), 1e-9)
        * latency_scale
    )
    use_y = x_prev is not None and eta > 0

    cobj = carbon_coef + lat_coef
    if use_y:
        cobj = np.concatenate([cobj, eta * lam_v])
    nv = len(cobj)

    # equality: each (u, s) sums to one
    pair_id = u_i * S + s_i
    A_eq = coo_matrix((np.ones(n), (pair_id, np.arange(n))), shape=(U * S, nv)).tocsr()
    b_eq = np.ones(U * S)

    rows, cols, vals, b_ub = [], [], [], []
    # capacity
    for r in range(R):
        m = np.nonzero(r_i == r)[0]
        rows += [len(b_ub)] * len(m); cols += list(m); vals += list(lam_v[m] * sc.cpu_ms[s_i[m]])
        b_ub.append(st.cap_work[r])
    # cost budget
    if budget is not None:
        rows += [len(b_ub)] * n; cols += list(range(n)); vals += list(lam_v * st.cost_req[s_i, r_i])
        b_ub.append(budget)
    # switching linearisation:  x - y <= xp   and  -x - y <= -xp
    if use_y:
        xp = x_prev[u_i, s_i, r_i]
        for k in range(n):
            rows += [len(b_ub), len(b_ub)]; cols += [k, n + k]; vals += [1.0, -1.0]; b_ub.append(xp[k])
            rows += [len(b_ub), len(b_ub)]; cols += [k, n + k]; vals += [-1.0, -1.0]; b_ub.append(-xp[k])
    A_ub = coo_matrix((vals, (rows, cols)), shape=(len(b_ub), nv)).tocsr()

    t0 = time.perf_counter()
    res = linprog(cobj, A_ub=A_ub, b_ub=np.array(b_ub), A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, 1)] * n + [(0, None)] * (nv - n), method="highs")
    dt = time.perf_counter() - t0
    info = {"solve_ms": dt * 1000, "status": int(res.status), "n_vars": nv, "n_cons": A_ub.shape[0] + U * S}
    if res.status != 0:
        return None, info
    x = np.zeros((U, S, R))
    x[u_i, s_i, r_i] = res.x[:n]

    if not feasible(x, lam, sc, st, budget, tol=1e-5):
        info["status"] = -1
        return None, info

    return x, info


def solve_static_best(sc: Scenario, st: Static, cost_budget_mult: float | None = 1.15):
    """Offline optimal ONE time-invariant routing-fraction tensor x[u,s,r].

    Minimizes total TRUE-carbon emissions over the whole known horizon.
    Enforces routing eligibility, regional capacity, and optionally the SAME
    epoch-specific latency-baseline-relative cost budget at EVERY epoch.
    This is a hindsight benchmark, not a deployable online policy.

    Raises RuntimeError if there is no feasible fixed plan; never silently
    returns a different policy. Infeasibility is scientifically meaningful.
    """
    from scipy.sparse import coo_matrix

    idx = np.argwhere(st.eligible)
    if not len(idx):
        raise RuntimeError("Static-best infeasible: no SLO-eligible destinations")
    u_i, s_i, r_i = idx.T
    n, T, U, S, R = len(idx), sc.T, sc.U, sc.S, sc.R
    lam = sc.demand_rps  # [T,U,S] requests/s
    dt = sc.epoch_seconds

    # Carbon objective: sum over t of requests/s * seconds * kWh/req * PUE * true g/kWh.
    c = (lam[:, u_i, s_i] * sc.carbon_true[:, r_i]).sum(axis=0)
    c = c * dt * sc.energy_kwh_per_req[s_i] * sc.pue[r_i]

    # All epoch-region capacity inequalities: sum_u,s lam[t,u,s]*cpu_s*x[u,s,r] <= cap[r].
    times = np.arange(T, dtype=np.int64)
    rows_cap = (times[:, None] * R + r_i[None, :]).ravel()
    cols_cap = np.broadcast_to(np.arange(n), (T, n)).ravel()
    data_cap = (lam[:, u_i, s_i] * sc.cpu_ms[s_i]).ravel()
    A_cap = coo_matrix((data_cap, (rows_cap, cols_cap)), shape=(T * R, n)).tocsr()
    b_cap = np.tile(st.cap_work, T)

    blocks = [A_cap]
    bounds = [b_cap]
    if cost_budget_mult is not None:
        # Match existing Oracle's per-epoch budget definition exactly.
        # This step uses the existing latency_plan as the reference and
        # therefore inherits its known best-effort-overflow limitation.
        b_cost = np.empty(T)
        for t in range(T):
            lx = latency_plan(lam[t], sc, st)
            b_cost[t] = cost_budget_mult * plan_cost(lx, lam[t], st.cost_req)
        cost_coef = lam[:, u_i, s_i] * st.cost_req[s_i, r_i]
        A_cost = coo_matrix(
            (cost_coef.ravel(),
             (np.repeat(times, n), np.tile(np.arange(n), T))),
            shape=(T, n),
        ).tocsr()
        blocks.append(A_cost)
        bounds.append(b_cost)

    from scipy.sparse import vstack
    A_ub = vstack(blocks, format="csr")
    b_ub = np.concatenate(bounds)
    pair_id = u_i * S + s_i
    A_eq = coo_matrix((np.ones(n), (pair_id, np.arange(n))),
                      shape=(U * S, n)).tocsr()

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq,
                  b_eq=np.ones(U * S), bounds=[(0, 1)] * n, method="highs")
    if not res.success:
        raise RuntimeError(f"Static-best has no feasible fixed plan: {res.message}")
    x = np.zeros((U, S, R))
    x[u_i, s_i, r_i] = res.x
    # Do not renormalize a solved LP: that could invalidate capacity constraints.
    row_sums = x.sum(axis=2)
    if not np.allclose(row_sums, 1, atol=1e-6):
        raise AssertionError("Static-best LP returned invalid routing row sums")
    for t in range(T):
        budget = (None if cost_budget_mult is None else
                  cost_budget_mult * plan_cost(latency_plan(lam[t], sc, st), lam[t], st.cost_req))
        if not feasible(x, lam[t], sc, st, budget, tol=1e-5):
            raise AssertionError(f"Static-best plan fails constraints at epoch {t}")
    return x


# ---------------------------------------------------------------------------
# policies
# ---------------------------------------------------------------------------
@dataclass
class PolicyConfig:
    name: str
    kind: str                         # latency_only | carbon_only | static_best | eams_greedy | eams_lp | eams | oracle
    estimator: str = "ema"            # ema | last
    half_life_h: float = 3.0
    hysteresis_rel: float = 0.02      # epsilon: min predicted relative carbon saving to change plan
    switch_penalty: float = 0.5       # eta (see solve_lp)
    cost_budget_mult: float | None = 1.15   # x latency-only cost; None = no budget
    lp_every: int = 4                 # epochs between scheduled LP runs (hybrid)
    lp_trigger_rel: float = 0.10      # re-run LP early if any region's c_hat moved by this much
    weights: tuple = (0.5, 0.3, 0.2)  # alpha, beta, gamma for eams_greedy
    latency_weight: float = 0.0       # optional latency term in the LP objective (Pareto sweeps)
    extra: dict = field(default_factory=dict)


class Policy:
    def __init__(self, pc: PolicyConfig, sc: Scenario, st: Static):
        self.pc, self.sc, self.st = pc, sc, st
        self.est = CarbonEstimator(pc.estimator, pc.half_life_h, sc.epoch_minutes)
        self.c_at_last_lp = None
        self.static_best_x = (solve_static_best(sc, st, pc.cost_budget_mult)
                              if pc.kind == "static_best" else None)

    def decide(self, t: int, lam: np.ndarray, x_prev: np.ndarray | None):
        sc, st, pc = self.sc, self.st, self.pc
        info = {"solver": "none", "solve_ms": 0.0, "fallback": False, "held": False, "budget_relaxed": False}
        if pc.kind == "static_best":
            # The SAME routing fractions at every epoch, regardless of changing demand.
            return self.static_best_x.copy(), info
        try:
            lat_x = latency_plan(lam, sc, st)
        except InfeasibleRoutingError as exc:
            raise InfeasibleRoutingError(
                f"Epoch {t}: no full-demand SLO-safe routing "
                f"plan exists: {exc}"
            ) from exc

        if not feasible(lat_x, lam, sc, st, None):
            raise InfeasibleRoutingError(
                f"Epoch {t}: latency fallback failed validation"
            )
        if pc.kind == "latency_only":
            return lat_x, info

        budget = None
        if pc.cost_budget_mult is not None:
            budget = pc.cost_budget_mult * plan_cost(lat_x, lam, st.cost_req)

        if pc.kind == "carbon_only":
            c = sc.carbon_obs[t]
            score = np.broadcast_to((sc.energy_kwh_per_req[:, None] * sc.pue[None, :] * c[None, :])[None], st.eligible.shape)
            return greedy_fill(score.copy(), lam, sc, st), info

        if pc.kind == "oracle":
            x, li = solve_lp(lam, sc.carbon_true[t], None, sc, st, budget, 0.0, pc.latency_weight)
            info.update(solver="lp", solve_ms=li["solve_ms"])
            if x is None and budget is not None:
                x, li = solve_lp(lam, sc.carbon_true[t], None, sc, st, None, 0.0, pc.latency_weight)
                info["budget_relaxed"] = True
            if x is None:
                x, info["fallback"] = lat_x, True
            return x, info

        c_hat = self.est.update(sc.carbon_obs[t])

        # --- candidate plan --------------------------------------------------
        if pc.kind == "eams_greedy":
            a, b, g = pc.weights
            carbon_term = _minmax(sc.pue * c_hat)
            price_term = _minmax(sc.price)
            score = np.zeros(st.eligible.shape)
            for u in range(sc.U):
                score[u] = (a * carbon_term + b * _minmax(sc.rtt_ms[u]) + g * price_term)[None, :]
            cand = greedy_fill(score, lam, sc, st)
            info["solver"] = "greedy"
        else:
            run_lp = pc.kind == "eams_lp" or x_prev is None or t % max(pc.lp_every, 1) == 0
            if not run_lp and self.c_at_last_lp is not None:
                moved = np.abs(c_hat - self.c_at_last_lp) / np.maximum(self.c_at_last_lp, 1e-9)
                run_lp = bool(np.any(moved > pc.lp_trigger_rel))
            if not run_lp and not feasible(x_prev, lam, sc, st, budget):
                run_lp = True                     # demand changed: previous plan no longer fits
            if run_lp:
                cand, li = solve_lp(lam, c_hat, x_prev, sc, st, budget, pc.switch_penalty, pc.latency_weight)
                info.update(solver="lp", solve_ms=li["solve_ms"])
                if cand is None and budget is not None:
                    cand, li = solve_lp(lam, c_hat, x_prev, sc, st, None, pc.switch_penalty, pc.latency_weight)
                    info["budget_relaxed"] = True
                    budget = None
                if cand is not None:
                    self.c_at_last_lp = c_hat.copy()
            else:
                cand = x_prev
                info["solver"] = "keep"

        # --- hysteresis (confidence rule, policy layer) ------------------------
        if (x_prev is not None and cand is not None and cand is not x_prev and pc.hysteresis_rel > 0
                and feasible(x_prev, lam, sc, st, budget)):
            g_new = plan_carbon_rate(cand, lam, sc.energy_kwh_per_req, sc.pue, c_hat)
            g_old = plan_carbon_rate(x_prev, lam, sc.energy_kwh_per_req, sc.pue, c_hat)
            if g_old - g_new < pc.hysteresis_rel * g_old:
                cand, info["held"] = x_prev, True

        # --- verification and fallback ----------------------------------------
        if cand is None or not feasible(cand, lam, sc, st, budget):
            if x_prev is not None and feasible(x_prev, lam, sc, st, budget):
                cand = x_prev
            else:
                cand = lat_x
            info["fallback"] = True
        # Final safety check, including any explicitly relaxed cost budget.
        if not feasible(cand, lam, sc, st, budget):
            # A verified latency fallback may exceed the normal cost budget.
            if budget is not None and feasible(cand, lam, sc, st, None):
                info["budget_relaxed"] = True
                budget = None
            else:
                raise InfeasibleRoutingError(
                    f"Epoch {t}: no verified routing plan available"
                )

        # Never return an invalid full-demand plan.
        assert feasible(cand, lam, sc, st, budget)

        return cand, info


def default_policies(extra: dict | None = None) -> list[PolicyConfig]:
    e = extra or {}
    return [
        PolicyConfig("Latency-only", "latency_only"),
        PolicyConfig("Carbon-only", "carbon_only", cost_budget_mult=None),
        PolicyConfig("Static-best", "static_best",
                     cost_budget_mult=e.get("cost_budget_mult", 1.15)),
        PolicyConfig("EAMS-greedy", "eams_greedy", **e),
        PolicyConfig("EAMS", "eams", **e),
        PolicyConfig("Oracle", "oracle", **{k: v for k, v in e.items() if k == "cost_budget_mult"}),
    ]
