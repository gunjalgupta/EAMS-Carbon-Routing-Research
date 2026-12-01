"""Routing policies.

Every policy returns a plan x[u, s, r] (fraction of service-s traffic from user
region u sent to cloud region r; rows sum to 1) at the start of each epoch.

Policies
--------
latency_only   nearest eligible region first, spill to the next-nearest on capacity
carbon_only    lowest *observed* carbon intensity among SLO-eligible regions, every
               epoch, no smoothing / hysteresis / cost budget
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
    shares = np.array([s.share for s in sc.services], dtype=float)
    cpu_mean = float((sc.cpu_ms * shares).sum() / shares.sum())
    p95 = p95_at_utilisation(sc.rtt_ms, sc.cpu_ms, cpu_mean, sc.cores, sc.rho_max)
    elig = p95 <= sc.slo_ms[None, :, None]
    none = ~elig.any(axis=2)
    if none.any():                         # fall back to the nearest region for those pairs
        nearest = sc.rtt_ms.argmin(axis=1)
        for u, s in zip(*np.nonzero(none)):
            elig[u, s, nearest[u]] = True
    return Static(eligible=elig, no_eligible=none, cap_work=sc.rho_max * sc.capacity_cpu_ms_per_s,
                  cost_req=sc.cost_per_req(), predicted_p95=p95)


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


def feasible(x, lam, sc: Scenario, st: Static, budget: float | None, tol=1e-6) -> bool:
    if np.any(x[~st.eligible] > tol):
        return False
    if np.any(work_per_region(x, lam, sc.cpu_ms) > st.cap_work * (1 + tol)):
        return False
    if budget is not None and plan_cost(x, lam, st.cost_req) > budget * (1 + 1e-6):
        return False
    return bool(np.allclose(x.sum(axis=2), 1.0, atol=1e-6))


def greedy_fill(order_score: np.ndarray, lam: np.ndarray, sc: Scenario, st: Static) -> np.ndarray:
    """Assign each (u, s) to its best-scoring eligible regions up to capacity.

    order_score[u, s, r]: lower is better. Pairs are processed largest-first.
    Overflow that fits nowhere eligible goes to the nearest region with spare
    capacity (an SLO miss rather than an overload), and finally to the least
    loaded region (an overload, which the evaluator will count).
    """
    U, S, R = order_score.shape
    x = np.zeros((U, S, R))
    left = st.cap_work.copy()
    pairs = sorted(((u, s) for u in range(U) for s in range(S)),
                   key=lambda p: -lam[p] * sc.cpu_ms[p[1]])
    for u, s in pairs:
        need = lam[u, s] * sc.cpu_ms[s]
        if need <= 0:
            x[u, s, np.argmin(np.where(st.eligible[u, s], order_score[u, s], np.inf))] = 1.0
            continue
        rem = 1.0
        cand = [r for r in np.argsort(order_score[u, s]) if st.eligible[u, s, r]]
        cand += [r for r in np.argsort(sc.rtt_ms[u]) if not st.eligible[u, s, r]]
        for r in cand:
            if rem <= 1e-12:
                break
            take = min(rem, max(left[r], 0.0) / need)
            if take > 0:
                x[u, s, r] += take
                left[r] -= take * need
                rem -= take
        if rem > 1e-12:
            r = int(np.argmax(left))
            x[u, s, r] += rem
            left[r] -= rem * need
    return x


def latency_plan(lam, sc, st):
    return greedy_fill(np.broadcast_to(sc.rtt_ms[:, None, :], st.eligible.shape).copy(), lam, sc, st)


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
    eta = switch_penalty * (mean grams per request at current intensities), so
    switch_penalty=1 means "moving one request's worth of traffic costs as much as
    that request's carbon".  Returns (x, info).
    """
    U, S, R = st.eligible.shape
    idx = np.argwhere(st.eligible)                      # rows: (u, s, r)
    n = len(idx)
    u_i, s_i, r_i = idx[:, 0], idx[:, 1], idx[:, 2]
    lam_v = lam[u_i, s_i]
    carbon_coef = lam_v * sc.energy_kwh_per_req[s_i] * sc.pue[r_i] * c_hat[r_i]
    mean_g_per_req = carbon_coef.sum() / max(lam_v.sum(), 1e-12)
    eta = switch_penalty * mean_g_per_req
    lat_coef = latency_weight * lam_v * sc.rtt_ms[u_i, r_i] * mean_g_per_req / max(sc.rtt_ms.mean(), 1e-9)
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
    x[u_i, s_i, r_i] = np.clip(res.x[:n], 0, 1)
    x /= x.sum(axis=2, keepdims=True)
    return x, info


# ---------------------------------------------------------------------------
# policies
# ---------------------------------------------------------------------------
@dataclass
class PolicyConfig:
    name: str
    kind: str                         # latency_only | carbon_only | eams_greedy | eams_lp | eams | oracle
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

    def decide(self, t: int, lam: np.ndarray, x_prev: np.ndarray | None):
        sc, st, pc = self.sc, self.st, self.pc
        info = {"solver": "none", "solve_ms": 0.0, "fallback": False, "held": False, "budget_relaxed": False}
        lat_x = latency_plan(lam, sc, st)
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
        return cand, info


def default_policies(extra: dict | None = None) -> list[PolicyConfig]:
    e = extra or {}
    return [
        PolicyConfig("Latency-only", "latency_only"),
        PolicyConfig("Carbon-only", "carbon_only", cost_budget_mult=None),
        PolicyConfig("EAMS-greedy", "eams_greedy", **e),
        PolicyConfig("EAMS", "eams", **e),
        PolicyConfig("Oracle", "oracle", **{k: v for k, v in e.items() if k == "cost_budget_mult"}),
    ]
