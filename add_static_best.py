#!/usr/bin/env python3
"""Patch EAMS-Carbon-Routing with a genuine time-invariant hindsight Static-best LP.
Run from repository root: python /path/to/add_static_best.py
"""
from pathlib import Path
import ast

p = Path('eams/policies.py')
if not p.exists():
    raise SystemExit('Run this script from the EAMS-Carbon-Routing repository root.')
s = p.read_text()
if 'def solve_static_best(' in s:
    raise SystemExit('Static-best patch already appears present; no changes made.')

anchor = '# ---------------------------------------------------------------------------\n# policies\n# ---------------------------------------------------------------------------'
if s.count(anchor) != 1:
    raise SystemExit('Repository differs from inspected version (policies insertion point).')
new_func = '''def solve_static_best(sc: Scenario, st: Static, cost_budget_mult: float | None = 1.15):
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


'''
s = s.replace(anchor, new_func + anchor)

needle = '        self.c_at_last_lp = None\n'
replacement = '''        self.c_at_last_lp = None
        self.static_best_x = (solve_static_best(sc, st, pc.cost_budget_mult)
                              if pc.kind == "static_best" else None)
'''
if s.count(needle) != 1:
    raise SystemExit('Repository differs from inspected version (__init__).')
s = s.replace(needle, replacement)
needle = '        lat_x = latency_plan(lam, sc, st)\n'
replacement = '''        if pc.kind == "static_best":
            # The SAME routing fractions at every epoch, regardless of changing demand.
            return self.static_best_x.copy(), info
        lat_x = latency_plan(lam, sc, st)
'''
if s.count(needle) != 1:
    raise SystemExit('Repository differs from inspected version (decide).')
s = s.replace(needle, replacement)
needle = '        PolicyConfig("Carbon-only", "carbon_only", cost_budget_mult=None),\n'
replacement = '''        PolicyConfig("Carbon-only", "carbon_only", cost_budget_mult=None),
        PolicyConfig("Static-best", "static_best",
                     cost_budget_mult=e.get("cost_budget_mult", 1.15)),
'''
if s.count(needle) != 1:
    raise SystemExit('Repository differs from inspected version (default_policies).')
s = s.replace(needle, replacement)
s = s.replace('kind: str                         # latency_only | carbon_only | eams_greedy | eams_lp | eams | oracle',
              'kind: str                         # latency_only | carbon_only | static_best | eams_greedy | eams_lp | eams | oracle')
s = s.replace('eams_greedy    weighted score', 'static_best    one hindsight-optimal time-INVARIANT plan over all epochs\neams_greedy    weighted score')
ast.parse(s)
backup = p.with_suffix('.py.before_static_best')
if backup.exists():
    raise SystemExit(f'Backup already exists: {backup}; aborting to avoid overwriting it')
backup.write_text(p.read_text())
p.write_text(s)
print(f'Patched {p}; original saved to {backup}')
print('Run tests and then: python -m eams.cli main --config configs/real_carboncast.yaml --days 7')
