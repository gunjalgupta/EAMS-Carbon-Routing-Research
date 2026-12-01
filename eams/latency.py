"""End-to-end latency model.

For a request of service s from user region u served in cloud region r:

    latency = RTT(u, r) + W_r + E_s

    W_r  queueing delay in region r, modelled as an M/M/c queue with c = cores
         and mean service time = the load-weighted mean CPU time in r.
         P(W_r > t) = C_r * exp(-theta_r * t), C_r = Erlang-C probability,
         theta_r = (c - a) / S_bar  (per ms),  a = busy cores.
    E_s  service time, exponential with mean cpu_ms[s].

The tail P(latency > t) has a closed form (mixture of an exponential and a
hypo-exponential), so p95 and the fraction of requests above the SLO are
computed exactly from the distribution - no sampling and no averaging of
percentiles. When a request population is split across regions with weights
x_r, its latency distribution is the x-weighted mixture of the per-region
distributions, and its p95 is found by bisection on that mixture. (A
weighted average of per-region p95s is NOT the p95 of the mixture.)

The model ignores inter-service call fan-out: EAMS routes at the ingress of a
fully replicated application stack. See README "Assumptions".
"""
from __future__ import annotations

import numpy as np


def erlang_c(a: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Erlang-C waiting probability for offered load a (busy servers) and c servers.
    Vectorised over regions. Returns 1.0 where a >= c (unstable)."""
    a = np.asarray(a, dtype=float)
    c = np.asarray(c, dtype=int)
    out = np.ones_like(a)
    for i in range(a.size):
        ai, ci = a.flat[i], int(c.flat[i])
        if ai <= 0:
            out.flat[i] = 0.0
            continue
        if ai >= ci:
            out.flat[i] = 1.0
            continue
        b = 1.0
        for k in range(1, ci + 1):          # Erlang-B recursion (numerically stable)
            b = ai * b / (k + ai * b)
        rho = ai / ci
        out.flat[i] = b / (1 - rho * (1 - b))
    return out


def region_queue_state(work_cpu_ms_per_s: np.ndarray, rate_rps: np.ndarray, cores: np.ndarray):
    """Return (C, theta_per_ms, overloaded) for each region."""
    a = work_cpu_ms_per_s / 1000.0                       # busy cores
    with np.errstate(divide="ignore", invalid="ignore"):
        s_bar = np.where(rate_rps > 0, work_cpu_ms_per_s / rate_rps, 1.0)   # ms
    C = erlang_c(a, cores)
    theta = np.maximum(cores - a, 1e-9) / s_bar
    overloaded = a >= cores
    return C, theta, overloaded


def tail_single(t: np.ndarray, rtt: np.ndarray, C: np.ndarray, theta: np.ndarray, nu: np.ndarray,
                overloaded: np.ndarray) -> np.ndarray:
    """P(RTT + W + E > t). All args broadcast together."""
    x = t - rtt
    pos = np.maximum(x, 0.0)
    e_nu = np.exp(-nu * pos)
    e_th = np.exp(-theta * pos)
    same = np.isclose(theta, nu)
    with np.errstate(divide="ignore", invalid="ignore"):
        hypo = np.where(same, (1 + nu * pos) * e_nu, (theta * e_nu - nu * e_th) / (theta - nu))
    tail = (1 - C) * e_nu + C * hypo
    tail = np.where(x <= 0, 1.0, tail)
    return np.where(overloaded, 1.0, np.clip(tail, 0.0, 1.0))


def mixture_quantile(q: float, weights: np.ndarray, rtt: np.ndarray, C: np.ndarray, theta: np.ndarray,
                     nu: np.ndarray, overloaded: np.ndarray, hi: float = 20000.0, iters: int = 50) -> np.ndarray:
    """q-quantile of an x-weighted mixture over the last axis (regions).

    weights, rtt, ... have shape [..., R]; result has shape [...].
    Returns `hi` where the population is routed to an overloaded region.
    """
    target = 1 - q
    lo_t = np.zeros(weights.shape[:-1])
    hi_t = np.full(weights.shape[:-1], hi)
    for _ in range(iters):
        mid = (lo_t + hi_t) / 2
        tail = (weights * tail_single(mid[..., None], rtt, C, theta, nu, overloaded)).sum(-1)
        above = tail > target
        lo_t = np.where(above, mid, lo_t)
        hi_t = np.where(above, hi_t, mid)
    return hi_t


def p95_at_utilisation(rtt: np.ndarray, cpu_ms_service: np.ndarray, cpu_ms_mean: float, cores: np.ndarray,
                       rho: float) -> np.ndarray:
    """Predicted p95 [u, s, r] if region r ran at utilisation rho.
    Used to build the SLO eligibility sets."""
    a = rho * cores
    rate = a * 1000.0 / cpu_ms_mean
    C, theta, ov = region_queue_state(a * 1000.0, rate, cores)
    U, R = rtt.shape
    S = len(cpu_ms_service)
    w = np.ones((U, S, 1))
    out = np.zeros((U, S, R))
    for r in range(R):
        out[:, :, r] = mixture_quantile(0.95, w, rtt[:, None, r:r + 1],
                                        C[r], theta[r], 1.0 / cpu_ms_service[None, :, None], ov[r])
    return out
