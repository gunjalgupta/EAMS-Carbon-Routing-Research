"""Scenario construction: regions, user regions, services, network, workload, carbon.

A Scenario holds everything the simulator needs as numpy arrays:

    rtt_ms[u, r]        round-trip time from user region u to cloud region r (ms)
    demand_rps[t, u, s] request rate per epoch (req/s)
    carbon_true[t, r]   carbon intensity in effect during epoch t (gCO2eq/kWh)
    carbon_obs[t, r]    what the controller is allowed to see at the start of
                        epoch t (lagged by `observation_lag_hours`, optional noise)

Indices: t = epoch, u = user region, s = service, r = cloud region.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import carbon as carbon_mod
from . import workload as workload_mod


@dataclass
class Region:
    id: str
    name: str
    zone: str          # Electricity Maps zone key
    lat: float
    lon: float
    cores: int         # cores available to the replicated application
    pue: float
    price: float       # relative price per CPU-second (1.0 = cheapest)
    demo_mean: float = 300.0   # only used by the synthetic DEMO carbon generator
    demo_amp: float = 0.15


@dataclass
class UserRegion:
    id: str
    lat: float
    lon: float
    utc_offset_h: float
    peak_rps: float


@dataclass
class Service:
    id: str
    cpu_ms: float        # mean CPU time per request (ms) = mean service time
    slo_p95_ms: float    # end-to-end p95 latency SLO (ms)
    share: float         # share of each user region's requests


@dataclass
class Scenario:
    name: str
    epoch_minutes: int
    index: pd.DatetimeIndex
    regions: list[Region]
    users: list[UserRegion]
    services: list[Service]
    rtt_ms: np.ndarray
    demand_rps: np.ndarray
    carbon_true: np.ndarray
    carbon_obs: np.ndarray
    energy_kwh_per_req: np.ndarray      # [s]
    rho_max: float
    carbon_source: str
    meta: dict = field(default_factory=dict)

    # convenience -----------------------------------------------------------
    @property
    def T(self) -> int:
        return len(self.index)

    @property
    def U(self) -> int:
        return len(self.users)

    @property
    def S(self) -> int:
        return len(self.services)

    @property
    def R(self) -> int:
        return len(self.regions)

    @property
    def epoch_seconds(self) -> float:
        return self.epoch_minutes * 60.0

    @property
    def cpu_ms(self) -> np.ndarray:
        return np.array([s.cpu_ms for s in self.services])

    @property
    def slo_ms(self) -> np.ndarray:
        return np.array([s.slo_p95_ms for s in self.services])

    @property
    def cores(self) -> np.ndarray:
        return np.array([r.cores for r in self.regions], dtype=float)

    @property
    def pue(self) -> np.ndarray:
        return np.array([r.pue for r in self.regions])

    @property
    def price(self) -> np.ndarray:
        return np.array([r.price for r in self.regions])

    @property
    def capacity_cpu_ms_per_s(self) -> np.ndarray:
        """CPU-ms of work each region can absorb per second."""
        return self.cores * 1000.0

    def cost_per_req(self) -> np.ndarray:
        """[s, r] relative cost of one request (price x CPU-seconds)."""
        return np.outer(self.cpu_ms / 1000.0, self.price)


# ---------------------------------------------------------------------------
# network
# ---------------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2) -> float:
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def build_rtt(users, regions, net_cfg: dict, root: Path) -> np.ndarray:
    model = net_cfg.get("model", "geo")
    if model == "geo":
        # RTT = 2 * distance * route_inflation / fibre speed + fixed overhead
        speed = net_cfg.get("fibre_km_per_ms", 200.0)     # ~2/3 c
        infl = net_cfg.get("route_inflation", 1.6)
        base = net_cfg.get("base_ms", 2.0)
        rtt = np.zeros((len(users), len(regions)))
        for i, u in enumerate(users):
            for j, r in enumerate(regions):
                d = haversine_km(u.lat, u.lon, r.lat, r.lon)
                rtt[i, j] = base + 2 * d * infl / speed
        return rtt
    if model == "matrix":
        m = net_cfg["matrix_ms"]
        return np.array([[m[u.id][r.id] for r in regions] for u in users], dtype=float)
    if model == "csv":
        df = pd.read_csv(root / net_cfg["csv"], index_col=0)
        return np.array([[df.loc[u.id, r.id] for r in regions] for u in users], dtype=float)
    raise ValueError(f"unknown network model {model}")


# ---------------------------------------------------------------------------
# loader
# ---------------------------------------------------------------------------
def load_scenario(config_path: str | Path, overrides: dict | None = None) -> Scenario:
    config_path = Path(config_path)
    root = config_path.resolve().parent.parent      # repo root (configs/ lives in it)
    cfg = yaml.safe_load(config_path.read_text())
    if overrides:
        cfg = _deep_update(cfg, overrides)

    regions = [Region(**r) for r in cfg["regions"]]
    users = [UserRegion(**u) for u in cfg["users"]]
    services = [Service(**s) for s in cfg["services"]]

    epoch_min = int(cfg.get("epoch_minutes", 15))
    start = pd.Timestamp(cfg["start"])
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    days = float(cfg["days"])
    T = int(round(days * 24 * 60 / epoch_min))
    index = pd.date_range(start, periods=T, freq=f"{epoch_min}min")

    # carbon --------------------------------------------------------------
    ccfg = cfg["carbon"]
    hourly_true = carbon_mod.load_hourly(ccfg, regions, start, days, root)   # DataFrame [hours x regions]
    true = carbon_mod.to_epochs(hourly_true, index)
    lag = int(ccfg.get("observation_lag_hours", 1))
    obs_hourly = hourly_true.shift(lag).bfill()
    noise = float(ccfg.get("observation_noise_rel", 0.0))
    bias = float(ccfg.get("observation_bias_rel", 0.0))
    if noise < 0 or not np.isfinite(noise):
        raise ValueError("observation_noise_rel must be finite and nonnegative")
    if not np.isfinite(bias) or bias <= -1:
        raise ValueError("observation_bias_rel must be finite and greater than -1")
    if noise > 0:
        rng = np.random.default_rng(int(ccfg.get("seed", 0)) + 99)
        obs_hourly = obs_hourly * (1 + rng.normal(0, noise, obs_hourly.shape))
    # Bias applies even when stochastic observation noise is disabled.
    obs_hourly = obs_hourly * (1 + bias)
    obs = carbon_mod.to_epochs(obs_hourly.clip(lower=0), index)

    # workload ------------------------------------------------------------
    demand = workload_mod.build_demand(cfg["workload"], users, services, index, root)

    # network -------------------------------------------------------------
    rtt = build_rtt(users, regions, cfg.get("network", {}), root)

    # energy per request ---------------------------------------------------
    ecfg = cfg.get("energy", {})
    w_core = float(ecfg.get("dynamic_watts_per_busy_core", 8.0))
    # kWh = cpu_seconds * watts / 3.6e6
    e = np.array([s.cpu_ms / 1000.0 * w_core / 3.6e6 for s in services])

    return Scenario(
        name=cfg.get("name", config_path.stem),
        epoch_minutes=epoch_min,
        index=index,
        regions=regions,
        users=users,
        services=services,
        rtt_ms=rtt,
        demand_rps=demand,
        carbon_true=true,
        carbon_obs=obs,
        energy_kwh_per_req=e,
        rho_max=float(cfg.get("rho_max", 0.8)),
        carbon_source=ccfg.get("source", "demo"),
        meta={"config": str(config_path), "cfg": cfg},
    )


def _deep_update(base: dict, upd: dict) -> dict:
    out = dict(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out
