"""Carbon-intensity data: Electricity Maps CSV loader, a clearly-labelled DEMO
generator (for smoke tests only), a constructed-trace generator, and the smoothing / estimation used by EAMS.

Real data
---------
Download the free hourly CSV datasets from the Electricity Maps data portal
(https://portal.electricitymaps.com/datasets, free account required) for every
zone listed in your config, put them in data/raw/, then run

    python scripts/prepare_electricitymaps.py --config configs/real.yaml

which writes data/processed/carbon_hourly.csv (UTC hourly index, one column per
cloud-region id). That processed file is what `source: electricitymaps_csv`
reads.

The Electricity Maps datasets are licensed under ODbL; cite them as the portal
asks and keep the attribution in any redistributed derivative.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_hourly(ccfg: dict, regions, start: pd.Timestamp, days: float, root: Path) -> pd.DataFrame:
    hours = pd.date_range(start.floor("h"), periods=int(np.ceil(days * 24)) + 1, freq="h")
    src = ccfg.get("source", "demo")
    if src == "demo":
        return demo_hourly(regions, hours, seed=int(ccfg.get("seed", 1)))
    if src in ("processed_csv", "electricitymaps_csv"):
        path = root / ccfg.get("csv", "data/processed/carbon_hourly.csv")
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Download the Electricity Maps CSVs into data/raw/ and run "
                "scripts/prepare_electricitymaps.py first (see data/README.md).")
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        missing = [r.id for r in regions if r.id not in df.columns]
        if missing:
            raise KeyError(f"processed carbon file lacks columns for regions {missing}")
        df = df[[r.id for r in regions]].reindex(hours)
        gaps = df.isna().sum().sum()
        if gaps:
            df = df.interpolate(limit=6).ffill().bfill()
        if df.isna().any().any():
            raise ValueError("carbon trace does not cover the configured period")
        return df
    if src == "shifted_trace":
        return shifted_trace_hourly(ccfg, regions, hours, root)
    raise ValueError(f"unknown carbon source {src}")


def to_epochs(hourly: pd.DataFrame, index: pd.DatetimeIndex) -> np.ndarray:
    """Step-hold hourly values over the (finer) epoch index."""
    return hourly.reindex(index, method="ffill").to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# synthetic traces (NOT data - for smoke tests and the three-region scenario only)
# ---------------------------------------------------------------------------
def demo_hourly(regions, hours: pd.DatetimeIndex, seed: int = 1) -> pd.DataFrame:
    """Synthetic diurnal + AR(1) traces around each region's `demo_mean`.

    These numbers are ILLUSTRATIVE. They exist so the pipeline runs end-to-end
    without downloads. Never report results from them in a paper.
    """
    rng = np.random.default_rng(seed)
    h = np.arange(len(hours))
    out = {}
    for r in regions:
        local = (hours.hour.to_numpy() + r.lon / 15.0) % 24
        diurnal = -np.cos((local - 3) / 24 * 2 * np.pi)       # peak in the evening
        ar = np.zeros(len(h))
        for i in range(1, len(h)):
            ar[i] = 0.9 * ar[i - 1] + rng.normal(0, 0.05)
        out[r.id] = np.clip(r.demo_mean * (1 + r.demo_amp * diurnal + ar), 5, None)
    return pd.DataFrame(out, index=hours)


def shifted_trace_hourly(ccfg, regions, hours, root) -> pd.DataFrame:
    """Constructed traces: ONE base trace, per-region time shift,
    scaling to a target mean, and multiplicative Gaussian noise.

    If `base_csv` (a processed single-zone hourly file) is given it is used as
    the base trace; otherwise the DEMO generator provides it.
    """
    rng = np.random.default_rng(int(ccfg.get("seed", 1)))
    base_csv = ccfg.get("base_csv")
    if base_csv:
        s = pd.read_csv(root / base_csv, index_col=0, parse_dates=True).iloc[:, 0]
        if s.index.tz is None:
            s.index = s.index.tz_localize("UTC")
        base = s.reindex(hours).interpolate().ffill().bfill().to_numpy()
    else:
        base = demo_hourly(regions[:1], hours, seed=int(ccfg.get("seed", 1))).iloc[:, 0].to_numpy()
    shifts = ccfg.get("shift_hours", {})
    noise = float(ccfg.get("noise_rel", 0.05))
    out = {}
    for r in regions:
        b = np.roll(base, int(shifts.get(r.id, 0)))
        b = b / b.mean() * r.demo_mean
        out[r.id] = np.clip(b * (1 + rng.normal(0, noise, len(b))), 5, None)
    return pd.DataFrame(out, index=hours)


# ---------------------------------------------------------------------------
# estimation used by the controller
# ---------------------------------------------------------------------------
class CarbonEstimator:
    """What EAMS believes the carbon intensity is at the start of each epoch.

    mode = "last"  : latest observation (no smoothing)
    mode = "ema"   : c_hat_t = lam * c_obs_t + (1 - lam) * c_hat_{t-1}
                     lam is derived from a half-life in hours.
    """

    def __init__(self, mode: str = "ema", half_life_h: float = 3.0, epoch_minutes: int = 15):
        self.mode = mode
        steps = max(half_life_h * 60.0 / epoch_minutes, 1e-9)
        self.lam = 1.0 - 0.5 ** (1.0 / steps)
        self.state = None

    def update(self, c_obs: np.ndarray) -> np.ndarray:
        if self.mode == "last" or self.state is None:
            self.state = c_obs.astype(float).copy()
        else:
            self.state = self.lam * c_obs + (1 - self.lam) * self.state
        return self.state
