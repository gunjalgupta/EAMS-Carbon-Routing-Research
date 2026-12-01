"""Request demand per epoch, user region and service (req/s).

source: synthetic
    Diurnal curve in each user region's local time (morning and evening peaks),
    weekend reduction, multiplicative noise. Fully specified by the config.

source: azure_functions
    Shape taken from the public Azure Functions 2019 invocation trace
    (per-minute invocation counts, files invocations_per_function_md.anon.dNN.csv).
    All functions are summed into one per-minute series, normalised to peak 1,
    tiled over the evaluation period and scaled to each user region's peak_rps.
    The trace only supplies the *shape*; absolute rates come from the config.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def build_demand(wcfg: dict, users, services, index: pd.DatetimeIndex, root: Path) -> np.ndarray:
    src = wcfg.get("source", "synthetic")
    T, U, S = len(index), len(users), len(services)
    shares = np.array([s.share for s in services], dtype=float)
    shares = shares / shares.sum()
    rng = np.random.default_rng(int(wcfg.get("seed", 7)))
    noise = float(wcfg.get("noise_rel", 0.05))

    demand = np.zeros((T, U, S))
    if src == "synthetic":
        for i, u in enumerate(users):
            local_h = ((index.hour + index.minute / 60.0) + u.utc_offset_h) % 24
            shape = _diurnal(local_h.to_numpy())
            local_dow = (index + pd.Timedelta(hours=u.utc_offset_h)).dayofweek.to_numpy()
            shape = shape * np.where(local_dow >= 5, 1 - float(wcfg.get("weekend_drop", 0.3)), 1.0)
            shape = shape * (1 + rng.normal(0, noise, T))
            demand[:, i, :] = np.clip(shape, 0.02, None)[:, None] * u.peak_rps * shares[None, :]
        return demand

    if src == "azure_functions":
        files = sorted((root / wcfg["trace_dir"]).glob(wcfg.get("glob", "invocations_per_function_md.anon.d*.csv")))
        if not files:
            raise FileNotFoundError(f"no Azure Functions trace files in {wcfg['trace_dir']} (see data/README.md)")
        per_min = []
        for f in files:
            df = pd.read_csv(f)
            minute_cols = [c for c in df.columns if c.isdigit()]
            per_min.append(df[minute_cols].sum(axis=0).to_numpy(dtype=float))
        series = np.concatenate(per_min)
        series = series / series.max()
        step = int(index.freq.n if index.freq is not None else 15)   # minutes per epoch
        agg = series[: len(series) // step * step].reshape(-1, step).mean(axis=1)
        agg = agg / agg.max()
        for i, u in enumerate(users):
            # shift so the trace's day aligns with local time of each user region
            shift = int(round(-u.utc_offset_h * 60 / step))
            tiled = np.resize(np.roll(agg, shift), T)
            demand[:, i, :] = np.clip(tiled, 0.02, None)[:, None] * u.peak_rps * shares[None, :]
        return demand

    raise ValueError(f"unknown workload source {src}")


def _diurnal(h: np.ndarray) -> np.ndarray:
    """Two-peak day (10:00 and 20:00 local), trough ~04:00, normalised to max 1."""
    g = (0.15
         + 0.75 * np.exp(-((h - 10.5) ** 2) / (2 * 2.5 ** 2))
         + 1.00 * np.exp(-((h - 20.0) ** 2) / (2 * 2.0 ** 2)))
    return g / 1.0 / (0.15 + 0.75 * np.exp(-((20.0 - 10.5) ** 2) / 12.5) + 1.0)
