"""Figures for the paper. Static matplotlib (PDF + PNG), one axis per chart,
fixed categorical colour order (colour follows the policy, never its rank),
thin marks, recessive grid, legend whenever >= 2 series."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
POLICY_ORDER = ["Latency-only", "Carbon-only", "EAMS-greedy", "EAMS", "Oracle"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def colour(name: str) -> str:
    if name in POLICY_ORDER:
        return PALETTE[POLICY_ORDER.index(name)]
    return PALETTE[hash(name) % len(PALETTE)]


def _style(ax, xlabel, ylabel, title=None):
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    if title:
        ax.set_title(title, color=INK, loc="left", fontsize=10)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def _save(fig, out: Path, stem: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def cumulative_carbon(traces: dict[str, pd.DataFrame], out: Path):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for name, df in traces.items():
        ax.plot(df.index, df["carbon_g"].cumsum() / 1000, lw=1.6, color=colour(name), label=name)
    _style(ax, "Time (UTC)", "Cumulative carbon (kg CO$_2$e)")
    ax.legend(frameon=False, fontsize=8)
    fig.autofmt_xdate()
    _save(fig, out, "fig_cumulative_carbon")


def latency_cdf(cdfs: dict[str, np.ndarray], grid: np.ndarray, slos: list[float], out: Path):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for name, cdf in cdfs.items():
        ax.plot(grid, cdf, lw=1.6, color=colour(name), label=name)
    for s in sorted(set(slos)):
        ax.axvline(s, color=MUTED, lw=0.8, ls="--")
        ax.text(s, 0.02, f" SLO {s:.0f} ms", color=MUTED, fontsize=7, rotation=90, va="bottom")
    ax.set_ylim(0, 1.01)
    _style(ax, "End-to-end latency (ms)", "CDF of requests")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _save(fig, out, "fig_latency_cdf")


def p95_timeseries(traces: dict[str, pd.DataFrame], out: Path, days: int = 7):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for name, df in traces.items():
        d = df.iloc[: int(days * 24 * 60 / ((df.index[1] - df.index[0]).seconds / 60))]
        ax.plot(d.index, d["p95_ms"], lw=1.0, color=colour(name), label=name)
    _style(ax, "Time (UTC)", "p95 latency per epoch (ms)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.autofmt_xdate()
    _save(fig, out, "fig_p95_per_epoch")


def region_shares(df: pd.DataFrame, regions: list[str], out: Path, name: str, days: int = 7):
    d = df.iloc[: int(days * 24 * 60 / ((df.index[1] - df.index[0]).seconds / 60))]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ys = [d[f"share_{r}"].to_numpy() for r in regions]
    ax.stackplot(d.index, ys, labels=regions, colors=PALETTE[: len(regions)], edgecolor="white", linewidth=0.3)
    ax.set_ylim(0, 1)
    _style(ax, "Time (UTC)", f"Share of traffic ({name})")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.autofmt_xdate()
    _save(fig, out, f"fig_region_share_{name.replace(' ', '_')}")


def pareto(points: pd.DataFrame, baselines: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    p = points.sort_values("p95_mean_ms")
    ax.plot(p["p95_mean_ms"], p["carbon_reduction_pct"], "-o", ms=4, lw=1.4, color=colour("EAMS"),
            label="EAMS (latency-weight sweep)")
    for name, row in baselines.iterrows():
        ax.plot(row["p95_mean_ms"], row["carbon_reduction_pct"], "s", ms=7, color=colour(name), label=name)
    _style(ax, "Mean per-epoch p95 latency (ms)", "Carbon reduction vs Latency-only (%)")
    ax.legend(frameon=False, fontsize=7)
    _save(fig, out, "fig_pareto")


def ablation(tab: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    t = tab.sort_values("carbon_reduction_pct")
    ax.barh(t.index, t["carbon_reduction_pct"], color=colour("EAMS"), height=0.6)
    for i, (v, ch) in enumerate(zip(t["carbon_reduction_pct"], t["churn_pct"])):
        ax.text(v, i, f"  {v:.1f}%  (churn {ch:.2f}%/epoch)", va="center", fontsize=7, color=INK)
    ax.set_xlim(0, max(t["carbon_reduction_pct"].max() * 1.45, 1))
    _style(ax, "Carbon reduction vs Latency-only (%)", "")
    _save(fig, out, "fig_ablation")


def scalability(df: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for i, (R, g) in enumerate(df.groupby("regions")):
        ax.plot(g["services"], g["solve_ms"], "-o", ms=4, lw=1.4, color=PALETTE[i], label=f"{R} regions")
    ax.set_xscale("log")
    ax.set_yscale("log")
    _style(ax, "Number of services |S|", "LP solve time (ms)")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, out, "fig_scalability")
