#!/usr/bin/env python3
"""Build data/processed/carbon_hourly.csv from the open CarbonCast dataset.

CarbonCast (UMass Amherst LIDS, Apache-2.0) publishes hourly carbon intensity
(gCO2e/kWh) for 13 grids, computed from public generation data (US EIA,
ENTSO-E) with per-source emission factors:
    https://github.com/UMass-LIDS/CarbonCast   (files data/<GRID>/<GRID>_{direct,lifecycle}_emissions.csv)
Period: 2020-01-01 to 2021-12-31, hourly, UTC. Production-based intensity.

    python scripts/prepare_carboncast.py --config configs/real_carboncast.yaml

The script sparse-clones only the emissions files (a few MB) into
data/raw/CarbonCast/ unless --source points at an existing clone. Each region in
the config names its grid in the `zone` field (e.g. PJM, BPAT, DE, SE).

Cite: D. Maji, P. Shenoy, R. K. Sitaraman, "CarbonCast: Multi-Day Forecasting of
Grid Carbon Intensity", ACM BuildSys 2022; and "Multi-day Forecasting of
Electric Grid Carbon Intensity using Machine Learning", ACM SIGENERGY Energy
Informatics Review 2023.
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/UMass-LIDS/CarbonCast"


def ensure_clone(dest: Path) -> Path:
    if (dest / "data").exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"cloning emissions files from {REPO} ...")
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "--no-cone",
                    "/data/*/*_direct_emissions.csv", "/data/*/*_lifecycle_emissions.csv", "/LICENSE.md"], check=True)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/real_carboncast.yaml")
    ap.add_argument("--source", default="data/raw/CarbonCast", help="CarbonCast clone (cloned if missing)")
    ap.add_argument("--out", default="data/processed/carbon_hourly.csv")
    a = ap.parse_args()

    cfg = yaml.safe_load((ROOT / a.config).read_text())
    signal = cfg.get("carbon", {}).get("signal", "direct")
    kind = "lifecycle" if signal == "lca" else "direct"
    src = ensure_clone(ROOT / a.source)

    cols, sums, rep = {}, [], []
    for r in cfg["regions"]:
        f = src / "data" / r["zone"] / f"{r['zone']}_{kind}_emissions.csv"
        if not f.exists():
            sys.exit(f"missing {f} - is '{r['zone']}' a CarbonCast grid? "
                     "(AUS_QLD BPAT CISO DE ERCO ES FPL ISNE NL NYISO PJM PL SE)")
        sums.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(src)}")
        df = pd.read_csv(f)
        t = pd.to_datetime(df["UTC time"], utc=True)
        s = pd.Series(pd.to_numeric(df["carbon_intensity"], errors="coerce").to_numpy(), index=t)
        s = s[~s.index.duplicated()].sort_index().resample("1h").mean()
        cols[r["id"]] = s
    out = pd.DataFrame(cols)
    out.index.name = "datetime_utc"
    dest = ROOT / a.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest)
    (src / "SHA256SUMS.used").write_text("\n".join(sums) + "\n")

    rep = ["| region | grid | first | last | hours | missing | mean | min | max |", "|---|---|---|---|---|---|---|---|---|"]
    for r in cfg["regions"]:
        s = out[r["id"]]
        rep.append(f"| {r['id']} | {r['zone']} | {s.first_valid_index()} | {s.last_valid_index()} | {s.notna().sum()} "
                   f"| {s.isna().sum()} | {s.mean():.1f} | {s.min():.1f} | {s.max():.1f} |")
    (dest.parent / "coverage.md").write_text(
        f"Source: CarbonCast ({REPO}), {kind} carbon intensity, gCO2e/kWh, hourly UTC\n\n" + "\n".join(rep) + "\n")
    print(f"wrote {dest} ({len(out)} hours)\n" + "\n".join(rep))


if __name__ == "__main__":
    main()
