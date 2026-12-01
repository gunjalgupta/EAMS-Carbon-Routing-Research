#!/usr/bin/env python3
"""Turn downloaded Electricity Maps CSV datasets into the simulator's input.

    python scripts/prepare_electricitymaps.py --config configs/real.yaml

Reads every *.csv in data/raw/ (the hourly datasets you downloaded from
https://portal.electricitymaps.com/datasets), keeps the zones named in the
config's regions, and writes

    data/processed/carbon_hourly.csv   UTC hourly index, one column per region id
    data/processed/coverage.md         per-region coverage / gaps / mean / min / max
    data/raw/SHA256SUMS                checksums of the raw files you used

Column names differ slightly between dataset versions, so they are matched
loosely: a datetime column containing "datetime", a zone column containing
"zone" and "id", and a carbon-intensity column containing "carbon intensity"
plus "direct" or "lca" (config carbon.signal). If a file has no zone column,
the zone key is taken from the file name (e.g. DE_2024_hourly.csv).
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent


def find_col(cols, *needles, exclude=()):
    for c in cols:
        lc = c.lower()
        if all(n in lc for n in needles) and not any(e in lc for e in exclude):
            return c
    return None


def read_one(path: Path, signal: str, known_zones: set[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    tcol = find_col(df.columns, "datetime") or find_col(df.columns, "time")
    zcol = find_col(df.columns, "zone", "id")
    if signal == "lca":
        ccol = find_col(df.columns, "carbon", "intensity", "lca")
    else:
        ccol = find_col(df.columns, "carbon", "intensity", "direct") or \
               find_col(df.columns, "carbon", "intensity", exclude=("lca",))
    if tcol is None or ccol is None:
        raise ValueError(f"{path.name}: cannot find datetime / carbon-intensity columns in {list(df.columns)}")
    if zcol is None:
        stem = path.stem
        zone = next((z for z in sorted(known_zones, key=len, reverse=True) if stem.startswith(z)), None)
        if zone is None:
            zone = re.split(r"[_ ]", stem)[0]
        df["__zone"] = zone
        zcol = "__zone"
    out = pd.DataFrame({
        "time": pd.to_datetime(df[tcol], utc=True),
        "zone": df[zcol].astype(str),
        "ci": pd.to_numeric(df[ccol], errors="coerce"),
    })
    return out.dropna(subset=["ci"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/real.yaml")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed/carbon_hourly.csv")
    a = ap.parse_args()

    cfg = yaml.safe_load((ROOT / a.config).read_text())
    signal = cfg.get("carbon", {}).get("signal", "direct")
    regions = cfg["regions"]
    zones = {r["zone"] for r in regions}

    raw = ROOT / a.raw
    files = sorted(raw.glob("*.csv"))
    if not files:
        sys.exit(f"No CSV files in {raw}. Download them first - see data/README.md")

    frames, sums = [], []
    for f in files:
        sums.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}")
        d = read_one(f, signal, zones)
        d = d[d["zone"].isin(zones)]
        if len(d):
            frames.append(d)
            print(f"  {f.name}: {len(d)} rows, zones {sorted(d['zone'].unique())}")
        else:
            print(f"  {f.name}: no configured zones - skipped")
    (raw / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    if not frames:
        sys.exit("None of the files contain the zones named in the config.")

    long = pd.concat(frames).drop_duplicates(["time", "zone"])
    wide = long.pivot(index="time", columns="zone", values="ci").sort_index()
    wide = wide.resample("1h").mean()

    missing = zones - set(wide.columns)
    if missing:
        sys.exit(f"Missing data for zones {sorted(missing)} - download those datasets too.")

    out = pd.DataFrame({r["id"]: wide[r["zone"]] for r in regions})
    out.index.name = "datetime_utc"
    dest = ROOT / a.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest)

    rep = ["| region | zone | first | last | hours | missing | mean | min | max |", "|---|---|---|---|---|---|---|---|---|"]
    for r in regions:
        s = out[r["id"]]
        rep.append(f"| {r['id']} | {r['zone']} | {s.first_valid_index()} | {s.last_valid_index()} | {s.notna().sum()} "
                   f"| {s.isna().sum()} | {s.mean():.1f} | {s.min():.1f} | {s.max():.1f} |")
    (dest.parent / "coverage.md").write_text(
        f"Signal: carbon intensity ({signal}), gCO2e/kWh, source: Electricity Maps datasets (ODbL)\n\n" + "\n".join(rep) + "\n")
    print(f"\nwrote {dest} ({len(out)} hours) and {dest.parent / 'coverage.md'}")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
