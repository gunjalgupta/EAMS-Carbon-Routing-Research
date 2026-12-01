#!/usr/bin/env python3
"""Download carbon intensity from the Electricity Maps API for every zone in a config.

Run this on your own machine (the API key stays with you; never commit it):

    export ELECTRICITYMAPS_TOKEN=em_...            # Windows PowerShell: $env:ELECTRICITYMAPS_TOKEN="em_..."

    # 1) check what your key allows (one day, one zone)
    python scripts/fetch_electricitymaps_api.py --config configs/real.yaml --check

    # 2) full year -> data/processed/carbon_hourly.csv (the file the simulator reads)
    python scripts/fetch_electricitymaps_api.py --config configs/real.yaml --start 2024-01-01 --end 2025-01-01

    # last 24 hours only (works on every plan)
    python scripts/fetch_electricitymaps_api.py --config configs/real.yaml --last24h

Historical ranges use the v4 `carbon-intensity/past-range` endpoint. Electricity
Maps documents it as part of paid/academic plans; free personal keys usually
get only the last 24 hours. `--check` tells you which case you are in.
Requests are made in 7-day chunks.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.electricitymaps.com/v4"


def get(path: str, params: dict, token: str) -> dict:
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"auth-token": token})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:300]
        raise RuntimeError(f"HTTP {e.code} for {path} {params.get('zone')}: {body}") from None


def rows_to_series(payload: dict) -> pd.Series:
    rows = payload.get("data") or payload.get("history") or []
    s = pd.Series({pd.Timestamp(x["datetime"]): x.get("carbonIntensity") for x in rows}, dtype=float)
    if s.index.tz is None:
        s.index = s.index.tz_localize("UTC")
    return s.sort_index()


def past_range(zone: str, start: datetime, end: datetime, token: str, emission: str) -> pd.Series:
    parts, t = [], start
    while t < end:
        t2 = min(t + timedelta(days=7), end)
        p = {"zone": zone, "start": t.strftime("%Y-%m-%dT%H:%MZ"), "end": t2.strftime("%Y-%m-%dT%H:%MZ"),
             "emissionFactorType": emission}
        parts.append(rows_to_series(get("carbon-intensity/past-range", p, token)))
        t = t2
        time.sleep(0.2)
    s = pd.concat(parts)
    return s[~s.index.duplicated()].sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/real.yaml")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2025-01-01")
    ap.add_argument("--check", action="store_true", help="test one day for the first zone and exit")
    ap.add_argument("--last24h", action="store_true", help="fetch only the last 24 hours (free tier)")
    ap.add_argument("--out", default="data/processed/carbon_hourly.csv")
    a = ap.parse_args()

    token = os.environ.get("ELECTRICITYMAPS_TOKEN")
    if not token:
        sys.exit("Set ELECTRICITYMAPS_TOKEN first (see the top of this file).")
    cfg = yaml.safe_load((ROOT / a.config).read_text())
    emission = "lifecycle" if cfg.get("carbon", {}).get("signal") == "lca" else "direct"
    regions = cfg["regions"]

    if a.check:
        z = regions[0]["zone"]
        try:
            s = rows_to_series(get("carbon-intensity/history", {"zone": z}, token))
            print(f"last-24h  ({z}): OK, {len(s)} points")
        except RuntimeError as e:
            print(f"last-24h  ({z}): FAILED - {e}")
        try:
            st = datetime(2024, 1, 1, tzinfo=timezone.utc)
            s = past_range(z, st, st + timedelta(days=1), token, emission)
            print(f"past-range({z}): OK, {len(s)} points -> your key can download historical years")
        except RuntimeError as e:
            print(f"past-range({z}): FAILED - {e}\n  -> your key has no historical access; "
                  "use scripts/prepare_carboncast.py instead")
        return

    cols = {}
    for r in regions:
        try:
            if a.last24h:
                cols[r["id"]] = rows_to_series(get("carbon-intensity/history", {"zone": r["zone"]}, token))
            else:
                st = datetime.fromisoformat(a.start).replace(tzinfo=timezone.utc)
                en = datetime.fromisoformat(a.end).replace(tzinfo=timezone.utc)
                cols[r["id"]] = past_range(r["zone"], st, en, token, emission)
            print(f"  {r['id']:<14} {r['zone']:<12} {len(cols[r['id']])} hours")
        except RuntimeError as e:
            sys.exit(f"  {r['id']:<14} {r['zone']:<12} FAILED: {e}")

    df = pd.DataFrame(cols)
    df.index.name = "datetime_utc"
    out = ROOT / ("data/live/carbon_last24h.csv" if a.last24h else a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out)
    print(f"wrote {out} ({len(df)} rows, {df.isna().sum().sum()} missing values)")


if __name__ == "__main__":
    main()
