#!/usr/bin/env python3
"""Replay EAMS decisions into Istio and measure HTTP routing.

Dry-run by default. --apply changes Kubernetes temporarily.
Original routing weights are restored in a finally block.
"""

import argparse
import csv
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from eams_to_istio import (
    calculate, read_live_weights, SUBSETS
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "routing_replay"
CONTEXT = "kind-eams-local"
NAMESPACE = "eams-demo"
URL = "http://api-service.eams-demo.svc.cluster.local/"


def apply_weights(weights):
    command = [
        sys.executable,
        str(ROOT / "scripts" / "update_weights.py"),
        *(str(weights[s]) for s in SUBSETS),
    ]
    start = time.perf_counter()
    subprocess.run(command, check=True)
    duration_ms = 1000 * (time.perf_counter() - start)

    actual = read_live_weights()
    if actual != weights:
        raise RuntimeError(
            f"Verification mismatch: {actual} != {weights}"
        )
    return duration_ms


def collect_requests(n):
    # Run all requests inside the traffic-client container.
    # This avoids starting kubectl separately for every request.
    script = f"""
i=0
while [ "$i" -lt {n} ]; do
  response=$(curl -sS --max-time 5 \
    -w '|%{{http_code}}|%{{time_total}}' \
    '{URL}' 2>/dev/null)
  printf '%s' "$response" | tr -d '\\n'
  printf '\\n'
  i=$((i + 1))
done
"""

    cmd = [
        "kubectl", "--context", CONTEXT,
        "-n", NAMESPACE,
        "exec", "deploy/traffic-client",
        "-c", "curl",
        "--", "sh", "-c", script,
    ]

    result = subprocess.run(
        cmd, capture_output=True, text=True, check=True
    )

    observations = []
    for line in result.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) != 3:
            observations.append(("", 0, math.nan))
            continue

        body, code, seconds = parts
        try:
            observations.append(
                (body.strip(), int(code), float(seconds) * 1000)
            )
        except ValueError:
            observations.append(("", 0, math.nan))

    if len(observations) != n:
        raise RuntimeError(
            f"Expected {n} responses, got {len(observations)}"
        )
    return observations


def percentile(values, p):
    if not values:
        return math.nan
    return float(np.percentile(values, p))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--penalty", type=float, default=0.2)
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--settle-seconds", type=float, default=2)
    parser.add_argument(
        "--apply", action="store_true",
        help="Apply weights and send live HTTP traffic"
    )
    args = parser.parse_args()

    if args.start < 0 or args.epochs < 1 or args.requests < 1:
        parser.error("Invalid start, epochs or request count")
    if not math.isfinite(args.penalty) or args.penalty < 0:
        parser.error("Invalid switching penalty")
    if (
        not math.isfinite(args.settle_seconds)
        or args.settle_seconds < 0
    ):
        parser.error("Invalid settling time")

    print("\n=== PRECOMPUTING EAMS DECISIONS ===")
    decisions = []
    for epoch in range(args.start, args.start + args.epochs):
        result = calculate(epoch, args.penalty)
        decisions.append(result)
        print(
            f"Epoch {epoch}: "
            f"{result['weights']} "
            f"({result['solver']})"
        )

    if not args.apply:
        print("\nDRY RUN: no Kubernetes changes.")
        print("Use --apply to run the actual experiment.")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    original = read_live_weights()
    print("\nOriginal weights:", original)

    summary_rows = []
    raw_rows = []
    last = original.copy()

    try:
        for decision in decisions:
            epoch = decision["epoch"]
            target = decision["weights"]

            print(f"\n=== EPOCH {epoch} ===")

            if target != last:
                patch_ms = apply_weights(target)
                print(f"Patch+verification: {patch_ms:.1f} ms")
                last = target.copy()
            else:
                patch_ms = 0.0
                print("Weights unchanged; patch skipped.")

            # A fixed settling interval is NOT a measurement
            # of Envoy's configuration propagation delay.
            time.sleep(args.settle_seconds)

            observations = collect_requests(args.requests)

            counts = Counter()
            latencies = []
            errors = 0

            for body, code, ms in observations:
                valid = code == 200 and body in SUBSETS

                if valid:
                    counts[body] += 1
                    if math.isfinite(ms):
                        latencies.append(ms)
                else:
                    errors += 1

                raw_rows.append({
                    "epoch": epoch,
                    "response_region": body,
                    "http_code": code,
                    "latency_ms": ms,
                })

            row = {
                "epoch": epoch,
                "time": decision["time"],
                "penalty": args.penalty,
                "patch_verify_ms": round(patch_ms, 3),
                "requests": args.requests,
                "errors": errors,
                "p50_ms": round(percentile(latencies, 50), 3),
                "p95_ms": round(percentile(latencies, 95), 3),
            }

            for subset in SUBSETS:
                row[f"{subset}_expected_pct"] = target[subset]
                row[f"{subset}_observed_pct"] = round(
                    100 * counts[subset] / args.requests, 2
                )

            summary_rows.append(row)

            print("Expected:", target)
            print("Observed:", dict(counts))
            print(
                f"Errors={errors}, "
                f"p50={row['p50_ms']:.2f} ms, "
                f"p95={row['p95_ms']:.2f} ms"
            )

            # Statistical advisory only, not a hard failure.
            for subset in SUBSETS:
                p = target[subset] / 100
                observed = counts[subset]
                expected = args.requests * p

                sigma = math.sqrt(
                    args.requests * p * (1 - p)
                )
                tolerance = 3 * sigma + 2

                if abs(observed - expected) > tolerance:
                    print(
                        f"WARNING: {subset} observed count "
                        f"{observed} differs substantially "
                        f"from expected {expected:.1f}"
                    )

    finally:
        print("\nRestoring original routing weights...")
        try:
            current = read_live_weights()
            if current != original:
                apply_weights(original)
            print("Original weights restored:", original)
        except Exception as exc:
            print(
                "RESTORATION FAILED — verify VirtualService manually:",
                exc,
                file=sys.stderr,
            )

        if summary_rows:
            for filename, rows in [
                ("summary.csv", summary_rows),
                ("requests.csv", raw_rows),
            ]:
                with (OUT / filename).open("w", newline="") as f:
                    writer = csv.DictWriter(
                        f, fieldnames=list(rows[0])
                    )
                    writer.writeheader()
                    writer.writerows(rows)

            print(f"Results saved in {OUT}")


if __name__ == "__main__":
    main()
