#!/usr/bin/env python3
"""Controlled Istio backend outage and recovery experiment.

Changes only demo resources in kind-eams-local/eams-demo.
Restores original replica counts and routing weights in finally.
"""

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from eams_to_istio import SUBSETS, read_live_weights

CONTEXT = "kind-eams-local"
NS = "eams-demo"
HOST = "http://api-service.eams-demo.svc.cluster.local/"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "live_outage"

BASE = ["kubectl", "--context", CONTEXT, "-n", NS]
DEPLOYMENTS = [
    "api-region-a", "api-region-b", "api-region-c"
]


def run(args, timeout=120):
    return subprocess.run(
        args, check=True, text=True,
        capture_output=True, timeout=timeout
    ).stdout.strip()


def replicas(name):
    data = json.loads(
        run(BASE + ["get", "deployment", name, "-o", "json"])
    )
    return int(data["spec"].get("replicas", 1))


def scale(name, count):
    run(BASE + [
        "scale", f"deployment/{name}",
        f"--replicas={count}"
    ])
    print(f"Scaled {name} to {count} replicas")


def wait_ready(name, expected, timeout=120):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        data = json.loads(
            run(BASE + [
                "get", "deployment", name, "-o", "json"
            ])
        )
        current = data["status"].get("readyReplicas", 0)
        total = data["status"].get("replicas", 0)

        if current == expected and total == expected:
            return

        time.sleep(1)

    raise TimeoutError(
        f"{name} did not reach {expected} ready replicas"
    )


def set_weights(weights):
    command = [
        sys.executable,
        str(ROOT / "scripts" / "update_weights.py"),
        *(str(weights[s]) for s in SUBSETS)
    ]

    start = time.perf_counter()
    subprocess.run(command, check=True)
    elapsed = (time.perf_counter() - start) * 1000

    actual = read_live_weights()
    if actual != weights:
        raise RuntimeError(
            f"Weight verification failed: {actual}"
        )
    return elapsed


def sample_requests(count):
    # All requests originate inside the existing traffic-client pod.
    script = f"""
i=0
while [ "$i" -lt {count} ]; do
  curl -sS --max-time 3 \
    -w '|%{{http_code}}|%{{time_total}}' \
    '{HOST}' 2>/dev/null
  printf '\\n'
  i=$((i + 1))
done
"""

    output = run(
        BASE + [
            "exec", "deploy/traffic-client",
            "-c", "curl", "--",
            "sh", "-c", script
        ],
        timeout=max(120, count * 4)
    )

    observations = []

    for line in output.replace("\n|", "|").splitlines():
        parts = line.strip().rsplit("|", 2)
        try:
            body, code, seconds = parts
            observations.append({
                "backend": body.strip(),
                "http_code": int(code),
                "latency_ms": float(seconds) * 1000
            })
        except (ValueError, TypeError):
            observations.append({
                "backend": "",
                "http_code": 0,
                "latency_ms": math.nan
            })

    if len(observations) != count:
        raise RuntimeError(
            f"Expected {count} responses; got {len(observations)}"
        )

    return observations


def measure(phase, count, weights, all_rows):
    observations = sample_requests(count)

    successes = [
        x for x in observations
        if x["http_code"] == 200
        and x["backend"] in SUBSETS
    ]
    counts = Counter(x["backend"] for x in successes)
    errors = count - len(successes)

    latency = [
        x["latency_ms"] for x in successes
        if math.isfinite(x["latency_ms"])
    ]

    for index, item in enumerate(observations):
        all_rows.append({
            "phase": phase,
            "request_index": index + 1,
            **item
        })

    result = {
        "phase": phase,
        "requests": count,
        "successes": len(successes),
        "errors": errors,
        "error_pct": round(100 * errors / count, 2),
        "p50_ms": round(
            float(np.percentile(latency, 50)), 3
        ) if latency else math.nan,
        "p95_ms": round(
            float(np.percentile(latency, 95)), 3
        ) if latency else math.nan,
    }

    for subset in SUBSETS:
        result[f"{subset}_target_pct"] = weights[subset]
        result[f"{subset}_count"] = counts[subset]

    print(
        f"{phase}: "
        f"success={len(successes)}/{count}, "
        f"errors={errors}, "
        f"counts={dict(counts)}, "
        f"p95={result['p95_ms']} ms"
    )

    return result


def save_csv(filename, records):
    if not records:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / filename).open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(records[0])
        )
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--requests", type=int, default=100
    )
    parser.add_argument(
        "--settle", type=float, default=3
    )
    parser.add_argument(
        "--apply", action="store_true"
    )
    args = parser.parse_args()

    if args.requests < 1 or args.settle < 0:
        parser.error("Invalid arguments")

    original = read_live_weights()
    original_replicas = {
        name: replicas(name) for name in DEPLOYMENTS
    }

    print("Original weights:", original)
    print("Original replicas:", original_replicas)

    if not args.apply:
        print("\nDRY RUN: no Kubernetes changes.")
        print(
            "Planned phases: baseline -> unexpected outage "
            "-> traffic evacuation -> restoration"
        )
        return

    if any(n < 1 for n in original_replicas.values()):
        raise RuntimeError(
            "All three backends must be available before testing"
        )

    # Use a known 30/70 allocation for comparability.
    baseline = {
        "region-a": 30,
        "region-b": 70,
        "region-c": 0
    }
    evacuated = {
        "region-a": 0,
        "region-b": 100,
        "region-c": 0
    }

    summary = []
    raw = []
    failure_started = False

    try:
        print("\n=== 1. Healthy baseline ===")
        set_weights(baseline)
        time.sleep(args.settle)
        summary.append(
            measure(
                "healthy_baseline", args.requests,
                baseline, raw
            )
        )

        print("\n=== 2. Unexpected region-a outage ===")
        failure_started = True
        scale("api-region-a", 0)
        wait_ready("api-region-a", 0)
        time.sleep(args.settle)

        # We deliberately leave 30% weight on the failed subset.
        summary.append(
            measure(
                "unexpected_outage", args.requests,
                baseline, raw
            )
        )

        print("\n=== 3. Controller-informed evacuation ===")
        patch_ms = set_weights(evacuated)
        print(f"Patch + verification: {patch_ms:.1f} ms")
        time.sleep(args.settle)

        summary.append(
            measure(
                "evacuated", args.requests,
                evacuated, raw
            )
        )

        print("\n=== 4. Backend restoration ===")
        scale(
            "api-region-a",
            original_replicas["api-region-a"]
        )
        wait_ready(
            "api-region-a",
            original_replicas["api-region-a"]
        )

        patch_ms = set_weights(baseline)
        print(f"Patch + verification: {patch_ms:.1f} ms")
        time.sleep(args.settle)

        summary.append(
            measure(
                "restored", args.requests,
                baseline, raw
            )
        )

    finally:
        print("\n=== Restoring original cluster state ===")
        try:
            if failure_started:
                for name, n in original_replicas.items():
                    scale(name, n)
                for name, n in original_replicas.items():
                    wait_ready(name, n)

            set_weights(original)

            print("Weights restored:", read_live_weights())
            print(
                "Replicas restored:",
                {name: replicas(name) for name in DEPLOYMENTS}
            )
        except Exception as exc:
            print(
                "RESTORATION ERROR:", exc,
                file=sys.stderr
            )
            print(
                "Inspect the demo deployments and VirtualService "
                "before continuing.",
                file=sys.stderr
            )

        save_csv("summary.csv", summary)
        save_csv("requests.csv", raw)
        print(f"Results directory: {OUT}")


if __name__ == "__main__":
    main()
