#!/usr/bin/env python3
"""Health-aware EAMS -> Istio demo controller.

Poll Kubernetes backend readiness, mask modeled regions belonging
to unavailable demo subsets, recompute EAMS, and optionally apply.

--apply is required for writes. No backend is scaled by this script.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from eams_to_istio import (
    EAMS, SUBSETS, calculate, integer_weights,
    read_live_weights,
)

from eams.scenario import load_scenario
from eams.cli import _eams_kwargs
from eams.policies import (
    Policy, PolicyConfig, build_static, feasible,
)

BASE = [
    "kubectl", "--context", "kind-eams-local",
    "-n", "eams-demo",
]

DEPLOYMENTS = {
    "region-a": "api-region-a",
    "region-b": "api-region-b",
    "region-c": "api-region-c",
}


def health_snapshot():
    result = subprocess.run(
        BASE + ["get", "deployments", "-o", "json"],
        capture_output=True, text=True, check=True,
    )
    items = {
        x["metadata"]["name"]: x
        for x in json.loads(result.stdout)["items"]
    }

    health = {}
    for subset, name in DEPLOYMENTS.items():
        if name not in items:
            health[subset] = False
            continue

        obj = items[name]
        desired = obj["spec"].get("replicas", 1)
        ready = obj["status"].get("readyReplicas", 0)
        available = obj["status"].get(
            "availableReplicas", 0
        )

        health[subset] = (
            desired >= 1 and ready >= 1
            and available >= 1
        )

    return health


def optimized_weights(epoch, penalty, health):
    if not any(health.values()):
        raise RuntimeError("No healthy demo destinations")

    # Reproduce the original scenario and controller history.
    # At the selected epoch, apply the health mask before deciding.
    cfg = EAMS / "configs" / "real_carboncast_constrained.yaml"
    sc = load_scenario(
        str(cfg), {"days": max(7, epoch // 24 + 1)}
    )
    st = build_static(sc)

    settings = _eams_kwargs(sc)
    settings["switch_penalty"] = penalty
    controller = Policy(
        PolicyConfig(
            name="EAMS health-aware",
            kind="eams", **settings
        ),
        sc, st,
    )

    previous = None
    plan = None
    lam = None

    down = [
        i for i, subset in enumerate(SUBSETS)
        if not health[subset]
    ]

    for t in range(epoch + 1):
        if t == epoch and down:
            for r in range(len(sc.regions)):
                if r % 3 in down:
                    st.eligible[:, :, r] = False
                    st.cap_work[r] = 0.0

            st.no_eligible[:] = ~st.eligible.any(axis=2)

        lam = sc.demand_rps[t]
        plan, _ = controller.decide(t, lam, previous)

        if not feasible(plan, lam, sc, st, None):
            raise RuntimeError(
                f"EAMS produced infeasible plan at epoch {t}"
            )

        previous = plan.copy()

    volume = np.einsum("usr,us->r", plan, lam)
    buckets = np.zeros(3)

    for r, amount in enumerate(volume):
        buckets[r % 3] += amount

    if buckets.sum() <= 0:
        raise RuntimeError("Zero modeled demand")

    weights = integer_weights(buckets)

    for i, subset in enumerate(SUBSETS):
        if not health[subset] and weights[i] != 0:
            raise RuntimeError(
                f"Unsafe nonzero allocation to {subset}"
            )

    return dict(zip(SUBSETS, weights))


def apply_weights(weights):
    updater = (
        Path(__file__).resolve().parent
        / "update_weights.py"
    )

    start = time.perf_counter()
    subprocess.run(
        [
            sys.executable, str(updater),
            *(str(weights[s]) for s in SUBSETS),
        ],
        check=True,
    )
    patch_ms = 1000 * (
        time.perf_counter() - start
    )

    actual = read_live_weights()
    if actual != weights:
        raise RuntimeError(
            f"Verification mismatch: {actual} != {weights}"
        )
    return patch_ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", type=int, default=24)
    parser.add_argument("--penalty", type=float, default=0.2)
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--assume-down", choices=SUBSETS,
        help="Dry-run a failure without changing Kubernetes"
    )
    args = parser.parse_args()

    if args.epoch < 0 or args.interval <= 0:
        parser.error("Invalid epoch or interval")
    if not np.isfinite(args.penalty) or args.penalty < 0:
        parser.error("Invalid penalty")
    if args.watch and args.assume_down:
        parser.error("--watch and --assume-down cannot combine")
    if args.apply and args.assume_down:
        parser.error("--assume-down is dry-run only")

    previous_health = None
    previous_weights = None

    try:
        while True:
            health = health_snapshot()

            if args.assume_down:
                health[args.assume_down] = False

            signature = tuple(health[s] for s in SUBSETS)

            if signature != previous_health:
                print("\nBackend health:", health, flush=True)
                try:
                    if all(health.values()):
                        # Preserve exact behavior of the
                        # original validated adapter.
                        result = calculate(
                            args.epoch, args.penalty
                        )
                        weights = result["weights"]
                    else:
                        weights = optimized_weights(
                            args.epoch, args.penalty, health
                        )

                    print(
                        "EAMS proposed weights:",
                        weights, flush=True
                    )

                    previous_weights = weights.copy()

                    if args.apply:
                        current = read_live_weights()
                        if current != weights:
                            duration = apply_weights(weights)
                            print(
                                "Applied + verified in "
                                f"{duration:.1f} ms",
                                flush=True,
                            )
                        else:
                            print(
                                "Weights already match",
                                flush=True,
                            )
                    else:
                        print(
                            "DRY RUN — no changes applied",
                            flush=True,
                        )

                except Exception as exc:
                    print(
                        "OPTIMIZATION/APPLY ERROR:",
                        repr(exc),
                        file=sys.stderr,
                        flush=True,
                    )
                    print(
                        "No emergency fallback was applied. "
                        "Inspect routing before sending traffic.",
                        file=sys.stderr,
                        flush=True,
                    )

                previous_health = signature

            if not args.watch:
                break

            time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\nController stopped.")
        print(
            "Last proposed weights:", previous_weights
        )


if __name__ == "__main__":
    main()
