#!/usr/bin/env python3
"""EAMS optimizer -> 3-subset Istio control-plane demo.

Default: dry-run. Add --apply to update and verify VirtualService.
The 10-to-3 grouping is an illustrative control-plane mapping,
NOT a physical regional deployment or carbon measurement.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EAMS = ROOT

if not (EAMS / "eams" / "scenario.py").exists():
    sys.exit(f"EAMS repository not found at {EAMS}")

sys.path.insert(0, str(EAMS))

from eams.scenario import load_scenario
from eams.cli import _eams_kwargs
from eams.policies import Policy, PolicyConfig, build_static, feasible

SUBSETS = ["region-a", "region-b", "region-c"]
CONTEXT = "kind-eams-local"
NAMESPACE = "eams-demo"
VS_NAME = "eams-routing"


def integer_weights(shares):
    """Largest-remainder rounding: nonnegative integers summing to 100."""
    values = np.asarray(shares, dtype=float)

    if (
        values.shape != (3,)
        or not np.isfinite(values).all()
        or np.any(values < -1e-9)
        or values.sum() <= 0
    ):
        raise ValueError(f"Invalid destination shares: {values}")

    values = np.maximum(values, 0)
    exact = 100 * values / values.sum()
    result = np.floor(exact).astype(int)

    remainder = 100 - int(result.sum())
    order = np.argsort(-(exact - result), kind="stable")
    for i in order[:remainder]:
        result[i] += 1

    assert result.sum() == 100
    return result.tolist()


def calculate(epoch, penalty):
    config = EAMS / "configs" / "real_carboncast_constrained.yaml"
    days = max(7, (epoch // 24) + 1)

    sc = load_scenario(str(config), {"days": days})
    st = build_static(sc)

    if epoch >= sc.T:
        raise ValueError(f"Epoch {epoch} exceeds scenario length {sc.T}")

    settings = _eams_kwargs(sc)
    settings["switch_penalty"] = penalty

    pc = PolicyConfig(
        name="EAMS Istio demo",
        kind="eams",
        **settings,
    )
    controller = Policy(pc, sc, st)
    previous = None

    # Replay every preceding epoch so switching costs, smoothing
    # and hysteresis have their intended history.
    for t in range(epoch + 1):
        lam = sc.demand_rps[t]
        plan, info = controller.decide(t, lam, previous)

        if not feasible(plan, lam, sc, st, None):
            raise RuntimeError(f"Unsafe EAMS plan at epoch {t}")

        previous = plan.copy()

    # Demand-weighted aggregation over user groups and services:
    # per-region request volume = sum_{u,s} demand[u,s]*plan[u,s,r]
    volume = np.einsum("usr,us->r", plan, lam)

    # Fixed, explicit, illustrative grouping of ten regions.
    # Every original region is included exactly once.
    buckets = np.zeros(3, dtype=float)
    mapping = {}

    for r, region in enumerate(sc.regions):
        bucket = r % 3
        buckets[bucket] += float(volume[r])
        mapping[str(region.id)] = SUBSETS[bucket]

    if volume.sum() <= 0:
        raise RuntimeError("No traffic in selected epoch")

    shares = buckets / volume.sum()
    weights = integer_weights(shares)

    return {
        "epoch": epoch,
        "time": str(sc.index[epoch]),
        "penalty": penalty,
        "mapping": mapping,
        "fractions": dict(zip(SUBSETS, shares.tolist())),
        "weights": dict(zip(SUBSETS, weights)),
        "solver": str(info.get("solver", "unknown")),
    }


def read_live_weights():
    command = [
        "kubectl", "--context", CONTEXT,
        "-n", NAMESPACE, "get",
        "virtualservice", VS_NAME,
        "-o", "json",
    ]
    response = subprocess.run(
        command, capture_output=True, text=True, check=True
    )
    obj = json.loads(response.stdout)
    routes = obj["spec"]["http"][0]["route"]

    result = {}
    for route in routes:
        subset = route["destination"]["subset"]
        if subset not in SUBSETS or subset in result:
            raise RuntimeError(f"Unexpected or duplicate subset: {subset}")
        result[subset] = int(route["weight"])

    if set(result) != set(SUBSETS):
        raise RuntimeError(f"Unexpected VirtualService routes: {result}")

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", type=int, default=24)
    parser.add_argument("--penalty", type=float, default=0.2)
    parser.add_argument(
        "--apply", action="store_true",
        help="Apply and verify routing weights in Istio"
    )
    args = parser.parse_args()

    if args.epoch < 0 or not np.isfinite(args.penalty):
        parser.error("Invalid epoch or penalty")
    if args.penalty < 0:
        parser.error("Switching penalty cannot be negative")

    result = calculate(args.epoch, args.penalty)
    weights = result["weights"]

    print("\n=== EAMS optimizer result ===")
    print("Time:", result["time"])
    print("Penalty:", result["penalty"])
    print("Solver:", result["solver"])
    print("\nRegion-to-demo-subset mapping:")
    for region, subset in result["mapping"].items():
        print(f"  {region:20s} -> {subset}")

    print("\nDemand-weighted destination fractions:")
    for subset, fraction in result["fractions"].items():
        print(f"  {subset}: {100*fraction:.3f}%")

    print("\nIstio integer weights:", weights)

    if not args.apply:
        print("\nDRY RUN — Kubernetes was not modified.")
        return

    updater = Path(__file__).with_name("update_weights.py")
    command = [
        sys.executable, str(updater),
        *(str(weights[s]) for s in SUBSETS)
    ]

    print("\nApplying to Istio...")
    subprocess.run(command, check=True)

    actual = read_live_weights()
    if actual != weights:
        raise RuntimeError(
            f"Verification failed! Expected={weights}, actual={actual}"
        )

    print("VERIFIED: VirtualService weights match optimizer output.")


if __name__ == "__main__":
    main()
