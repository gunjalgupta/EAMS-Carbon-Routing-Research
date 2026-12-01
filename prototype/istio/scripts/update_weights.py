#!/usr/bin/env python3
"""Update demo Istio VirtualService weights; later wire to EAMS LP output.
Usage: python3 scripts/update_weights.py 50 35 15
"""
import json
import subprocess
import sys

if len(sys.argv) != 4:
    sys.exit("Usage: python3 scripts/update_weights.py REGION_A REGION_B REGION_C")
try:
    weights = [int(x) for x in sys.argv[1:]]
except ValueError:
    sys.exit("Weights must be integers")
if any(x < 0 or x > 100 for x in weights) or sum(weights) != 100:
    sys.exit("Weights must be in [0,100] and sum to exactly 100")

host = "api-service.eams-demo.svc.cluster.local"
routes = [
    {"destination": {"host": host, "subset": subset}, "weight": weight}
    for subset, weight in zip(["region-a", "region-b", "region-c"], weights)
]
patch = {"spec": {"http": [{"route": routes}]}}
subprocess.run(
    ["kubectl", "--context", "kind-eams-local", "-n", "eams-demo", "patch", "virtualservice", "eams-routing",
     "--type=merge", "-p", json.dumps(patch)],
    check=True,
)
print(f"Applied traffic weights: {dict(zip(['region-a','region-b','region-c'], weights))}")
