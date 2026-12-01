#!/usr/bin/env bash
set -euo pipefail
kubectl --context kind-eams-local -n eams-demo exec deployment/traffic-client -c curl -- sh -c '
  i=0
  while [ "$i" -lt 100 ]; do
    curl -fsS --max-time 5 http://api-service.eams-demo.svc.cluster.local/ || true
    i=$((i+1))
  done
' | sort | uniq -c
