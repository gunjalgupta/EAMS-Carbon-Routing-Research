#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v brew >/dev/null 2>&1; then echo 'Homebrew missing: https://brew.sh'; exit 1; fi
if ! command -v docker >/dev/null 2>&1; then echo 'Docker CLI missing. Install and start Docker Desktop first.'; exit 1; fi
if ! docker info >/dev/null 2>&1; then echo 'Docker engine not running. Start Docker Desktop first.'; exit 1; fi
brew list kind >/dev/null 2>&1 || brew install kind
brew list kubectl >/dev/null 2>&1 || brew install kubectl
if ! kind get clusters | grep -qx 'eams-local'; then
  kind create cluster --name eams-local --wait 180s
fi
kubectl config use-context kind-eams-local >/dev/null
if ! command -v istioctl >/dev/null 2>&1; then
  echo 'Installing istioctl using official Istio download script...'
  mkdir -p .tools
  (cd .tools && curl -fsSL https://istio.io/downloadIstio | sh -)
  ISTIO_BINARY="$(find "$(pwd)/.tools" -type f -name istioctl | head -n 1)"
  if [[ -z "$ISTIO_BINARY" ]]; then echo 'Could not locate downloaded istioctl'; exit 1; fi
else
  ISTIO_BINARY="$(command -v istioctl)"
fi
"$ISTIO_BINARY" install --set profile=demo -y
kubectl apply -f manifests/00-namespace.yaml
kubectl apply -f manifests/10-workloads.yaml
kubectl -n eams-demo rollout status deployment/api-region-a --timeout=180s
kubectl -n eams-demo rollout status deployment/api-region-b --timeout=180s
kubectl -n eams-demo rollout status deployment/api-region-c --timeout=180s
kubectl -n eams-demo rollout status deployment/traffic-client --timeout=180s
kubectl apply -f manifests/20-destination-rule.yaml
kubectl apply -f manifests/30-virtual-service.yaml
printf '\nReady. Check injection: kubectl -n eams-demo get pods\n'
printf 'Test: bash scripts/test-routing.sh\n'
