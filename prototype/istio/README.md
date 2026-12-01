# EAMS Kubernetes + Istio Local Starter

## Scope
Local demonstration of **Istio weighted HTTP traffic routing**, using three simulated region backends. It does **not** demonstrate real geographic latency, real-region deployment, measured CO2 savings, or production SLO safety. The supplied routing weights are initial examples, not outputs from the paper's algorithm.

## Prerequisites (macOS)
- Homebrew: https://brew.sh
- Docker Desktop: https://docs.docker.com/desktop/setup/install/mac-install/ (start the Docker engine)
- At least roughly 6-8 GB free memory for the demo recommended, depending on other running applications.

## Fast setup
```bash
cd ~/Desktop/EAMS-Carbon-Routing/prototype/istio
bash scripts/setup.sh
kubectl --context kind-eams-local -n eams-demo get pods
kubectl --context kind-eams-local -n eams-demo get virtualservice,destinationrule
bash scripts/test-routing.sh
```

Pods for all three region backends and traffic-client should show **2/2 containers** (application + Istio sidecar). The count output from 100 requests will vary around 50/35/15; it is statistical, not exact.

To change the split:
```bash
python3 scripts/update_weights.py 25 25 50
bash scripts/test-routing.sh
```

## Inspect / troubleshoot
```bash
kubectl --context kind-eams-local -n eams-demo get pods
kubectl --context kind-eams-local -n eams-demo describe virtualservice eams-routing
kubectl --context kind-eams-local -n eams-demo get endpointslices
kubectl --context kind-eams-local -n eams-demo logs deployment/traffic-client -c istio-proxy --tail=30
```
If pods show `1/1` rather than `2/2`, ensure the eams-demo namespace has `istio-injection=enabled`, and restart workloads after installing Istio:
```bash
kubectl --context kind-eams-local -n eams-demo rollout restart deployment
kubectl --context kind-eams-local -n eams-demo rollout status deployment/traffic-client
```
If test counts show only one region, allow a few seconds for routing configuration propagation and retry. Check the client sidecar; calling through a host-side port-forward may bypass the client mesh route.

## Integration with Python EAMS
The controller outputs fractions `x[u,s,r,t]`. Each user/service pair needs its own Istio matching rule (e.g., matching a trusted source identity or gateway-determined header) to preserve its routing distinctions. **Do not sum all user regions together without demand weights**. In this first local proof of concept, `update_weights.py` only patches a single aggregate route for one service. An eventual integration should: normalize fractions, generate integer weights summing to 100, ensure destination subsets exist, apply with Kubernetes API, observe propagation/acknowledgments, and log rollback/fallback decisions.

## Teardown
```bash
bash scripts/cleanup.sh
```
This deletes only the `kind` cluster named `eams-local`. It does not uninstall Docker, Homebrew, kubectl, or local Istio CLI files.

## Official documentation
- https://kind.sigs.k8s.io/docs/user/quick-start
- https://istio.io/latest/docs/setup/additional-setup/getting-started-istio-apis/
- https://istio.io/latest/docs/tasks/traffic-management/traffic-shifting/
