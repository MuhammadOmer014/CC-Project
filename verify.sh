#!/usr/bin/env bash
# verify.sh — End-to-end pipeline verification
#
# What it does:
#   1. Generates resnet18.onnx if missing
#   2. Builds both Docker images
#   3. Deploys all K8s manifests
#   4. Waits for every pod to be Ready
#   5. Sends one POST /infer request and checks the response is a JSON label list
#   6. Prints PASS or FAIL with details
#
# Docker Desktop K8s : run as-is from Git Bash or WSL
# Minikube (Windows) : run "minikube -p minikube docker-env | Invoke-Expression"
#                      in PowerShell FIRST, then run this in Git Bash
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
info() { echo -e "${YELLOW}[INFO]${NC}  $*"; }
pass() { echo -e "${GREEN}[PASS]${NC}  $*"; }
fail() { echo -e "${RED}[FAIL]${NC}  $*"; exit 1; }

# ── 1. resnet18.onnx ─────────────────────────────────────────────────────────
info "Checking resnet18.onnx..."
if [ ! -f resnet18.onnx ]; then
    info "Not found — exporting from PyTorch (takes ~30s)..."
    python3 -c "
import torch
from torchvision.models import resnet18, ResNet18_Weights
m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
m.eval()
torch.onnx.export(
    m, torch.zeros(1, 3, 224, 224), 'resnet18.onnx',
    input_names=['input'], output_names=['output'],
    dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}},
    dynamo=False,
)
print('export complete')
" || fail "ONNX export failed. Install: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu"
fi
SIZE=$(python3 -c "import os; print(f'{os.path.getsize(\"resnet18.onnx\")//1024//1024} MB')")
pass "resnet18.onnx present ($SIZE)"

# ── 2. Docker builds ──────────────────────────────────────────────────────────
info "Building ml-service:latest..."
docker build -t ml-service:latest -f Dockerfile . \
    || fail "ml-service build failed — check Dockerfile"
pass "ml-service:latest built"

info "Building dispatcher:latest..."
docker build -t dispatcher:latest -f Dockerfile.dispatcher . \
    || fail "dispatcher build failed — check Dockerfile.dispatcher"
pass "dispatcher:latest built"

# ── 3. Deploy ─────────────────────────────────────────────────────────────────
info "Removing previous deployment (if any)..."
kubectl delete deployment ml-service dispatcher prometheus --ignore-not-found --wait=true 2>/dev/null || true
kubectl delete hpa --all --ignore-not-found 2>/dev/null || true
kubectl delete service ml-service dispatcher prometheus --ignore-not-found 2>/dev/null || true
kubectl delete configmap prometheus-config --ignore-not-found 2>/dev/null || true
kubectl delete serviceaccount prometheus --ignore-not-found 2>/dev/null || true
kubectl delete clusterrole prometheus --ignore-not-found 2>/dev/null || true
kubectl delete clusterrolebinding prometheus --ignore-not-found 2>/dev/null || true

info "Applying k8s/ manifests..."
kubectl apply -f k8s/ || fail "kubectl apply -f k8s/ failed"
pass "Manifests applied"

# ── 4. Wait for pods ──────────────────────────────────────────────────────────
info "Waiting for ml-service pod (up to 180s — ONNX model loads and warms up on startup)..."
kubectl wait --for=condition=ready pod -l app=ml-service --timeout=180s \
    || fail "ml-service not ready. Debug: kubectl describe pod -l app=ml-service"
pass "ml-service pod ready"

info "Waiting for dispatcher pod (up to 60s)..."
kubectl wait --for=condition=ready pod -l app=dispatcher --timeout=60s \
    || fail "dispatcher not ready. Debug: kubectl describe pod -l app=dispatcher"
pass "dispatcher pod ready"

info "Waiting for prometheus pod (up to 60s)..."
kubectl wait --for=condition=ready pod -l app=prometheus --timeout=60s \
    || fail "prometheus not ready. Debug: kubectl describe pod -l app=prometheus"
pass "prometheus pod ready"

echo ""
kubectl get pods
echo ""

# ── 5. Send test request ──────────────────────────────────────────────────────
info "Sending test POST /infer..."
info "Trying localhost:30080 (NodePort) then localhost:8080 (port-forward)..."

python3 - <<'PYEOF'
import requests, base64, numpy as np, cv2, sys, json, time

time.sleep(2)

img = np.zeros((224, 224, 3), np.uint8)
_, buf = cv2.imencode('.jpg', img)
b64 = base64.b64encode(buf).decode()

for url in ["http://localhost:30080", "http://localhost:8080"]:
    try:
        r = requests.post(f"{url}/infer", json={"image": b64}, timeout=30)
        if r.status_code == 200:
            labels = r.json()
            if not isinstance(labels, list) or len(labels) == 0:
                print(f"FAIL: response is not a non-empty list: {r.text}")
                sys.exit(1)
            print(f"Reached dispatcher at {url}")
            print(f"Response: {json.dumps(labels[:3])}")
            sys.exit(0)
        else:
            print(f"  {url}: HTTP {r.status_code} — {r.text[:80]}")
    except Exception as e:
        print(f"  {url}: {e}")

print("")
print("FAIL: Dispatcher not reachable at localhost:30080 or localhost:8080")
print("Minikube users: run  kubectl port-forward service/dispatcher 8080:8080  then retry")
sys.exit(1)
PYEOF

pass "POST /infer returned a JSON label list"
echo ""
echo -e "${GREEN}╔══════════════════════════════════╗${NC}"
echo -e "${GREEN}║   ALL CHECKS PASSED  ✓           ║${NC}"
echo -e "${GREEN}╚══════════════════════════════════╝${NC}"
