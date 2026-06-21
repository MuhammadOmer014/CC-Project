#!/usr/bin/env bash
# run_experiments.sh — Run all 3 autoscaling experiments in order
#
# Prerequisites (run in separate terminals BEFORE this script):
#   kubectl port-forward service/dispatcher 8080:8080
#   kubectl port-forward service/prometheus 9090:9090
#
# OR on Docker Desktop K8s, NodePort localhost:30080 / localhost:30090 works directly.
# This script auto-detects which port is reachable.
#
# On Windows: run in Git Bash
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
info()    { echo -e "${YELLOW}[INFO]${NC} $*"; }
success() { echo -e "${GREEN}[DONE]${NC} $*"; }
section() {
    echo ""
    echo -e "${CYAN}╔══════════════════════════════════════════╗${NC}"
    echo -e "${CYAN}║  $*${NC}"
    echo -e "${CYAN}╚══════════════════════════════════════════╝${NC}"
}
prompt() { read -rp "$1" _; }

# ── Auto-detect dispatcher URL ────────────────────────────────────────────────
info "Detecting service URLs..."
DISPATCHER=""
for port in 8080 30080; do
    if python3 -c "
import requests, sys
try:
    r = requests.get('http://localhost:${port}/health', timeout=2)
    sys.exit(0 if r.status_code == 200 else 1)
except Exception:
    sys.exit(1)
" 2>/dev/null; then
        DISPATCHER="http://localhost:${port}"
        break
    fi
done

PROM=""
for port in 9090 30090; do
    if python3 -c "
import requests, sys
try:
    r = requests.get('http://localhost:${port}/-/healthy', timeout=2)
    sys.exit(0 if r.status_code == 200 else 1)
except Exception:
    sys.exit(1)
" 2>/dev/null; then
        PROM="http://localhost:${port}"
        break
    fi
done

if [ -z "$DISPATCHER" ]; then
    echo -e "${RED}ERROR:${NC} Dispatcher not reachable at localhost:8080 or localhost:30080"
    echo "Start port-forward:  kubectl port-forward service/dispatcher 8080:8080"
    exit 1
fi
if [ -z "$PROM" ]; then
    echo -e "${RED}ERROR:${NC} Prometheus not reachable at localhost:9090 or localhost:30090"
    echo "Start port-forward:  kubectl port-forward service/prometheus 9090:9090"
    exit 1
fi

info "Dispatcher → $DISPATCHER"
info "Prometheus → $PROM"

# ── Cluster reset (run between every experiment) ──────────────────────────────
reset_cluster() {
    info "Removing all HPAs and scaling ml-service to 1 replica..."
    kubectl delete hpa --all --ignore-not-found
    kubectl scale deployment/ml-service --replicas=1
    info "Waiting 20s for replica to stabilize..."
    sleep 20
    kubectl get deployment ml-service
}

# ══════════════════════════════════════════════════════════════════════════════
section "EXPERIMENT 1 — Custom Autoscaler"
# ══════════════════════════════════════════════════════════════════════════════
reset_cluster

echo ""
echo -e "Open ${CYAN}TWO${NC} new terminals and run these commands:"
echo ""
echo -e "  ${GREEN}Terminal A:${NC}  python autoscaler.py --prometheus $PROM"
echo -e "  ${GREEN}Terminal B:${NC}  python replica_logger.py --label custom_autoscaler"
echo ""
prompt "Press ENTER once both are running and Terminal A shows polling output..."

info "Starting load test (~10 minutes, 630s workload)..."
python3 load_test.py --dispatcher "$DISPATCHER" --manual

echo ""
echo "Load test finished."
prompt "Stop autoscaler and replica_logger (Ctrl-C in their terminals). Press ENTER when stopped..."

info "Fetching metrics from Prometheus and saving..."
python3 plot_results.py --label custom_autoscaler --save --prometheus "$PROM"
success "Experiment 1 done  →  experiment_data/custom_autoscaler.json + custom_autoscaler.png"

# ══════════════════════════════════════════════════════════════════════════════
section "EXPERIMENT 2 — HPA at 70% CPU Target"
# ══════════════════════════════════════════════════════════════════════════════
reset_cluster

kubectl apply -f k8s/hpa-70.yaml
info "Waiting 30s for HPA to read initial CPU metrics..."
sleep 30
kubectl get hpa

echo ""
echo -e "Open ${CYAN}ONE${NC} new terminal and run:"
echo ""
echo -e "  ${GREEN}Terminal A:${NC}  python replica_logger.py --label hpa_70"
echo ""
prompt "Press ENTER once the logger is running..."

info "Starting load test (~10 minutes)..."
python3 load_test.py --dispatcher "$DISPATCHER" --manual

echo ""
echo "Load test finished."
prompt "Stop replica_logger (Ctrl-C). Press ENTER when stopped..."

info "Fetching metrics from Prometheus and saving..."
python3 plot_results.py --label hpa_70 --save --prometheus "$PROM"
success "Experiment 2 done  →  experiment_data/hpa_70.json + hpa_70.png"

# ══════════════════════════════════════════════════════════════════════════════
section "EXPERIMENT 3 — HPA at 90% CPU Target"
# ══════════════════════════════════════════════════════════════════════════════
reset_cluster

kubectl apply -f k8s/hpa-90.yaml
info "Waiting 30s for HPA to read initial CPU metrics..."
sleep 30
kubectl get hpa

echo ""
echo -e "Open ${CYAN}ONE${NC} new terminal and run:"
echo ""
echo -e "  ${GREEN}Terminal A:${NC}  python replica_logger.py --label hpa_90"
echo ""
prompt "Press ENTER once the logger is running..."

info "Starting load test (~10 minutes)..."
python3 load_test.py --dispatcher "$DISPATCHER" --manual

echo ""
echo "Load test finished."
prompt "Stop replica_logger (Ctrl-C). Press ENTER when stopped..."

info "Fetching metrics from Prometheus and saving..."
python3 plot_results.py --label hpa_90 --save --prometheus "$PROM"
success "Experiment 3 done  →  experiment_data/hpa_90.json + hpa_90.png"

# ══════════════════════════════════════════════════════════════════════════════
section "Generating Comparison Figure"
# ══════════════════════════════════════════════════════════════════════════════
python3 plot_results.py --compare --prometheus "$PROM"
success "Comparison figure  →  experiment_data/comparison.png"

echo ""
echo -e "${GREEN}╔══════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║  ALL 3 EXPERIMENTS COMPLETE  ✓           ║${NC}"
echo -e "${GREEN}╚══════════════════════════════════════════╝${NC}"
echo ""
echo "Required submission figure: experiment_data/comparison.png"
