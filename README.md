# Elastic ML Inference Serving — Cloud Computing Project

## Overview

This project implements elastic autoscaling for a ResNet18 image classification service running on Kubernetes (Minikube). A custom autoscaler using application-level metrics (queue length, p99 latency, incoming RPS) is compared against Kubernetes HPA at 70% and 90% CPU targets.

## System Components

| Component | File | Description |
|---|---|---|
| ML Inference Service | `model_server.py` | ResNet18 ONNX inference, aiohttp server, port 8010 |
| Dispatcher | `dispatcher.py` | Async queue, load balances to ML replicas, exposes Prometheus metrics on port 8080 |
| Custom Autoscaler | `autoscaler.py` | Runs on laptop, scales ml-service via kubectl every 10s |
| Load Tester | `load_test.py` | Sends requests following professor's workload.txt pattern |
| Replica Logger | `replica_logger.py` | Logs replica count to CSV every 15s during experiments |
| Plot Script | `plot_results.py` | Fetches metrics from Prometheus, generates comparison figures |

## Requirements

- Docker Desktop with Kubernetes enabled (or Minikube)
- Python 3.11+
- kubectl configured

Install Python dependencies:
```bash
pip install -r requirements.txt
```

## Step 1 — Build Docker Images

```bash
# Build inside Minikube's Docker daemon (so K8s can use them)
minikube start --cpus=6 --memory=8192
eval $(minikube docker-env)   # Linux/Mac
# OR on Windows PowerShell:
minikube -p minikube docker-env | Invoke-Expression

docker build -t ml-service:latest -f Dockerfile .
docker build -t dispatcher:latest -f Dockerfile.dispatcher .
```

## Step 2 — Deploy to Kubernetes

```bash
kubectl apply -f k8s/
kubectl get pods   # wait until all show Running
```

Expected pods:
```
dispatcher-xxxxx      1/1   Running
ml-service-xxxxx      1/1   Running
prometheus-xxxxx      1/1   Running
```

## Step 3 — Enable Metrics Server (required for HPA)

```bash
minikube addons enable metrics-server
# Wait 60 seconds, then verify:
kubectl get hpa   # should show CPU%, not <unknown>
```

## Step 4 — Port Forwarding (Windows / Minikube)

Open two terminals and keep them running throughout experiments:

```bash
# Terminal 1
kubectl port-forward service/dispatcher 8080:8080

# Terminal 2
kubectl port-forward service/prometheus 9090:9090
```

## Step 5 — Run Experiments

### Experiment 1: Custom Autoscaler

```bash
# Reset
kubectl delete hpa --all
kubectl scale deployment/ml-service --replicas=1

# Terminal 3 — autoscaler
python autoscaler.py --prometheus http://localhost:9090

# Terminal 4 — replica logger
python replica_logger.py --label custom_autoscaler

# Terminal 5 — load test (start last)
python load_test.py --dispatcher http://localhost:8080 --manual
```

After load test completes (~10 min), stop autoscaler and logger, then save results:
```bash
python plot_results.py --label custom_autoscaler --save --prometheus http://localhost:9090
```

### Experiment 2: HPA 70% CPU Target

```bash
# Reset
kubectl delete hpa --all
kubectl scale deployment/ml-service --replicas=1
kubectl apply -f k8s/hpa-70.yaml
kubectl get hpa   # verify CPU% visible

# Terminal 3 — replica logger
python replica_logger.py --label hpa_70

# Terminal 4 — load test
python load_test.py --dispatcher http://localhost:8080 --manual
```

After complete:
```bash
python plot_results.py --label hpa_70 --save --prometheus http://localhost:9090
```

### Experiment 3: HPA 90% CPU Target

```bash
# Reset
kubectl delete hpa --all
kubectl scale deployment/ml-service --replicas=1
kubectl apply -f k8s/hpa-90.yaml

# Terminal 3 — replica logger
python replica_logger.py --label hpa_90

# Terminal 4 — load test
python load_test.py --dispatcher http://localhost:8080 --manual
```

After complete:
```bash
python plot_results.py --label hpa_90 --save --prometheus http://localhost:9090
```

## Step 6 — Generate Comparison Plot

```bash
python plot_results.py --compare --prometheus http://localhost:9090
```

Output saved to `experiment_data/comparison.png`.

## Custom Autoscaler Strategy

The custom autoscaler (`autoscaler.py`) uses **four signals** to make scaling decisions every 10 seconds:

1. **Incoming RPS** (`rate(dispatcher_requests_received_total[30s])`) — proactive: scales before queue builds
2. **p99 Latency** — emergency scale-up when SLO (0.5s) is breached
3. **Early warning** — scales at 70% of SLO (0.35s) before breach occurs
4. **Queue depth** — reactive safety net when queue exceeds 2 requests per replica

**Why it outperforms HPA:**
- HPA reacts to CPU utilization — a lagging indicator. By the time CPU is high, the queue is already full and latency is already broken (45-90 second reaction lag).
- The custom autoscaler reacts to incoming RPS within 10-30 seconds, scaling before the queue builds.

## SLO

Target: server-side p99 latency < 0.5 seconds.

## Workload

The load test uses the professor's `workload.txt` file — a real Twitter stream trace with:
- ~630 seconds total duration
- Peak load: 44 RPS
- Low baseline: 5-10 RPS
