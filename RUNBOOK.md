# RUNBOOK — Simple Steps

Run in PowerShell from `C:\laragon\www\CC-Project`.
Open terminals as noted. Do steps in order, top to bottom.

---

## A. START THE CLUSTER (skip if `kubectl get pods` already works)

**1.** Start Minikube:
```powershell
minikube start --cpus=9 --memory=9216
```

**2.** Build the images:
```powershell
minikube -p minikube docker-env | Invoke-Expression
docker build -t ml-service:latest -f Dockerfile .
docker build -t dispatcher:latest -f Dockerfile.dispatcher .
```

**3.** Deploy:
```powershell
kubectl apply -f k8s/
minikube addons enable metrics-server
```

**4.** Wait until all pods are Running:
```powershell
kubectl get pods
```

---

## B. OPEN PORT-FORWARDS (leave both terminals open all day)

**5.** Terminal A:
```powershell
kubectl port-forward service/dispatcher 8080:8080
```

**6.** Terminal B:
```powershell
kubectl port-forward service/prometheus 9090:9090
```

---

## C. RUN 1 — CUSTOM AUTOSCALER

**7.** Reset:
```powershell
kubectl delete hpa --all
kubectl scale deployment/ml-service --replicas=1
```

**8.** Terminal C — start autoscaler, wait until it shows `1 → 3`:
```powershell
python autoscaler.py --prometheus http://localhost:9090
```

**9.** Terminal D — start logger:
```powershell
python replica_logger.py --label custom_autoscaler
```

**10.** Terminal E — start load test (LAST). Wait ~10 min until it says "complete":
```powershell
python load_test.py --dispatcher http://localhost:8080 --manual
```

**11.** Press Ctrl-C in Terminal C and Terminal D. Then save:
```powershell
python plot_results.py --label custom_autoscaler --save --prometheus http://localhost:9090
```

---

## D. RUN 2 — HPA 70%   (do NOT start autoscaler.py)

**12.** Reset and apply HPA-70:
```powershell
kubectl delete hpa --all
kubectl scale deployment/ml-service --replicas=1
kubectl apply -f k8s/hpa-70.yaml
```

**13.** Wait until it shows a CPU % (not `<unknown>`):
```powershell
kubectl get hpa
```

**14.** Terminal D — logger:
```powershell
python replica_logger.py --label hpa_70
```

**15.** Terminal E — load test (LAST), wait ~10 min:
```powershell
python load_test.py --dispatcher http://localhost:8080 --manual
```

**16.** Ctrl-C the logger. Save:
```powershell
python plot_results.py --label hpa_70 --save --prometheus http://localhost:9090
```

---

## E. RUN 3 — HPA 90%   (do NOT start autoscaler.py)

**17.** Reset and apply HPA-90:
```powershell
kubectl delete hpa --all
kubectl scale deployment/ml-service --replicas=1
kubectl apply -f k8s/hpa-90.yaml
```

**18.** Wait until it shows a CPU %:
```powershell
kubectl get hpa
```

**19.** Terminal D — logger:
```powershell
python replica_logger.py --label hpa_90
```

**20.** Terminal E — load test (LAST), wait ~10 min:
```powershell
python load_test.py --dispatcher http://localhost:8080 --manual
```

**21.** Ctrl-C the logger. Save:
```powershell
python plot_results.py --label hpa_90 --save --prometheus http://localhost:9090
```

---

## F. FINAL COMPARISON FIGURE

**22.** Make the comparison plot:
```powershell
kubectl delete hpa --all
python plot_results.py --compare --prometheus http://localhost:9090
```
Result: `experiment_data/comparison.png` — this is your deliverable.

---

## REMEMBER

- `autoscaler.py` runs in **Run 1 only**. Never during HPA runs.
- Always start the **load test LAST**.
- If a port-forward dies, just re-run its command (step 5 or 6).
- Before each run, if you scaled up before: `kubectl scale deployment/ml-service --replicas=1`.

## IF A PORT-FORWARD CHECK IS NEEDED
```powershell
(Invoke-WebRequest "http://localhost:8080/health" -TimeoutSec 4 -UseBasicParsing).StatusCode   # want 200
(Invoke-WebRequest "http://localhost:9090/api/v1/query?query=up" -TimeoutSec 4 -UseBasicParsing).StatusCode   # want 200
```
