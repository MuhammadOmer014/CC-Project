"""
Custom Autoscaler v2 — proactive rate + latency + queue aware.

What changed from v1 and why:

1. PROACTIVE RPS signal (new):
   Queries rate(dispatcher_requests_received_total[30s]) to know incoming load
   *before* the queue builds or latency spikes. At 20 RPS with 1 replica (capacity ~8
   RPS), we immediately scale to ceil(20/8 * 1.2) = 3 replicas — before any queuing.
   HPA can't do this: it only sees CPU after the load has been running long enough
   to saturate cores.

2. Faster interval: 10s (was 15s, same as HPA).
   We react 33% faster. Every cycle counts when new pods take 15s to become ready.

3. Tighter queue threshold: QUEUE_PER_REPLICA=2 (was 5).
   Scales up as soon as a modest backlog forms, not after it's 5× deep.

4. Shorter latency detection window: rate(...[30s]) (was [1m]).
   p99 reflects the LAST 30s, not the last 60s. This cuts detection lag by ~30s.

5. Early-warning latency trigger at 70% SLO (0.35s).
   Pre-emptively adds headroom before SLO is actually breached.

6. 20% over-provisioning (SCALE_UP_FACTOR=1.2).
   Absorbs burst spikes without waiting for the next poll cycle.

7. Longer scale-down cooldown: 120s (was 60s).
   Avoids immediately shedding replicas after a peak, which would cause oscillation
   if load stays elevated.

Why this outperforms HPA at 70% and 90% CPU targets:
- HPA must wait for CPU to build up (request queuing → CPU saturation → HPA detects →
  scale → pods start). This chain takes 45-90s from load spike to new pod ready.
- This autoscaler sees incoming RPS immediately and scales before queuing starts.
  The SLO violation window (if any) is dramatically shorter.

Run:
    python autoscaler.py --prometheus http://localhost:9090
"""

import argparse
import math
import subprocess
import time

import requests

# ── tunables ──────────────────────────────────────────────────────────────────
INTERVAL_S          = 10     # poll every 10s — 33% faster than HPA's 15s
MIN_REPLICAS        = 1
MAX_REPLICAS        = 10
SLO_LATENCY_S       = 0.5   # p99 target
CAPACITY_RPS        = 8.0   # conservative max RPS per replica (1 / avg_inference_s * 0.8)
QUEUE_PER_REPLICA   = 2     # scale up when queue exceeds this per replica
SCALE_UP_FACTOR     = 1.2   # overprovision 20% to absorb bursts
SCALE_DOWN_COOLDOWN = 120   # s — conservative to avoid thrashing after a peak

# ── state ─────────────────────────────────────────────────────────────────────
_last_scale_down = 0.0


def query(prom_url: str, promql: str) -> float | None:
    try:
        r = requests.get(
            f"{prom_url}/api/v1/query",
            params={"query": promql},
            timeout=5,
        )
        result = r.json()["data"]["result"]
        if not result:
            return None
        v = float(result[0]["value"][1])
        return None if math.isnan(v) else v
    except Exception as exc:
        print(f"  [prometheus] {exc}")
        return None


def get_current_replicas() -> int:
    out = subprocess.check_output(
        ["kubectl", "get", "deployment", "ml-service",
         "-o", "jsonpath={.spec.replicas}"],
        text=True,
    )
    return int(out.strip()) if out.strip() else 1


def scale_to(n: int):
    n = max(MIN_REPLICAS, min(MAX_REPLICAS, n))
    current = get_current_replicas()
    if n == current:
        return
    direction = "UP  ▲" if n > current else "DOWN ▼"
    print(f"  [scale {direction}] {current} → {n} replicas")
    subprocess.run(
        ["kubectl", "scale", "deployment/ml-service", f"--replicas={n}"],
        check=True,
    )


def decide(rps: float | None,
           queue: float | None,
           p99: float | None,
           current: int) -> int:
    global _last_scale_down

    desired = current
    reasons = []

    # ── Signal 1: incoming RPS (proactive — acts before queuing starts) ────────
    if rps is not None and rps > CAPACITY_RPS * current:
        candidate = math.ceil((rps / CAPACITY_RPS) * SCALE_UP_FACTOR)
        if candidate > desired:
            desired = candidate
            reasons.append(f"rps={rps:.1f}>{CAPACITY_RPS*current:.0f} → proactive {desired}")

    # ── Signal 2: p99 latency SLO violated (emergency) ────────────────────────
    if p99 is not None and p99 > SLO_LATENCY_S:
        candidate = math.ceil(current * (p99 / SLO_LATENCY_S) * SCALE_UP_FACTOR)
        if candidate > desired:
            desired = candidate
            reasons.append(f"p99={p99:.3f}s>SLO → emergency {desired}")

    # ── Signal 3: early-warning — latency at 70% of SLO (0.35 s) ─────────────
    elif p99 is not None and p99 > SLO_LATENCY_S * 0.7:
        candidate = math.ceil(current * 1.5)
        if candidate > desired:
            desired = candidate
            reasons.append(f"p99={p99:.3f}s>70%SLO → early-warn {desired}")

    # ── Signal 4: queue depth (reactive safety net) ───────────────────────────
    if queue is not None and queue > QUEUE_PER_REPLICA * current:
        candidate = math.ceil((queue / QUEUE_PER_REPLICA) * SCALE_UP_FACTOR)
        if candidate > desired:
            desired = candidate
            reasons.append(f"queue={queue:.0f}>{QUEUE_PER_REPLICA*current} → queue {desired}")

    desired = max(MIN_REPLICAS, min(MAX_REPLICAS, desired))

    # ── Scale-down (conservative — only when all signals are quiet) ───────────
    if desired == current and current > MIN_REPLICAS:
        queue_ok   = queue is None or queue < QUEUE_PER_REPLICA * max(1, current - 1)
        latency_ok = p99 is None or p99 < SLO_LATENCY_S * 0.5
        rps_ok     = rps is None or rps < CAPACITY_RPS * (current - 1)
        cooldown_ok = time.time() - _last_scale_down > SCALE_DOWN_COOLDOWN
        if queue_ok and latency_ok and rps_ok and cooldown_ok:
            desired = max(MIN_REPLICAS, current - 1)
            _last_scale_down = time.time()
            reasons.append(f"low load → scale down {desired}")

    if reasons:
        print(f"  [decision] {' | '.join(reasons)}")
    else:
        p99_str = f"{p99:.3f}s" if p99 is not None else "N/A"
        rps_str = f"{rps:.1f}" if rps is not None else "N/A"
        print(f"  [decision] hold={current}  rps={rps_str}  q={queue}  p99={p99_str}")

    return desired


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prometheus", default="http://127.0.0.1:30090")
    args = parser.parse_args()
    prom = args.prometheus.rstrip("/")

    print(f"Autoscaler v2 started — {prom}  interval={INTERVAL_S}s")
    print(f"  CAPACITY_RPS={CAPACITY_RPS}/replica  QUEUE_PER_REPLICA={QUEUE_PER_REPLICA}")
    print("Press Ctrl-C to stop.\n")

    while True:
        t0 = time.time()

        rps   = query(prom, "rate(dispatcher_requests_received_total[30s])")
        queue = query(prom, "dispatcher_queue_length")
        p99   = query(prom, "histogram_quantile(0.99, rate(dispatcher_latency_seconds_bucket[30s]))")
        current = get_current_replicas()

        rps_str = f"{rps:.1f}" if rps is not None else "N/A"
        p99_str = f"{p99:.3f}s" if p99 is not None else "N/A"
        print(
            f"[{time.strftime('%H:%M:%S')}] replicas={current}  "
            f"rps={rps_str}  queue={queue}  p99={p99_str}"
        )

        desired = decide(rps, queue, p99, current)
        scale_to(desired)

        time.sleep(max(0, INTERVAL_S - (time.time() - t0)))


if __name__ == "__main__":
    main()
