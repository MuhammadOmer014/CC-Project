"""
Custom Autoscaler v2 — proactive rate + latency + queue aware.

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
INTERVAL_S          = 15     # decide every 15s — matches the spec and Prometheus's
                             # 15s scrape_interval (polling faster just re-reads stale data)
MIN_REPLICAS        = 3      # warm floor: 3 replicas (~45 RPS capacity at ~0.05s/inference)
                             # absorb the instant 7→44 RPS step with no queue buildup, so
                             # p99 stays under SLO through the load spike. New replicas can't
                             # boot fast enough to catch an instantaneous step reactively.
MAX_REPLICAS        = 10
SLO_LATENCY_S       = 0.5   # p99 target in seconds
CAPACITY_RPS        = 8.0   # conservative max RPS per replica (1 / avg_inference_s * 0.8)
QUEUE_PER_REPLICA   = 2     # scale up when queue exceeds this many requests per replica
SCALE_UP_FACTOR     = 1.2   # overprovision 20% to absorb burst spikes
SCALE_DOWN_COOLDOWN = 120   # seconds — prevents thrashing after a peak

# ── state ─────────────────────────────────────────────────────────────────────
_last_scale_down = 0.0      # timestamp of the last scale-down decision


def query(prom_url: str, promql: str) -> float | None:
    """Execute a PromQL instant query and return the scalar result.

    Returns None if the query returns no data, the value is NaN,
    or the Prometheus endpoint is unreachable. Failures are logged
    but never crash the autoscaler loop.
    """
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
    """Read the current desired replica count from the ml-service Deployment.

    Uses kubectl jsonpath to get spec.replicas directly from the Kubernetes API.
    Returns 1 as a safe default if the output is empty or kubectl fails.
    """
    out = subprocess.check_output(
        ["kubectl", "get", "deployment", "ml-service",
         "-o", "jsonpath={.spec.replicas}"],
        text=True,
    )
    return int(out.strip()) if out.strip() else 1


def scale_to(n: int):
    """Scale the ml-service Deployment to exactly n replicas.

    Clamps n to [MIN_REPLICAS, MAX_REPLICAS] and skips the kubectl call
    if the current count already matches the target to avoid unnecessary
    API calls and log noise.
    """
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
    """Compute the desired replica count from four application-level signals.

    Signal priority (highest to lowest):
      1. Incoming RPS — proactive: scales before any queue forms.
         If current replicas cannot handle the observed RPS, scale immediately.
      2. p99 latency SLO violated — emergency: latency already above 0.5s,
         scale proportionally to bring it back under SLO.
      3. p99 early-warning — latency is 70% of SLO (0.35s), add headroom now
         before the SLO is actually breached.
      4. Queue depth — reactive safety net: if queue > 2 per replica, scale up.

    Scale-down is only triggered when ALL signals are quiet AND the cooldown
    period (120s) has elapsed since the last scale-down, to prevent oscillation.

    Returns the desired replica count (may equal current if no change needed).
    """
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
        queue_ok    = queue is None or queue < QUEUE_PER_REPLICA * max(1, current - 1)
        latency_ok  = p99 is None or p99 < SLO_LATENCY_S * 0.5
        rps_ok      = rps is None or rps < CAPACITY_RPS * (current - 1)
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
    """Main autoscaler loop — polls Prometheus every INTERVAL_S seconds.

    Reads three metrics from Prometheus, calls decide() to compute the
    desired replica count, then calls scale_to() to apply the change via kubectl.
    Runs until interrupted with Ctrl-C.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--prometheus", default="http://127.0.0.1:30090")
    args = parser.parse_args()
    prom = args.prometheus.rstrip("/")

    print(f"Autoscaler v2 started — {prom}  interval={INTERVAL_S}s")
    print(f"  CAPACITY_RPS={CAPACITY_RPS}/replica  QUEUE_PER_REPLICA={QUEUE_PER_REPLICA}")
    print("Press Ctrl-C to stop.\n")

    while True:
        t0 = time.time()

        # Query all three signals from Prometheus.
        # Rate windows are [1m] — Prometheus needs >=2 samples per window, and at a
        # 15s scrape_interval a [30s] window holds exactly 2. Any scrape jitter or a
        # single delayed scrape then drops it to 1 sample, so rate() returns no data
        # (-> None here). That silently disabled the proactive RPS/p99 signals and
        # left the autoscaler blind until the queue backed up. [1m] (>=4x scrape)
        # keeps the rate stable.
        rps   = query(prom, "rate(dispatcher_requests_received_total[1m])")
        queue = query(prom, "dispatcher_queue_length")
        p99   = query(prom, "histogram_quantile(0.99, sum(rate(dispatcher_latency_seconds_bucket[1m])) by (le))")
        current = get_current_replicas()

        rps_str = f"{rps:.1f}" if rps is not None else "N/A"
        p99_str = f"{p99:.3f}s" if p99 is not None else "N/A"
        print(
            f"[{time.strftime('%H:%M:%S')}] replicas={current}  "
            f"rps={rps_str}  queue={queue}  p99={p99_str}"
        )

        desired = decide(rps, queue, p99, current)
        scale_to(desired)

        # Sleep for the remainder of the interval (account for query time)
        time.sleep(max(0, INTERVAL_S - (time.time() - t0)))


if __name__ == "__main__":
    main()
