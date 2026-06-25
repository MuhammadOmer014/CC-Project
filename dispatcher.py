import asyncio
import time
import os
from aiohttp import web, ClientSession, ClientTimeout, TCPConnector
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST

# ── configuration (override via env vars in K8s) ──────────────────────────────
ML_SERVICE_URL = os.environ.get("ML_SERVICE_URL", "http://ml-service:8010/infer")
MAX_QUEUE_SIZE  = int(os.environ.get("MAX_QUEUE_SIZE", "500"))
NUM_WORKERS     = int(os.environ.get("NUM_WORKERS", "50"))
PORT            = int(os.environ.get("LISTEN_PORT", "8080"))

# ── prometheus metrics ────────────────────────────────────────────────────────
# These are scraped by Prometheus every 15s and queried by the custom autoscaler
RECV    = Counter(  "dispatcher_requests_received_total",  "Requests received from Load Tester")
DONE    = Counter(  "dispatcher_requests_processed_total", "Requests successfully forwarded")
DROPPED = Counter(  "dispatcher_requests_dropped_total",   "Requests dropped (queue full)")
Q_LEN   = Gauge(    "dispatcher_queue_length",             "Current queue depth")
LATENCY = Histogram("dispatcher_latency_seconds",          "End-to-end latency (enqueue→reply)",
                    buckets=[.05, .1, .2, .3, .5, .75, 1.0, 2.0, 5.0, 10.0])

# ── shared queue ──────────────────────────────────────────────────────────────
_queue: asyncio.Queue = None   # created inside the event loop


async def worker(session: ClientSession):
    """Continuously pull requests from the shared queue and forward to an ML replica.

    Each worker holds one in-flight request at a time. With NUM_WORKERS=50,
    up to 50 requests can be in flight concurrently across all ML replicas.
    The queue decouples the arrival rate (bursty) from the processing rate (steady).
    """
    while True:
        fut, image_b64, t0 = await _queue.get()
        Q_LEN.dec()
        try:
            async with session.post(
                ML_SERVICE_URL,
                json={"image": image_b64},
                timeout=ClientTimeout(total=10.0),
            ) as resp:
                result = await resp.json()
            LATENCY.observe(time.perf_counter() - t0)   # record end-to-end latency
            DONE.inc()
            fut.set_result(result)
        except Exception as exc:
            if not fut.done():
                fut.set_exception(exc)
        finally:
            _queue.task_done()


# ── request handlers ──────────────────────────────────────────────────────────

async def infer_handler(request: web.Request) -> web.Response:
    """Handle POST /infer — enqueue the request and wait for a worker to process it.

    Flow:
      1. Increment received counter and extract image from JSON body
      2. Create a Future that the worker will resolve when inference completes
      3. Put (future, image, timestamp) on the queue — non-blocking (put_nowait)
      4. Await the future with a 30s timeout
      5. Return the label list or an error status code
    Returns 503 if the queue is full, 504 if a worker takes more than 30s.
    """
    RECV.inc()
    req = await request.json()
    image_b64 = req["image"]

    loop = asyncio.get_running_loop()
    fut  = loop.create_future()

    try:
        _queue.put_nowait((fut, image_b64, time.perf_counter()))
        Q_LEN.inc()
    except asyncio.QueueFull:
        DROPPED.inc()
        return web.Response(status=503, text="Queue full")

    try:
        result = await asyncio.wait_for(fut, timeout=30.0)
        return web.json_response(result)
    except asyncio.TimeoutError:
        return web.Response(status=504, text="Timed out waiting for replica")
    except Exception as exc:
        return web.Response(status=502, text=f"Replica error: {exc}")


async def metrics_handler(request: web.Request) -> web.Response:
    """Handle GET /metrics — serve Prometheus metrics in text exposition format.

    Prometheus scrapes this endpoint every 15s (configured in prometheus-config.yaml).
    The custom autoscaler queries Prometheus to read these metrics.
    """
    return web.Response(body=generate_latest(),
                        headers={"Content-Type": CONTENT_TYPE_LATEST})


async def health_handler(request: web.Request) -> web.Response:
    """Handle GET /health — Kubernetes readiness probe endpoint.

    Returns 200 OK immediately. If this endpoint responds, the dispatcher
    is ready to accept and queue inference requests.
    """
    return web.Response(text="ok")


# ── lifecycle ─────────────────────────────────────────────────────────────────

async def on_startup(app):
    """Create the async queue and spawn all worker coroutines on startup.

    Called once by aiohttp when the server starts. Workers run as background
    tasks for the lifetime of the process.
    """
    global _queue
    _queue = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
    # force_close=True opens a fresh TCP connection per request so kube-proxy picks a
    # backend pod each time, spreading load across ALL ml-service replicas. With the
    # default keep-alive connector, connections opened while there was 1 replica stay
    # pinned to that pod, so scaled-up replicas receive zero traffic and the autoscaler
    # is effectively useless (one pod handles everything → SLO breach under load).
    session = ClientSession(connector=TCPConnector(force_close=True))
    app["session"] = session
    app["workers"] = [
        asyncio.create_task(worker(session)) for _ in range(NUM_WORKERS)
    ]
    print(f"Dispatcher ready — {NUM_WORKERS} workers → {ML_SERVICE_URL}")


async def on_cleanup(app):
    """Cancel all worker tasks and close the HTTP session on shutdown.

    Ensures no connections are leaked when the container stops.
    """
    for t in app["workers"]:
        t.cancel()
    await asyncio.gather(*app["workers"], return_exceptions=True)
    await app["session"].close()


# ── app ───────────────────────────────────────────────────────────────────────
app = web.Application(client_max_size=10 * 1024 * 1024)
app.on_startup.append(on_startup)
app.on_cleanup.append(on_cleanup)
app.add_routes([
    web.post("/infer",   infer_handler),
    web.get( "/metrics", metrics_handler),
    web.get( "/health",  health_handler),
])

if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=PORT, access_log=None)
