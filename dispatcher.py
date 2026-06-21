import asyncio
import time
import os
from aiohttp import web, ClientSession, ClientTimeout
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST

# ── configuration (override via env vars in K8s) ──────────────────────────────
ML_SERVICE_URL = os.environ.get("ML_SERVICE_URL", "http://ml-service:8010/infer")
MAX_QUEUE_SIZE  = int(os.environ.get("MAX_QUEUE_SIZE", "500"))
NUM_WORKERS     = int(os.environ.get("NUM_WORKERS", "50"))
PORT            = int(os.environ.get("LISTEN_PORT", "8080"))

# ── prometheus metrics ────────────────────────────────────────────────────────
RECV    = Counter(  "dispatcher_requests_received_total",  "Requests received from Load Tester")
DONE    = Counter(  "dispatcher_requests_processed_total", "Requests successfully forwarded")
DROPPED = Counter(  "dispatcher_requests_dropped_total",   "Requests dropped (queue full)")
Q_LEN   = Gauge(    "dispatcher_queue_length",             "Current queue depth")
LATENCY = Histogram("dispatcher_latency_seconds",          "End-to-end latency (enqueue→reply)",
                    buckets=[.05, .1, .2, .3, .5, .75, 1.0, 2.0, 5.0, 10.0])

# ── shared queue ──────────────────────────────────────────────────────────────
_queue: asyncio.Queue = None   # created inside the event loop


async def worker(session: ClientSession):
    """Pull one request at a time from the queue and forward to an ML replica."""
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
            LATENCY.observe(time.perf_counter() - t0)
            DONE.inc()
            fut.set_result(result)
        except Exception as exc:
            if not fut.done():
                fut.set_exception(exc)
        finally:
            _queue.task_done()


# ── request handlers ──────────────────────────────────────────────────────────
async def infer_handler(request: web.Request) -> web.Response:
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
    return web.Response(body=generate_latest(),
                        headers={"Content-Type": CONTENT_TYPE_LATEST})


async def health_handler(request: web.Request) -> web.Response:
    return web.Response(text="ok")


# ── lifecycle ─────────────────────────────────────────────────────────────────
async def on_startup(app):
    global _queue
    _queue = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
    session = ClientSession()
    app["session"] = session
    app["workers"] = [
        asyncio.create_task(worker(session)) for _ in range(NUM_WORKERS)
    ]
    print(f"Dispatcher ready — {NUM_WORKERS} workers → {ML_SERVICE_URL}")


async def on_cleanup(app):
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
