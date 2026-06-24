"""
Load tester for the ML Inference dispatcher.

Sends HTTP requests to the dispatcher /infer endpoint following the per-second
RPS schedule defined in workload.txt (professor's real Twitter stream trace).

Usage:
    python load_test.py --dispatcher http://localhost:8080 --manual
"""

import argparse
import glob
import os
import base64
import cv2

DISPATCHER_DEFAULT = "http://127.0.0.1:30080"
IMAGE_DIR    = os.path.join(os.path.dirname(__file__), "images")
WORKLOAD_FILE = os.path.join(os.path.dirname(__file__), "workload.txt")


def load_workload() -> list[int]:
    """Read per-second RPS values from workload.txt and return them as a list of ints.

    The file contains space-separated integers, one per second of the experiment.
    Each value is the number of requests that should be sent during that second.
    Total duration: 630 seconds. Peak: 44 RPS at t≈254s.
    """
    with open(WORKLOAD_FILE) as f:
        values = [int(x) for x in f.read().split()]
    print(f"Workload: {len(values)}s total, peak={max(values)} RPS, avg={sum(values)/len(values):.1f} RPS")
    return values


def load_images(image_dir: str) -> list[str]:
    """Load all JPEG images from image_dir, resize to 256×256, and base64-encode them.

    Pre-encoding avoids repeating the encode work inside the hot send loop.
    Images are sorted so the order is deterministic across runs.
    Raises FileNotFoundError if no .jpg files are found.
    """
    paths = sorted(glob.glob(os.path.join(image_dir, "*.jpg")))
    if not paths:
        raise FileNotFoundError(f"No .jpg images found in {image_dir}")
    encoded = []
    for p in paths:
        img = cv2.imread(p)
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR)
        _, buf = cv2.imencode(".jpg", img)
        encoded.append(base64.b64encode(buf.tobytes()).decode("utf-8"))
    print(f"Loaded {len(encoded)} images from {image_dir}")
    return encoded


def run_with_load_tester(dispatcher_url: str):
    """Send the workload using the official reconfigurable-ml-pipeline LoadTester library.

    This is the preferred method if the library is installed. Falls back to
    run_manual() if the import fails.
    """
    from load_tester import LoadTester

    images = load_images(IMAGE_DIR)
    rps_schedule = load_workload()
    endpoint = f"{dispatcher_url}/infer"

    print(f"Starting load test → {endpoint}")
    tester = LoadTester(url=endpoint, images=images, rps_schedule=rps_schedule)
    tester.run()
    print("Load test complete.")


def run_manual(dispatcher_url: str):
    """Send the workload manually using Python threads — no external library needed.

    For each second in the workload schedule:
      - Compute the inter-request interval (1.0 / rps)
      - Spawn a daemon thread for each request so sends don't block each other
      - Cycle through the pre-encoded images to avoid always sending the same image
      - Progress is printed every 30 seconds

    Timeout per request is 5s to prevent thread accumulation at peak load.
    """
    import time
    import threading
    import requests

    images    = load_images(IMAGE_DIR)
    workload  = load_workload()
    endpoint  = f"{dispatcher_url}/infer"
    img_cycle = images * (max(workload) + 1)   # enough copies to cycle through at any RPS

    print(f"[manual mode] Starting load test → {endpoint}")

    idx = 0
    for second, rps in enumerate(workload):
        if rps <= 0:
            time.sleep(1.0)
            continue

        interval = 1.0 / rps
        t_end = time.time() + 1.0   # each entry covers exactly 1 second

        if second % 30 == 0:
            print(f"  t={second}s  {rps} RPS")

        def fire(img_b64):
            """Send one POST /infer request. Errors are silently ignored."""
            try:
                requests.post(endpoint, json={"image": img_b64}, timeout=5)
            except Exception:
                pass

        while time.time() < t_end:
            t_send = time.time()
            threading.Thread(target=fire, args=(img_cycle[idx % len(img_cycle)],), daemon=True).start()
            idx += 1
            elapsed = time.time() - t_send
            time.sleep(max(0, interval - elapsed))

    print("Load test complete.")


def main():
    """Parse arguments and run the load test using the appropriate method.

    Tries the load_tester library first; falls back to manual mode if not installed
    or if --manual is explicitly passed.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--dispatcher", default=DISPATCHER_DEFAULT,
                        help=f"Dispatcher base URL (default: {DISPATCHER_DEFAULT})")
    parser.add_argument("--manual", action="store_true",
                        help="Use manual sender instead of load_tester library")
    args = parser.parse_args()

    if args.manual:
        run_manual(args.dispatcher)
    else:
        try:
            run_with_load_tester(args.dispatcher)
        except ImportError:
            print("load_tester not installed. Falling back to manual mode.")
            print("Install with: pip install git+https://github.com/reconfigurable-ml-pipeline/load_tester\n")
            run_manual(args.dispatcher)


if __name__ == "__main__":
    main()
