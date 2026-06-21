"""
Logs ml-service replica count to a CSV file every 15 seconds.

Run this in a separate terminal DURING each experiment, then stop it (Ctrl-C).

Usage:
    python replica_logger.py --label custom_autoscaler
    python replica_logger.py --label hpa_70
    python replica_logger.py --label hpa_90
"""

import argparse
import csv
import os
import subprocess
import time

DATA_DIR = os.path.join(os.path.dirname(__file__), "experiment_data")
os.makedirs(DATA_DIR, exist_ok=True)


def get_replicas() -> int:
    out = subprocess.check_output(
        ["kubectl", "get", "deployment", "ml-service",
         "-o", "jsonpath={.spec.replicas}"],
        text=True,
    )
    return int(out.strip()) if out.strip() else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True,
                        choices=["custom_autoscaler", "hpa_70", "hpa_90"])
    parser.add_argument("--interval", type=int, default=15,
                        help="Polling interval in seconds (default: 15)")
    args = parser.parse_args()

    csv_path = os.path.join(DATA_DIR, f"{args.label}_replicas.csv")
    print(f"Logging replica count → {csv_path}")
    print("Press Ctrl-C to stop.\n")

    t_start = time.time()
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["elapsed_s", "replicas"])

        while True:
            t0 = time.time()
            try:
                r = get_replicas()
                elapsed = t0 - t_start
                writer.writerow([f"{elapsed:.1f}", r])
                f.flush()
                print(f"  t={elapsed:6.0f}s  replicas={r}")
            except Exception as exc:
                print(f"  [error] {exc}")

            elapsed = time.time() - t0
            time.sleep(max(0, args.interval - elapsed))


if __name__ == "__main__":
    main()
