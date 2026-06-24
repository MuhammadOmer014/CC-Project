"""
Fetch experiment metrics from Prometheus and plot comparison figures.

Run AFTER each experiment. Saves one PNG per run, then overlays all three.

Usage:
    # Save data right after an experiment:
    python plot_results.py --label custom_autoscaler --save --prometheus http://localhost:9090

    # After all three runs, generate the comparison figure:
    python plot_results.py --compare --prometheus http://localhost:9090
"""

import argparse
import csv
import json
import os
import time
import requests
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

PROMETHEUS_DEFAULT = "http://127.0.0.1:30090"
DATA_DIR = os.path.join(os.path.dirname(__file__), "experiment_data")
os.makedirs(DATA_DIR, exist_ok=True)


# ── Prometheus helpers ────────────────────────────────────────────────────────

def prom_range(prom_url: str, query: str, start: float, end: float, step: int = 15):
    """Execute a Prometheus range query and return (timestamps, values) lists.

    Queries the /api/v1/query_range endpoint over [start, end] with the given
    step in seconds. Returns two empty lists if the query returns no data.
    Raises requests.HTTPError if the Prometheus API returns an error status.
    """
    r = requests.get(
        f"{prom_url}/api/v1/query_range",
        params={"query": query, "start": start, "end": end, "step": step},
        timeout=10,
    )
    r.raise_for_status()
    results = r.json()["data"]["result"]
    if not results:
        return [], []
    times, values = zip(*results[0]["values"])
    return [float(t) for t in times], [float(v) for v in values]


def load_replica_csv(label: str):
    """Load replica count timeseries from the CSV written by replica_logger.py.

    Returns (elapsed_times, replica_counts) as two lists of floats.
    Returns two empty lists if the CSV file does not exist for this label.
    Used instead of kube-state-metrics which is not available in this setup.
    """
    csv_path = os.path.join(DATA_DIR, f"{label}_replicas.csv")
    if not os.path.exists(csv_path):
        return [], []
    times, values = [], []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            times.append(float(row["elapsed_s"]))
            values.append(float(row["replicas"]))
    print(f"Loaded replica CSV: {csv_path} ({len(times)} samples)")
    return times, values


def fetch_experiment(prom_url: str, duration_minutes: int = 12, label: str = ""):
    """Fetch p99 latency timeseries from Prometheus and replica counts from CSV.

    Queries the last duration_minutes of Prometheus history for the p99 latency
    histogram metric. Replica counts are loaded from the CSV file for this label.
    Latency timestamps are normalised to seconds-since-experiment-start (t=0).

    Returns a dict with keys 'latency' and 'replicas', each containing
    't' (list of timestamps) and 'v' (list of values).
    """
    end = time.time()
    start = end - duration_minutes * 60

    print(f"Fetching metrics for last {duration_minutes} min …")

    ts_latency, v_latency = prom_range(
        prom_url,
        "histogram_quantile(0.99, rate(dispatcher_latency_seconds_bucket[1m]))",
        start, end,
    )
    # Replica count: load from CSV logged by replica_logger.py (preferred)
    ts_replicas, v_replicas = load_replica_csv(label) if label else ([], [])
    if not ts_replicas:
        print("  (no replica CSV found — replica chart will be empty)")

    # Normalise latency timestamps to seconds-since-start
    t0 = ts_latency[0] if ts_latency else start

    return {
        "latency":  {"t": [t - t0 for t in ts_latency], "v": v_latency},
        "replicas": {"t": ts_replicas, "v": v_replicas},
    }


# ── plotting ──────────────────────────────────────────────────────────────────

COLORS = {
    "custom_autoscaler": "tab:blue",
    "hpa_70":            "tab:orange",
    "hpa_90":            "tab:green",
}
LABELS = {
    "custom_autoscaler": "Custom Autoscaler",
    "hpa_70":            "HPA (70% CPU target)",
    "hpa_90":            "HPA (90% CPU target)",
}


def plot_single(data: dict, label: str, out_path: str):
    """Plot p99 latency and replica count for a single experiment and save to PNG.

    Top subplot: p99 latency over time with a red dashed SLO line at 0.5s.
    Bottom subplot: replica count as a step chart (changes are instantaneous).
    Both subplots share the same x-axis (time in seconds).
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    ax1.plot(data["latency"]["t"], data["latency"]["v"],
             color=COLORS.get(label, "tab:blue"), linewidth=1.5)
    ax1.axhline(0.5, color="red", linestyle="--", linewidth=1, label="SLO (0.5 s)")
    ax1.set_ylabel("p99 Latency (s)")
    ax1.set_title(f"{LABELS.get(label, label)} — p99 Latency & Replica Count")
    ax1.legend()
    ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax1.grid(True, alpha=0.3)

    ax2.step(data["replicas"]["t"], data["replicas"]["v"],
             color=COLORS.get(label, "tab:blue"), linewidth=1.5, where="post")
    ax2.set_ylabel("Replicas (CPU cores)")
    ax2.set_xlabel("Time (s)")
    ax2.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.close()


def plot_comparison(all_data: dict):
    """Overlay all three experiments on a single figure and save as comparison.png.

    Top subplot: p99 latency for all three runs on the same axes, with SLO line.
    Bottom subplot: replica count for all three runs on the same axes.
    This is the required submission figure showing the custom autoscaler
    outperforming both HPA variants.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    for label, data in all_data.items():
        color = COLORS.get(label, None)
        disp  = LABELS.get(label, label)

        if data["latency"]["t"]:
            ax1.plot(data["latency"]["t"], data["latency"]["v"],
                     color=color, linewidth=1.5, label=disp)
        if data["replicas"]["t"]:
            ax2.step(data["replicas"]["t"], data["replicas"]["v"],
                     color=color, linewidth=1.5, label=disp, where="post")

    ax1.axhline(0.5, color="red", linestyle="--", linewidth=1, label="SLO (0.5 s)")
    ax1.set_ylabel("p99 Latency (s)")
    ax1.set_title("Autoscaler Comparison — p99 Latency & Replica Count")
    ax1.legend()
    ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax1.grid(True, alpha=0.3)

    ax2.set_ylabel("Replicas (CPU cores)")
    ax2.set_xlabel("Time (s)")
    ax2.legend()
    ax2.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(DATA_DIR, "comparison.png")
    plt.savefig(out, dpi=150)
    print(f"Saved: {out}")
    plt.show()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    """Parse CLI arguments and run either --save (single experiment) or --compare (all three).

    --save: fetch metrics from Prometheus for the last --duration minutes,
            save to a JSON file, and generate a single-experiment PNG.
    --compare: load the three saved JSON files and generate the comparison PNG.
    Both modes can be combined in one call.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--prometheus", default=PROMETHEUS_DEFAULT)
    parser.add_argument("--label", choices=["custom_autoscaler", "hpa_70", "hpa_90"],
                        help="Label for this experiment run")
    parser.add_argument("--save", action="store_true",
                        help="Fetch from Prometheus and save data for this run")
    parser.add_argument("--duration", type=int, default=13,
                        help="Minutes of history to fetch (default: 13)")
    parser.add_argument("--compare", action="store_true",
                        help="Load all saved runs and plot comparison figure")
    args = parser.parse_args()

    if args.save:
        if not args.label:
            parser.error("--label is required with --save")
        data = fetch_experiment(args.prometheus, args.duration, label=args.label)
        json_path = os.path.join(DATA_DIR, f"{args.label}.json")
        with open(json_path, "w") as f:
            json.dump(data, f)
        print(f"Data saved: {json_path}")
        plot_single(data, args.label, os.path.join(DATA_DIR, f"{args.label}.png"))

    if args.compare:
        all_data = {}
        for label in ["custom_autoscaler", "hpa_70", "hpa_90"]:
            json_path = os.path.join(DATA_DIR, f"{label}.json")
            if os.path.exists(json_path):
                with open(json_path) as f:
                    all_data[label] = json.load(f)
                print(f"Loaded: {json_path}")
            else:
                print(f"Missing: {json_path} (skipping)")
        if all_data:
            plot_comparison(all_data)
        else:
            print("No saved experiment data found. Run with --save first.")


if __name__ == "__main__":
    main()
