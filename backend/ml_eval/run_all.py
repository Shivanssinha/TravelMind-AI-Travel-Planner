"""
run_all.py — Single-command runner for TravelMind ML Evaluation (Tasks 2–4).

Usage:
    python backend/ml_eval/run_all.py
    python backend/ml_eval/run_all.py --labels backend/ml_eval/labels_proxy.csv
    python backend/ml_eval/run_all.py --labels backend/ml_eval/labels.csv --seed 42

Arguments:
    --labels      Path to labels CSV (default: backend/ml_eval/labels_proxy.csv)
    --results-dir Path to output directory (default: backend/ml_eval/results)
    --seed        Random seed (default: 42)

All outputs are written to --results-dir. Files are marked PROXY when
labels_proxy.csv is used. Re-run with --labels backend/ml_eval/labels.csv
when human labels are ready — no code changes needed.

NOTE: This script does NOT generate labels (run generate_dataset.py first).
      It runs: evaluate.py -> train_weights.py -> latency_bench.py
"""

import argparse
import sys
import os
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup — allow running from repo root or from ml_eval/ itself
# ---------------------------------------------------------------------------
THIS_DIR = Path(__file__).parent.resolve()
BACKEND_DIR = THIS_DIR.parent
REPO_ROOT = BACKEND_DIR.parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# ---------------------------------------------------------------------------
# CLI arguments
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="TravelMind ML Evaluation runner (Tasks 2–4)")
    p.add_argument(
        "--labels",
        default=str(THIS_DIR / "labels_proxy.csv"),
        help="Path to labels CSV (default: labels_proxy.csv)",
    )
    p.add_argument(
        "--results-dir",
        default=str(THIS_DIR / "results"),
        help="Directory for all output files (default: backend/ml_eval/results)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for train/test split and bootstrap CI (default: 42)",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Import task modules
# ---------------------------------------------------------------------------
def import_tasks():
    """Import evaluate, train_weights, latency_bench from the same directory."""
    import importlib.util

    tasks = {}
    for name in ("evaluate", "train_weights", "latency_bench"):
        spec = importlib.util.spec_from_file_location(name, THIS_DIR / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        tasks[name] = mod
    return tasks


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def banner(text: str):
    line = "=" * 70
    print(f"\n{line}")
    print(f"  {text}")
    print(f"{line}")


def check_labels_file(labels_path: str):
    p = Path(labels_path)
    if not p.exists():
        print(f"\n[ERROR] Labels file not found: {labels_path}")
        print("Run generate_dataset.py first:")
        print("  python backend/ml_eval/generate_dataset.py")
        sys.exit(1)
    is_proxy = "proxy" in p.name.lower()
    if is_proxy:
        print("\n⚠  WARNING: Using PROXY labels — results are circular sanity checks,")
        print("   not independent human-judged metrics. See README.md §Limitations.")
    return is_proxy


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    labels_path = str(Path(args.labels).resolve())
    results_dir = str(Path(args.results_dir).resolve())
    seed = args.seed

    is_proxy = check_labels_file(labels_path)
    suffix = "_PROXY" if is_proxy else "_HUMAN"

    # Route human evaluation to results/human/ if default results_dir was provided
    if not is_proxy and Path(results_dir) == THIS_DIR / "results":
        results_dir = str(THIS_DIR / "results" / "human")

    os.makedirs(results_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("  TravelMind ML Evaluation — run_all.py")
    print("=" * 70)
    print(f"  Labels file : {labels_path}")
    print(f"  Results dir : {results_dir}")
    print(f"  Random seed : {seed}")
    print(f"  Mode        : {'PROXY (sanity check)' if is_proxy else 'HUMAN (ground truth)'}")

    tasks = import_tasks()
    overall_start = time.perf_counter()

    # Convert to Path objects (task functions expect Path, not str)
    labels_path_obj = Path(labels_path)
    results_dir_obj = Path(results_dir)

    # -----------------------------------------------------------------------
    # Task 2: Baselines + ablation
    # -----------------------------------------------------------------------
    banner("TASK 2 — Baselines and Ablation (evaluate.py)")
    t0 = time.perf_counter()
    try:
        tasks["evaluate"].run_evaluation(
            labels_path=labels_path_obj,
            results_dir=results_dir_obj,
            seed=seed,
        )
        print(f"  ✅ Task 2 complete ({time.perf_counter() - t0:.1f}s)")
    except Exception as e:
        print(f"  ❌ Task 2 FAILED: {e}")
        raise

    # -----------------------------------------------------------------------
    # Task 3: Learn weights
    # -----------------------------------------------------------------------
    banner("TASK 3 — Learning Ranking Weights (train_weights.py)")
    t0 = time.perf_counter()
    try:
        tasks["train_weights"].train_and_evaluate_weights(
            labels_path=labels_path_obj,
            results_dir=results_dir_obj,
            seed=seed,
        )
        print(f"  ✅ Task 3 complete ({time.perf_counter() - t0:.1f}s)")
    except Exception as e:
        print(f"  ❌ Task 3 FAILED: {e}")
        raise

    # -----------------------------------------------------------------------
    # Task 4: Latency benchmark
    # -----------------------------------------------------------------------
    banner("TASK 4 — Latency Benchmark (latency_bench.py)")
    t0 = time.perf_counter()
    try:
        tasks["latency_bench"].run_latency_benchmark(results_dir=results_dir_obj)
        print(f"  ✅ Task 4 complete ({time.perf_counter() - t0:.1f}s)")
    except Exception as e:
        print(f"  ❌ Task 4 FAILED: {e}")
        raise

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    total = time.perf_counter() - overall_start
    banner("SUMMARY — All outputs written")

    result_files = sorted(Path(results_dir).iterdir())
    for f in result_files:
        print(f"  {f.name}")

    proxy_note = " (PROXY — circular, sanity-check only)" if is_proxy else " (HUMAN labels)"
    print(f"\n  Labels used  : {Path(labels_path).name}{proxy_note}")
    print(f"  Total runtime: {total:.1f}s")
    print("\n  To rerun with human labels:")
    print("    python backend/ml_eval/run_all.py --labels backend/ml_eval/labels.csv")
    print("\n  See backend/ml_eval/results/results.md for paste-ready IEEE tables.")
    print("  See backend/ml_eval/README.md for full methodology and limitations.\n")


# ---------------------------------------------------------------------------
# Entry point — also expose callable API for testing
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
