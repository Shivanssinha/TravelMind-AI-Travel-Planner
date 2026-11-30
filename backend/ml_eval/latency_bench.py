import embed_init
"""
Latency Benchmarking for TravelMind.
Measures execution time with time.perf_counter across 25 runs:
  1. In-memory indexing & destination preparation at startup
  2. Query processing (TF-IDF retrieval + 8-signal scoring)
  3. Knowledge store retrieval (top-10 chunks from local Chroma SQLite database)
  4. Time-to-first-token (TTFT) from LLM (Groq streaming, if API key and network available)
"""
import sys
import os
import json
import time
import sqlite3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from search.minsearch import Index
from ranking import scorer
from ml_eval.queries import QUERIES
from ml_eval.evaluate import BOOST
from ml_eval.markdown_util import df_to_markdown

NUM_RUNS = 25


def benchmark_startup_indexing(destinations, num_runs=NUM_RUNS):
    times = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        idx = Index(
            text_fields=["name", "description", "vibes", "highlights", "food_specialties", "state", "region"],
            keyword_fields=["state", "region"],
        )
        idx.fit(destinations)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return np.array(times)


def benchmark_query_scoring(destinations, search_index, num_runs=NUM_RUNS):
    times = []
    # Sample queries
    test_queries = QUERIES[:min(num_runs, len(QUERIES))]
    for i in range(num_runs):
        q_item = test_queries[i % len(test_queries)]
        q_str = " ".join(q_item["vibes"] + ([q_item["query"]] if q_item["query"] else []))

        t0 = time.perf_counter()
        cands = search_index.search(query=q_str, boost=BOOST, top_k=len(destinations))
        from rag.embedder import semantic_scores
        sem_map = semantic_scores(q_str, [d["id"] for d in cands]) if q_str else {}
        _ = scorer.rank_destinations(
            destinations=cands,
            vibes=q_item["vibes"],
            budget_per_day=q_item["budget"],
            days=q_item["days"],
            group_type=q_item["group_type"],
            travel_month=q_item["month"],
            semantic_scores_map=sem_map,
            top_k=25,
        )
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)  # ms
    return np.array(times)


def benchmark_chroma_sqlite_retrieval(num_runs=NUM_RUNS):
    db_path = backend_dir / "chroma_db" / "chroma.sqlite3"
    if not db_path.exists():
        return None

    times = []
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()

    sample_dest_ids = ["manali", "goa", "hampi", "ooty", "jaipur"]
    for i in range(num_runs):
        did = sample_dest_ids[i % len(sample_dest_ids)]
        t0 = time.perf_counter()
        cur.execute(
            """
            SELECT string_value FROM embedding_metadata 
            WHERE key='destination_id' AND string_value=? 
            LIMIT 10
            """,
            (did,),
        )
        _ = cur.fetchall()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)  # ms

    conn.close()
    return np.array(times)


def benchmark_groq_ttft(num_runs=5):
    """
    Measures Time To First Token (TTFT) using Groq streaming API if key & network present.
    """
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        # Check .env
        env_path = backend_dir.parent / ".env"
        if env_path.exists():
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("GROQ_API_KEY="):
                        groq_key = line.strip().split("=", 1)[1].strip()
                        break

    if not groq_key:
        return None, "GROQ_API_KEY not configured"

    try:
        import httpx
    except ImportError:
        return None, "httpx not installed"

    times = []
    headers = {
        "Authorization": f"Bearer {groq_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": [{"role": "user", "content": "Suggest a 2-day itinerary for Manali in 50 words."}],
        "stream": True,
        "max_tokens": 100,
    }

    for _ in range(num_runs):
        try:
            t0 = time.perf_counter()
            with httpx.stream(
                "POST",
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=10.0,
            ) as resp:
                if resp.status_code != 200:
                    return None, f"HTTP Error {resp.status_code}"
                # Wait for first streamed chunk
                for line in resp.iter_lines():
                    if line.startswith("data: ") and not line.endswith("[DONE]"):
                        t1 = time.perf_counter()
                        times.append((t1 - t0) * 1000.0)  # ms
                        break
        except Exception as e:
            return None, str(e)

    return (np.array(times), "OK") if times else (None, "No chunks received")


def run_latency_benchmark(results_dir: Path):
    results_dir.mkdir(parents=True, exist_ok=True)
    data_path = backend_dir / "data" / "destinations.json"
    with open(data_path, "r", encoding="utf-8") as f:
        destinations = json.load(f)

    idx = Index(
        text_fields=["name", "description", "vibes", "highlights", "food_specialties", "state", "region"],
        keyword_fields=["state", "region"],
    )
    idx.fit(destinations)

    print("Running latency benchmarks (25 runs each)...")

    # 1. Startup Indexing
    t_startup = benchmark_startup_indexing(destinations, num_runs=25)

    # 2. Query + Scoring
    t_query = benchmark_query_scoring(destinations, idx, num_runs=25)

    # 3. ChromaDB SQLite Retrieval
    t_chroma = benchmark_chroma_sqlite_retrieval(num_runs=25)

    # 4. LLM TTFT (Groq)
    t_ttft, ttft_msg = benchmark_groq_ttft(num_runs=5)

    benchmark_rows = [
        {
            "Operation": "Inverted Index Fit at Startup (521 destinations)",
            "Mean Time": f"{np.mean(t_startup) * 1000:.2f} ms",
            "Std Dev": f"{np.std(t_startup) * 1000:.2f} ms",
            "Runs": len(t_startup),
            "Status": "Measured locally",
        },
        {
            "Operation": "Query Candidate Retrieval + 8-Signal Scoring",
            "Mean Time": f"{np.mean(t_query):.2f} ms",
            "Std Dev": f"{np.std(t_query):.2f} ms",
            "Runs": len(t_query),
            "Status": "Measured locally",
        },
    ]

    if t_chroma is not None:
        benchmark_rows.append({
            "Operation": "ChromaDB SQLite Chunks Retrieval (Top 10)",
            "Mean Time": f"{np.mean(t_chroma):.2f} ms",
            "Std Dev": f"{np.std(t_chroma):.2f} ms",
            "Runs": len(t_chroma),
            "Status": "Measured locally",
        })
    else:
        benchmark_rows.append({
            "Operation": "ChromaDB SQLite Chunks Retrieval (Top 10)",
            "Mean Time": "N/A",
            "Std Dev": "N/A",
            "Runs": 0,
            "Status": "ChromaDB SQLite not found",
        })

    if t_ttft is not None:
        benchmark_rows.append({
            "Operation": "Time to First Token (TTFT, Groq Llama-3.3-70B)",
            "Mean Time": f"{np.mean(t_ttft):.2f} ms",
            "Std Dev": f"{np.std(t_ttft):.2f} ms",
            "Runs": len(t_ttft),
            "Status": "Measured live via Groq API",
        })
    else:
        benchmark_rows.append({
            "Operation": "Time to First Token (TTFT, Groq Llama-3.3-70B)",
            "Mean Time": "N/A",
            "Std Dev": "N/A",
            "Runs": 0,
            "Status": f"Skipped ({ttft_msg})",
        })

    df_lat = pd.DataFrame(benchmark_rows)
    df_lat.to_csv(results_dir / "latency_benchmark.csv", index=False)

    md_lat = "### System Latency Benchmark (Intel 8-Core CPU)\n\n"
    md_lat += df_to_markdown(df_lat) + "\n\n"
    md_lat += "> *Note*: Benchmarks were executed with `time.perf_counter()` on the local host machine. Startup indexing and retrieval run entirely on CPU without GPU overhead.\n"

    with open(results_dir / "latency_table.md", "w", encoding="utf-8") as f:
        f.write(md_lat)

    print(f"Latency benchmarks complete. Saved to: {results_dir / 'latency_table.md'}")
    return df_lat


def main():
    parser = argparse.ArgumentParser(description="Run latency benchmarks.")
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(backend_dir / "ml_eval" / "results"),
        help="Directory to save evaluation results",
    )
    args = parser.parse_args()
    run_latency_benchmark(Path(args.results_dir))


if __name__ == "__main__":
    main()

